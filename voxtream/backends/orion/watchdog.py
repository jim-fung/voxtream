"""Worker crash/hang watchdog (ORX-406).

PRD §5.4 acceptance: "Main process remains responsive and replaces or disables
a failed worker within a bound." The existing runner already had a 300s
``subprocess.run`` timeout (mapped to ``ERR_TIMEOUT``), but that timeout is a
single in-line call — it does not detect a worker that is slowly drifting, and
it cannot be composed with the rotation policy without a separate observer.

This module is that separate observer. A :class:`WorkerWatchdog` wraps a frame
lifecycle (``begin_frame`` → ``end_frame``) and, when a worker process is
attached via :meth:`WorkerWatchdog.start_monitor`, spawns a DAEMON thread that
polls the worker's heartbeat and process status. On a hard-deadline breach
(the "bound" the PRD requires) the monitor marks the worker HUNG, fires the
``on_hung`` callback, and raises :class:`WatchdogTimeout` into itself (caught
and logged — the caller never sees it on the monitor thread). On a
non-zero/signal-killed process exit it marks the worker DEAD and fires
``on_dead``.

Composition contract
--------------------

The watchdog reports state; it does not enforce rotation itself. The caller
wires ``on_hung``/``on_dead`` to drive
:class:`~voxtream.backends.orion.safety.WorkerRotationPolicy` (ORX-409) and
the existing :class:`~voxtream.backends.orion.errors.OrionError` taxonomy
(ORX-400). The watchdog MUST NOT duplicate :class:`SerializationGuard`
(ORX-506); it only records the busy invariant so a second ``begin_frame``
raises (the guard enforces serialization across frames).

Pure Python + stdlib (``threading``, ``subprocess``, ``time``, ``enum``,
``dataclasses``). No torch, no MLX, no ANE. This is a leaf module.
"""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from voxtream.backends.orion.errors import OrionError

# ---------------------------------------------------------------------------
# Deadline policy
# ---------------------------------------------------------------------------

#: Default poll interval for the monitor thread. Kept coarse so the monitor is
#: cheap; the hard deadline is the contract that matters. Tests inject a fake
#: clock and a near-zero poll interval rather than sleeping.
_DEFAULT_POLL_MS = 50


@dataclass(frozen=True)
class WatchdogDeadline:
    """Soft/hard heartbeat deadlines (the PRD "bound").

    Attributes:
        soft_ms: warn threshold. A frame BUSY past ``soft_ms`` since its last
            heartbeat is still considered live; the monitor records it but does
            not act. Lets a future telemetry hook surface slow workers without
            false-rotating them.
        hard_ms: failure threshold. A frame BUSY past ``hard_ms`` since its
            last heartbeat is declared HUNG. This is the "bound" the PRD
            acceptance gate requires. Must be >= ``soft_ms``.
    """

    soft_ms: int = 1000
    hard_ms: int = 5000

    def __post_init__(self) -> None:
        if self.soft_ms < 0:
            raise ValueError(f"soft_ms must be non-negative; got {self.soft_ms}")
        if self.hard_ms < self.soft_ms:
            raise ValueError(
                f"hard_ms ({self.hard_ms}) must be >= soft_ms ({self.soft_ms})"
            )


# ---------------------------------------------------------------------------
# Worker state
# ---------------------------------------------------------------------------


class WorkerState(Enum):
    """Lifecycle states a watched worker can be in.

    The state machine is::

        IDLE --begin_frame--> BUSY --end_frame--> IDLE
        BUSY --hard-deadline--> HUNG   (terminal until reset/disable)
        BUSY --process exit non-zero--> DEAD  (terminal until reset/disable)
        any --disable--> DISABLED      (hard terminal)
    """

    IDLE = "idle"
    BUSY = "busy"
    HUNG = "hung"
    DEAD = "dead"
    DISABLED = "disabled"


@dataclass(frozen=True)
class WorkerHealth:
    """Frozen snapshot of a worker's watched state at one instant.

    ``last_heartbeat`` is in :func:`time.monotonic` units (monotonic, not
    wall-clock, so it is unaffected by system time changes). All fields are
    copied under the watchdog's lock, so a snapshot is a consistent read.
    """

    last_heartbeat: float
    frames_in_flight: int
    last_error: OrionError | None
    state: WorkerState
    reason: str | None


# ---------------------------------------------------------------------------
# Failure signal
# ---------------------------------------------------------------------------


class WatchdogTimeout(Exception):
    """Raised by the monitor thread on a hard-deadline breach.

    The exception is raised *inside* the monitor thread (where it is caught
    and logged) so the thread exits cleanly; the caller observes the breach
    via the HUNG state, the ``on_hung`` callback, and (in the runner
    integration) the ``proc.communicate(timeout=...)`` that the watchdog's
    deadline has effectively shortened. The runner maps this to
    :attr:`OrionError.ERR_TIMEOUT`.
    """


# ---------------------------------------------------------------------------
# Watchdog errors (mirrors guards.py style)
# ---------------------------------------------------------------------------


class WatchdogBusy(RuntimeError):
    """Raised when ``begin_frame`` is called while a frame is already BUSY.

    Mirrors :class:`SerializationError` semantics: the watchdog reports the
    busy invariant; the surrounding :class:`SerializationGuard` enforces
    single-stream serialization across frames.
    """


class WatchdogDisabled(RuntimeError):
    """Raised when ``begin_frame`` is called on a DISABLED worker.

    A disabled worker must not accept new frames; the caller is expected to
    rotate to a fresh worker (or fail the request) before reusing the
    watchdog.
    """


# ---------------------------------------------------------------------------
# The watchdog
# ---------------------------------------------------------------------------


class WorkerWatchdog:
    """Tracks one worker's frame lifecycle and (optionally) monitors a process.

    The watchdog is constructed once per worker and reused across frames:
    ``begin_frame`` / ``end_frame`` bracket each depth frame, and
    ``start_monitor`` / ``stop_monitor`` bracket the subprocess that serves
    that frame. A clock callable (default :func:`time.monotonic`) is injected
    so tests can advance time without real sleeps.

    Thread-safety: every read/write of the watched fields is guarded by an
    internal lock, so :meth:`health` is a consistent snapshot and the monitor
    thread never races ``begin_frame`` / ``end_frame``.
    """

    def __init__(
        self,
        deadline: WatchdogDeadline | None = None,
        on_hung: Callable[[WorkerHealth], None] | None = None,
        on_dead: Callable[[WorkerHealth], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._deadline: WatchdogDeadline = deadline or WatchdogDeadline()
        self._on_hung = on_hung
        self._on_dead = on_dead
        self._clock = clock

        # Watched state. All five fields are read/written under ``_lock`` so
        # ``health()`` returns a consistent frozen snapshot.
        self._lock = threading.Lock()
        self._state: WorkerState = WorkerState.IDLE
        self._last_heartbeat: float = clock()
        self._frames_in_flight: int = 0
        self._last_error: OrionError | None = None
        self._reason: str | None = None

        # Monitor bookkeeping. ``_stop_event`` is set by ``stop_monitor`` and
        # polled by the monitor loop. ``_monitor_thread`` is held only so the
        # caller can join it; it is a DAEMON thread so a forgotten ``stop``
        # cannot keep the process alive.
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None

    # -- read-only config --------------------------------------------------

    @property
    def deadline(self) -> WatchdogDeadline:
        """The configured soft/hard deadline policy (read-only)."""
        return self._deadline

    # -- frame lifecycle ---------------------------------------------------

    def begin_frame(self) -> None:
        """Mark the worker BUSY and record the initial heartbeat.

        Raises :class:`WatchdogDisabled` if the worker has been disabled, and
        :class:`WatchdogBusy` if a frame is already in flight. Composes with
        :class:`SerializationGuard`: the watchdog reports the busy invariant;
        the guard enforces single-stream serialization.
        """
        with self._lock:
            if self._state is WorkerState.DISABLED:
                raise WatchdogDisabled(
                    "worker is disabled; rotate to a fresh worker before "
                    "reusing this watchdog"
                )
            if self._state is WorkerState.BUSY:
                raise WatchdogBusy(
                    "a frame is already in-flight; the watchdog is "
                    "single-frame — call end_frame() before begin_frame()"
                )
            # A HUNG/DEAD worker can be re-armed by a fresh begin_frame after
            # the caller has decided how to recover (rotate/retry). This
            # mirrors CancellationGuard.begin-after-cancel semantics.
            self._state = WorkerState.BUSY
            self._last_heartbeat = self._clock()
            self._frames_in_flight += 1
            self._last_error = None
            self._reason = None

    def heartbeat(self) -> None:
        """Refresh ``last_heartbeat`` for the in-flight frame.

        A no-op if no frame is in flight (the runner may call this from a
        progress hook between frames; it must not raise in that case).
        """
        with self._lock:
            if self._state is WorkerState.BUSY:
                self._last_heartbeat = self._clock()

    def end_frame(self, error: OrionError | None = None) -> None:
        """Mark the worker IDLE and record the frame's terminal error.

        Always called by the runner's ``finally`` block, whether the frame
        succeeded, failed natively, or was timed out by the monitor. Records
        the error (``None`` for success) so the next :meth:`health` snapshot
        carries the most recent failure.
        """
        with self._lock:
            # Only BUSY transitions to IDLE here. If the monitor already moved
            # the worker to HUNG/DEAD, end_frame must not clobber that
            # terminal state — the caller learns the failure via health() and
            # the on_hung/on_dead callback, not via state being reset.
            if self._state is WorkerState.BUSY:
                self._state = WorkerState.IDLE
            self._last_error = error
            self._frames_in_flight = 0

    def disable(self, reason: str) -> None:
        """Mark the worker DISABLED; further ``begin_frame`` calls raise.

        Used when the host decides a worker is unrecoverable (e.g. repeated
        HUNG/DEAD transitions) and wants a hard stop on new frames. The
        reason is recorded on the next :meth:`health` snapshot.
        """
        with self._lock:
            self._state = WorkerState.DISABLED
            self._reason = reason
            self._frames_in_flight = 0

    # -- snapshot ----------------------------------------------------------

    def health(self) -> WorkerHealth:
        """Return a frozen, consistent snapshot of the watched state."""
        with self._lock:
            return WorkerHealth(
                last_heartbeat=self._last_heartbeat,
                frames_in_flight=self._frames_in_flight,
                last_error=self._last_error,
                state=self._state,
                reason=self._reason,
            )

    # -- monitor -----------------------------------------------------------

    def start_monitor(
        self,
        proc: subprocess.Popen | None,
        *,
        frame_label: str = "",
        poll_ms: int = _DEFAULT_POLL_MS,
    ) -> threading.Thread:
        """Spawn a DAEMON thread that watches ``proc`` and the heartbeat.

        The monitor exits when any of these becomes true:

        * the worker leaves the BUSY state (``end_frame``/``disable`` was
          called from the main thread), or
        * the monitored process exits (zero, non-zero, or signal), or
        * :meth:`stop_monitor` sets the stop event, or
        * the heartbeat breaches the hard deadline (the monitor declares HUNG,
          fires ``on_hung``, then exits).

        On a hard-deadline breach the monitor raises
        :class:`WatchdogTimeout` *into itself* (caught and logged) so the
        thread exits cleanly rather than propagating into the interpreter's
        default exception handler. The caller observes the breach via the
        HUNG state and the ``on_hung`` callback.

        Returns the spawned thread (DAEMON) so the caller may ``join`` it via
        :meth:`stop_monitor`. ``proc`` may be ``None`` for a pure-heartbeat
        monitor (no process-death detection; useful for tests of the hang
        path without spawning a child).
        """
        # Reset the stop event so a reused watchdog can start a fresh monitor.
        self._stop_event.clear()

        thread = threading.Thread(
            target=self._monitor_loop,
            name=f"orion-watchdog-{frame_label}" if frame_label else "orion-watchdog",
            args=(proc, poll_ms),
            daemon=True,  # never block process exit
        )
        self._monitor_thread = thread
        thread.start()
        return thread

    def stop_monitor(self, timeout_ms: int = 100) -> None:
        """Signal the monitor to exit and join it.

        Idempotent: safe to call from a ``finally`` block even if no monitor
        was started, or if it already exited. The join is bounded so a
        runaway monitor cannot hang shutdown.
        """
        self._stop_event.set()
        thread = self._monitor_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_ms / 1000.0)
        self._monitor_thread = None

    # -- monitor internals -------------------------------------------------

    def _monitor_loop(self, proc: subprocess.Popen | None, poll_ms: int) -> None:
        """Poll loop run by the monitor thread.

        Designed to be cheap: each iteration checks the heartbeat under the
        lock, polls the process status (non-blocking), and sleeps for
        ``poll_ms``. The clock is injected, so tests advance time without
        real sleeps.
        """
        hard_s = self._deadline.hard_ms / 1000.0
        sleep_s = max(poll_ms, 1) / 1000.0
        try:
            while True:
                if self._stop_event.is_set():
                    return

                # 1) Heartbeat / hard-deadline check.
                with self._lock:
                    state = self._state
                    last_hb = self._last_heartbeat
                if state is not WorkerState.BUSY:
                    # Frame ended (IDLE) or worker moved to a terminal state
                    # (HUNG/DEAD/DISABLED) — monitor's job is done.
                    return
                now = self._clock()
                if now - last_hb > hard_s:
                    self._declare_hung(frame_label=None)
                    return

                # 2) Process-death check. ``poll()`` is non-blocking; None
                # means still running. A non-None returncode means the child
                # exited (zero, non-zero, or signal). Zero exits are handled
                # by the runner via end_frame(); we only declare DEAD for a
                # non-zero/signal exit so a clean shutdown is not mis-reported
                # as a crash.
                if proc is not None:
                    rc = proc.poll()
                    if rc is not None and rc != 0:
                        self._declare_dead(rc)
                        return

                # 3) Sleep cooperatively so stop_monitor can wake us promptly.
                self._stop_event.wait(timeout=sleep_s)
        except WatchdogTimeout:
            # Expected: raised inside _declare_hung to short-circuit the loop.
            return
        except Exception:  # noqa: BLE001 - monitor must never propagate
            # A monitor-thread crash must not take the process down. The
            # failure is observable via health() (state stays BUSY and the
            # runner's communicate(timeout=...) will still fire).
            return

    def _declare_hung(self, *, frame_label: str | None) -> None:
        """Mark the worker HUNG, fire ``on_hung``, then raise WatchdogTimeout.

        Raising here short-circuits the monitor loop; the exception is caught
        in :meth:`_monitor_loop` (or propagates out of ``start_monitor``'s
        thread into the caught wrapper).
        """
        with self._lock:
            if self._state is WorkerState.BUSY:
                self._state = WorkerState.HUNG
                self._reason = (
                    f"heartbeat breached hard deadline "
                    f"({self._deadline.hard_ms}ms)"
                )
            snapshot = self.health_locked()
        if self._on_hung is not None:
            try:
                self._on_hung(snapshot)
            except Exception:  # noqa: BLE001 - callback errors are isolated
                pass
        raise WatchdogTimeout(
            f"worker declared HUNG after {self._deadline.hard_ms}ms "
            f"without heartbeat"
        )

    def _declare_dead(self, returncode: int) -> None:
        """Mark the worker DEAD and fire ``on_dead``. Does not raise."""
        with self._lock:
            if self._state is WorkerState.BUSY:
                self._state = WorkerState.DEAD
                self._reason = f"monitored process exited with {returncode}"
            snapshot = self.health_locked()
        if self._on_dead is not None:
            try:
                self._on_dead(snapshot)
            except Exception:  # noqa: BLE001 - callback errors are isolated
                pass

    # -- locked snapshot helper -------------------------------------------

    def health_locked(self) -> WorkerHealth:
        """Build a snapshot assuming ``self._lock`` is already held.

        Lets ``_declare_hung``/``_declare_dead`` read a consistent snapshot
        in the same critical section that mutated state, without re-entering
        the (non-reentrant) lock.
        """
        return WorkerHealth(
            last_heartbeat=self._last_heartbeat,
            frames_in_flight=self._frames_in_flight,
            last_error=self._last_error,
            state=self._state,
            reason=self._reason,
        )


__all__ = [
    "WatchdogDeadline",
    "WatchdogDisabled",
    "WatchdogBusy",
    "WatchdogTimeout",
    "WorkerHealth",
    "WorkerState",
    "WorkerWatchdog",
]
