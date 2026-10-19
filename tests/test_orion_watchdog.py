"""Unit tests for the worker crash/hang watchdog (ORX-406).

Pure Python, no ANE, no compile budget. The monitor's clock is injected so the
HUNG path is exercised without real sleeps > 50ms; the DEAD path uses real
short-lived subprocesses (``false`` exits 1; ``kill -9 $$`` is signal-killed).
Verifies:

* begin/end frame lifecycle and the busy invariant.
* monitor declares HUNG on a hard-deadline breach (fake clock).
* monitor declares DEAD on a non-zero/signal process exit.
* the monitor thread exits cleanly on frame end (no leaked thread).
* on_hung/on_dead callbacks fire with a correct WorkerHealth snapshot.
* disable() blocks further begin_frame().
* WatchdogTimeout is raised by the monitor on a hard-deadline breach.
* OrionRunner() without a watchdog still works (backward-compat).
* composition: on_hung drives WorkerRotationPolicy (ORX-409).
"""

from __future__ import annotations

import subprocess
import threading
import time

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.errors import OrionError
from voxtream.backends.orion.runner import HIDDEN_SHAPE, OrionDepthEvalRequest, OrionRunner
from voxtream.backends.orion.safety import WorkerRotationPolicy, WorkerRotationReason
from voxtream.backends.orion.watchdog import (
    WatchdogBusy,
    WatchdogDeadline,
    WatchdogDisabled,
    WatchdogTimeout,
    WorkerHealth,
    WorkerState,
    WorkerWatchdog,
)

# ---------------------------------------------------------------------------
# Fake clock helper
# ---------------------------------------------------------------------------


class _FakeClock:
    """A controllable monotonic clock for deterministic monitor tests.

    ``now()`` returns the current fake time; tests call ``advance()`` to move
    it forward. The monitor reads the clock via the injected callable, so no
    real sleeping is required to breach a deadline.
    """

    def __init__(self, start: float = 0.0) -> None:
        self._t = start
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._t

    def advance(self, dt: float) -> None:
        with self._lock:
            self._t += dt


# ---------------------------------------------------------------------------
# 1. begin_frame then end_frame(None) leaves state IDLE, no error
# ---------------------------------------------------------------------------


def test_begin_then_end_leaves_idle_no_error():
    wd = WorkerWatchdog()
    wd.begin_frame()
    h = wd.health()
    assert h.state is WorkerState.BUSY
    assert h.frames_in_flight == 1
    assert h.last_error is None
    wd.end_frame(None)
    h = wd.health()
    assert h.state is WorkerState.IDLE
    assert h.frames_in_flight == 0
    assert h.last_error is None  # success records no error


def test_end_frame_records_error():
    wd = WorkerWatchdog()
    wd.begin_frame()
    wd.end_frame(OrionError.ERR_EVAL_FAILED)
    h = wd.health()
    assert h.state is WorkerState.IDLE
    assert h.last_error is OrionError.ERR_EVAL_FAILED


def test_health_snapshot_is_frozen():
    wd = WorkerWatchdog()
    wd.begin_frame()
    snap = wd.health()
    wd.end_frame(None)
    # The snapshot must not change when the live state does (copy-on-read).
    assert snap.state is WorkerState.BUSY
    assert wd.health().state is WorkerState.IDLE


# ---------------------------------------------------------------------------
# 2. begin_frame twice raises (busy invariant)
# ---------------------------------------------------------------------------


def test_begin_frame_twice_raises_busy():
    wd = WorkerWatchdog()
    wd.begin_frame()
    with pytest.raises(WatchdogBusy):
        wd.begin_frame()


# ---------------------------------------------------------------------------
# WatchdogDeadline validation
# ---------------------------------------------------------------------------


def test_deadline_defaults():
    d = WatchdogDeadline()
    assert d.soft_ms == 1000
    assert d.hard_ms == 5000


def test_deadline_rejects_hard_below_soft():
    with pytest.raises(ValueError, match="hard_ms"):
        WatchdogDeadline(soft_ms=2000, hard_ms=1000)


def test_deadline_rejects_negative_soft():
    with pytest.raises(ValueError, match="soft_ms"):
        WatchdogDeadline(soft_ms=-1, hard_ms=10)


# ---------------------------------------------------------------------------
# 3. Monitor declares HUNG when hard_ms elapses without heartbeat (fake clock)
# ---------------------------------------------------------------------------


def test_monitor_declares_hung_on_hard_deadline_breach():
    """A BUSY frame whose heartbeat breaches hard_ms is declared HUNG.

    Uses a fake clock so the breach is instantaneous from wall-clock's view;
    the only real sleeping is the monitor's poll wait (1ms).
    """
    clock = _FakeClock()
    fired: list[WorkerHealth] = []
    wd = WorkerWatchdog(
        deadline=WatchdogDeadline(soft_ms=10, hard_ms=100),
        on_hung=lambda h: fired.append(h),
        clock=clock,
    )
    wd.begin_frame()
    # Advance the clock past the hard deadline BEFORE the monitor polls, so
    # the very first heartbeat check in the loop detects the breach.
    clock.advance(150)
    thread = wd.start_monitor(None, frame_label="hung", poll_ms=1)
    thread.join(timeout=2.0)

    assert not thread.is_alive(), "monitor thread must exit after declaring HUNG"
    h = wd.health()
    assert h.state is WorkerState.HUNG
    assert h.reason is not None
    assert "hard deadline" in h.reason
    # The on_hung callback fired exactly once with the HUNG snapshot.
    assert len(fired) == 1
    assert fired[0].state is WorkerState.HUNG


def test_monitor_does_not_declare_hung_within_soft_deadline():
    """A frame still inside its hard deadline is NOT declared HUNG."""
    clock = _FakeClock()
    fired: list[WorkerHealth] = []
    wd = WorkerWatchdog(
        deadline=WatchdogDeadline(soft_ms=50, hard_ms=1000),
        on_hung=lambda h: fired.append(h),
        clock=clock,
    )
    wd.begin_frame()
    thread = wd.start_monitor(None, poll_ms=2)
    # Let the monitor poll a few times while the clock stays well inside the
    # deadline. ~10ms of wall-clock, well under the 50ms real-sleep ceiling.
    # NB: clock units are seconds (monotonic), so advance(0.010) == 10ms,
    # far below the 1.0s (1000ms) hard deadline.
    time.sleep(0.010)
    clock.advance(0.010)
    time.sleep(0.010)
    wd.stop_monitor(timeout_ms=500)
    assert not thread.is_alive()
    assert wd.health().state is WorkerState.BUSY
    assert fired == []


# ---------------------------------------------------------------------------
# 4. Monitor declares DEAD when monitored process exits non-zero
# ---------------------------------------------------------------------------


def test_monitor_declares_dead_on_nonzero_exit():
    """A child exiting non-zero (``false``) is declared DEAD."""
    fired: list[WorkerHealth] = []
    wd = WorkerWatchdog(on_dead=lambda h: fired.append(h))
    wd.begin_frame()
    proc = subprocess.Popen(["false"])  # exits 1
    thread = wd.start_monitor(proc, frame_label="dead-false", poll_ms=2)
    proc.wait()
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    h = wd.health()
    assert h.state is WorkerState.DEAD
    assert h.reason is not None
    assert "exited with 1" in h.reason
    assert len(fired) == 1
    assert fired[0].state is WorkerState.DEAD


def test_monitor_declares_dead_on_signal_kill():
    """A child killed by a signal (``kill -9 $$``) is declared DEAD."""
    fired: list[WorkerHealth] = []
    wd = WorkerWatchdog(on_dead=lambda h: fired.append(h))
    wd.begin_frame()
    proc = subprocess.Popen(["sh", "-c", "kill -9 $$"])  # signal-killed (-9)
    thread = wd.start_monitor(proc, frame_label="dead-sig", poll_ms=2)
    proc.wait()
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    h = wd.health()
    assert h.state is WorkerState.DEAD
    assert h.reason is not None
    assert "exited with -9" in h.reason
    assert len(fired) == 1


def test_monitor_clean_exit_is_not_dead():
    """A child exiting 0 does NOT get declared DEAD (handled by end_frame).

    A zero exit is a clean shutdown the runner maps to OK via end_frame(); the
    monitor must not mis-report it as a crash.
    """
    fired: list[WorkerHealth] = []
    wd = WorkerWatchdog(on_dead=lambda h: fired.append(h))
    wd.begin_frame()
    proc = subprocess.Popen(["true"])  # exits 0
    thread = wd.start_monitor(proc, poll_ms=2)
    proc.wait()
    # The frame is ended by the caller (the runner's finally). Simulate that:
    wd.end_frame(OrionError.OK)
    wd.stop_monitor(timeout_ms=500)
    assert not thread.is_alive()
    assert fired == []
    assert wd.health().state is WorkerState.IDLE


# ---------------------------------------------------------------------------
# 5. Monitor thread exits cleanly on frame end (no leaked thread)
# ---------------------------------------------------------------------------


def test_monitor_exits_on_frame_end():
    """end_frame(IDLE) makes the monitor exit; no leaked thread."""
    wd = WorkerWatchdog()
    wd.begin_frame()
    thread = wd.start_monitor(None, poll_ms=2)
    wd.end_frame(None)
    wd.stop_monitor(timeout_ms=500)
    assert thread.is_alive() is False


def test_monitor_exits_on_disable():
    """disable() also makes the monitor exit (terminal state)."""
    wd = WorkerWatchdog()
    wd.begin_frame()
    thread = wd.start_monitor(None, poll_ms=2)
    wd.disable("unrecoverable")
    wd.stop_monitor(timeout_ms=500)
    assert thread.is_alive() is False
    assert wd.health().state is WorkerState.DISABLED


# ---------------------------------------------------------------------------
# 6. on_hung / on_dead callbacks fire with correct WorkerHealth
# ---------------------------------------------------------------------------


def test_on_hung_callback_receives_hung_snapshot():
    clock = _FakeClock()
    received: list[WorkerHealth] = []
    wd = WorkerWatchdog(
        deadline=WatchdogDeadline(soft_ms=5, hard_ms=50),
        on_hung=lambda h: received.append(h),
        clock=clock,
    )
    wd.begin_frame()
    clock.advance(60)
    t = wd.start_monitor(None, poll_ms=1)
    t.join(timeout=2.0)
    assert len(received) == 1
    snap = received[0]
    assert isinstance(snap, WorkerHealth)
    assert snap.state is WorkerState.HUNG
    assert snap.frames_in_flight == 1
    assert snap.reason is not None


def test_on_dead_callback_receives_dead_snapshot():
    received: list[WorkerHealth] = []
    wd = WorkerWatchdog(on_dead=lambda h: received.append(h))
    wd.begin_frame()
    proc = subprocess.Popen(["false"])
    t = wd.start_monitor(proc, poll_ms=2)
    proc.wait()
    t.join(timeout=2.0)
    assert len(received) == 1
    snap = received[0]
    assert snap.state is WorkerState.DEAD
    assert snap.frames_in_flight == 1


def test_callbacks_are_isolated_from_callback_exceptions():
    """A callback that raises must not crash the monitor or suppress state."""
    clock = _FakeClock()

    def bad_cb(_h: WorkerHealth) -> None:
        raise RuntimeError("callback exploded")

    wd = WorkerWatchdog(
        deadline=WatchdogDeadline(soft_ms=5, hard_ms=50),
        on_hung=bad_cb,
        clock=clock,
    )
    wd.begin_frame()
    clock.advance(60)
    t = wd.start_monitor(None, poll_ms=1)
    t.join(timeout=2.0)
    assert not t.is_alive()
    # The state still moved to HUNG despite the callback raising.
    assert wd.health().state is WorkerState.HUNG


# ---------------------------------------------------------------------------
# 7. disable(reason) prevents further begin_frame
# ---------------------------------------------------------------------------


def test_disable_prevents_begin_frame():
    wd = WorkerWatchdog()
    wd.disable("repeated hangs")
    with pytest.raises(WatchdogDisabled):
        wd.begin_frame()
    h = wd.health()
    assert h.state is WorkerState.DISABLED
    assert h.reason == "repeated hangs"


def test_disable_after_hung_then_begin_still_disabled():
    wd = WorkerWatchdog()
    wd.disable("done")
    # Re-disable is idempotent; begin_frame keeps raising.
    wd.disable("again")
    with pytest.raises(WatchdogDisabled):
        wd.begin_frame()


# ---------------------------------------------------------------------------
# 8. WatchdogTimeout raised by monitor on hard-deadline breach
# ---------------------------------------------------------------------------


def test_watchdog_timeout_is_raised_internally(monkeypatch):
    """_declare_hung raises WatchdogTimeout (caught by the monitor loop).

    The exception never escapes to the caller (the monitor catches and logs
    it), but the class is the public signal type the runner integrates with.
    We verify the raise directly and that the monitor thread swallows it.
    """
    clock = _FakeClock()
    captured: list[BaseException] = []

    # Wrap _declare_hung to capture the exception it raises.
    orig_declare_hung = WorkerWatchdog._declare_hung

    def spying_declare_hung(self, *, frame_label):
        try:
            orig_declare_hung(self, frame_label=frame_label)
        except WatchdogTimeout as exc:
            captured.append(exc)
            raise

    monkeypatch.setattr(WorkerWatchdog, "_declare_hung", spying_declare_hung)

    wd = WorkerWatchdog(
        deadline=WatchdogDeadline(soft_ms=5, hard_ms=50),
        clock=clock,
    )
    wd.begin_frame()
    clock.advance(60)
    t = wd.start_monitor(None, poll_ms=1)
    t.join(timeout=2.0)

    assert not t.is_alive()
    assert len(captured) == 1
    assert isinstance(captured[0], WatchdogTimeout)
    assert "HUNG" in str(captured[0])


# ---------------------------------------------------------------------------
# 9. Backward-compat: OrionRunner() with no watchdog still works
# ---------------------------------------------------------------------------


def _hidden(fill: float = 0.0) -> np.ndarray:
    return np.full(HIDDEN_SHAPE, fill, dtype=np.float16)


def test_runner_without_watchdog_is_unaffected(tmp_path, monkeypatch):
    """No watchdog attached -> the existing subprocess.run path is used.

    Re-asserts one canonical runner behavior (timeout mapping) to prove the
    integration did not change the default path. The mocked subprocess
    contract is preserved because the watchdog path is also gated on
    ``not _subprocess_is_mocked()``.
    """

    def raising_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=300)

    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run", raising_run
    )
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    req = OrionDepthEvalRequest(
        export_dir=export_dir,
        hidden_cond=_hidden(1.0),
        hidden_uncond=_hidden(2.0),
        orion_binary=tmp_path / "absent-orion",
    )
    result = OrionRunner().eval_depth_frame(req)  # no watchdog kwarg
    assert result.success is False
    assert result.error is OrionError.ERR_TIMEOUT


def test_runner_accepts_watchdog_kwarg_without_error():
    """Constructing OrionRunner(watchdog=...) does not raise (opt-in wiring)."""
    wd = WorkerWatchdog()
    runner = OrionRunner(watchdog=wd)
    assert runner._watchdog is wd  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 10. Composition: HUNG worker triggers WorkerRotationPolicy (ORX-409)
# ---------------------------------------------------------------------------


def test_on_hung_drives_worker_rotation_policy():
    """A HUNG worker's on_hung callback drives WorkerRotationPolicy.

    The watchdog reports state; it does not rotate itself. The caller wires
    on_hung to ask the policy whether to rotate, and ERR_TIMEOUT maps to
    WORKER_HUNG (ORX-409). This is the documented composition contract.
    """
    from voxtream.backends.orion.ledger import CompileLedger

    clock = _FakeClock()
    policy = WorkerRotationPolicy()
    ledger = CompileLedger.create(planned=20, threshold=90)
    decisions: list[tuple[bool, WorkerRotationReason | None]] = []

    def on_hung(_health: WorkerHealth) -> None:
        # The runner maps a HUNG worker to ERR_TIMEOUT; the policy then
        # recommends rotation with reason WORKER_HUNG.
        should, reason = policy.should_rotate(
            ledger=ledger, reason=OrionError.ERR_TIMEOUT
        )
        decisions.append((should, reason))

    wd = WorkerWatchdog(
        deadline=WatchdogDeadline(soft_ms=5, hard_ms=50),
        on_hung=on_hung,
        clock=clock,
    )
    wd.begin_frame()
    clock.advance(60)
    t = wd.start_monitor(None, poll_ms=1)
    t.join(timeout=2.0)

    assert not t.is_alive()
    assert wd.health().state is WorkerState.HUNG
    assert len(decisions) == 1
    should_rotate, reason = decisions[0]
    assert should_rotate is True
    assert reason is WorkerRotationReason.WORKER_HUNG


# ---------------------------------------------------------------------------
# Integration: runner + watchdog with a REAL short-lived subprocess
# ---------------------------------------------------------------------------


def test_runner_watchdog_path_succeeds_with_real_subprocess(tmp_path):
    """The watchdog runner path completes a frame via Popen + monitor.

    Uses a stand-in script for the Orion binary so the full Popen +
    start_monitor + communicate + end_frame + stop_monitor lifecycle runs
    against a real (non-mocked) subprocess.
    """
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    fake_bin = tmp_path / "orion"
    # Minimal stand-in: write the expected outputs + evidence, exit 0.
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, json, os, numpy as np\n"
        "out = ev = None\n"
        "args = sys.argv[1:]\n"
        "i = 0\n"
        "while i < len(args):\n"
        "    if args[i] == '--output': out = args[i+1]; i += 2; continue\n"
        "    if args[i] == '--evidence': ev = args[i+1]; i += 2; continue\n"
        "    i += 1\n"
        "os.makedirs(out, exist_ok=True)\n"
        "shp = (1,1024,1,32)\n"
        "np.full(shp, 3.0, np.float16).tofile(out + '/final_norm_cond.fp16.bin')\n"
        "np.full(shp, 4.0, np.float16).tofile(out + '/final_norm_uncond.fp16.bin')\n"
        "json.dump({'compile_count_delta': 1, 'timing': {'full_loop': {'p99_ms': 60.0}}}, open(ev,'w'))\n"
        "sys.exit(0)\n"
    )
    fake_bin.chmod(0o755)

    wd = WorkerWatchdog(deadline=WatchdogDeadline(soft_ms=50, hard_ms=5000))
    runner = OrionRunner(watchdog=wd)
    req = OrionDepthEvalRequest(
        export_dir=export_dir,
        hidden_cond=_hidden(1.0),
        hidden_uncond=_hidden(2.0),
        max_compiles=3,
        orion_binary=fake_bin,
    )
    result = runner.eval_depth_frame(req)
    assert result.success is True
    assert result.error is OrionError.OK
    assert result.compile_count == 1
    # The watchdog returned to IDLE (end_frame ran in the runner's cleanup).
    assert wd.health().state is WorkerState.IDLE


def test_runner_watchdog_path_maps_nonzero_exit(tmp_path):
    """A non-zero exit through the watchdog path maps via _exit_code_to_error."""
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    fake_bin = tmp_path / "orion_fail"
    fake_bin.write_text("#!/usr/bin/env python3\nimport sys; sys.exit(7)\n")
    fake_bin.chmod(0o755)

    wd = WorkerWatchdog(deadline=WatchdogDeadline(hard_ms=5000))
    runner = OrionRunner(watchdog=wd)
    req = OrionDepthEvalRequest(
        export_dir=export_dir,
        hidden_cond=_hidden(),
        hidden_uncond=_hidden(),
        orion_binary=fake_bin,
    )
    result = runner.eval_depth_frame(req)
    assert result.success is False
    assert result.error is OrionError.ERR_WORKER_DIED  # exit 7
    h = wd.health()
    # end_frame recorded the mapped error; state is IDLE (not DEAD) because the
    # runner ends the frame from the main thread before the monitor observes it.
    assert h.state is WorkerState.IDLE
    assert h.last_error is OrionError.ERR_WORKER_DIED


def test_runner_watchdog_timeout_path_bounded(tmp_path):
    """A hanging subprocess is bounded by the watchdog's hard deadline.

    The hard deadline is 200ms; the frame must fail with ERR_TIMEOUT well
    inside the 300s absolute cap. This is the PRD "bound" acceptance.
    """
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    fake_bin = tmp_path / "orion_hang"
    fake_bin.write_text("#!/usr/bin/env python3\nimport time; time.sleep(3600)\n")
    fake_bin.chmod(0o755)

    wd = WorkerWatchdog(deadline=WatchdogDeadline(soft_ms=20, hard_ms=200))
    runner = OrionRunner(watchdog=wd)
    req = OrionDepthEvalRequest(
        export_dir=export_dir,
        hidden_cond=_hidden(),
        hidden_uncond=_hidden(),
        orion_binary=fake_bin,
    )
    t0 = time.monotonic()
    result = runner.eval_depth_frame(req)
    elapsed = time.monotonic() - t0
    assert result.success is False
    assert result.error is OrionError.ERR_TIMEOUT
    # Bounded: must return far inside the 300s cap (allow generous slack for
    # CI scheduling; the contract is "within a bound", not "exactly 200ms").
    assert elapsed < 5.0, f"watchdog failed to bound the hang: {elapsed:.2f}s"
    assert wd.health().last_error is OrionError.ERR_TIMEOUT
