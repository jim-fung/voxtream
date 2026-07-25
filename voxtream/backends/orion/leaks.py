"""IOSurface / resource leak accounting (ORX-402).

PRD ORX-402 acceptance gate: "Success, failure, cancellation, and worker death
return to a measured resource baseline." This module is the host-side
measurement. It does NOT replace the native G008 test (which wraps
``IOSurfaceCreate``/``IOSurfaceRelease`` to track
``g_surfaces_allocated``/``g_surfaces_freed`` on the ANE side); it mirrors that
discipline on the Python side for the resources the host owns and can observe:

* the per-frame temp directory the :class:`~voxtream.backends.orion.runner.OrionRunner`
  creates and removes;
* individual temp files written into those directories (best effort);
* the depth-eval subprocess the runner spawns;
* the ANE IOSurface count the worker reports back via the evidence JSON
  (``resources.surfaces_live``) — host-side mirror only, default 0 when the
  worker does not report.

The discipline is **copy-on-write**, matching
:class:`~voxtream.backends.orion.state.DepthFrameState`: counters are frozen
snapshots (:class:`ResourceBaseline`) and :meth:`ResourceBaseline.diff` reports
the growth between two snapshots without mutating either. The
:class:`ResourceAccountant` is the single mutable owner; :meth:`snapshot`
produces an immutable :class:`ResourceBaseline` a test or the failure matrix can
hold and later diff. The runner calls ``track_*`` on entry to a resource's
lifetime and ``release_*`` on exit (in a ``finally`` block), so a path that
returns to baseline produces a zero delta regardless of success, failure,
cancellation, or worker death.

Usage at a transaction boundary::

    accountant = ResourceAccountant()
    before = ResourceBaseline.baseline()      # zero reference point
    runner = OrionRunner(accountant=accountant)
    runner.eval_depth_frame(request)          # tracks/releases temp dir + subprocess
    accountant.assert_at_baseline(before)     # raises ResourceLeakError on a leak

Passing no accountant to :class:`~voxtream.backends.orion.runner.OrionRunner`
is zero-overhead and identical to today's behavior (ORX-402 is opt-in).

Pure Python + stdlib. No torch, no MLX, no ANE. Consumes zero compiler budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import-cycle guard only
    pass

# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------

#: Counter names :meth:`ResourceBaseline.diff` reports, in stable order. Kept as
#: a module constant so the leak message and the test assertions reference one
#: source of truth. Mirrors the ResourceBaseline field tuple.
_COUNTER_NAMES: tuple[str, ...] = (
    "temp_dirs_live",
    "temp_files_live",
    "subprocesses_live",
    "surfaces_accounted",
    "bytes_in_temp",
)

#: Lifecycle phases :meth:`ResourceAccountant.assert_at_baseline` accepts for
#: the ``when`` label. Matches the four outcomes the ORX-402 gate enumerates.
_VALID_WHEN: frozenset[str] = frozenset({"success", "failure", "cancel", "worker_death"})


@dataclass(frozen=True)
class ResourceBaseline:
    """Frozen snapshot of host-observable resource counts at one instant.

    Five counters, all defaulting to zero (a clean boundary):

    Attributes:
        temp_dirs_live: number of per-frame temp directories currently tracked
            by the accountant (the runner creates one per ``eval_depth_frame``
            call and removes it in a ``finally`` block).
        temp_files_live: number of individual temp files currently tracked by
            the accountant (best effort; the runner does not enumerate every
            file written into a temp dir, but a caller may track specific ones).
        subprocesses_live: number of Orion depth-eval subprocesses currently
            tracked by the accountant.
        surfaces_accounted: host-side mirror of the ANE IOSurface count the
            worker reported in its evidence JSON (``resources.surfaces_live``).
            This is accounting only — the worker is the source of truth for the
            real surface count. Defaults to 0 when the worker does not report.
        bytes_in_temp: aggregate bytes across the live temp dirs and files.
            Best effort, populated when the caller passes a byte estimate to
            :meth:`ResourceAccountant.track_temp_dir` /
            :meth:`ResourceAccountant.track_temp_file`.
    """

    temp_dirs_live: int = 0
    temp_files_live: int = 0
    subprocesses_live: int = 0
    surfaces_accounted: int = 0
    bytes_in_temp: int = 0

    def __post_init__(self) -> None:
        # Coerce + clamp so a buggy caller cannot construct a negative
        # counter (a release-without-track would otherwise produce -1, which
        # would mask a real leak in diff()).
        for name in _COUNTER_NAMES:
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int; got {type(value).__name__}"
                )
            if value < 0:
                raise ValueError(
                    f"{name} must be non-negative; got {value}"
                )

    # -- capture / compare -------------------------------------------------

    @classmethod
    def baseline(cls, accountant: "ResourceAccountant | None" = None) -> "ResourceBaseline":
        """Return a frozen capture of current counts as a reference point.

        With no argument this is the all-zero clean baseline. With an
        ``accountant`` it returns that accountant's current
        :meth:`ResourceAccountant.snapshot` — so a caller writes
        ``before = ResourceBaseline.baseline(accountant)`` at a transaction
        boundary and later diffs against a fresh snapshot. Zero deltas are
        expected at a clean boundary.
        """
        if accountant is None:
            return cls()
        return accountant.snapshot()

    def diff(self, other: "ResourceBaseline") -> "ResourceDelta":
        """Return the per-counter growth of ``self`` relative to ``other``.

        Each delta field carries the ``expected`` (from ``other``), ``actual``
        (from ``self``), and ``excess`` (``actual - expected``) for one counter.
        A positive ``excess`` means the counter has GROWN since ``other`` (a
        potential leak); a non-positive ``excess`` means it has not.
        :meth:`ResourceAccountant.assert_at_baseline` treats any excess above
        the tolerance as a leak.
        """
        if not isinstance(other, ResourceBaseline):
            raise TypeError(
                f"other must be ResourceBaseline; got {type(other).__name__}"
            )
        return ResourceDelta(
            temp_dirs_live=_counter_delta(
                "temp_dirs_live", other.temp_dirs_live, self.temp_dirs_live
            ),
            temp_files_live=_counter_delta(
                "temp_files_live", other.temp_files_live, self.temp_files_live
            ),
            subprocesses_live=_counter_delta(
                "subprocesses_live",
                other.subprocesses_live,
                self.subprocesses_live,
            ),
            surfaces_accounted=_counter_delta(
                "surfaces_accounted",
                other.surfaces_accounted,
                self.surfaces_accounted,
            ),
            bytes_in_temp=_counter_delta(
                "bytes_in_temp", other.bytes_in_temp, self.bytes_in_temp
            ),
        )


@dataclass(frozen=True)
class _CounterDelta:
    """Per-counter ``expected`` / ``actual`` / ``excess`` triple (internal).

    ``excess`` defaults to ``actual - expected`` (derived in ``__post_init__``)
    so a caller cannot hand-build a delta that disagrees with its inputs.
    """

    expected: int
    actual: int
    excess: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "excess", self.actual - self.expected)


def _counter_delta(name: str, expected: int, actual: int) -> _CounterDelta:
    """Build a ``_CounterDelta`` with coercion + name for diagnostics."""
    if not isinstance(expected, int) or isinstance(expected, bool):
        raise TypeError(
            f"{name} expected must be int; got {type(expected).__name__}"
        )
    if not isinstance(actual, int) or isinstance(actual, bool):
        raise TypeError(
            f"{name} actual must be int; got {type(actual).__name__}"
        )
    return _CounterDelta(expected=expected, actual=actual)


@dataclass(frozen=True)
class ResourceDelta:
    """Per-counter growth between two :class:`ResourceBaseline` snapshots.

    Each field is a :class:`_CounterDelta` carrying ``expected``, ``actual``,
    and ``excess`` (``actual - expected``) for one counter. A positive
    ``excess`` is growth (potential leak); a non-positive ``excess`` is not.
    :attr:`leaked` and :attr:`leaked_counters` summarize the result.
    """

    temp_dirs_live: _CounterDelta
    temp_files_live: _CounterDelta
    subprocesses_live: _CounterDelta
    surfaces_accounted: _CounterDelta
    bytes_in_temp: _CounterDelta

    def __post_init__(self) -> None:
        # ``tolerance`` is applied at assert time, not stored. Re-derive excess
        # from expected/actual so a hand-built delta cannot disagree.
        for name in _COUNTER_NAMES:
            cd = getattr(self, name)
            if not isinstance(cd, _CounterDelta):
                raise TypeError(
                    f"{name} must be _CounterDelta; got {type(cd).__name__}"
                )
            object.__setattr__(cd, "excess", cd.actual - cd.expected)

    def _iter_counters(self) -> list[tuple[str, _CounterDelta]]:
        """Return ``(counter_name, delta)`` for every counter, in stable order."""
        return [(name, getattr(self, name)) for name in _COUNTER_NAMES]

    @property
    def leaked(self) -> bool:
        """True when ANY counter grew above zero (excess > 0)."""
        return any(cd.excess > 0 for _name, cd in self._iter_counters())

    @property
    def leaked_counters(self) -> list[str]:
        """Names of counters with ``excess > 0``, in stable counter order."""
        return [name for name, cd in self._iter_counters() if cd.excess > 0]

    def leak_records(self, *, when: str) -> list["ResourceLeak"]:
        """Build one :class:`ResourceLeak` per counter with ``excess > 0``.

        ``when`` labels the lifecycle phase (``"success"`` / ``"failure"`` /
        ``"cancel"`` / ``"worker_death"``) so a post-mortem can triage which
        outcome leaked. Tolerance is applied by the caller before this is
        called (the accountant subtracts it from each excess).
        """
        return [
            ResourceLeak(
                counter_name=name,
                expected=cd.expected,
                actual=cd.actual,
                excess=cd.excess,
                when=when,
            )
            for name, cd in self._iter_counters()
            if cd.excess > 0
        ]


# ---------------------------------------------------------------------------
# Leak record + error
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResourceLeak:
    """Immutable record of one counter that exceeded its baseline (post-mortem).

    Attributes:
        counter_name: which :class:`ResourceBaseline` counter leaked (one of
            :data:`_COUNTER_NAMES`).
        expected: the baseline value the counter should have returned to.
        actual: the value the counter had when the assertion fired.
        excess: ``actual - expected`` after tolerance is applied (always > 0).
        when: the lifecycle phase the leak was observed in — one of
            ``"success"``, ``"failure"``, ``"cancel"``, ``"worker_death"``.
    """

    counter_name: str
    expected: int
    actual: int
    excess: int
    when: str


class ResourceLeakError(RuntimeError):
    """Raised when a resource counter is above baseline + tolerance (ORX-402).

    Carries the :class:`ResourceDelta` that fired and a message naming which
    counters leaked and by how much, so a post-mortem can render the failure
    without re-deriving it.
    """

    def __init__(self, *, delta: ResourceDelta, message: str) -> None:
        self.delta: ResourceDelta = delta
        self.message: str = message
        super().__init__(message)

    def __str__(self) -> str:  # pragma: no cover - trivial formatting
        return self.message


# ---------------------------------------------------------------------------
# The accountant
# ---------------------------------------------------------------------------


@dataclass
class ResourceAccountant:
    """Mutable owner of host-observable resource counts (ORX-402).

    Wraps a ``dict[Path, ResourceBaseline]`` keyed by live temp-directory path
    (each value carries that dir's per-resource contribution), plus a parallel
    map for individually tracked temp files, a set of live subprocess ids, and a
    host-side mirror of the worker-reported surface count. :meth:`snapshot`
    aggregates all of these into one immutable :class:`ResourceBaseline` a
    caller can hold and later diff.

    The runner calls ``track_*`` on entry to a resource's lifetime and
    ``release_*`` on exit (in a ``finally`` block), so a path that returns to
    baseline produces a zero diff regardless of success, failure, cancellation,
    or worker death. :meth:`assert_at_baseline` is the gate the failure matrix
    and tests call at the transaction boundary.
    """

    # Per temp-directory contribution: path -> baseline with that dir's
    # ``bytes_in_temp`` contribution (``temp_dirs_live`` on each entry is 0
    # because the dir COUNT is the dict length). Stored per path so
    # :meth:`release_temp_dir` can subtract exactly what :meth:`track_temp_dir`
    # added.
    _dir_entries: dict[Path, ResourceBaseline] = field(default_factory=dict)
    # Per temp-file contribution: path -> baseline with that file's
    # ``bytes_in_temp`` contribution. Separate from dirs so a caller can track
    # individual files without a containing dir, and so release is exact.
    _file_entries: dict[Path, ResourceBaseline] = field(default_factory=dict)
    # Live subprocess ids. A set (not a count) so duplicate releases are no-ops.
    _subprocesses: set[int] = field(default_factory=set)
    # Host-side mirror of the worker-reported ANE surface count (default 0).
    _surfaces_accounted: int = 0
    # Post-mortem log of every leak this accountant has raised on.
    failures: list[ResourceLeak] = field(default_factory=list)

    # -- temp dirs ---------------------------------------------------------

    def track_temp_dir(self, path: Path, *, bytes_estimate: int = 0) -> None:
        """Record the creation of a per-frame temp directory.

        ``bytes_estimate`` is an optional best-effort byte contribution that
        flows into the aggregate ``bytes_in_temp`` counter; pass 0 when unknown.
        """
        key = Path(path)
        # A re-track on the same path overwrites the contribution (the runner
        # creates a fresh mkdtemp per call, so this is defensive only).
        self._dir_entries[key] = ResourceBaseline(
            bytes_in_temp=max(int(bytes_estimate), 0),
        )

    def release_temp_dir(self, path: Path) -> None:
        """Record the removal of a per-frame temp directory.

        Idempotent: releasing a path that was never tracked (or already
        released) is a no-op, so a ``finally`` block that always releases is
        safe even on paths that failed before :meth:`track_temp_dir`.
        """
        self._dir_entries.pop(Path(path), None)

    # -- temp files --------------------------------------------------------

    def track_temp_file(self, path: Path, *, bytes_estimate: int = 0) -> None:
        """Record the creation of an individual temp file (best effort).

        ``bytes_estimate`` flows into the aggregate ``bytes_in_temp`` counter.
        Use this for specific files whose lifetime you want to account for
        independently of their containing directory.
        """
        key = Path(path)
        self._file_entries[key] = ResourceBaseline(
            bytes_in_temp=max(int(bytes_estimate), 0),
        )

    def release_temp_file(self, path: Path) -> None:
        """Record the removal of an individual temp file. Idempotent."""
        self._file_entries.pop(Path(path), None)

    # -- subprocesses ------------------------------------------------------

    def track_subprocess(self, pid: int) -> None:
        """Record the start of an Orion depth-eval subprocess."""
        self._subprocesses.add(int(pid))

    def release_subprocess(self, pid: int) -> None:
        """Record the end of an Orion depth-eval subprocess. Idempotent."""
        self._subprocesses.discard(int(pid))

    # -- ANE-side surfaces (host mirror) -----------------------------------

    def record_surfaces(self, count: int) -> None:
        """Mirror the worker-reported live ANE surface count.

        Additive in the sense that the worker reports the latest live count
        (not a delta) in each evidence JSON; the accountant stores the most
        recent value. A worker that freed all its surfaces reports 0 at
        end-of-frame; one that leaked reports a nonzero count, which
        :meth:`assert_at_baseline` catches.
        """
        self._surfaces_accounted = max(int(count), 0)

    # -- snapshot / assertion ----------------------------------------------

    def snapshot(self) -> ResourceBaseline:
        """Aggregate all live counters into one immutable :class:`ResourceBaseline`."""
        bytes_in_temp = sum(
            entry.bytes_in_temp
            for entry in (*self._dir_entries.values(), *self._file_entries.values())
        )
        return ResourceBaseline(
            temp_dirs_live=len(self._dir_entries),
            temp_files_live=len(self._file_entries),
            subprocesses_live=len(self._subprocesses),
            surfaces_accounted=self._surfaces_accounted,
            bytes_in_temp=bytes_in_temp,
        )

    def assert_at_baseline(
        self,
        baseline: ResourceBaseline,
        *,
        tolerance: int = 0,
        when: str = "success",
    ) -> None:
        """Raise :class:`ResourceLeakError` if any counter is above baseline.

        Snapshots the current counts, diffs against ``baseline``, and raises
        when any counter's excess exceeds ``tolerance``. ``when`` labels the
        lifecycle phase (``"success"`` / ``"failure"`` / ``"cancel"`` /
        ``"worker_death"``) on each :class:`ResourceLeak` record for
        post-mortem triage. Detected leaks are appended to :attr:`failures`
        before the raise so the matrix can collect them even if the caller
        swallows the error.
        """
        if when not in _VALID_WHEN:
            raise ValueError(
                f"when must be one of {sorted(_VALID_WHEN)}; got {when!r}"
            )
        current = self.snapshot()
        delta = current.diff(baseline)
        # Apply tolerance: shrink each counter's excess by the tolerance floor
        # before deciding whether it leaked. Tolerance is a per-counter grace
        # (e.g. one transient temp file) — not a total across all counters.
        tol = max(int(tolerance), 0)
        leaks: list[ResourceLeak] = []
        for name, cd in delta._iter_counters():
            if cd.excess > tol:
                # Build the leak record with the tolerance-adjusted excess so
                # post-mortem numbers match the decision that fired.
                leaks.append(
                    ResourceLeak(
                        counter_name=name,
                        expected=cd.expected,
                        actual=cd.actual,
                        excess=cd.excess - tol,
                        when=when,
                    )
                )
        if leaks:
            self.failures.extend(leaks)
            summary = ", ".join(
                f"{leak.counter_name}=+{leak.excess}" for leak in leaks
            )
            message = (
                f"resource leak detected ({when}): {summary} above baseline "
                f"+ tolerance {tol}"
            )
            raise ResourceLeakError(delta=delta, message=message)


__all__ = [
    "ResourceAccountant",
    "ResourceBaseline",
    "ResourceDelta",
    "ResourceLeak",
    "ResourceLeakError",
]
