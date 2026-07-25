"""Durable compile-budget ledger (ORX-408).

Python mirror of the C struct in ``core/orion_compile_ledger.h``. The native
runtime's ``orion_compile_count()`` (Orion ``core/ane_runtime.m``) is a
process-static monotonic counter: it records nothing about planned/cached/failed
compiles and diverges from the true count after a cache clear. This ledger is
the structured view the PRD requires — planned, cached, successful, failed, and
remaining compiles are visible, and the threshold fails closed.

Field-for-field compatible with the C ``OrionCompileLedger`` struct.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from voxtream.backends.orion.errors import COMPILE_EMPIRICAL_LIMIT, COMPILE_THRESHOLD_DEFAULT


class CompileBudgetExhausted(RuntimeError):
    """Raised when a fresh compile is attempted past the safety threshold.

    The PRD (§12 item 9) requires replacing the worker before compile count 90
    rather than testing the empirical limit (~119). This exception makes that
    safety threshold structural: :meth:`CompileLedger.record_compile` raises it
    on any non-cached attempt once ``successful >= threshold``, so a caller
    cannot silently burn past the budget by forgetting to poll ``exhausted``.
    """

    def __init__(
        self, *, successful: int, threshold: int, empirical_limit: int
    ) -> None:
        self.successful = successful
        self.threshold = threshold
        self.empirical_limit = empirical_limit
        super().__init__(
            f"compile budget exhausted: {successful} successful compiles "
            f"reached the safety threshold {threshold} "
            f"(empirical limit {empirical_limit}); replace the worker "
            f"or pre-check CompileLedger.exhausted before a fresh compile"
        )


@dataclass
class CompileLedger:
    """Per-run compile-budget accounting.

    Mirrors the C ``OrionCompileLedger`` struct. ``threshold`` defaults to the
    PRD safety threshold (90) and ``empirical_limit`` to the observed ANE limit
    (119); both are pinned at construction like the C ``orion_ledger_init``.
    """

    planned: int = 0
    cached: int = 0
    successful: int = 0
    failed: int = 0
    threshold: int = COMPILE_THRESHOLD_DEFAULT
    empirical_limit: int = COMPILE_EMPIRICAL_LIMIT

    @classmethod
    def create(cls, planned: int, threshold: int = COMPILE_THRESHOLD_DEFAULT) -> CompileLedger:
        """Construct a ledger mirroring C ``orion_ledger_init``.

        ``cached`` / ``successful`` / ``failed`` start at zero and
        ``empirical_limit`` is pinned to the observed ANE limit.
        """
        return cls(
            planned=planned,
            cached=0,
            successful=0,
            failed=0,
            threshold=threshold,
            empirical_limit=COMPILE_EMPIRICAL_LIMIT,
        )

    def record_compile(self, success: bool, cached: bool) -> None:
        """Record one compile attempt.

        A cached hit advances neither ``successful`` nor ``failed``. A non-cached
        success advances ``successful``; a non-cached failure advances ``failed``
        only (it does not consume a success slot).

        **Fail-closed (PRD §12 item 9):** a *fresh* compile attempt (``cached``
        is False) once the budget is already exhausted raises
        :class:`CompileBudgetExhausted` rather than silently recording the 91st
        compile. Cached hits remain allowed — they do not consume budget. This
        makes the safety threshold structural rather than contractual; callers
        that pre-check ``exhausted`` never hit the raise.
        """
        if cached:
            self.cached += 1
            return
        if self.exhausted:
            raise CompileBudgetExhausted(
                successful=self.successful,
                threshold=self.threshold,
                empirical_limit=self.empirical_limit,
            )
        if success:
            self.successful += 1
        else:
            self.failed += 1

    @property
    def remaining(self) -> int:
        """Remaining fresh-compile budget: ``threshold - successful`` (>= 0)."""
        return max(self.threshold - self.successful, 0)

    @property
    def exhausted(self) -> bool:
        """Fail-closed test: true once ``successful`` reaches ``threshold``."""
        return self.successful >= self.threshold

    def to_dict(self) -> dict:
        """JSON-serializable summary (mirrors C ``orion_ledger_to_dict``)."""
        return {
            "planned": self.planned,
            "cached": self.cached,
            "successful": self.successful,
            "failed": self.failed,
            "threshold": self.threshold,
            "empirical_limit": self.empirical_limit,
            "remaining": self.remaining,
            "exhausted": self.exhausted,
        }


__all__ = ["CompileBudgetExhausted", "CompileLedger"]
