"""Orion native failure taxonomy (ORX-400).

Python mirror of the C enum in ``core/orion_error.h``. The integer values of
:class:`OrionError` are a stability contract and MUST match the C
``OrionError`` enum exactly; the C header owns the source of truth and only
appends (never renumbers). See the cross-language mapping table below.

Native failure → recommended action (PRD ORX-400: every native failure maps to
retry, worker replacement, MLX recovery, or request failure):

    ORION_OK                       -> CONTINUE      (no action)
    ORION_ERR_COMPILE_FAILED       -> RETRY
    ORION_ERR_EVAL_FAILED          -> RETRY
    ORION_ERR_BUDGET_EXHAUSTED     -> WORKER_REPLACE (fail-closed; rotate worker)
    ORION_ERR_SURFACE_INVALID      -> RETRY
    ORION_ERR_PLAN_INVALID         -> REQUEST_FAIL
    ORION_ERR_TIMEOUT              -> WORKER_REPLACE
    ORION_ERR_WORKER_DIED          -> WORKER_REPLACE
    ORION_ERR_CANCELLED            -> CANCEL         (clean discard)
    ERR_PROTOCOL_MISMATCH          -> REQUEST_FAIL   (host-side only; see below)

``ERR_PROTOCOL_MISMATCH`` (ORX-405) is the one entry that is NOT mirrored from
``core/orion_error.h``: it is a host-side (Python) error detected when the
Orion ``depth-eval`` CLI echoes a ``protocol_version`` that does not match the
runner's :data:`~voxtream.backends.orion.runner.PROTOCOL_VERSION`. The C worker
cannot observe host/CLI wire-shape mismatches, so the host owns this code. It
appends at value 9 (the C enum tops out at ``ERR_CANCELLED = 8``) and never
renumbers existing values; if a future C release adds its own value 9, this
host-side code must be relocated. Recommended action is ``REQUEST_FAIL`` — a
protocol mismatch means the binary is wrong/incompatible and the user must
rebuild or pick a different backend; it is NOT retryable.

:class:`OrionErrorAction` also includes :attr:`MLX_RECOVERY`, which the host
orchestrator applies when worker rotation is exhausted (for example after
repeated BUDGET_EXHAUSTED / WORKER_DIED on a host whose ANE can no longer
serve). No single native error recommends MLX recovery as its *primary* action;
it is an orchestration-level escalation. It is present here so the two sides
agree on the full action space.
"""

from __future__ import annotations

from enum import IntEnum

# PRD safety threshold and observed ANE limit per process. Kept in sync with
# core/orion_error.h (ORION_COMPILE_THRESHOLD_DEFAULT / _EMPIRICAL_LIMIT).
COMPILE_THRESHOLD_DEFAULT = 90
COMPILE_EMPIRICAL_LIMIT = 119


class OrionError(IntEnum):
    """Native failure codes. Values mirror the C enum ``OrionError`` 1:1.

    The one exception is :attr:`ERR_PROTOCOL_MISMATCH`, a host-side (Python)
    code from ORX-405 with no C counterpart (the C worker cannot observe a
    host/CLI wire-shape mismatch). It appends at 9 and never renumbers the
    C-mirrored values 0..8.
    """

    OK = 0
    ERR_COMPILE_FAILED = 1
    ERR_EVAL_FAILED = 2
    ERR_BUDGET_EXHAUSTED = 3
    ERR_SURFACE_INVALID = 4
    ERR_PLAN_INVALID = 5
    ERR_TIMEOUT = 6
    ERR_WORKER_DIED = 7
    ERR_CANCELLED = 8
    #: ORX-405: host-side only (no C mirror). The Orion ``depth-eval`` CLI
    #: echoed a ``protocol_version`` in its evidence JSON that does not match
    #: the runner's :data:`PROTOCOL_VERSION` — the binary is
    #: wrong/incompatible and the user must rebuild or pick a different
    #: backend. Recommended action ``REQUEST_FAIL`` (not retryable).
    ERR_PROTOCOL_MISMATCH = 9


class OrionErrorAction(IntEnum):
    """Recovery actions the host may take for a native failure."""

    CONTINUE = 0
    RETRY = 1
    WORKER_REPLACE = 2
    MLX_RECOVERY = 3
    REQUEST_FAIL = 4
    CANCEL = 5


# C ``orion_error_name`` string for each code (mirrors orion_error.c).
_ERROR_NAMES = {
    OrionError.OK: "ORION_OK",
    OrionError.ERR_COMPILE_FAILED: "ORION_ERR_COMPILE_FAILED",
    OrionError.ERR_EVAL_FAILED: "ORION_ERR_EVAL_FAILED",
    OrionError.ERR_BUDGET_EXHAUSTED: "ORION_ERR_BUDGET_EXHAUSTED",
    OrionError.ERR_SURFACE_INVALID: "ORION_ERR_SURFACE_INVALID",
    OrionError.ERR_PLAN_INVALID: "ORION_ERR_PLAN_INVALID",
    OrionError.ERR_TIMEOUT: "ORION_ERR_TIMEOUT",
    OrionError.ERR_WORKER_DIED: "ORION_ERR_WORKER_DIED",
    OrionError.ERR_CANCELLED: "ORION_ERR_CANCELLED",
    # Host-side only (ORX-405); no C counterpart — use the host's own name
    # rather than the ORION_* C convention to make the provenance explicit.
    OrionError.ERR_PROTOCOL_MISMATCH: "ERR_PROTOCOL_MISMATCH",
}

# Primary recommended action per native error (mirrors orion_error.c).
_RECOMMENDED_ACTIONS = {
    OrionError.OK: OrionErrorAction.CONTINUE,
    OrionError.ERR_COMPILE_FAILED: OrionErrorAction.RETRY,
    OrionError.ERR_EVAL_FAILED: OrionErrorAction.RETRY,
    OrionError.ERR_BUDGET_EXHAUSTED: OrionErrorAction.WORKER_REPLACE,
    OrionError.ERR_SURFACE_INVALID: OrionErrorAction.RETRY,
    OrionError.ERR_PLAN_INVALID: OrionErrorAction.REQUEST_FAIL,
    OrionError.ERR_TIMEOUT: OrionErrorAction.WORKER_REPLACE,
    OrionError.ERR_WORKER_DIED: OrionErrorAction.WORKER_REPLACE,
    OrionError.ERR_CANCELLED: OrionErrorAction.CANCEL,
    # ORX-405: host-side protocol mismatch — the binary is wrong/incompatible;
    # the user must rebuild or pick a different backend. NOT retryable.
    OrionError.ERR_PROTOCOL_MISMATCH: OrionErrorAction.REQUEST_FAIL,
}


def error_name(error: OrionError) -> str:
    """Return the C ``orion_error_name`` string for a code.

    Unknown values return ``"ORION_UNKNOWN"`` (matching the C sentinel).
    """
    try:
        return _ERROR_NAMES[OrionError(error)]
    except ValueError:
        return "ORION_UNKNOWN"


def recommended_action(error: OrionError) -> OrionErrorAction:
    """Return the PRD-mapped recommended action for a native failure.

    Unknown values return :attr:`OrionErrorAction.REQUEST_FAIL` (fail closed,
    matching the C ``orion_error_recommended_action`` default).
    """
    try:
        return _RECOMMENDED_ACTIONS[OrionError(error)]
    except ValueError:
        return OrionErrorAction.REQUEST_FAIL


__all__ = [
    "COMPILE_THRESHOLD_DEFAULT",
    "COMPILE_EMPIRICAL_LIMIT",
    "OrionError",
    "OrionErrorAction",
    "error_name",
    "recommended_action",
]
