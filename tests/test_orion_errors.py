"""Mirror of Orion's tests/test_orion_error.c for the ORX-400 taxonomy.

Asserts the Python OrionError IntEnum matches the C enum values, every code has
a name and a recommended action, unknown codes fail closed, and the action
mapping matches the documented PRD recovery policy.
"""

from __future__ import annotations

import pytest

from voxtream.backends.orion.errors import (
    OrionError,
    OrionErrorAction,
    error_name,
    recommended_action,
)

# Stable value contract: these integers MUST match core/orion_error.h.
EXPECTED_VALUES = {
    OrionError.OK: 0,
    OrionError.ERR_COMPILE_FAILED: 1,
    OrionError.ERR_EVAL_FAILED: 2,
    OrionError.ERR_BUDGET_EXHAUSTED: 3,
    OrionError.ERR_SURFACE_INVALID: 4,
    OrionError.ERR_PLAN_INVALID: 5,
    OrionError.ERR_TIMEOUT: 6,
    OrionError.ERR_WORKER_DIED: 7,
    OrionError.ERR_CANCELLED: 8,
}


def test_values_match_c_enum():
    assert EXPECTED_VALUES == {code: code.value for code in OrionError}


def test_values_are_contiguous_from_zero():
    values = sorted(code.value for code in OrionError)
    assert values == list(range(len(values)))


@pytest.mark.parametrize("code", list(OrionError))
def test_every_code_has_a_name(code):
    name = error_name(code)
    assert name and name != "ORION_UNKNOWN"


@pytest.mark.parametrize("code", list(OrionError))
def test_every_code_has_an_action(code):
    assert recommended_action(code) in OrionErrorAction


def test_unknown_codes_fail_closed():
    assert error_name(999) == "ORION_UNKNOWN"
    assert recommended_action(999) == OrionErrorAction.REQUEST_FAIL


# PRD recovery policy per native error.
EXPECTED_ACTIONS = {
    OrionError.OK: OrionErrorAction.CONTINUE,
    OrionError.ERR_COMPILE_FAILED: OrionErrorAction.RETRY,
    OrionError.ERR_EVAL_FAILED: OrionErrorAction.RETRY,
    OrionError.ERR_BUDGET_EXHAUSTED: OrionErrorAction.WORKER_REPLACE,
    OrionError.ERR_SURFACE_INVALID: OrionErrorAction.RETRY,
    OrionError.ERR_PLAN_INVALID: OrionErrorAction.REQUEST_FAIL,
    OrionError.ERR_TIMEOUT: OrionErrorAction.WORKER_REPLACE,
    OrionError.ERR_WORKER_DIED: OrionErrorAction.WORKER_REPLACE,
    OrionError.ERR_CANCELLED: OrionErrorAction.CANCEL,
}


@pytest.mark.parametrize("code,action", list(EXPECTED_ACTIONS.items()))
def test_action_mapping_matches_prd(code, action):
    assert recommended_action(code) is action


def test_action_enum_covers_prd_action_space():
    # Every documented PRD outcome is representable.
    for name in ("CONTINUE", "RETRY", "WORKER_REPLACE", "MLX_RECOVERY", "REQUEST_FAIL", "CANCEL"):
        assert hasattr(OrionErrorAction, name)
