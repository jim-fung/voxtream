"""Mirror of Orion's tests/test_orion_ledger.c for the ORX-408 ledger.

Asserts cached/successful/failed accounting, that remaining decreases only on
fresh successes, and that exhaustion fails closed at the threshold.
"""

from __future__ import annotations

import pytest

from voxtream.backends.orion.errors import COMPILE_EMPIRICAL_LIMIT, COMPILE_THRESHOLD_DEFAULT
from voxtream.backends.orion.ledger import CompileLedger


def test_init_defaults():
    ledger = CompileLedger.create(planned=10)
    assert ledger.planned == 10
    assert ledger.cached == 0
    assert ledger.successful == 0
    assert ledger.failed == 0
    assert ledger.threshold == COMPILE_THRESHOLD_DEFAULT
    assert ledger.empirical_limit == COMPILE_EMPIRICAL_LIMIT
    assert ledger.remaining == COMPILE_THRESHOLD_DEFAULT
    assert ledger.exhausted is False


def test_remaining_decreases_on_success():
    ledger = CompileLedger.create(planned=5, threshold=4)
    before = ledger.remaining
    ledger.record_compile(success=True, cached=False)
    assert ledger.remaining == before - 1
    assert ledger.successful == 1
    assert ledger.failed == 0
    assert ledger.cached == 0


def test_failed_does_not_advance_successful():
    ledger = CompileLedger.create(planned=5, threshold=4)
    before = ledger.remaining
    ledger.record_compile(success=False, cached=False)
    assert ledger.failed == 1
    assert ledger.successful == 0
    assert ledger.remaining == before
    assert ledger.exhausted is False


def test_cached_does_not_advance_successful():
    ledger = CompileLedger.create(planned=5, threshold=4)
    before = ledger.remaining
    # A cache hit ignores the success flag entirely.
    ledger.record_compile(success=True, cached=True)
    assert ledger.cached == 1
    assert ledger.successful == 0
    assert ledger.failed == 0
    assert ledger.remaining == before


def test_exhaustion_at_threshold():
    ledger = CompileLedger.create(planned=5, threshold=3)
    for _ in range(3):
        ledger.record_compile(success=True, cached=False)
    assert ledger.exhausted is True
    assert ledger.remaining == 0
    # One more success keeps it exhausted and clamps remaining at 0.
    ledger.record_compile(success=True, cached=False)
    assert ledger.exhausted is True
    assert ledger.remaining == 0


def test_not_exhausted_below_threshold():
    ledger = CompileLedger.create(planned=5, threshold=3)
    ledger.record_compile(success=True, cached=False)
    ledger.record_compile(success=True, cached=False)
    assert ledger.exhausted is False
    assert ledger.remaining == 1


def test_failures_do_not_count_toward_exhaustion():
    ledger = CompileLedger.create(planned=5, threshold=2)
    ledger.record_compile(success=False, cached=False)
    ledger.record_compile(success=False, cached=False)
    assert ledger.exhausted is False
    assert ledger.failed == 2
    assert ledger.successful == 0


def test_to_dict_mirrors_c_json():
    ledger = CompileLedger.create(planned=2, threshold=2)
    ledger.record_compile(success=True, cached=False)
    ledger.record_compile(success=False, cached=False)
    ledger.record_compile(success=True, cached=True)

    data = ledger.to_dict()
    assert data == {
        "planned": 2,
        "cached": 1,
        "successful": 1,
        "failed": 1,
        "threshold": 2,
        "empirical_limit": COMPILE_EMPIRICAL_LIMIT,
        "remaining": 1,
        "exhausted": False,
    }


@pytest.mark.parametrize("field_name", ["planned", "cached", "successful", "failed", "threshold", "empirical_limit"])
def test_ledger_fields_match_c_struct(field_name):
    # The dataclass exposes the same named fields as the C OrionCompileLedger.
    ledger = CompileLedger.create(planned=1)
    assert hasattr(ledger, field_name)
