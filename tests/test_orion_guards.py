"""Tests for ORX-505 (cancellation safety) + ORX-506 (serialization).

Pure-Python, no ANE. Verifies:
- Repeated cancellation is idempotent (no deadlock, no leak).
- Cancellation between frames returns to a clean baseline.
- Concurrent frame execution is rejected (single-stream serialized).
- Commit after cancel is rejected.
"""

from __future__ import annotations

import threading
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.guards import (
    CancellationError,
    CancellationGuard,
    SerializationError,
    SerializationGuard,
)


# ---------------------------------------------------------------------------
# ORX-505: Cancellation safety
# ---------------------------------------------------------------------------


def test_begin_then_cancel_is_clean():
    g = CancellationGuard()
    g.begin()
    assert g.in_flight
    g.cancel()
    assert not g.in_flight
    assert g.cancelled
    assert g.cancel_count == 1


def test_repeated_cancel_is_idempotent():
    g = CancellationGuard()
    g.begin()
    g.cancel()
    g.cancel()  # second cancel must not raise
    g.cancel()  # third cancel must not raise
    assert g.cancel_count == 1  # only the first counted


def test_cancel_without_begin_is_noop():
    g = CancellationGuard()
    g.cancel()  # no frame in-flight — idempotent no-op
    assert g.cancel_count == 0


def test_begin_after_cancel_is_clean():
    """A new frame can begin after the previous was cancelled."""
    g = CancellationGuard()
    g.begin()
    g.cancel()
    g.begin()  # must not raise
    assert g.in_flight
    assert not g.cancelled  # new frame resets cancellation


def test_commit_after_cancel_rejected():
    g = CancellationGuard()
    g.begin()
    g.cancel()
    with pytest.raises(CancellationError):
        g.commit()


def test_commit_without_begin_rejected():
    g = CancellationGuard()
    with pytest.raises(CancellationError):
        g.commit()


def test_begin_while_in_flight_rejected():
    g = CancellationGuard()
    g.begin()
    with pytest.raises(SerializationError):
        g.begin()


def test_reset_clears_everything():
    g = CancellationGuard()
    g.begin()
    g.cancel()
    g.begin()
    g.commit()
    assert g.cancel_count == 1
    g.reset()
    assert not g.in_flight
    assert not g.cancelled
    assert not g.committed
    assert g.cancel_count == 0


def test_cancellation_returns_clean_baseline():
    """After cancel, the guard is ready for a new frame with no residual state."""
    g = CancellationGuard()
    for _ in range(5):
        g.begin()
        g.cancel()
    # After 5 cancel cycles, cancel_count = 5 but state is clean.
    assert g.cancel_count == 5
    assert not g.in_flight
    g.begin()
    assert g.in_flight
    g.commit()
    assert g.committed


# ---------------------------------------------------------------------------
# ORX-506: Single-stream serialization
# ---------------------------------------------------------------------------


def test_concurrent_execution_rejected():
    """A second acquire while busy must raise."""
    g = SerializationGuard()
    g.acquire()
    with pytest.raises(SerializationError):
        g.acquire()
    g.release()


def test_release_allows_next_acquire():
    g = SerializationGuard()
    g.acquire()
    g.release()
    g.acquire()  # must not raise
    g.release()


def test_context_manager():
    g = SerializationGuard()
    with g:
        assert g.busy
        with pytest.raises(SerializationError):
            g.acquire()
    assert not g.busy


def test_concurrent_thread_rejected():
    """A second thread cannot acquire while the first holds the lock."""
    g = SerializationGuard()
    barrier = threading.Event()
    errors: list[Exception] = []

    def worker():
        barrier.wait(timeout=1)
        try:
            g.acquire()
        except Exception as exc:
            errors.append(exc)

    g.acquire()
    t = threading.Thread(target=worker)
    t.start()
    barrier.set()
    t.join(timeout=2)
    g.release()

    assert len(errors) == 1
    assert isinstance(errors[0], SerializationError)


def test_release_without_acquire_is_noop():
    g = SerializationGuard()
    g.release()  # must not raise
    assert not g.busy
