"""Tests for OPS-BL-001: structured server request metrics."""

from __future__ import annotations

import threading

import pytest

pytestmark = pytest.mark.server

from voxtream.server_metrics import ServerMetrics


def test_metrics_snapshot_starts_empty():
    m = ServerMetrics()
    snap = m.snapshot()
    assert snap["requests"]["started"] == 0
    assert snap["requests"]["completed"] == 0
    assert snap["requests"]["errored"] == 0
    assert snap["requests"]["cancelled"] == 0
    assert snap["lock_wait_ms"]["count"] == 0
    assert snap["fpl_ms"]["count"] == 0
    assert snap["frame_latency_ms"]["count"] == 0
    assert snap["queue"]["depth"] == 0
    assert snap["cache"]["hits"] == 0


def test_record_request_started_increments():
    m = ServerMetrics()
    m.record_request_started()
    m.record_request_started()
    assert m.snapshot()["requests"]["started"] == 2


def test_record_request_completed_increments():
    m = ServerMetrics()
    m.record_request_started()
    m.record_request_completed()
    snap = m.snapshot()
    assert snap["requests"]["started"] == 1
    assert snap["requests"]["completed"] == 1


def test_record_request_errored_increments():
    m = ServerMetrics()
    m.record_request_errored()
    assert m.snapshot()["requests"]["errored"] == 1


def test_record_request_cancelled_increments():
    m = ServerMetrics()
    m.record_request_cancelled()
    assert m.snapshot()["requests"]["cancelled"] == 1


def test_record_lock_wait_tracks_mean_min_max():
    m = ServerMetrics()
    m.record_lock_wait(10.0)
    m.record_lock_wait(30.0)
    m.record_lock_wait(20.0)
    snap = m.snapshot()["lock_wait_ms"]
    assert snap["count"] == 3
    assert snap["mean"] == 20.0
    assert snap["min"] == 10.0
    assert snap["max"] == 30.0


def test_record_fpl_tracks_mean_min_max():
    m = ServerMetrics()
    m.record_fpl(50.0)
    m.record_fpl(70.0)
    snap = m.snapshot()["fpl_ms"]
    assert snap["count"] == 2
    assert snap["mean"] == 60.0
    assert snap["min"] == 50.0
    assert snap["max"] == 70.0


def test_record_frame_latency_accumulates():
    m = ServerMetrics()
    for ms in [5.0, 10.0, 15.0]:
        m.record_frame_latency(ms)
    snap = m.snapshot()["frame_latency_ms"]
    assert snap["count"] == 3
    assert snap["mean"] == 10.0
    assert snap["min"] == 5.0
    assert snap["max"] == 15.0


def test_queue_depth_tracks_enqueue_dequeue_and_peak():
    m = ServerMetrics()
    m.record_queue_enqueue()
    m.record_queue_enqueue()
    m.record_queue_enqueue()
    assert m.snapshot()["queue"]["depth"] == 3
    assert m.snapshot()["queue"]["peak_depth"] == 3
    m.record_queue_dequeue()
    assert m.snapshot()["queue"]["depth"] == 2
    assert m.snapshot()["queue"]["peak_depth"] == 3  # peak unchanged


def test_queue_dequeue_clamped_at_zero():
    m = ServerMetrics()
    m.record_queue_dequeue()  # should not go negative
    assert m.snapshot()["queue"]["depth"] == 0


def test_update_cache_stats():
    m = ServerMetrics()
    m.update_cache_stats(hits=42, misses=3, evictions=1)
    snap = m.snapshot()["cache"]
    assert snap["hits"] == 42
    assert snap["misses"] == 3
    assert snap["evictions"] == 1


def test_metrics_thread_safe():
    m = ServerMetrics()
    errors = []

    def worker():
        try:
            for _ in range(100):
                m.record_request_started()
                m.record_lock_wait(5.0)
                m.record_fpl(10.0)
                m.record_frame_latency(2.0)
                m.record_queue_enqueue()
                m.record_queue_dequeue()
                m.record_request_completed()
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    snap = m.snapshot()
    assert snap["requests"]["started"] == 400
    assert snap["requests"]["completed"] == 400
    assert snap["lock_wait_ms"]["count"] == 400
    assert snap["fpl_ms"]["count"] == 400
    assert snap["frame_latency_ms"]["count"] == 400


def test_snapshot_is_json_serializable():
    import json

    m = ServerMetrics()
    m.record_request_started()
    m.record_fpl(42.0)
    snap = m.snapshot()
    # Must not raise.
    json.dumps(snap)


def test_isolated_worker_scaling_evaluation_document_exists():
    """OPS-BL-001: an architectural evaluation for worker scaling must exist."""
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "docs" / "isolated-worker-scaling-evaluation.md"
    assert p.exists(), "isolated-worker-scaling-evaluation.md missing"
    text = p.read_text()
    # Must evaluate all three options.
    for option in [
        "Per-worker generator instances",
        "Process pooling",
        "KV-cache isolation",
    ]:
        assert option in text, f"evaluation missing option: {option}"
    # Must analyze mutable state.
    assert "KV cache" in text or "KV-cache" in text
    assert "Mimi" in text
    assert "sink" in text.lower()
    # Must provide a recommendation table.
    assert "Recommendation" in text or "recommendation" in text
    # Must discuss memory trade-offs.
    assert "memory" in text.lower() or "VRAM" in text
