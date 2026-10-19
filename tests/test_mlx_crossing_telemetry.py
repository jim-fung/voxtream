"""Tests for MLX-BL-001: Torch/MLX boundary-crossing instrumentation."""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.mlx

# These tests exercise the MLX adapter, which requires mlx.
mlx = pytest.importorskip("mlx")
torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

import mlx.core as mx  # noqa: E402

from voxtream.backends.mlx.adapter import (  # noqa: E402
    CrossingCounters,
    CrossingTelemetry,
    _global_telemetry,
    _to_mx,
    _to_torch,
)


def test_crossing_counters_default_zero():
    c = CrossingCounters()
    assert c.to_mx_calls == 0
    assert c.to_mx_bytes == 0
    assert c.to_mx_elapsed_s == 0.0
    assert c.to_torch_calls == 0
    assert c.to_torch_bytes == 0
    assert c.to_torch_elapsed_s == 0.0


def test_to_mx_increments_call_count_and_bytes():
    """_to_mx must increment the to_mx counters."""
    _global_telemetry.reset()
    t = torch.zeros((4, 8), dtype=torch.float32)
    _to_mx(t)
    snap = _global_telemetry.snapshot()
    assert snap.to_mx_calls == 1
    assert snap.to_mx_bytes == 4 * 8 * 4  # float32 = 4 bytes
    assert snap.to_mx_elapsed_s > 0.0


def test_to_torch_increments_call_count_and_bytes():
    """_to_torch must increment the to_torch counters."""
    _global_telemetry.reset()
    arr = mx.zeros((4, 8), dtype=mx.float32)
    _to_torch(arr, device="cpu", dtype=torch.float32)
    snap = _global_telemetry.snapshot()
    assert snap.to_torch_calls == 1
    assert snap.to_torch_bytes > 0
    assert snap.to_torch_elapsed_s > 0.0


def test_multiple_crossings_accumulate():
    """Repeated crossings must accumulate counts and bytes."""
    _global_telemetry.reset()
    t = torch.ones((2, 4), dtype=torch.float32)
    for _ in range(5):
        _to_mx(t)
    snap = _global_telemetry.snapshot()
    assert snap.to_mx_calls == 5
    assert snap.to_mx_bytes == 5 * 2 * 4 * 4  # 5 × 2×4×float32


def test_reset_returns_previous_and_clears():
    """reset() returns previous values and zeroes the counters."""
    _global_telemetry.reset()
    t = torch.ones((3,), dtype=torch.float32)
    _to_mx(t)
    prev = _global_telemetry.reset()
    assert prev.to_mx_calls == 1
    snap = _global_telemetry.snapshot()
    assert snap.to_mx_calls == 0
    assert snap.to_mx_bytes == 0


def test_byte_cost_for_int64_tensor():
    """int64 tensors must report 8 bytes per element."""
    _global_telemetry.reset()
    t = torch.zeros((10,), dtype=torch.int64)
    _to_mx(t)
    snap = _global_telemetry.snapshot()
    assert snap.to_mx_bytes == 10 * 8  # int64 = 8 bytes/element


def test_telemetry_is_thread_safe():
    """Concurrent writes must not lose increments."""
    import threading

    _global_telemetry.reset()
    t = torch.ones((2,), dtype=torch.float32)

    def worker():
        for _ in range(100):
            _to_mx(t)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    snap = _global_telemetry.snapshot()
    assert snap.to_mx_calls == 400  # 4 threads × 100 calls


def test_adapter_exposes_crossing_telemetry():
    """MLXModelAdapter must expose the telemetry accessors."""
    import inspect

    from voxtream.backends.mlx.adapter import MLXModelAdapter

    assert hasattr(MLXModelAdapter, "crossing_telemetry")
    assert hasattr(MLXModelAdapter, "crossing_snapshot")
    assert hasattr(MLXModelAdapter, "reset_crossing_telemetry")
    # crossing_telemetry returns the global instance.
    assert MLXModelAdapter.crossing_telemetry() is _global_telemetry


def test_crossing_snapshot_returns_independent_copy():
    """snapshot() returns a copy; mutating it must not affect the global state."""
    _global_telemetry.reset()
    t = torch.ones((1,), dtype=torch.float32)
    _to_mx(t)
    snap = _global_telemetry.snapshot()
    snap.to_mx_calls = 999  # mutate the copy
    fresh = _global_telemetry.snapshot()
    assert fresh.to_mx_calls == 1  # global unaffected


def test_round_trip_records_both_directions():
    """A to_mx then to_torch round trip must record both crossings."""
    _global_telemetry.reset()
    t = torch.ones((4, 4), dtype=torch.float32)
    mx_arr = _to_mx(t)
    _to_torch(mx_arr, device="cpu", dtype=torch.float32)
    snap = _global_telemetry.snapshot()
    assert snap.to_mx_calls == 1
    assert snap.to_torch_calls == 1
    assert snap.to_mx_bytes > 0
    assert snap.to_torch_bytes > 0


def test_elapsed_time_is_reasonable():
    """Recorded elapsed time should be small but non-negative."""
    _global_telemetry.reset()
    t = torch.randn((100, 100), dtype=torch.float32)
    _to_mx(t)
    snap = _global_telemetry.snapshot()
    assert 0.0 <= snap.to_mx_elapsed_s < 1.0  # should be fast


def test_independent_telemetry_instance():
    """A standalone CrossingTelemetry instance works independently."""
    tel = CrossingTelemetry()
    tel.record_to_mx(100, 0.001)
    tel.record_to_torch(200, 0.002)
    snap = tel.snapshot()
    assert snap.to_mx_calls == 1
    assert snap.to_mx_bytes == 100
    assert snap.to_torch_calls == 1
    assert snap.to_torch_bytes == 200
