"""Lightweight structured request metrics for the WebSocket server.

OPS-BL-001: tracks lock-wait time, queue depth, cancellation count, FPL,
frame latency, cache stats, and request outcomes. Thread-safe. Exposed via
``GET /metrics`` as a JSON snapshot.

Designed to be zero-overhead when not read: counters are incremented with
simple integer additions under a lock. No external dependencies.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class FrameLatencyStats:
    """Rolling frame-latency accumulator (mean, min, max, count)."""

    count: int = 0
    sum_ms: float = 0.0
    min_ms: float = float("inf")
    max_ms: float = 0.0


class ServerMetrics:
    """Thread-safe server-wide metrics collector.

    All methods are safe to call from both the asyncio event-loop thread and
    the generation worker thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

        # Request counters.
        self._requests_started = 0
        self._requests_completed = 0
        self._requests_errored = 0
        self._requests_cancelled = 0

        # Latency accumulators (milliseconds).
        self._lock_wait_count = 0
        self._lock_wait_sum_ms = 0.0
        self._lock_wait_min_ms = float("inf")
        self._lock_wait_max_ms = 0.0

        self._fpl_count = 0
        self._fpl_sum_ms = 0.0
        self._fpl_min_ms = float("inf")
        self._fpl_max_ms = 0.0

        self._frame = FrameLatencyStats()

        # Queue depth (instantaneous, updated as frames enter/leave the queue).
        self._queue_depth = 0
        self._queue_depth_peak = 0

        # Cache stats (pulled from the generator's BoundedPromptCache on snapshot).
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_evictions = 0

    # --- Recording methods ---

    def record_request_started(self) -> None:
        with self._lock:
            self._requests_started += 1

    def record_request_completed(self) -> None:
        with self._lock:
            self._requests_completed += 1

    def record_request_errored(self) -> None:
        with self._lock:
            self._requests_errored += 1

    def record_request_cancelled(self) -> None:
        with self._lock:
            self._requests_cancelled += 1

    def record_lock_wait(self, elapsed_ms: float) -> None:
        with self._lock:
            self._lock_wait_count += 1
            self._lock_wait_sum_ms += elapsed_ms
            self._lock_wait_min_ms = min(self._lock_wait_min_ms, elapsed_ms)
            self._lock_wait_max_ms = max(self._lock_wait_max_ms, elapsed_ms)

    def record_fpl(self, elapsed_ms: float) -> None:
        with self._lock:
            self._fpl_count += 1
            self._fpl_sum_ms += elapsed_ms
            self._fpl_min_ms = min(self._fpl_min_ms, elapsed_ms)
            self._fpl_max_ms = max(self._fpl_max_ms, elapsed_ms)

    def record_frame_latency(self, elapsed_ms: float) -> None:
        with self._lock:
            self._frame.count += 1
            self._frame.sum_ms += elapsed_ms
            self._frame.min_ms = min(self._frame.min_ms, elapsed_ms)
            self._frame.max_ms = max(self._frame.max_ms, elapsed_ms)

    def record_queue_enqueue(self) -> None:
        with self._lock:
            self._queue_depth += 1
            self._queue_depth_peak = max(self._queue_depth_peak, self._queue_depth)

    def record_queue_dequeue(self) -> None:
        with self._lock:
            self._queue_depth = max(0, self._queue_depth - 1)

    def update_cache_stats(self, hits: int, misses: int, evictions: int) -> None:
        with self._lock:
            self._cache_hits = hits
            self._cache_misses = misses
            self._cache_evictions = evictions

    # --- Snapshot ---

    def snapshot(self) -> dict:
        """Return a point-in-time JSON-serializable metrics snapshot."""
        with self._lock:
            lock_wait_mean = (
                self._lock_wait_sum_ms / self._lock_wait_count
                if self._lock_wait_count > 0
                else 0.0
            )
            fpl_mean = (
                self._fpl_sum_ms / self._fpl_count if self._fpl_count > 0 else 0.0
            )
            frame_mean = (
                self._frame.sum_ms / self._frame.count
                if self._frame.count > 0
                else 0.0
            )
            return {
                "requests": {
                    "started": self._requests_started,
                    "completed": self._requests_completed,
                    "errored": self._requests_errored,
                    "cancelled": self._requests_cancelled,
                },
                "lock_wait_ms": {
                    "count": self._lock_wait_count,
                    "mean": round(lock_wait_mean, 3),
                    "min": round(self._lock_wait_min_ms, 3)
                    if self._lock_wait_min_ms != float("inf")
                    else 0.0,
                    "max": round(self._lock_wait_max_ms, 3),
                },
                "fpl_ms": {
                    "count": self._fpl_count,
                    "mean": round(fpl_mean, 3),
                    "min": round(self._fpl_min_ms, 3)
                    if self._fpl_min_ms != float("inf")
                    else 0.0,
                    "max": round(self._fpl_max_ms, 3),
                },
                "frame_latency_ms": {
                    "count": self._frame.count,
                    "mean": round(frame_mean, 3),
                    "min": round(self._frame.min_ms, 3)
                    if self._frame.min_ms != float("inf")
                    else 0.0,
                    "max": round(self._frame.max_ms, 3),
                },
                "queue": {
                    "depth": self._queue_depth,
                    "peak_depth": self._queue_depth_peak,
                },
                "cache": {
                    "hits": self._cache_hits,
                    "misses": self._cache_misses,
                    "evictions": self._cache_evictions,
                },
            }
