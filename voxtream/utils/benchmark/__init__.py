"""Benchmark infrastructure for VoXtream real-time performance measurement.

The core data structures (:class:`FrameProfiler`, schema dataclasses,
:mod:`stats`) require only NumPy — no PyTorch. The :func:`run_benchmark`
runner imports ``SpeechGenerator`` lazily inside the function body so
this package can be imported in environments without torch installed.
"""

from voxtream.utils.benchmark.profiler import FrameProfiler, FrameTiming
from voxtream.utils.benchmark.schema import (
    SCHEMA_VERSION,
    BackendConfig,
    BenchmarkResult,
    CaseMetrics,
    DistributionStats,
    EnvironmentInfo,
    PlacementConfig,
    StageBreakdown,
    result_to_dict,
    result_to_json,
)

__all__ = [
    "SCHEMA_VERSION",
    "BackendConfig",
    "BenchmarkResult",
    "CaseMetrics",
    "DistributionStats",
    "EnvironmentInfo",
    "FrameProfiler",
    "FrameTiming",
    "PlacementConfig",
    "StageBreakdown",
    "result_to_dict",
    "result_to_json",
    "run_benchmark",
]


def __getattr__(name: str):
    """Lazy-import run_benchmark to avoid pulling torch at package import."""
    if name == "run_benchmark":
        from voxtream.utils.benchmark.runner import run_benchmark

        return run_benchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
