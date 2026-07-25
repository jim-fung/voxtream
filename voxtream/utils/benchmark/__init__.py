"""Benchmark infrastructure for VoXtream real-time performance measurement.

The core data structures (:class:`FrameProfiler`, schema dataclasses,
:mod:`stats`) require only NumPy — no PyTorch. The :func:`run_benchmark`
runner imports ``SpeechGenerator`` lazily inside the function body so
this package can be imported in environments without torch installed.
"""

from voxtream.utils.benchmark.evidence import (
    BaselineManifest,
    RunLayout,
    ThermalProtocol,
    THERMAL_PROTOCOLS,
    freeze_full_baseline,
    freeze_orion_revision,
    freeze_voxtream_baseline,
    get_thermal_protocol,
    provenance_from_manifest,
    validate_depth_loop_evidence,
    validate_orion_chain_result,
    validate_result_provenance,
    ProvenanceError,
)
from voxtream.utils.benchmark.profiler import FrameProfiler, FrameTiming
from voxtream.utils.benchmark.schema import (
    SCHEMA_VERSION,
    ArtifactIdentity,
    BackendConfig,
    BenchmarkResult,
    CaseMetrics,
    CompileStats,
    DistributionStats,
    EnergyStats,
    EnvironmentInfo,
    FallbackEvent,
    PlacementConfig,
    Provenance,
    QualityMetrics,
    RevisionIdentity,
    StageBreakdown,
    ThermalSample,
    result_to_dict,
    result_to_json,
)

__all__ = [
    "SCHEMA_VERSION",
    "ArtifactIdentity",
    "BackendConfig",
    "BaselineManifest",
    "BenchmarkResult",
    "CaseMetrics",
    "CompileStats",
    "DistributionStats",
    "EnergyStats",
    "EnvironmentInfo",
    "FallbackEvent",
    "FrameProfiler",
    "FrameTiming",
    "PlacementConfig",
    "Provenance",
    "ProvenanceError",
    "QualityMetrics",
    "RevisionIdentity",
    "RunLayout",
    "StageBreakdown",
    "THERMAL_PROTOCOLS",
    "ThermalProtocol",
    "ThermalSample",
    "capture_depth_loop_baseline",
    "freeze_full_baseline",
    "freeze_orion_revision",
    "freeze_voxtream_baseline",
    "get_thermal_protocol",
    "provenance_from_manifest",
    "result_to_dict",
    "result_to_json",
    "run_benchmark",
    "validate_depth_loop_evidence",
    "validate_orion_chain_result",
    "validate_result_provenance",
]


def __getattr__(name: str):
    """Lazy-import torch-dependent modules to keep package import light.

    ``run_benchmark`` and ``capture_depth_loop_baseline`` pull torch/mlx/moshi
    transitively; everything else is dependency-free so the package imports in
    any CI environment.
    """
    if name == "run_benchmark":
        from voxtream.utils.benchmark.runner import run_benchmark

        return run_benchmark
    if name == "capture_depth_loop_baseline":
        from voxtream.utils.benchmark.depth_baseline import capture_depth_loop_baseline

        return capture_depth_loop_baseline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
