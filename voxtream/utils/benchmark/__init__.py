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
    "freeze_full_baseline",
    "freeze_orion_revision",
    "freeze_voxtream_baseline",
    "get_thermal_protocol",
    "provenance_from_manifest",
    "result_to_dict",
    "result_to_json",
    "run_benchmark",
    "validate_result_provenance",
]


def __getattr__(name: str):
    """Lazy-import run_benchmark to avoid pulling torch at package import."""
    if name == "run_benchmark":
        from voxtream.utils.benchmark.runner import run_benchmark

        return run_benchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
