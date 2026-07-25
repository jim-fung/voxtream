"""Dataclass schema for serialized benchmark results.

Every benchmark run produces a :class:`BenchmarkResult` which can be
serialized to JSON via :func:`result_to_dict` / :func:`result_to_json`.
The schema version is bumped when the JSON shape changes incompatibly,
allowing downstream comparison tools to validate.

Version 2.0.0 adds evidence provenance (VXANE-A004): revision identity,
artifact identity, compile/cache stats, native stage timings, thermal
protocol and samples, energy, fallback events, quality metrics, and raw
artifact linkage.  All new fields default to ``None`` / empty so legacy
v1 results remain deserializable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "2.1.0"

V1_SCHEMA_VERSION = "1.0.0"
# 2.0.0 results remain readable (back-compatible) but the aggregate.fpl_ms
# keys changed from mean/min/max to warm_*/cold_* in 2.1.0.  Consumers reading
# 2.0.0 results should still use the old keys; 2.1.0 emitters use the new keys.
COMPATIBLE_VERSIONS = {V1_SCHEMA_VERSION, "2.0.0", SCHEMA_VERSION}


def is_v2_schema(schema_version: str) -> bool:
    """Return True for any 2.x schema version (2.0.0 or 2.1.0)."""
    return schema_version != V1_SCHEMA_VERSION and schema_version in COMPATIBLE_VERSIONS


# ---------------------------------------------------------------------------
# v1 core dataclasses (fields preserved, extended with optional v2 fields)
# ---------------------------------------------------------------------------


@dataclass
class EnvironmentInfo:
    python_version: str
    torch_version: str
    platform: str
    machine: str
    processor: str
    macos_version: str | None
    chip: str | None
    cpu_count: int
    memory_gb: float
    macos_build: str | None = None
    kernel_version: str | None = None
    mlx_version: str | None = None
    power_mode: str | None = None
    thermal_state: str | None = None
    private_frameworks: list[str] | None = None


@dataclass
class BackendConfig:
    device: str
    dtype: str
    compile_mode: str | None
    cfg_gamma: float | None
    batch_size: int
    transformer_backend: str = "torch"
    codec_backend: str = "torch"
    quantize: int = 0
    quantize_bits: int = 8
    quantize_scope: str = "none"


@dataclass
class PlacementConfig:
    generator_device: str
    generator_dtype: str
    mimi_device: str
    mimi_dtype: str
    speaker_encoder_device: str
    speaker_encoder_dtype: str
    sidon_device: str
    vad_device: str


@dataclass
class DistributionStats:
    count: int
    mean_ms: float
    median_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    min_ms: float
    std_ms: float


@dataclass
class StageBreakdown:
    stage_name: str
    stats: DistributionStats


@dataclass
class CaseMetrics:
    case_id: str
    prompt_audio: str
    text: str
    text_mode: str
    num_frames: int
    duration_sec: float
    request_to_first_packet_ms: float
    prompt_prep_ms: float
    text_prep_ms: float
    first_frame_gen_time_ms: float
    frame_interval_stats: DistributionStats
    stage_breakdowns: list[StageBreakdown]
    rtf: float
    peak_memory_mb: float | None = None


# ---------------------------------------------------------------------------
# v2 provenance dataclasses (VXANE-A004)
# ---------------------------------------------------------------------------


@dataclass
class RevisionIdentity:
    """Git revisions and dirty state for both repositories."""

    voxtream_revision: str | None = None
    voxtream_dirty: bool | None = None
    orion_revision: str | None = None
    orion_dirty: bool | None = None
    orion_compiler_flags: str | None = None
    orion_build_command: str | None = None


@dataclass
class ArtifactIdentity:
    """Content-addressed hashes of model/config/corpus/graph artifacts."""

    model_checkpoint_sha256: str | None = None
    model_config_sha256: str | None = None
    generator_config_sha256: str | None = None
    corpus_sha256: str | None = None
    baseline_json_sha256: str | None = None
    graph_hash: str | None = None
    plan_hash: str | None = None
    weight_manifest_sha256: str | None = None
    input_artifacts: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class Provenance:
    """Container grouping revision and artifact identity."""

    revisions: RevisionIdentity = field(default_factory=RevisionIdentity)
    artifacts: ArtifactIdentity = field(default_factory=ArtifactIdentity)


@dataclass
class CompileStats:
    """Compiler/cache accounting for ANE program lifecycle."""

    compile_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    fallback_count: int = 0
    fallback_reasons: list[str] = field(default_factory=list)


@dataclass
class ThermalSample:
    """Single thermal/power observation during a benchmark run."""

    timestamp_ms: float
    thermal_state: str | None = None
    power_watts: float | None = None


@dataclass
class EnergyStats:
    samples: list[ThermalSample] = field(default_factory=list)
    total_joules: float | None = None


@dataclass
class QualityMetrics:
    """Numerical quality comparison against a reference backend."""

    max_abs_error: float | None = None
    nrmse: float | None = None
    logit_max_abs_error: float | None = None
    token_agreement: float | None = None


@dataclass
class FallbackEvent:
    """A single fallback from ANE to host during a run."""

    case_id: str
    stage: str
    reason: str
    elapsed_ms: float


@dataclass
class BenchmarkResult:
    schema_version: str
    timestamp: str
    environment: EnvironmentInfo
    backend: BackendConfig
    placement: PlacementConfig
    compile: bool
    cases: list[CaseMetrics]
    aggregate: dict[str, Any] = field(default_factory=dict)
    run_id: str | None = None
    tier: str | None = None
    provenance: Provenance | None = None
    compile_stats: CompileStats | None = None
    quality: QualityMetrics | None = None
    thermal_protocol: str | None = None
    thermal_samples: list[ThermalSample] = field(default_factory=list)
    energy: EnergyStats | None = None
    fallback_events: list[FallbackEvent] = field(default_factory=list)
    raw_artifacts: dict[str, dict[str, str]] = field(default_factory=dict)
    baseline_reference: str | None = None


def _to_serializable(obj: Any) -> Any:
    """Recursively convert dataclass / tuple / None to JSON-safe types."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def result_to_dict(result: BenchmarkResult) -> dict[str, Any]:
    serialized = _to_serializable(result)
    if result.schema_version == V1_SCHEMA_VERSION:
        for field_name in (
            "run_id",
            "tier",
            "provenance",
            "compile_stats",
            "quality",
            "thermal_protocol",
            "thermal_samples",
            "energy",
            "fallback_events",
            "raw_artifacts",
            "baseline_reference",
        ):
            serialized.pop(field_name, None)
        for field_name in (
            "macos_build",
            "kernel_version",
            "mlx_version",
            "power_mode",
            "thermal_state",
            "private_frameworks",
        ):
            serialized["environment"].pop(field_name, None)
    return serialized


def result_to_json(result: BenchmarkResult, indent: int = 2) -> str:
    return json.dumps(result_to_dict(result), indent=indent, ensure_ascii=False)
