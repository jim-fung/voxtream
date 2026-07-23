"""Dataclass schema for serialized benchmark results.

Every benchmark run produces a :class:`BenchmarkResult` which can be
serialized to JSON via :func:`result_to_dict` / :func:`result_to_json`.
The schema version is bumped when the JSON shape changes incompatibly,
allowing downstream comparison tools to validate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0.0"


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
    return _to_serializable(result)


def result_to_json(result: BenchmarkResult, indent: int = 2) -> str:
    return json.dumps(result_to_dict(result), indent=indent, ensure_ascii=False)
