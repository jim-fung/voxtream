"""Benchmark runner: orchestrates warmup, per-case profiling, and reporting.

Public entry point: :func:`run_benchmark`.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from voxtream.utils.benchmark.environment import detect_environment
from voxtream.utils.benchmark.evidence import get_thermal_protocol
from voxtream.utils.benchmark.profiler import FrameProfiler
from voxtream.utils.benchmark.schema import (
    SCHEMA_VERSION,
    V1_SCHEMA_VERSION,
    BackendConfig,
    BenchmarkResult,
    CaseMetrics,
    PlacementConfig,
    Provenance,
    StageBreakdown,
    ThermalSample,
)
from voxtream.utils.benchmark.stats import distribution_stats_ms, distribution_stats_ns

if TYPE_CHECKING:
    from voxtream.config import SpeechGeneratorConfig
    from voxtream.generator import SpeechGenerator


_DTYPE_NAMES = {
    "float32": "float32",
    "float16": "float16",
    "bfloat16": "bfloat16",
}


def _dtype_name(dtype) -> str:
    """Convert a torch.dtype to a short name, tolerating non-torch callers."""
    try:
        return _DTYPE_NAMES.get(str(dtype).removeprefix("torch."), str(dtype))
    except Exception:
        return str(dtype)


def _reset_peak_memory(device: str) -> None:
    """Reset supported accelerator peak-memory counters before a request."""
    try:
        import torch

        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _peak_memory_mb(device: str) -> float | None:
    """Read a peak-memory measurement when the backend exposes one."""
    try:
        import torch

        if device == "cuda" and torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024**2)
    except Exception:
        pass
    # MPS exposes current allocation, not a request peak. Do not mislabel it.
    return None


def _build_backend_config(generator: SpeechGenerator, *, compile: bool) -> BackendConfig:
    ctx = generator.ctx
    compile_mode = None
    if getattr(generator, "compile", False) and generator.transformer_backend == "torch":
        compile_mode = "torch.compile"
    elif ctx.device == "cuda" and generator.transformer_backend == "torch":
        compile_mode = "cudagraph"
    codec_backend = (
        "mlx" if type(generator.mimi).__name__.startswith("MLX") else "torch"
    )
    return BackendConfig(
        device=ctx.device,
        dtype=_dtype_name(ctx.dtype),
        compile_mode=compile_mode,
        cfg_gamma=generator.config.cfg_gamma,
        batch_size=ctx.batch_size,
        transformer_backend=generator.transformer_backend,
        codec_backend=codec_backend,
        quantize=getattr(generator, "quantize", 0),
        quantize_bits=getattr(generator, "quantize_bits", 8),
        quantize_scope="depth" if getattr(generator, "quantize", 0) else "none",
    )


def _build_placement_config(generator: SpeechGenerator) -> PlacementConfig:
    ctx = generator.ctx
    gen_dtype = _dtype_name(ctx.dtype)
    return PlacementConfig(
        generator_device=ctx.device,
        generator_dtype=gen_dtype,
        mimi_device=ctx.device,
        mimi_dtype=gen_dtype,
        speaker_encoder_device=ctx.device,
        speaker_encoder_dtype=gen_dtype,
        sidon_device="cpu" if ctx.device == "mps" else ctx.device,
        vad_device="cpu",
    )


def _run_single_case(
    generator: SpeechGenerator,
    prompt_audio: str,
    text: str,
    case_id: str,
    text_mode: str,
    device: str,
) -> tuple[CaseMetrics, FrameProfiler, list[float]]:
    """Run one benchmark case and return (metrics, profiler)."""
    profiler = FrameProfiler()

    # Peak memory baseline (CUDA needs reset before; MPS is snapshot)
    _reset_peak_memory(device)

    gen_times_ms: list[float] = []
    frame_count = 0

    prompt_path = Path(prompt_audio)

    stream_kwargs: dict[str, Any] = {"profiler": profiler}
    if text_mode == "streaming":
        from voxtream.utils.generator import text_generator

        stream_kwargs["text"] = text_generator(text)
    else:
        stream_kwargs["text"] = text

    wall_start = time.perf_counter_ns()
    for audio_frame, gen_time in generator.generate_stream(
        prompt_audio_path=prompt_path, **stream_kwargs
    ):
        gen_times_ms.append(gen_time * 1000.0)
        frame_count += 1
    wall_end = time.perf_counter_ns()

    peak_mem = _peak_memory_mb(device)

    # ------------------------------------------------------------------
    # Derive metrics from profiler and yielded gen_times
    # ------------------------------------------------------------------
    true_fpl_ns = (
        profiler.first_frame_ns - profiler.request_start_ns
        if profiler.first_frame_ns is not None and profiler.request_start_ns
        else 0
    )

    # Frame-interval distribution from gen_times (post-warmup, all frames
    # including first). For steady-state we exclude the first frame.
    if len(gen_times_ms) > 1:
        steady_frame_stats = distribution_stats_ms(gen_times_ms[1:])
    else:
        steady_frame_stats = distribution_stats_ms(gen_times_ms)

    # Stage breakdowns from profiler
    stage_breakdowns: list[StageBreakdown] = []
    for stage_name in profiler.all_stage_names():
        samples = profiler.stage_samples_ns(stage_name)
        stage_breakdowns.append(
            StageBreakdown(
                stage_name=stage_name,
                stats=distribution_stats_ns(samples),
            )
        )

    rtf = steady_frame_stats.mean_ms / generator.config.mimi_frame_ms if steady_frame_stats.count else 0.0

    metrics = CaseMetrics(
        case_id=case_id,
        prompt_audio=str(prompt_audio),
        text=text[:200],
        text_mode=text_mode,
        num_frames=frame_count,
        duration_sec=(wall_end - wall_start) / 1e9,
        request_to_first_packet_ms=true_fpl_ns / 1e6,
        prompt_prep_ms=profiler.prompt_prep_ns / 1e6,
        text_prep_ms=profiler.text_prep_ns / 1e6,
        first_frame_gen_time_ms=gen_times_ms[0] if gen_times_ms else 0.0,
        frame_interval_stats=steady_frame_stats,
        stage_breakdowns=stage_breakdowns,
        rtf=rtf,
        peak_memory_mb=peak_mem,
    )
    return metrics, profiler, gen_times_ms


def run_benchmark(
    config: SpeechGeneratorConfig,
    spk_rate_config: dict | None,
    meta_rows: list[dict],
    *,
    device: str | None = None,
    compile: bool = False,
    text_mode: str = "streaming",
    warmup: bool = True,
    transformer_backend: str = "torch",
    quantize: int = 0,
    quantize_bits: int = 8,
    provenance: Provenance | None = None,
    run_id: str | None = None,
    tier: str | None = None,
    thermal_protocol: str | None = None,
    baseline_reference: str | None = None,
    raw_artifacts: dict[str, dict[str, str]] | None = None,
) -> BenchmarkResult:
    """Run a full benchmark sweep over ``meta_rows``.

    Parameters
    ----------
    config, spk_rate_config
        Generator / speaking-rate configuration passed to
        :class:`SpeechGenerator`.
    meta_rows
        List of dicts with at least ``prompt_audio`` and ``text`` keys.
    device
        Device override (``"auto"``, ``"cpu"``, ``"cuda"``, ``"mps"``).
    compile
        Whether to enable ``torch.compile`` on the generator.
    transformer_backend
        ``"torch"`` uses the existing PyTorch model; ``"mlx"`` uses the
        Apple-native transformer bundle together with the MLX Mimi decoder.
    text_mode
        ``"streaming"`` (default, uses :func:`text_generator`) or
        ``"non_streaming"`` (passes text as a plain string).
    warmup
        If ``True``, the first row is used for warm-up and excluded from
        metrics.

    Returns
    -------
    BenchmarkResult
        Fully-populated result object ready for JSON serialization.
    """
    from voxtream.generator import SpeechGenerator
    from voxtream.utils.generator import select_device, text_generator

    resolved_device = select_device(device)
    if thermal_protocol is not None:
        protocol = get_thermal_protocol(thermal_protocol)
        if protocol.pre_cooldown_sec:
            time.sleep(protocol.pre_cooldown_sec)
    generator = SpeechGenerator(
        config,
        spk_rate_config,
        compile=compile,
        device=resolved_device,
        transformer_backend=transformer_backend,
        quantize=quantize,
        quantize_bits=quantize_bits,
    )

    backend = _build_backend_config(generator, compile=compile)
    placement = _build_placement_config(generator)
    environment = detect_environment()
    thermal_start = time.perf_counter_ns()

    cases: list[CaseMetrics] = []
    frame_samples_ms: list[float] = []
    start_idx = 1 if warmup else 0
    cold_fpl_ms: float | None = None

    for idx, row in enumerate(meta_rows):
        if idx < start_idx:
            # Warm-up: run the case but capture its first-packet latency as the
            # cold-FPL sample (cold caches, cold Mimi streaming context).  All
            # other metrics are discarded; frame stats are not pooled.
            warmup_metrics, _profiler, _gen_times = _run_single_case(
                generator=generator,
                prompt_audio=row["prompt_audio"],
                text=row["text"],
                case_id="case-warmup",
                text_mode=text_mode,
                device=resolved_device,
            )
            cold_fpl_ms = warmup_metrics.request_to_first_packet_ms
            continue

        case_id = f"case-{idx:03d}"
        metrics, _profiler, gen_times_ms = _run_single_case(
            generator=generator,
            prompt_audio=row["prompt_audio"],
            text=row["text"],
            case_id=case_id,
            text_mode=text_mode,
            device=resolved_device,
        )
        cases.append(metrics)
        frame_samples_ms.extend(gen_times_ms[1:])

    # Aggregate across cases
    aggregate: dict[str, Any] = {}
    if cases:
        warm_fpl = [c.request_to_first_packet_ms for c in cases]
        fpl_entry: dict[str, Any] = {
            "warm_mean": float(np.mean(warm_fpl)),
            "warm_min": float(np.min(warm_fpl)),
            "warm_max": float(np.max(warm_fpl)),
            "warm_n": len(warm_fpl),
        }
        if cold_fpl_ms is not None:
            fpl_entry["cold_ms"] = cold_fpl_ms
            fpl_entry["cold_n"] = 1
        aggregate["fpl_ms"] = fpl_entry
        aggregate["rtf"] = {
            "mean": float(np.mean([c.rtf for c in cases])),
            "min": float(np.min([c.rtf for c in cases])),
            "max": float(np.max([c.rtf for c in cases])),
        }
        aggregate["frame_interval"] = asdict(distribution_stats_ms(frame_samples_ms))
        aggregate["prompt_prep_ms"] = {
            "mean": float(np.mean([c.prompt_prep_ms for c in cases])),
        }

    return BenchmarkResult(
        # A caller that has not frozen inputs must not emit a qualifying v2 result.
        schema_version=SCHEMA_VERSION if provenance is not None else V1_SCHEMA_VERSION,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        environment=environment,
        backend=backend,
        placement=placement,
        compile=compile,
        cases=cases,
        aggregate=aggregate,
        provenance=provenance,
        run_id=run_id,
        tier=tier,
        thermal_protocol=thermal_protocol,
        thermal_samples=[
            ThermalSample(timestamp_ms=0.0, thermal_state=environment.thermal_state),
            ThermalSample(
                timestamp_ms=(time.perf_counter_ns() - thermal_start) / 1e6,
                thermal_state=detect_environment().thermal_state,
            ),
        ] if thermal_protocol is not None else [],
        baseline_reference=baseline_reference,
        raw_artifacts=raw_artifacts or {},
    )
