"""Long-duration endurance and thermal measurement harness.

Drives :class:`voxtream.generator.SpeechGenerator.generate_stream` for a
sustained wall-clock duration, collecting per-frame timings, thermal samples,
memory pressure, and optional CoreAudio underrun telemetry from a
:class:`voxtream.playback.PlaybackBuffer` sink.

This implements the DoD requirements from ``apple-silicon-realtime-prd.md``
§21 that the standard benchmark does not cover:

* 60-second endurance run (frame-deadline misses, drift, leaks)
* 10-minute thermal run (thermal throttling regression ≤ 15%)
* CoreAudio underrun measurement (0 underruns after start)

The harness is *software only* — it must be run on the target M5 Pro with the
real model assets.  Tests in ``tests/test_benchmark_infra.py`` exercise it
with a mock generator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from voxtream.utils.benchmark.environment import _thermal_state
from voxtream.utils.benchmark.stats import distribution_stats_ms

# An 80 ms Mimi frame is the production cadence.  Any frame exceeding this
# deadline risks an audio underrun.
FRAME_DEADLINE_MS = 80.0

# A frame exceeding 2× the steady-state p99 is flagged as a likely
# sink-cache rebuild or thermal-throttle spike.
REBUILD_FLAG_MULTIPLIER = 2.0


@dataclass
class ThermalSample:
    """One thermal observation during an endurance run."""

    elapsed_ms: float
    thermal_state: str | None
    frame_index: int


@dataclass
class EnduranceResult:
    """Aggregated metrics from a long-duration generation run."""

    duration_sec: float
    total_frames: int
    frame_stats_ms: dict[str, float]  # p50/p90/p95/p99/max/count
    frame_deadline_misses: int
    rebuild_candidates: list[int]  # frame indices flagged as possible rebuilds
    thermal_samples: list[ThermalSample]
    rtf_first_30s: float
    rtf_last_30s: float
    thermal_drift_pct: float  # (last - first) / first × 100; negative = got faster
    peak_memory_mb: float | None
    underruns: int | None = None  # None if no playback sink attached
    underrun_samples: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "voxtream.endurance/1.0",
            "classification": "diagnostic" if self.frame_deadline_misses > 0 else "qualified",
            "duration_sec": self.duration_sec,
            "total_frames": self.total_frames,
            "frame_stats_ms": self.frame_stats_ms,
            "frame_deadline_misses": self.frame_deadline_misses,
            "rebuild_candidates": self.rebuild_candidates,
            "thermal_drift_pct": self.thermal_drift_pct,
            "rtf_first_30s": self.rtf_first_30s,
            "rtf_last_30s": self.rtf_last_30s,
            "peak_memory_mb": self.peak_memory_mb,
            "underruns": self.underruns,
            "underrun_samples": self.underrun_samples,
            "thermal_samples": [
                {"elapsed_ms": s.elapsed_ms, "thermal_state": s.thermal_state, "frame_index": s.frame_index}
                for s in self.thermal_samples
            ],
        }


def _peak_memory_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024**2)
    except Exception:
        pass
    return None


def _reset_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def run_endurance(
    generator: Any,
    *,
    prompt_audio_path: str,
    text: str,
    duration_sec: float,
    frame_ms: float = 80.0,
    thermal_sampling_ms: int = 1000,
    playback_sink: Any | None = None,
) -> EnduranceResult:
    """Drive generation for ``duration_sec`` and collect endurance metrics.

    Parameters
    ----------
    generator
        Object with a ``generate_stream`` method yielding ``(audio_frame, gen_time)``.
    prompt_audio_path
        Path passed to ``generate_stream``.
    text
        Text to synthesize (looped / padded as needed by the caller).
    duration_sec
        Wall-clock duration to sustain generation.  60 for endurance, 600 for thermal.
    frame_ms
        Per-frame audio duration (default 80 ms Mimi cadence).
    thermal_sampling_ms
        Interval between thermal-state polls.
    playback_sink
        Optional :class:`PlaybackBuffer`-like sink whose ``.telemetry`` exposes
        ``underruns`` and ``underrun_samples`` at the end of the run.
    """
    gen_times_ms: list[float] = []
    thermal_samples: list[ThermalSample] = []
    start_ns = time.perf_counter_ns()
    last_thermal_poll = 0  # relative ns since start, matching elapsed_ns
    _reset_peak_memory()

    frame_index = 0
    while True:
        elapsed_check = (time.perf_counter_ns() - start_ns) / 1e9
        if elapsed_check >= duration_sec:
            break
        # Re-invoke generate_stream each utterance so a short input loops
        # until the requested wall-clock duration has elapsed.
        stream = generator.generate_stream(
            prompt_audio_path=prompt_audio_path,
            text=text,
        )
        for audio_frame, gen_time in stream:
            elapsed_ns = time.perf_counter_ns() - start_ns
            elapsed_ms = elapsed_ns / 1e6
            if elapsed_ms / 1000.0 >= duration_sec:
                break

            gen_ms = gen_time * 1000.0
            gen_times_ms.append(gen_ms)
            frame_index += 1

            # Feed playback sink if attached.
            if playback_sink is not None:
                playback_sink.push(audio_frame)

            # Poll thermal state at the configured interval.
            if elapsed_ns - last_thermal_poll >= thermal_sampling_ms * 1_000_000:
                thermal_samples.append(
                    ThermalSample(
                        elapsed_ms=elapsed_ms,
                        thermal_state=_thermal_state(),
                        frame_index=frame_index,
                    )
                )
                last_thermal_poll = elapsed_ns

    wall_sec = (time.perf_counter_ns() - start_ns) / 1e9

    # --- Compute frame statistics ---
    stats = distribution_stats_ms(gen_times_ms) if gen_times_ms else None
    frame_stats = {
        "p50": stats.median_ms if stats else 0.0,
        "p90": stats.p90_ms if stats else 0.0,
        "p95": stats.p95_ms if stats else 0.0,
        "p99": stats.p99_ms if stats else 0.0,
        "max": stats.max_ms if stats else 0.0,
        "count": stats.count if stats else 0,
    }

    deadline_misses = sum(1 for t in gen_times_ms if t > FRAME_DEADLINE_MS)

    # Flag frames exceeding 2× the steady-state median as rebuild candidates.
    # Using median (not p99) avoids a single outlier raising the bar to include
    # itself — the point is to surface frames that deviate from normal behavior.
    rebuild_candidates: list[int] = []
    if stats and stats.median_ms > 0:
        threshold = stats.median_ms * REBUILD_FLAG_MULTIPLIER
        rebuild_candidates = [
            i for i, t in enumerate(gen_times_ms) if t > threshold
        ]

    # --- RTF drift (first 30s vs last 30s) ---
    frames_per_30s = int(30_000 / frame_ms)
    first_chunk = gen_times_ms[:frames_per_30s]
    last_chunk = gen_times_ms[-frames_per_30s:] if len(gen_times_ms) > frames_per_30s else []
    rtf_first = (sum(first_chunk) / len(first_chunk) / frame_ms) if first_chunk else 0.0
    rtf_last = (sum(last_chunk) / len(last_chunk) / frame_ms) if last_chunk else 0.0
    drift = ((rtf_last - rtf_first) / rtf_first * 100.0) if rtf_first > 0 else 0.0

    # --- Underrun telemetry ---
    underruns = None
    underrun_samples = None
    if playback_sink is not None:
        tel = getattr(playback_sink, "telemetry", None)
        if tel is not None:
            underruns = getattr(tel, "underruns", None)
            underrun_samples = getattr(tel, "underrun_samples", None)
        # Signal end-of-stream so the buffer drains.
        signal = getattr(playback_sink, "signal_eos", None)
        if signal:
            signal()

    return EnduranceResult(
        duration_sec=wall_sec,
        total_frames=frame_index,
        frame_stats_ms=frame_stats,
        frame_deadline_misses=deadline_misses,
        rebuild_candidates=rebuild_candidates,
        thermal_samples=thermal_samples,
        rtf_first_30s=rtf_first,
        rtf_last_30s=rtf_last,
        thermal_drift_pct=drift,
        peak_memory_mb=_peak_memory_mb(),
        underruns=underruns,
        underrun_samples=underrun_samples,
    )


__all__ = [
    "EnduranceResult",
    "FRAME_DEADLINE_MS",
    "REBUILD_FLAG_MULTIPLIER",
    "ThermalSample",
    "run_endurance",
]
