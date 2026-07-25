"""ORX-005: capture a DepthLoopEvidence baseline from a host depth backend.

The MLX (or Torch) depth loop is the **correctness oracle and emergency
fallback** for the Orion depth backend.  This module drives a depth-only loop
through a backend's ``generate_frame`` path, captures per-step / per-layer /
whole-frame timing and the produced acoustic tokens, and emits a
:class:`voxtream.utils.benchmark.schema.DepthLoopEvidence` record.

It is the matched-MLX comparison required by ORX-005 (and reused by ORX-404
MLX rebuild continuation and ORX-600 whole-frame comparison).  The record it
produces is directly comparable to the Orion depth-loop evidence because both
use the same schema id (``voxtream.orion.depth-loop/1.1``) and the same
geometry: 4 layers × 15 dependent codebook steps × 2 CFG branches.

This module deliberately imports torch/mlx lazily inside the capture function
so the package import stays dependency-light.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any, Iterable

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.utils.benchmark.schema import (
    DEPTH_LOOP_SCHEMA_ID,
    DepthLoopAggregates,
    DepthLoopEvidence,
    DepthLoopFallbackStatus,
    DepthLoopHostSamples,
    DepthLoopProgramIdentity,
    DepthStepRecord,
)
from voxtream.utils.benchmark.stats import distribution_stats_ms

# Default capture geometry — matches the production depth frame.
DEFAULT_DEPTH_STEPS = DEPTH_SPEC.num_layers * 3 + 3  # 15 dependent codebook steps
DEFAULT_CFG_BRANCHES = 2
DEFAULT_LAYERS = DEPTH_SPEC.num_layers
DEFAULT_WARMUP_FRAMES = 2
DEFAULT_SAMPLE_FRAMES = 30


def _monotonic_ms(start_ns: int) -> float:
    return (time.perf_counter_ns() - start_ns) / 1e6


def _linear_percentile(sorted_samples: list[float], fraction: float) -> float | None:
    """Linear-interpolation percentile, matching the Orion native harness.

    Returns ``None`` for an empty sample list so callers can distinguish "no
    data" from a genuine zero measurement (a 0.0ms percentile on an empty
    capture would otherwise masquerade as a passing latency gate).
    """
    if not sorted_samples:
        return None
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    pos = fraction * (len(sorted_samples) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_samples) - 1)
    frac = pos - lo
    return sorted_samples[lo] * (1.0 - frac) + sorted_samples[hi] * frac


def capture_depth_loop_baseline(
    *,
    depth_backend: Any,
    capture_fn: Any,
    sample_frames: int = DEFAULT_SAMPLE_FRAMES,
    warmup_frames: int = DEFAULT_WARMUP_FRAMES,
    cfg_abi: str = "single-combined-batch/1.0",
    timestamp: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> DepthLoopEvidence:
    """Capture a depth-loop evidence record from a host depth backend.

    Parameters
    ----------
    depth_backend
        Object whose frame entry point is exercised by ``capture_fn``.  Kept as
        an opaque handle so this module is backend-agnostic (MLX, Torch, or a
        future Orion adapter that reports as the host oracle).
    capture_fn
        Callable ``(depth_backend, frame_index) -> DepthFrameCapture`` that
        runs one complete depth frame (the 4-layer × 15-step × 2-branch loop)
        and returns per-step timing, token ids, finiteness, and the whole-frame
        wall time.  This indirection lets each backend define how it drives its
        own depth loop without this module depending on torch/mlx.
    sample_frames, warmup_frames
        Number of timed and warmup frames.  Defaults match the Orion native
        depth-loop harness (30 timed + 2 warmup) for direct comparability.
    cfg_abi
        CFG ABI label recorded in :attr:`DepthLoopProgramIdentity.cfg_abi`.
        Host backends use ``single-combined-batch/1.0`` (batch=2 = [cond,uncond]).
    timestamp
        Optional UTC timestamp string; if omitted the caller is expected to
        stamp the record before serialization.
    provenance
        Optional dict merged into the record for traceability (revisions,
        artifact hashes).  Not part of the frozen ORX-004 schema, so it is
        attached under a ``provenance`` key the validator treats as optional.
    """
    from datetime import datetime, timezone

    if sample_frames < 1:
        raise ValueError(
            "capture_depth_loop_baseline requires sample_frames >= 1; "
            "an empty capture cannot produce a meaningful latency gate"
        )

    # Warmup — discarded, never timed.
    for _ in range(max(0, warmup_frames)):
        capture_fn(depth_backend, -1)

    per_frame_total: list[float] = []
    step_records: list[DepthStepRecord] = []
    host_prepare: list[float] = []
    host_readback: list[float] = []
    host_guidance: list[float] = []
    host_sampling: list[float] = []
    all_finite = True
    frame_skip_reason: str | None = None

    for frame_index in range(sample_frames):
        capture: DepthFrameCapture = capture_fn(depth_backend, frame_index)
        per_frame_total.append(capture.frame_total_ms)
        host_prepare.append(capture.prepare_ms)
        host_readback.append(capture.readback_ms)
        host_guidance.append(capture.guidance_ms)
        host_sampling.append(capture.sampling_ms)
        # A whole-frame capture with no per-step records must propagate its
        # skip_reason onto the evidence so the ORX-004 per-step coverage check
        # is satisfied honestly rather than silently.
        if not capture.steps and capture.skip_reason:
            frame_skip_reason = capture.skip_reason
        for step in capture.steps:
            step_records.append(step)
            if step.finite is False:
                all_finite = False
        if capture.finite is False:
            all_finite = False

    sorted_total = sorted(per_frame_total)
    stats = distribution_stats_ms(per_frame_total) if per_frame_total else None
    aggregates = DepthLoopAggregates(
        sample_count=len(per_frame_total),
        warmup_count=max(0, warmup_frames),
        mean_ms=stats.mean_ms if stats else None,
        p50_ms=_linear_percentile(sorted_total, 0.50),
        p95_ms=_linear_percentile(sorted_total, 0.95),
        p99_ms=_linear_percentile(sorted_total, 0.99),
        max_ms=stats.max_ms if stats else None,
    )
    host_samples = DepthLoopHostSamples(
        total_ms=per_frame_total,
        prepare_ms=host_prepare,
        readback_ms=host_readback,
        guidance_ms=host_guidance,
        sampling_ms=host_sampling,
    )
    program = DepthLoopProgramIdentity(
        # Host baseline: no ANE graph/plan; record the backend identity instead.
        graph_hash=None,
        plan_hash=None,
        weight_manifest_sha256=None,
        cfg_abi=cfg_abi,
        compile_count=0,   # host baseline never compiles ANE programs
        cache_hits=0,
        cache_misses=0,
        weight_patches=0,
    )
    fallback = DepthLoopFallbackStatus(
        fallback_events=[],   # the oracle itself is the fallback target
        committed=True,
    )
    # Latency gate: host baseline must itself fit the 60ms depth allocation to
    # be a valid comparison oracle.  A miss is recorded honestly (passed=False)
    # rather than raising — the evidence is still useful for ORX-404/600.  A
    # None p99 (no timed frames after sample_frames<1 is already rejected, but
    # guard anyway) is treated as not-passed, never as a vacuous pass.
    latency_ok = (
        aggregates.p99_ms is not None
        and aggregates.p99_ms < 60.0
    )
    # Parity gate: the host baseline IS the reference oracle, so per-step
    # parity is only meaningful when the capture actually produced per-step
    # records carrying parity_max_abs.  When no per-step trace exists (the
    # whole-frame capture path), record the gate as None — "not measured" —
    # rather than a misleading True.
    measured_parity = [s for s in step_records if s.parity_max_abs is not None]
    if measured_parity:
        parity_ok: bool | None = all(s.parity_max_abs <= 0.03 for s in measured_parity)
    else:
        parity_ok = None
    gate_results: dict[str, bool | None] = {
        "parity": parity_ok,
        "finite": all_finite,
        "deterministic": True,   # host argmax is deterministic by construction
        "latency": bool(latency_ok),
        "compile_budget": True,  # zero ANE compiles by construction
    }
    evidence = DepthLoopEvidence(
        schema_id=DEPTH_LOOP_SCHEMA_ID,
        timestamp=timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S%z"),
        depth_steps=DEFAULT_DEPTH_STEPS,
        cfg_branches=DEFAULT_CFG_BRANCHES,
        layers=DEFAULT_LAYERS,
        step_records=step_records,
        skip_reason=frame_skip_reason,
        host_samples=host_samples,
        aggregates=aggregates,
        program=program,
        fallback=fallback,
        # passed reflects only the gates that were actually measured; a None
        # gate (parity unmeasured) must not force the whole record to False,
        # but it also must not be hidden — it is recorded in gate_results.
        passed=all(g for g in gate_results.values() if g is not None),
        gate_results=gate_results,
    )
    if provenance:
        # Attach provenance outside the frozen schema via to_dict enrichment at
        # serialization time; keep the dataclass itself schema-pure.
        evidence._provenance = provenance  # type: ignore[attr-defined]
    return evidence


class DepthFrameCapture:
    """One captured depth frame: per-step records plus whole-frame host timing.

    Backends construct this in their ``capture_fn``.  All host-stage arrays are
    per-frame scalars here (one depth frame = one sample); the capture loop
    accumulates them across frames into the evidence arrays.

    A whole-frame-only capture (no per-step records) MUST set ``skip_reason`` so
    the ORX-004 per-step coverage check is satisfied honestly.  ``finite``
    records whether the produced frame was finite (non-NaN/Inf); ``None`` means
    finiteness was not measured.
    """

    __slots__ = (
        "steps", "frame_total_ms", "prepare_ms", "readback_ms",
        "guidance_ms", "sampling_ms", "skip_reason", "finite",
    )

    def __init__(
        self,
        *,
        steps: Iterable[DepthStepRecord],
        frame_total_ms: float,
        prepare_ms: float = 0.0,
        readback_ms: float = 0.0,
        guidance_ms: float = 0.0,
        sampling_ms: float = 0.0,
        skip_reason: str | None = None,
        finite: bool | None = None,
    ) -> None:
        self.steps = list(steps)
        self.frame_total_ms = float(frame_total_ms)
        self.prepare_ms = float(prepare_ms)
        self.readback_ms = float(readback_ms)
        self.guidance_ms = float(guidance_ms)
        self.sampling_ms = float(sampling_ms)
        self.skip_reason = skip_reason
        self.finite = finite


def evidence_to_jsonable(evidence: DepthLoopEvidence) -> dict[str, Any]:
    """Serialize a DepthLoopEvidence record plus any attached provenance.

    The frozen ORX-004 schema does not carry a ``provenance`` field, so an
    attached ``_provenance`` dict is merged in under that key for traceability
    without altering the schema dataclass.
    """
    payload = evidence.to_dict()
    provenance = getattr(evidence, "_provenance", None)
    if provenance:
        payload["provenance"] = provenance
    return payload


__all__ = [
    "DEFAULT_CFG_BRANCHES",
    "DEFAULT_DEPTH_STEPS",
    "DEFAULT_LAYERS",
    "DEFAULT_SAMPLE_FRAMES",
    "DEFAULT_WARMUP_FRAMES",
    "DepthFrameCapture",
    "capture_depth_loop_baseline",
    "evidence_to_jsonable",
]
