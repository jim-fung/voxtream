"""Tests for the ORX-004 depth-loop evidence schema and validator.

These are pure schema / validation tests: they build
:class:`DepthLoopEvidence` in memory, round-trip it through ``to_dict()``,
and exercise :func:`validate_depth_loop_evidence`.  No Orion ANE execution
occurs, so no compiler budget is consumed.
"""

from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.unit

from voxtream.utils.benchmark.evidence import validate_depth_loop_evidence
from voxtream.utils.benchmark.schema import (
    DEPTH_LOOP_GATE_NAMES,
    DEPTH_LOOP_SCHEMA_ID,
    DEPTH_LOOP_SCHEMA_VERSION,
    DepthLoopAggregates,
    DepthLoopEvidence,
    DepthLoopFallbackStatus,
    DepthLoopHostSamples,
    DepthLoopProgramIdentity,
    DepthStepRecord,
    SCHEMA_VERSION,
)

DEPTH_STEPS = 15
CFG_BRANCHES = 2
LAYERS = 4


def _make_step_records(
    depth_steps: int = DEPTH_STEPS,
    cfg_branches: int = CFG_BRANCHES,
    layers: int = LAYERS,
) -> list[DepthStepRecord]:
    records: list[DepthStepRecord] = []
    for step in range(1, depth_steps + 1):
        for branch in range(cfg_branches):
            for layer in range(layers):
                records.append(
                    DepthStepRecord(
                        step=step,
                        branch=branch,
                        layer=layer,
                        prepare_ms=0.05,
                        device_eval_ms=2.0,
                        readback_ms=0.05,
                        total_ms=2.1,
                        parity_max_abs=0.015625,
                        parity_rel_l2=0.000420,
                        parity_reference="torch-fp16-hidden-state",
                        logits_info={"vocab": 2048, "argmax": 42},
                        sampled_token_id=42,
                        finite=True,
                    )
                )
    return records


def _make_valid_evidence() -> DepthLoopEvidence:
    return DepthLoopEvidence(
        timestamp="2026-07-25T13:00:00Z",
        depth_steps=DEPTH_STEPS,
        cfg_branches=CFG_BRANCHES,
        layers=LAYERS,
        step_records=_make_step_records(),
        host_samples=DepthLoopHostSamples(
            total_ms=[2.1, 2.2],
            prepare_ms=[0.05, 0.05],
            readback_ms=[0.05, 0.05],
            guidance_ms=[1.0, 1.0],
            sampling_ms=[0.2, 0.2],
        ),
        aggregates=DepthLoopAggregates(
            sample_count=30,
            warmup_count=2,
            mean_ms=61.34,
            p50_ms=60.94,
            p95_ms=62.25,
            p99_ms=70.81,
            max_ms=74.28,
        ),
        program=DepthLoopProgramIdentity(
            graph_hash="a" * 64,
            plan_hash="b" * 64,
            weight_manifest_sha256="c" * 64,
            cfg_abi="separate-eval/1.0",
            compile_count=2,
            cache_hits=0,
            cache_misses=2,
            weight_patches=3,
        ),
        fallback=DepthLoopFallbackStatus(fallback_events=[], committed=True),
        depth_budget_ms=60.0,
        frame_cadence_ms=80.0,
        passed=False,
        gate_results={
            "parity": True,
            "finite": True,
            "deterministic": True,
            "latency": False,
            "compile_budget": True,
        },
    )


class TestDepthLoopSchema:
    def test_schema_version_bumped(self):
        assert SCHEMA_VERSION == "2.2.0"

    def test_depth_loop_schema_id_constant(self):
        assert DEPTH_LOOP_SCHEMA_ID == "voxtream.orion.depth-loop/1.1"
        assert DEPTH_LOOP_SCHEMA_VERSION == "1.1"

    def test_gate_names_complete(self):
        assert set(DEPTH_LOOP_GATE_NAMES) == {
            "parity",
            "finite",
            "deterministic",
            "latency",
            "compile_budget",
        }

    def test_full_record_count_is_frame_geometry(self):
        assert len(_make_step_records()) == DEPTH_STEPS * CFG_BRANCHES * LAYERS

    def test_valid_evidence_roundtrips_and_validates(self):
        evidence = _make_valid_evidence()
        d = evidence.to_dict()

        # Top-level identity carries the dedicated depth-loop schema id.
        assert d["schema_id"] == DEPTH_LOOP_SCHEMA_ID
        assert d["schema_version"] == DEPTH_LOOP_SCHEMA_VERSION
        # Full per-step coverage (120 = 15 * 2 * 4).
        assert len(d["step_records"]) == DEPTH_STEPS * CFG_BRANCHES * LAYERS
        # Every gate is recorded.
        assert set(d["gate_results"]) == set(DEPTH_LOOP_GATE_NAMES)

        # Round-trip through JSON, then validate.
        problems = validate_depth_loop_evidence(json.loads(json.dumps(d)))
        assert problems == [], problems

    def test_step_record_is_frozen(self):
        record = _make_step_records()[0]
        try:
            record.total_ms = 99.0  # type: ignore[misc]
        except AttributeError:
            return
        raise AssertionError("DepthStepRecord should be frozen")

    def test_skip_reason_excuses_missing_step_records(self):
        evidence = _make_valid_evidence()
        evidence.step_records = evidence.step_records[:4]
        evidence.skip_reason = "diagnostic: single-layer probe, full loop not run"
        problems = validate_depth_loop_evidence(evidence.to_dict())
        assert problems == [], problems

    def test_missing_required_fields_reported(self):
        d = _make_valid_evidence().to_dict()
        d.pop("schema_id")  # missing schema id
        d["aggregates"].pop("p99_ms")  # missing tail latency
        d["program"].pop("compile_count")  # missing compile accounting
        d.pop("passed")  # missing outcome flag
        d["step_records"] = d["step_records"][:4]  # too few, no skip reason

        problems = validate_depth_loop_evidence(d)
        joined = "\n".join(problems)

        # Every removed / invalid required field is reported.
        assert problems, "expected at least one validation problem"
        assert "schema_id" in joined
        assert "p99_ms" in joined
        assert "compile_count" in joined
        assert "passed" in joined
        assert "step_records" in joined

    def test_unrecognized_schema_id_reported(self):
        evidence = _make_valid_evidence()
        evidence.schema_id = "voxtream.orion.depth-loop/9.9"
        problems = validate_depth_loop_evidence(evidence.to_dict())
        assert any("not a recognized depth-loop schema" in p for p in problems)

    def test_empty_record_reports_problems(self):
        problems = validate_depth_loop_evidence({})
        assert problems
        assert any("schema_id" in p for p in problems)
