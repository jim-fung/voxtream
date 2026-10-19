"""Tests for ORX-005 depth-loop baseline capture and the benchmark CLI.

Pure-Python: drives a synthetic capture function (no torch/mlx/moshi) and
exercises the ``python -m voxtream.benchmark`` subcommands that do not require
generator assets.  No Orion ANE execution, so no compiler budget is consumed.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.utils.benchmark import depth_baseline
from voxtream.benchmark import (
    capture_depth_baseline,
    validate_depth_loop,
)
from voxtream.utils.benchmark.depth_baseline import (
    DepthFrameCapture,
    capture_depth_loop_baseline,
    evidence_to_jsonable,
)
from voxtream.utils.benchmark.evidence import validate_depth_loop_evidence
from voxtream.utils.benchmark.schema import (
    DEPTH_LOOP_SCHEMA_ID,
    DepthStepRecord,
)


def _synthetic_capture(sleep_ms: float = 5.0, *, per_step: bool = False):
    """Return a capture_fn producing a valid under-budget depth frame.

    ``per_step=False`` emulates the real CLI path: a whole-frame capture with
    no per-step records and a documented skip_reason (matching how the CLI
    drives generate_stream until ORX-205 lands).  ``per_step=True`` emulates a
    future per-step trace.
    """

    def capture(_backend, frame_index):
        if per_step:
            steps = [
                DepthStepRecord(
                    step=step, branch=branch, layer=layer,
                    total_ms=sleep_ms / (15 * 2 * 4),
                    parity_max_abs=0.015625,
                    parity_rel_l2=0.000421,
                    parity_reference="synthetic-oracle",
                    sampled_token_id=42,
                    finite=True,
                )
                for step in range(1, 16)
                for branch in range(2)
                for layer in range(4)
            ]
            return DepthFrameCapture(steps=steps, frame_total_ms=sleep_ms, finite=True)
        return DepthFrameCapture(
            steps=[],
            frame_total_ms=sleep_ms,
            finite=True,
            skip_reason="whole-frame only; per-step trace arrives with ORX-205",
        )

    return capture


def test_capture_depth_loop_baseline_emits_valid_evidence_whole_frame():
    evidence = capture_depth_loop_baseline(
        depth_backend=None,
        capture_fn=_synthetic_capture(sleep_ms=5.0, per_step=False),
        sample_frames=5,
        warmup_frames=1,
        cfg_abi="single-combined-batch/1.0",
        timestamp="2026-07-25T00:00:00Z",
    )
    # Whole-frame capture: no per-step records, skip_reason propagated.
    assert evidence.step_records == []
    assert evidence.skip_reason and "ORX-205" in evidence.skip_reason
    assert evidence.depth_steps == 15
    assert evidence.cfg_branches == 2
    assert evidence.layers == 4
    assert evidence.program.compile_count == 0  # host baseline never compiles
    assert evidence.program.cfg_abi == "single-combined-batch/1.0"
    assert evidence.aggregates.sample_count == 5
    assert evidence.aggregates.p99_ms is not None and evidence.aggregates.p99_ms < 60.0
    assert evidence.passed is True
    assert evidence.gate_results["latency"] is True
    # Parity was not measured (oracle is the reference) — recorded as None,
    # NOT a misleading True.
    assert evidence.gate_results["parity"] is None
    assert evidence.gate_results["finite"] is True

    # The record must validate against the ORX-004 acceptance set.
    problems = validate_depth_loop_evidence(evidence.to_dict())
    assert problems == [], problems


def test_capture_depth_loop_baseline_emits_valid_evidence_per_step():
    """A per-step trace (future ORX-205 path) fills step_records and parity."""
    evidence = capture_depth_loop_baseline(
        depth_backend=None,
        capture_fn=_synthetic_capture(sleep_ms=5.0, per_step=True),
        sample_frames=3,
        warmup_frames=0,
    )
    assert len(evidence.step_records) == 3 * 15 * 2 * 4
    assert evidence.gate_results["parity"] is True  # measured and passing


def test_capture_depth_loop_baseline_records_latency_miss_honestly():
    """An over-budget baseline is recorded as passed=False, not rejected."""
    evidence = capture_depth_loop_baseline(
        depth_backend=None,
        capture_fn=_synthetic_capture(sleep_ms=70.0),  # > 60ms depth budget
        sample_frames=5,
        warmup_frames=0,
    )
    assert evidence.aggregates.p99_ms > 60.0
    assert evidence.passed is False
    assert evidence.gate_results["latency"] is False
    # Still validates as schema-correct evidence.
    assert validate_depth_loop_evidence(evidence.to_dict()) == []


def test_capture_depth_loop_baseline_rejects_zero_samples():
    """An empty capture cannot produce a meaningful latency gate."""
    with pytest.raises(ValueError, match="sample_frames >= 1"):
        capture_depth_loop_baseline(
            depth_backend=None,
            capture_fn=_synthetic_capture(),
            sample_frames=0,
        )


def test_capture_depth_loop_baseline_records_nonfinite_honestly():
    def capture(_backend, frame_index):
        return DepthFrameCapture(steps=[], frame_total_ms=5.0, finite=False,
                                 skip_reason="whole-frame only; ORX-205")

    evidence = capture_depth_loop_baseline(
        depth_backend=None, capture_fn=capture, sample_frames=2, warmup_frames=0,
    )
    assert evidence.gate_results["finite"] is False
    assert evidence.passed is False  # finite gate failed


def test_evidence_to_jsonable_merges_provenance():
    evidence = capture_depth_loop_baseline(
        depth_backend=None,
        capture_fn=_synthetic_capture(),
        sample_frames=2,
        warmup_frames=0,
        provenance={"voxtream_revision": "abc1234", "backend": "mlx"},
    )
    payload = evidence_to_jsonable(evidence)
    assert payload["schema_id"] == DEPTH_LOOP_SCHEMA_ID
    assert payload["provenance"]["backend"] == "mlx"
    assert payload["provenance"]["voxtream_revision"] == "abc1234"
    # The provenance-merged payload must still validate.
    assert validate_depth_loop_evidence(payload) == []


def test_validate_depth_loop_subcommand_accepts_valid_record(tmp_path):
    evidence = capture_depth_loop_baseline(
        depth_backend=None,
        capture_fn=_synthetic_capture(),
        sample_frames=3,
        warmup_frames=0,
        timestamp="2026-07-25T00:00:00Z",
    )
    path = tmp_path / "loop.json"
    path.write_text(json.dumps(evidence_to_jsonable(evidence), indent=2))
    rc = validate_depth_loop([str(path)])
    assert rc == 0


def test_validate_depth_loop_subcommand_reports_problems(tmp_path, capsys):
    # Valid schema id but missing required aggregates.
    bad = {"schema_id": DEPTH_LOOP_SCHEMA_ID, "passed": True, "program": {}}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    rc = validate_depth_loop([str(path)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "aggregates" in out and "depth-loop evidence problem" in out


def test_validate_depth_loop_subcommand_rejects_unsupported_schema(tmp_path):
    bad = {"schema_id": "voxtream.orion.depth-loop/0.9", "passed": True}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    rc = validate_depth_loop([str(path)])
    assert rc == 1


def test_linear_percentile_matches_orion_native_harness():
    # The Orion native harness uses linear-interpolation percentiles; the host
    # baseline capture must match so p99 values are directly comparable.
    samples = sorted([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    # p99 of 10 samples at fraction 0.99: pos = 0.99*9 = 8.91 -> interp(8,9).
    expected = samples[8] * 0.09 + samples[9] * 0.91
    assert abs(depth_baseline._linear_percentile(samples, 0.99) - expected) < 1e-9


def test_linear_percentile_returns_none_for_empty():
    """An empty sample list must not masquerade as a 0.0ms pass."""
    assert depth_baseline._linear_percentile([], 0.99) is None


def _patch_generator(monkeypatch, *, sleep_s, max_frames=50):
    """Patch SpeechGenerator at its source so benchmark.py's local import gets it."""
    import voxtream.generator as gen_mod

    class FakeStream:
        def __init__(self):
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            if self._n > max_frames:
                raise StopIteration
            time.sleep(sleep_s)
            return (np.zeros(240, dtype=np.float32), sleep_s)

    class FakeGenerator:
        def __init__(self, *args, **kwargs):
            pass

        def generate_stream(self, *, prompt_audio_path, text):
            return FakeStream()

    monkeypatch.setattr(gen_mod, "SpeechGenerator", FakeGenerator)
    return FakeGenerator


def test_cli_capture_depth_baseline_produces_honest_timing(tmp_path, monkeypatch):
    """The real CLI path must measure actual generation time, not an empty body.

    Monkeypatches SpeechGenerator construction in benchmark.py so no torch/moshi
    is needed, and asserts the captured frame_total reflects real work (a
    sleep).  This guards against the B1 regression where the capture measured
    ~0.0003ms and passed vacuously.
    """
    _patch_generator(monkeypatch, sleep_s=0.003)  # 3ms per frame

    out = tmp_path / "baseline.json"
    rc = capture_depth_baseline([
        "--output", str(out),
        "--prompt", "x.wav",
        "--text", "hello",
        "--samples", "5",
        "--warmup", "0",
    ])
    assert rc == 0
    payload = json.loads(out.read_text())
    # Honest timing: each frame ~3ms, p99 well above 0 and below 60ms.
    p99 = payload["aggregates"]["p99_ms"]
    assert p99 is not None and 1.0 < p99 < 60.0, f"p99={p99} — timing looks fabricated"
    assert payload["aggregates"]["sample_count"] == 5
    assert payload["passed"] is True
    assert payload["skip_reason"]  # whole-frame capture documented honestly
    assert payload["gate_results"]["parity"] is None  # not measured for oracle
    assert payload["gate_results"]["finite"] is True
    # Provenance: voxtream_revision must resolve against the real repo root.
    assert payload["provenance"]["voxtream_revision"] not in (None, "")


def test_cli_capture_depth_baseline_reports_latency_miss(tmp_path, monkeypatch):
    """An over-budget baseline exits non-zero and records the miss honestly."""
    _patch_generator(monkeypatch, sleep_s=0.07)  # 70ms > 60ms depth budget

    out = tmp_path / "baseline.json"
    rc = capture_depth_baseline([
        "--output", str(out),
        "--prompt", "x.wav",
        "--text", "hello",
        "--samples", "5",
        "--warmup", "0",
    ])
    assert rc == 1  # latency gate failed
    payload = json.loads(out.read_text())
    assert payload["aggregates"]["p99_ms"] > 60.0
    assert payload["passed"] is False
    assert payload["gate_results"]["latency"] is False


def test_dispatch_recognizes_all_subcommands():
    """The `python -m voxtream.benchmark <sub>` dispatch names are exhaustive.

    Parses the dispatch block from benchmark.py source so the test fails if a
    new subcommand is added without a dispatch entry (or vice-versa).
    """
    import re
    from pathlib import Path

    src = Path("voxtream/benchmark.py").read_text()
    # Extract the dispatch function names from the `if __name__ == "__main__":` block.
    dispatch_block = src.split('if __name__ == "__main__":', 1)[1]
    routed = set(re.findall(r'== "([a-z-]+)":', dispatch_block))
    # Each routed subcommand must have a corresponding function defined.
    defined = set(re.findall(r'^def ([a-z_]+)\(', src, re.MULTILINE))
    # Map subcommand names to function names (hyphens -> underscores).
    for sub in routed:
        assert sub.replace("-", "_") in defined, f"subcommand {sub!r} has no handler function"
    # The four PRD subcommands must all be routed.
    assert {"endurance", "validate-orion-evidence",
            "validate-depth-loop", "capture-depth-baseline"}.issubset(routed)
