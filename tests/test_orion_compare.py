"""Unit tests for the ORX-600 deterministic whole-frame comparison harness.

These tests exercise :class:`WholeFrameComparison` and
:func:`run_orx600_comparison` WITHOUT the Orion binary or any ANE hardware:
the :class:`OrionRunner` is driven by a monkeypatched ``subprocess.run`` that
writes the expected output tensors and an evidence JSON into the temp dir the
runner created. Zero compile budget is consumed.

The fixture export layout mirrors :mod:`voxtream.backends.orion.export`:
``ane_references/packed_hidden.batch{0,1}.fp16.bin`` (batch0 == conditional,
batch1 == unconditional) and ``packed_final_norm_output.batch{0,1}.fp16.bin``.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion import ORION_ROOT
from voxtream.backends.orion.compare import (
    WHOLE_FRAME_COMPARISON_SCHEMA_ID,
    WHOLE_FRAME_GATE_SCOPE,
    ComparisonResult,
    WholeFrameComparison,
    run_orx600_comparison,
)
from voxtream.backends.orion.runner import HIDDEN_SHAPE

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hidden(fill: float = 0.0) -> np.ndarray:
    """A valid ``[1, 1024, 1, 32]`` fp16 hidden-state tensor."""
    return np.full(HIDDEN_SHAPE, fill, dtype=np.float16)


def _argv_value(argv: list[str], flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


def _build_export(
    tmp_path: Path,
    *,
    cond_input: np.ndarray | None = None,
    uncond_input: np.ndarray | None = None,
    cond_output: np.ndarray | None = None,
    uncond_output: np.ndarray | None = None,
) -> Path:
    """Build a minimal v16-style export with the four ane_reference tensors.

    Defaults produce a self-consistent export where the inputs and outputs are
    distinct constant fills (so a test can compute expected metrics by hand).
    """
    export = tmp_path / "export"
    refs = export / "ane_references"
    refs.mkdir(parents=True)
    (cond_input if cond_input is not None else _hidden(1.0)).tofile(
        refs / "packed_hidden.batch0.fp16.bin"
    )
    (uncond_input if uncond_input is not None else _hidden(2.0)).tofile(
        refs / "packed_hidden.batch1.fp16.bin"
    )
    (cond_output if cond_output is not None else _hidden(3.0)).tofile(
        refs / "packed_final_norm_output.batch0.fp16.bin"
    )
    (uncond_output if uncond_output is not None else _hidden(4.0)).tofile(
        refs / "packed_final_norm_output.batch1.fp16.bin"
    )
    return export


def _make_fake_run(
    *,
    output_cond: np.ndarray,
    output_uncond: np.ndarray,
    returncode: int = 0,
    compile_count: int = 0,
    timing_ms: dict | None = None,
    stderr: bytes = b"",
    captured: dict | None = None,
):
    """Build a ``subprocess.run`` replacement that writes CLI outputs.

    On a zero exit it writes ``final_norm_{cond,uncond}.fp16.bin`` and an
    evidence JSON into the output dir the runner passed via argv. The written
    tensors are the *Orion* outputs the test wants compared against the export
    references.

    Only ``depth-eval`` invocations are intercepted; any other subprocess call
    (e.g. ``git rev-parse`` from provenance helpers) is delegated to the real
    ``subprocess.run`` so the evidence record can capture real revisions
    without the fake polluting non-CLI commands.
    """
    _real_run = subprocess.run

    def fake_run(argv, **kwargs):  # noqa: ANN001
        # Only intercept the Orion depth-eval CLI; pass through everything else
        # (git, etc.) so provenance helpers still work under the monkeypatch.
        is_depth_eval = (
            isinstance(argv, (list, tuple))
            and len(argv) >= 2
            and "depth-eval" in argv
        )
        if not is_depth_eval:
            return _real_run(argv, **kwargs)
        if captured is not None:
            captured["argv"] = list(argv)
            captured["tmpdir"] = Path(_argv_value(argv, "--output")).parent
            # Capture the serialized input bytes now — the runner's finally
            # block removes the temp dir after subprocess.run returns.
            input_dir = Path(_argv_value(argv, "--input"))
            captured["input_cond"] = np.fromfile(
                input_dir / "hidden_cond.fp16.bin", dtype=np.float16
            ).reshape(HIDDEN_SHAPE).copy()
            captured["input_uncond"] = np.fromfile(
                input_dir / "hidden_uncond.fp16.bin", dtype=np.float16
            ).reshape(HIDDEN_SHAPE).copy()
        if returncode == 0:
            output_dir = Path(_argv_value(argv, "--output"))
            output_dir.mkdir(parents=True, exist_ok=True)
            np.ascontiguousarray(output_cond, dtype=np.float16).tofile(
                output_dir / "final_norm_cond.fp16.bin"
            )
            np.ascontiguousarray(output_uncond, dtype=np.float16).tofile(
                output_dir / "final_norm_uncond.fp16.bin"
            )
            evidence_path = Path(_argv_value(argv, "--evidence"))
            evidence = {
                "compile_count_delta": compile_count,
                "compile_count_before": 0,
                "compile_count_after": compile_count,
            }
            if timing_ms is not None:
                evidence["timing"] = {"full_loop": dict(timing_ms), "samples": 1}
            evidence_path.write_text(json.dumps(evidence))
        return subprocess.CompletedProcess(
            args=argv, returncode=returncode, stdout=b"", stderr=stderr
        )

    return fake_run


# ---------------------------------------------------------------------------
# ComparisonResult: construction + parity gate logic
# ---------------------------------------------------------------------------


def test_comparison_result_defaults_timing_is_copied():
    res = ComparisonResult(
        orion_success=True,
        max_abs_cond=0.01,
        rel_l2_cond=0.001,
        max_abs_uncond=0.02,
        rel_l2_uncond=0.002,
        parity_pass=True,
        compile_count=1,
        timing_ms={"p99_ms": 0.5},
    )
    # timing_ms is defensively copied.
    assert isinstance(res.timing_ms, dict)
    assert res.timing_ms == {"p99_ms": 0.5}
    assert res.error is None
    assert res.fallback_used is False


def test_parity_gate_passes_within_thresholds():
    assert ComparisonResult.parity_ok(0.0, 0.0) is True
    assert ComparisonResult.parity_ok(0.03, 0.005) is True  # exactly at gate


def test_parity_gate_fails_over_threshold():
    assert ComparisonResult.parity_ok(0.0301, 0.001) is False  # max_abs over
    assert ComparisonResult.parity_ok(0.01, 0.0051) is False  # rel_l2 over


@pytest.mark.parametrize("bad", [math.inf, math.nan, -math.inf])
def test_parity_gate_fails_on_nonfinite(bad):
    # ORX-608: an unknown/undefined metric can never be a pass.
    assert ComparisonResult.parity_ok(bad, 0.0) is False
    assert ComparisonResult.parity_ok(0.0, bad) is False


def test_failure_result_marks_metrics_infinite_and_fallback():
    res = ComparisonResult._failure("boom")
    assert res.orion_success is False
    assert res.parity_pass is False
    assert res.fallback_used is True
    assert res.error == "boom"
    assert all(
        math.isfinite(getattr(res, f)) is False
        for f in (
            "max_abs_cond",
            "rel_l2_cond",
            "max_abs_uncond",
            "rel_l2_uncond",
        )
    )
    assert res.compile_count == 0


# ---------------------------------------------------------------------------
# WholeFrameComparison with a mock runner
# ---------------------------------------------------------------------------


def test_comparison_invokes_cli_and_computes_metrics(tmp_path, monkeypatch):
    """Bit-exact Orion output -> max_abs 0, rel_l2 0 -> parity_pass True."""
    export = _build_export(tmp_path)
    # Orion output == reference output exactly.
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(output_cond=_hidden(3.0), output_uncond=_hidden(4.0)),
    )
    harness = WholeFrameComparison(orion_binary=Path("/nonexistent/orion"))
    result = harness.compare_hidden_states(export)
    assert result.orion_success is True
    assert result.fallback_used is False
    assert result.max_abs_cond == 0.0
    assert result.max_abs_uncond == 0.0
    assert result.rel_l2_cond == 0.0
    assert result.rel_l2_uncond == 0.0
    assert result.parity_pass is True
    assert result.error is None


def test_comparison_computes_known_difference(tmp_path, monkeypatch):
    """A constant-offset Orion output yields a hand-computable max_abs.

    Reference cond == 3.0; Orion outputs 3.25 -> max_abs = 0.25 > 0.03 gate,
    so parity must fail even though rel_l2 is tiny for a large-norm reference.
    """
    export = _build_export(tmp_path)
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(output_cond=_hidden(3.25), output_uncond=_hidden(4.25)),
    )
    result = WholeFrameComparison(
        orion_binary=Path("/nonexistent/orion")
    ).compare_hidden_states(export)
    assert result.orion_success is True
    assert result.max_abs_cond == pytest.approx(0.25)
    assert result.max_abs_uncond == pytest.approx(0.25)
    assert result.parity_pass is False


def test_comparison_rel_l2_uses_reference_denominator(tmp_path, monkeypatch):
    """rel_l2 = ||a-b||/||b||; verify against a hand-computed value."""
    export = _build_export(tmp_path)
    # Zero reference norm would make rel_l2 undefined; here we use a small
    # perturbation on a unit-magnitude reference to keep the math finite and
    # hand-checkable via numpy in the assertion below.
    ref = np.full(HIDDEN_SHAPE, 1.0, dtype=np.float16)
    out = np.full(HIDDEN_SHAPE, 1.0 + 2 ** (-10), dtype=np.float16)  # small delta
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(output_cond=out, output_uncond=out),
    )
    # Patch the export references so we control the denominator.
    ref.tofile(export / "ane_references" / "packed_final_norm_output.batch0.fp16.bin")
    ref.tofile(export / "ane_references" / "packed_final_norm_output.batch1.fp16.bin")
    result = WholeFrameComparison(
        orion_binary=Path("/nonexistent/orion")
    ).compare_hidden_states(export)
    expected_rel_l2 = float(
        np.linalg.norm((out.astype(np.float32) - ref.astype(np.float32)).ravel())
        / np.linalg.norm(ref.astype(np.float32).ravel())
    )
    assert result.rel_l2_cond == pytest.approx(expected_rel_l2, rel=1e-6)


def test_comparison_records_compile_count_and_timing(tmp_path, monkeypatch):
    export = _build_export(tmp_path)
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(
            output_cond=_hidden(3.0),
            output_uncond=_hidden(4.0),
            compile_count=2,
            timing_ms={"p99_ms": 0.7, "mean_ms": 0.6},
        ),
    )
    result = WholeFrameComparison(
        orion_binary=Path("/nonexistent/orion")
    ).compare_hidden_states(export)
    assert result.compile_count == 2
    assert result.timing_ms["p99_ms"] == 0.7
    assert result.timing_ms["mean_ms"] == 0.6


def test_comparison_reads_correct_inputs_from_export(tmp_path, monkeypatch):
    """The CLI must be fed the export's frozen packed_hidden tensors.

    This guards the batch0->cond / batch1 -> uncond mapping by capturing the
    argv and checking the input bytes the runner serialized match the export.
    The input bytes are captured inside the fake ``subprocess.run`` (before the
    runner's ``finally`` block removes the temp dir).
    """
    cond_in = _hidden(7.0)
    uncond_in = _hidden(9.0)
    export = _build_export(
        tmp_path, cond_input=cond_in, uncond_input=uncond_in
    )
    captured: dict = {}
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(
            output_cond=_hidden(3.0), output_uncond=_hidden(4.0), captured=captured
        ),
    )
    WholeFrameComparison(
        orion_binary=Path("/nonexistent/orion")
    ).compare_hidden_states(export)
    # The fake_run captured the serialized input bytes before the runner's
    # finally block removed the temp dir.
    serialized_cond = captured["input_cond"]
    serialized_uncond = captured["input_uncond"]
    assert np.array_equal(serialized_cond, cond_in)
    assert np.array_equal(serialized_uncond, uncond_in)


# ---------------------------------------------------------------------------
# Fallback path (CLI failure -> fallback_used=True, parity_pass=False)
# ---------------------------------------------------------------------------


def test_cli_failure_marks_fallback_and_infinite_parity(tmp_path, monkeypatch):
    export = _build_export(tmp_path)
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(
            output_cond=_hidden(3.0),
            output_uncond=_hidden(4.0),
            returncode=2,
            stderr=b"parity mismatch layer 2",
        ),
    )
    result = WholeFrameComparison(
        orion_binary=Path("/nonexistent/orion")
    ).compare_hidden_states(export)
    assert result.orion_success is False
    assert result.fallback_used is True
    assert result.parity_pass is False
    assert "parity mismatch" in (result.error or "")


def test_binary_unavailable_records_fallback_without_invoking_cli(tmp_path):
    """A missing binary with a REAL (un-mocked) subprocess fails closed.

    The runner eager-probes the binary's existence when subprocess.run has NOT
    been replaced, returning a clean failure WITHOUT spawning a process. This
    test deliberately does NOT monkeypatch subprocess.run, so the eager probe
    fires and short-circuits before any depth-eval call.
    """
    export = _build_export(tmp_path)
    # Point at a missing binary (no subprocess mock): the eager probe fires.
    result = WholeFrameComparison(
        orion_binary=export / "does-not-exist"
    ).compare_hidden_states(export)
    assert result.orion_success is False
    assert result.fallback_used is True
    assert result.parity_pass is False
    assert "not found" in (result.error or "") or "unavailable" in (result.error or "")


def test_missing_reference_outputs_record_fallback(tmp_path, monkeypatch):
    """An export without the final_norm references fails closed."""
    export = _build_export(tmp_path)
    (export / "ane_references" / "packed_final_norm_output.batch0.fp16.bin").unlink()
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(output_cond=_hidden(3.0), output_uncond=_hidden(4.0)),
    )
    result = WholeFrameComparison(
        orion_binary=Path("/nonexistent/orion")
    ).compare_hidden_states(export)
    assert result.orion_success is False
    assert result.fallback_used is True
    assert "packed_final_norm_output" in (result.error or "")


def test_missing_reference_inputs_record_fallback(tmp_path, monkeypatch):
    export = _build_export(tmp_path)
    (export / "ane_references" / "packed_hidden.batch1.fp16.bin").unlink()
    result = WholeFrameComparison(
        orion_binary=Path("/nonexistent/orion")
    ).compare_hidden_states(export)
    assert result.orion_success is False
    assert result.fallback_used is True
    assert "packed_hidden" in (result.error or "")


# ---------------------------------------------------------------------------
# run_orx600_comparison: evidence record shape
# ---------------------------------------------------------------------------


def test_run_orx600_writes_valid_schema_record(tmp_path, monkeypatch):
    export = _build_export(tmp_path)
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(output_cond=_hidden(3.0), output_uncond=_hidden(4.0)),
    )
    out = tmp_path / "orx600.json"
    record = run_orx600_comparison(
        export, orion_binary=Path("/nonexistent/orion"), output_path=out
    )
    assert record["schema_id"] == WHOLE_FRAME_COMPARISON_SCHEMA_ID
    assert record["gate_scope"] == WHOLE_FRAME_GATE_SCOPE
    assert record["gate"] == {"max_abs": 0.03, "relative_l2": 0.005}
    assert record["parity"]["parity_pass"] is True
    assert record["orion_success"] is True
    assert record["fallback_used"] is False
    assert record["error"] is None
    assert "revisions" in record and "voxtream_revision" in record["revisions"]
    # File written.
    assert out.is_file()
    loaded = json.loads(out.read_text())
    assert loaded["schema_id"] == WHOLE_FRAME_COMPARISON_SCHEMA_ID
    assert loaded["parity"]["parity_pass"] is True


def test_run_orx600_serializes_infinite_metrics_as_null(tmp_path, monkeypatch):
    """A fallback record serializes +inf metrics as JSON null (ORX-608)."""
    export = _build_export(tmp_path)
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(
            output_cond=_hidden(3.0),
            output_uncond=_hidden(4.0),
            returncode=2,
            stderr=b"boom",
        ),
    )
    record = run_orx600_comparison(
        export, orion_binary=Path("/nonexistent/orion")
    )
    assert record["orion_success"] is False
    assert record["fallback_used"] is True
    parity = record["parity"]
    assert parity["max_abs_cond"] is None
    assert parity["rel_l2_cond"] is None
    assert parity["max_abs_uncond"] is None
    assert parity["rel_l2_uncond"] is None
    assert parity["parity_pass"] is False
    assert record["error"] is not None
    # The whole record must round-trip through JSON without NaN tokens.
    json.dumps(record)


def test_run_orx600_record_returns_without_output_path(tmp_path, monkeypatch):
    export = _build_export(tmp_path)
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _make_fake_run(output_cond=_hidden(3.0), output_uncond=_hidden(4.0)),
    )
    record = run_orx600_comparison(
        export, orion_binary=Path("/nonexistent/orion")
    )
    assert record["orion_success"] is True
