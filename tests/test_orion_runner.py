"""Unit tests for the Orion depth-eval subprocess runner (ORX-500/ORX-502).

These tests exercise the host-side bridge WITHOUT the Orion binary or any ANE
hardware: the dataclass contracts, the capability probe, the exit-code -> error
mapping, temp-dir cleanup, ledger recording, and output/evidence deserialization
are all driven by a monkeypatched ``subprocess.run``. Zero compile budget.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.interface import BackendCapabilities
from voxtream.backends.orion import ORION_ROOT
from voxtream.backends.orion.errors import OrionError
from voxtream.backends.orion.ledger import CompileLedger
from voxtream.backends.orion.runner import (
    HIDDEN_SHAPE,
    OrionDepthEvalRequest,
    OrionDepthEvalResult,
    OrionRunner,
)
from voxtream.backends.orion.state import NUM_CODEBOOK_STEPS

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _hidden(fill: float = 0.0) -> np.ndarray:
    """A valid ``[1, 1024, 1, 32]`` fp16 hidden-state tensor."""
    return np.full(HIDDEN_SHAPE, fill, dtype=np.float16)


def _argv_value(argv: list[str], flag: str) -> str:
    """Return the token following ``flag`` in an argv list."""
    idx = argv.index(flag)
    return argv[idx + 1]


def _make_request(
    tmp_path: Path,
    *,
    hidden_cond: np.ndarray | None = None,
    hidden_uncond: np.ndarray | None = None,
    max_compiles: int = 3,
    orion_binary: Path | None = None,
) -> OrionDepthEvalRequest:
    """Build a valid request whose export_dir exists under ``tmp_path``."""
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    return OrionDepthEvalRequest(
        export_dir=export_dir,
        hidden_cond=hidden_cond if hidden_cond is not None else _hidden(1.0),
        hidden_uncond=hidden_uncond if hidden_uncond is not None else _hidden(2.0),
        max_compiles=max_compiles,
        orion_binary=orion_binary if orion_binary is not None else Path("/nonexistent/orion"),
    )


def _fake_run(
    *,
    returncode: int = 0,
    compile_count: int = 0,
    timing_ms: dict | None = None,
    stderr: bytes = b"",
    write_outputs: bool = True,
    captured: dict | None = None,
    wire_format: str = "legacy",
):
    """Build a ``subprocess.run`` replacement.

    On a zero exit it writes the expected output tensors/tokens and an evidence
    JSON into the paths the runner passed via argv. ``captured`` (if given) is
    populated with the per-frame temp directory so a test can assert cleanup.

    ``wire_format`` selects the evidence JSON shape:
      * ``"legacy"`` (default) — flat ``compile_count`` + ``timing_ms`` (the
        pre-fix shape; kept for back-compat coverage).
      * ``"real"`` — the keys the Orion depth-eval CLI actually emits:
        ``compile_count_delta`` and nested ``timing.full_loop.{*_ms}``.
    """

    def fake_run(argv, **kwargs):  # noqa: ANN001 - matches subprocess.run signature
        if captured is not None:
            # input/output/evidence all share one parent = the temp dir.
            captured["tmpdir"] = Path(_argv_value(argv, "--output")).parent
            captured["argv"] = list(argv)
        if returncode == 0 and write_outputs:
            output_dir = Path(_argv_value(argv, "--output"))
            output_dir.mkdir(parents=True, exist_ok=True)
            np.full(HIDDEN_SHAPE, 3.0, dtype=np.float16).tofile(output_dir / "final_norm_cond.fp16.bin")
            np.full(HIDDEN_SHAPE, 4.0, dtype=np.float16).tofile(output_dir / "final_norm_uncond.fp16.bin")
            np.arange(NUM_CODEBOOK_STEPS, dtype=np.int32).tofile(output_dir / "tokens_cond.bin")
            (np.arange(NUM_CODEBOOK_STEPS, dtype=np.int32) + 100).tofile(
                output_dir / "tokens_uncond.bin"
            )
            evidence_path = Path(_argv_value(argv, "--evidence"))
            if wire_format == "real":
                # The keys apps/cli/commands/depth_eval.m actually emits.
                # timing_ms=None -> omit the timing block entirely (untimed run,
                # matching the CLI's `timed = !failure && full_loop_count > 0`).
                evidence: dict = {
                    "compile_count_delta": compile_count,
                    "compile_count_before": 0,
                    "compile_count_after": compile_count,
                }
                if timing_ms is not None:
                    full_loop = timing_ms or {
                        "p50_ms": 60.0, "p95_ms": 62.0, "p99_ms": 70.8,
                        "max_ms": 74.3, "mean_ms": 61.3,
                    }
                    evidence["timing"] = {
                        "timing_method": "actual-15-step-separate-cfg-depth-loop",
                        "full_loop": full_loop,
                        "samples": 30,
                    }
            else:
                evidence = {
                    "compile_count": compile_count,
                    "timing_ms": timing_ms or {"p99": 1.25},
                }
            evidence_path.write_text(json.dumps(evidence))
        return subprocess.CompletedProcess(args=argv, returncode=returncode, stdout=b"", stderr=stderr)

    return fake_run


# ---------------------------------------------------------------------------
# Dataclass construction / validation
# ---------------------------------------------------------------------------


def test_request_defaults(tmp_path):
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    req = OrionDepthEvalRequest(
        export_dir=export_dir,
        hidden_cond=_hidden(),
        hidden_uncond=_hidden(),
    )
    assert req.max_compiles == 3
    assert req.orion_binary == ORION_ROOT / "orion"
    # Stored as fp16 C-contiguous copies.
    assert req.hidden_cond.dtype == np.float16
    assert req.hidden_cond.shape == HIDDEN_SHAPE
    assert req.hidden_cond.flags["C_CONTIGUOUS"]


def test_request_coerces_export_dir_and_binary(tmp_path):
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    req = OrionDepthEvalRequest(
        export_dir=str(export_dir),
        hidden_cond=_hidden(),
        hidden_uncond=_hidden(),
        orion_binary=str(tmp_path / "custom-orion"),
    )
    assert isinstance(req.export_dir, Path)
    assert isinstance(req.orion_binary, Path)
    assert req.orion_binary == tmp_path / "custom-orion"


def test_request_rejects_wrong_shape(tmp_path):
    with pytest.raises(ValueError, match="hidden_cond shape"):
        OrionDepthEvalRequest(
            export_dir=tmp_path,
            hidden_cond=np.zeros((1, 1024, 1, 31), dtype=np.float16),
            hidden_uncond=_hidden(),
        )


def test_request_rejects_non_array(tmp_path):
    with pytest.raises(TypeError, match="numpy.ndarray"):
        OrionDepthEvalRequest(
            export_dir=tmp_path,
            hidden_cond=[[1.0]],
            hidden_uncond=_hidden(),
        )


def test_request_rejects_non_floating(tmp_path):
    with pytest.raises(TypeError, match="floating-point"):
        OrionDepthEvalRequest(
            export_dir=tmp_path,
            hidden_cond=np.zeros(HIDDEN_SHAPE, dtype=np.int32),
            hidden_uncond=_hidden(),
        )


@pytest.mark.parametrize("max_compiles", [0, -1, -5])
def test_request_rejects_nonpositive_max_compiles(tmp_path, max_compiles):
    with pytest.raises(ValueError, match="max_compiles must be positive"):
        OrionDepthEvalRequest(
            export_dir=tmp_path,
            hidden_cond=_hidden(),
            hidden_uncond=_hidden(),
            max_compiles=max_compiles,
        )


def test_result_failure_fields_default_none():
    res = OrionDepthEvalResult(
        success=False,
        error=OrionError.ERR_EVAL_FAILED,
        error_detail="boom",
        output_cond=None,
        output_uncond=None,
        tokens_cond=None,
        tokens_uncond=None,
        compile_count=0,
    )
    assert res.success is False
    assert res.error is OrionError.ERR_EVAL_FAILED
    assert res.output_cond is None
    assert res.tokens_cond is None
    assert res.timing_ms == {}
    assert res.evidence_path is None


def test_result_coerces_tokens_to_tuple():
    res = OrionDepthEvalResult(
        success=True,
        error=OrionError.OK,
        error_detail="",
        output_cond=_hidden(),
        output_uncond=_hidden(),
        tokens_cond=list(range(NUM_CODEBOOK_STEPS)),
        tokens_uncond=np.arange(NUM_CODEBOOK_STEPS),
        compile_count=1,
        timing_ms={"p99": 2.0},
    )
    assert isinstance(res.tokens_cond, tuple)
    assert isinstance(res.tokens_uncond, tuple)
    assert all(isinstance(t, int) for t in res.tokens_cond)
    assert len(res.tokens_cond) == NUM_CODEBOOK_STEPS
    assert res.timing_ms == {"p99": 2.0}


# ---------------------------------------------------------------------------
# availability()
# ---------------------------------------------------------------------------


def test_availability_false_when_binary_missing(tmp_path):
    runner = OrionRunner(orion_binary=tmp_path / "does-not-exist")
    caps = runner.availability()
    assert isinstance(caps, BackendCapabilities)
    assert caps.name == "orion"
    assert caps.available is False
    assert "not found" in caps.detail


def test_availability_false_when_not_executable(tmp_path):
    binary = tmp_path / "orion"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o644)  # readable but not executable
    runner = OrionRunner(orion_binary=binary)
    caps = runner.availability()
    assert caps.available is False
    assert "not executable" in caps.detail


def test_availability_true_when_executable(tmp_path):
    binary = tmp_path / "orion"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    runner = OrionRunner(orion_binary=binary)
    caps = runner.availability()
    assert caps.name == "orion"
    assert caps.available is True
    assert "available" in caps.detail


def test_availability_true_with_real_executable():
    # Use a guaranteed-present executable as a stand-in for the Orion binary.
    runner = OrionRunner(orion_binary=Path("/bin/ls"))
    assert runner.availability().available is True


# ---------------------------------------------------------------------------
# Exit-code -> error mapping (monkeypatched subprocess.run)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("returncode", "expected_error"),
    [
        (0, OrionError.OK),
        (2, OrionError.ERR_EVAL_FAILED),
        (3, OrionError.ERR_BUDGET_EXHAUSTED),
        (7, OrionError.ERR_WORKER_DIED),
        (8, OrionError.ERR_CANCELLED),
        (-11, OrionError.ERR_WORKER_DIED),  # SIGSEGV
        (-6, OrionError.ERR_WORKER_DIED),  # SIGABRT
        (-15, OrionError.ERR_WORKER_DIED),  # SIGTERM
        (99, OrionError.ERR_EVAL_FAILED),  # unknown -> conservative
        (1, OrionError.ERR_COMPILE_FAILED),  # CLI compile failure
    ],
)
def test_exit_code_mapping(tmp_path, monkeypatch, returncode, expected_error):
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=returncode, stderr=b"some failure"),
    )
    runner = OrionRunner()
    result = runner.eval_depth_frame(_make_request(tmp_path))
    assert result.error is expected_error
    assert result.success is (returncode == 0)


def test_nonzero_exit_carries_stderr_detail(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=2, stderr=b"layer 2 parity mismatch"),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is False
    assert "layer 2 parity mismatch" in result.error_detail


# ---------------------------------------------------------------------------
# Temp-dir cleanup
# ---------------------------------------------------------------------------


def test_temp_dir_cleaned_on_failure(tmp_path, monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=3, captured=captured),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is False
    assert "tmpdir" in captured
    assert not Path(captured["tmpdir"]).exists()


def test_temp_dir_cleaned_on_success(tmp_path, monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, captured=captured),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert "tmpdir" in captured
    assert not Path(captured["tmpdir"]).exists()


def test_temp_dir_cleaned_on_timeout(tmp_path, monkeypatch):
    captured: dict = {}

    def raising_run(argv, **kwargs):
        captured["tmpdir"] = Path(_argv_value(argv, "--output")).parent
        raise subprocess.TimeoutExpired(cmd=argv, timeout=300)

    monkeypatch.setattr("voxtream.backends.orion.runner.subprocess.run", raising_run)
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is False
    assert result.error is OrionError.ERR_TIMEOUT
    assert "timed out" in result.error_detail
    assert not Path(captured["tmpdir"]).exists()


# ---------------------------------------------------------------------------
# subprocess-level exceptions
# ---------------------------------------------------------------------------


def test_timeout_maps_to_err_timeout(tmp_path, monkeypatch):
    def raising_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=300)

    monkeypatch.setattr("voxtream.backends.orion.runner.subprocess.run", raising_run)
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is False
    assert result.error is OrionError.ERR_TIMEOUT


def test_filenotfound_maps_to_worker_died(tmp_path, monkeypatch):
    def raising_run(argv, **kwargs):
        raise FileNotFoundError(2, "No such file", argv[0])

    monkeypatch.setattr("voxtream.backends.orion.runner.subprocess.run", raising_run)
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is False
    assert result.error is OrionError.ERR_WORKER_DIED
    assert "not found" in result.error_detail


# ---------------------------------------------------------------------------
# Success deserialization + ledger recording
# ---------------------------------------------------------------------------


def test_success_reads_outputs_and_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(
            returncode=0,
            compile_count=2,
            timing_ms={"p50": 1.0, "p95": 1.2, "p99": 1.25, "max": 1.3, "mean": 1.05, "samples": [1.0, 1.1]},
        ),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert result.error is OrionError.OK
    assert result.error_detail == ""
    assert result.output_cond.shape == HIDDEN_SHAPE
    assert result.output_cond.dtype == np.float16
    assert np.all(result.output_cond == 3.0)
    assert np.all(result.output_uncond == 4.0)
    assert result.tokens_cond == tuple(range(NUM_CODEBOOK_STEPS))
    assert result.tokens_uncond == tuple(range(100, 100 + NUM_CODEBOOK_STEPS))
    assert result.compile_count == 2
    assert result.timing_ms["p99"] == 1.25
    assert result.timing_ms["samples"] == [1.0, 1.1]


def test_success_reads_real_cli_wire_format(tmp_path, monkeypatch):
    """The Orion depth-eval CLI emits compile_count_delta + nested timing.full_loop.

    The runner must read those keys (not the legacy flat compile_count /
    timing_ms), or compile-budget accounting (ORX-408) and latency telemetry
    silently break. This test guards the wire-format contract against the
    CLI source at apps/cli/commands/depth_eval.m (compile_count_delta @823,
    timing.full_loop.{p*_ms} @1017-1025).
    """
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(
            returncode=0,
            compile_count=2,
            timing_ms={"p50_ms": 60.0, "p95_ms": 62.0, "p99_ms": 70.8,
                       "max_ms": 74.3, "mean_ms": 61.3},
            wire_format="real",
        ),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    # compile_count must come from compile_count_delta, not the absent top-level key.
    assert result.compile_count == 2
    # timing_ms must be the flattened full_loop stats (with _ms suffix), not the
    # nested metadata object.
    assert result.timing_ms["p99_ms"] == 70.8
    assert result.timing_ms["p50_ms"] == 60.0
    assert result.timing_ms["max_ms"] == 74.3
    # The nested metadata must NOT leak into the flat stats dict.
    assert "timing_method" not in result.timing_ms
    assert "full_loop" not in result.timing_ms


def test_real_wire_format_with_absent_timing_block(tmp_path, monkeypatch):
    """An untimed real CLI run (no ``timing`` key) yields empty timing, no crash.

    The CLI only emits ``timing`` when ``timed = !failure && full_loop_count > 0``
    (depth_eval.m). The runner must tolerate its absence and surface ``{}``.
    """
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(
            returncode=0, compile_count=1, timing_ms=None, wire_format="real",
        ),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert result.compile_count == 1
    assert result.timing_ms == {}


def test_ledger_records_real_wire_format_compiles(tmp_path, monkeypatch):
    """compile_count_delta from the real wire format drives the ledger (ORX-408)."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, compile_count=3, wire_format="real"),
    )
    ledger = CompileLedger.create(planned=20, threshold=90)
    runner = OrionRunner(ledger=ledger)
    result = runner.eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert result.compile_count == 3
    # Three fresh compiles recorded into the ledger (not zero).
    assert ledger.successful == 3
    assert ledger.cached == 0


def test_ledger_records_compiles_on_success(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, compile_count=3),
    )
    ledger = CompileLedger.create(planned=20, threshold=90)
    runner = OrionRunner(ledger=ledger)
    result = runner.eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert ledger.successful == 3
    assert ledger.cached == 0
    assert ledger.failed == 0


def test_ledger_not_advanced_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=2, compile_count=5),  # failure: writes no evidence
    )
    ledger = CompileLedger.create(planned=20, threshold=90)
    result = OrionRunner(ledger=ledger).eval_depth_frame(_make_request(tmp_path))
    assert result.success is False
    assert ledger.successful == 0
    assert ledger.failed == 0  # the runner does not infer native failed compiles


def test_no_ledger_attached_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, compile_count=2),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is True


def test_missing_export_dir_returns_failure(tmp_path, monkeypatch):
    # Build a request then point its export dir at a path that does not exist.
    req = _make_request(tmp_path)
    object.__setattr__(req, "export_dir", tmp_path / "absent")
    result = OrionRunner().eval_depth_frame(req)
    assert result.success is False
    assert result.error is OrionError.ERR_EVAL_FAILED
    assert "export directory not found" in result.error_detail


def test_persistent_evidence_dir_returns_valid_path(tmp_path, monkeypatch):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, compile_count=1, timing_ms={"p99": 0.9}),
    )
    runner = OrionRunner(evidence_dir=evidence_dir)
    result = runner.eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert result.evidence_path is not None
    assert result.evidence_path.is_file()  # persists past temp cleanup
    assert result.evidence_path.parent == evidence_dir
    persisted = json.loads(result.evidence_path.read_text())
    assert persisted["compile_count"] == 1
    assert persisted["timing_ms"]["p99"] == 0.9


def test_command_argv_is_well_formed(tmp_path, monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, captured=captured),
    )
    OrionRunner().eval_depth_frame(_make_request(tmp_path, max_compiles=5))
    argv = captured["argv"]
    assert argv[1] == "depth-eval"
    assert _argv_value(argv, "--export-dir") == str((tmp_path / "export"))
    assert _argv_value(argv, "--max-compile") == "5"
    assert _argv_value(argv, "--input").endswith("input")
    assert _argv_value(argv, "--output").endswith("output")
    assert _argv_value(argv, "--evidence").endswith("evidence.json")


def test_eval_rejects_non_request(tmp_path):
    with pytest.raises(TypeError, match="OrionDepthEvalRequest"):
        OrionRunner().eval_depth_frame({"not": "a request"})  # type: ignore[arg-type]


def test_runner_close_is_noop():
    runner = OrionRunner()
    assert runner.close() is None  # must not raise
