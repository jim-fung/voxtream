"""ORX-405: the depth-eval subprocess bridge is explicitly versioned.

These tests pin the three pieces of the explicit protocol-version handshake
introduced by ORX-405, with no reliance on the Orion binary or ANE hardware:

  1. A module-level :data:`PROTOCOL_VERSION` constant exists, is a positive
     int, and carries a docstring (so a reader cannot miss the bump policy).
  2. The argv the runner builds for ``orion depth-eval`` carries a
     ``--protocol-version <N>`` flag with the runner's current version.
  3. On the success path the runner reads the CLI's evidence echo at
     ``evidence["protocol_version"]`` and:
       * matching echo  -> success, ``result.protocol_version_observed``
                          equals :data:`PROTOCOL_VERSION`.
       * mismatched echo-> fail closed with :data:`ERR_PROTOCOL_MISMATCH`.
       * missing echo   -> success (legacy back-compat), warning logged,
                          ``result.protocol_version_observed is None``.

The error is non-retryable (``REQUEST_FAIL``). Subprocess is mocked the same
way ``tests/test_orion_runner.py`` does it: a monkeypatched
``runner.subprocess.run`` is detected via the ``_REAL_SUBPROCESS_RUN``
snapshot, so success-path tests that pass a non-existent binary path with a
mocked subprocess still execute.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.errors import (
    OrionError,
    OrionErrorAction,
    recommended_action,
)
from voxtream.backends.orion.runner import (
    HIDDEN_SHAPE,
    PROTOCOL_VERSION,
    OrionDepthEvalRequest,
    OrionRunner,
    _build_depth_eval_cmd,
)

# ---------------------------------------------------------------------------
# Helpers (mirror tests/test_orion_runner.py)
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
    orion_binary: Path | None = None,
    protocol_version: int | None = None,
) -> OrionDepthEvalRequest:
    """Build a valid request whose export_dir exists under ``tmp_path``."""
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    kwargs: dict = dict(
        export_dir=export_dir,
        hidden_cond=_hidden(1.0),
        hidden_uncond=_hidden(2.0),
        max_compiles=3,
        orion_binary=orion_binary
        if orion_binary is not None
        else Path("/nonexistent/orion"),
    )
    if protocol_version is not None:
        kwargs["protocol_version"] = protocol_version
    return OrionDepthEvalRequest(**kwargs)


def _fake_run(
    *,
    returncode: int = 0,
    compile_count: int = 0,
    protocol_version_echo: int | None = None,
    captured: dict | None = None,
):
    """Build a ``subprocess.run`` replacement that writes outputs + evidence.

    ``protocol_version_echo`` controls the ``protocol_version`` key the mock
    CLI writes into its evidence JSON. ``None`` (default) OMITS the key,
    emulating a legacy/older CLI that does not yet echo.
    """

    def fake_run(argv, **kwargs):  # noqa: ANN001 - matches subprocess.run signature
        if captured is not None:
            captured["tmpdir"] = Path(_argv_value(argv, "--output")).parent
            captured["argv"] = list(argv)
        if returncode == 0:
            output_dir = Path(_argv_value(argv, "--output"))
            output_dir.mkdir(parents=True, exist_ok=True)
            np.full(HIDDEN_SHAPE, 3.0, dtype=np.float16).tofile(
                output_dir / "final_norm_cond.fp16.bin"
            )
            np.full(HIDDEN_SHAPE, 4.0, dtype=np.float16).tofile(
                output_dir / "final_norm_uncond.fp16.bin"
            )
            evidence: dict = {"compile_count": compile_count, "timing_ms": {}}
            if protocol_version_echo is not None:
                evidence["protocol_version"] = protocol_version_echo
            Path(_argv_value(argv, "--evidence")).write_text(json.dumps(evidence))
        return subprocess.CompletedProcess(
            args=argv, returncode=returncode, stdout=b"", stderr=b""
        )

    return fake_run


# ---------------------------------------------------------------------------
# 1. PROTOCOL_VERSION constant
# ---------------------------------------------------------------------------


def test_protocol_version_constant_documented():
    """``PROTOCOL_VERSION`` is a positive int with a docstring (bump policy)."""
    assert isinstance(PROTOCOL_VERSION, int)
    assert not isinstance(PROTOCOL_VERSION, bool)  # bool is an int subclass
    assert PROTOCOL_VERSION > 0
    # The docstring carries the bump policy + version history; assert it is
    # populated and mentions the things a maintainer must do on a bump.
    doc = PROTOCOL_VERSION.__doc__ if hasattr(PROTOCOL_VERSION, "__doc__") else None
    # Module-level constants don't carry per-name docstrings in Python; the
    # documentation lives in the module docstring's ORX-405 section AND in the
    # comment block immediately above the constant. Assert the module itself
    # documents the protocol version.
    import voxtream.backends.orion.runner as runner_mod

    assert "PROTOCOL_VERSION" in runner_mod.__doc__
    assert "ORX-405" in runner_mod.__doc__


def test_protocol_version_value_is_one():
    """The current wire-protocol version is v1 (ORX-405 introduced it)."""
    assert PROTOCOL_VERSION == 1


# ---------------------------------------------------------------------------
# 2. CLI command includes --protocol-version
# ---------------------------------------------------------------------------


def test_build_depth_eval_cmd_includes_protocol_version_flag():
    """The argv builder emits ``--protocol-version <N>`` with the given value."""
    cmd = _build_depth_eval_cmd(
        binary=Path("/opt/orion"),
        export_dir=Path("/x/export"),
        input_dir=Path("/x/input"),
        output_dir=Path("/x/output"),
        evidence_path=Path("/x/evidence.json"),
        max_compiles=7,
        protocol_version=1,
    )
    assert "--protocol-version" in cmd
    assert _argv_value(cmd, "--protocol-version") == "1"


def test_build_depth_eval_cmd_protocol_version_flag_is_last():
    """``--protocol-version`` is placed AFTER ``--max-compile`` (documented order)."""
    cmd = _build_depth_eval_cmd(
        binary=Path("/opt/orion"),
        export_dir=Path("/x/export"),
        input_dir=Path("/x/input"),
        output_dir=Path("/x/output"),
        evidence_path=Path("/x/evidence.json"),
        max_compiles=3,
        protocol_version=1,
    )
    assert cmd.index("--protocol-version") > cmd.index("--max-compile")


def test_cli_command_includes_protocol_version_flag(tmp_path, monkeypatch):
    """The runner actually sends ``--protocol-version`` to the CLI (end-to-end)."""
    captured: dict = {}
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, captured=captured),
    )
    OrionRunner().eval_depth_frame(_make_request(tmp_path))
    argv = captured["argv"]
    assert "--protocol-version" in argv
    assert _argv_value(argv, "--protocol-version") == str(PROTOCOL_VERSION)


def test_cli_command_uses_request_protocol_version(tmp_path, monkeypatch):
    """A request that lowers its version forwards the lowered value to the CLI."""
    captured: dict = {}
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, captured=captured),
    )
    OrionRunner().eval_depth_frame(_make_request(tmp_path, protocol_version=1))
    assert _argv_value(captured["argv"], "--protocol-version") == "1"


def test_request_rejects_nonpositive_protocol_version(tmp_path):
    """protocol_version must be a positive int (zero/negative rejected)."""
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    with pytest.raises(ValueError, match="protocol_version must be a positive int"):
        OrionDepthEvalRequest(
            export_dir=export_dir,
            hidden_cond=_hidden(),
            hidden_uncond=_hidden(),
            protocol_version=0,
        )


def test_request_rejects_bool_protocol_version(tmp_path):
    """protocol_version must be a real int, not a bool (which subclasses int)."""
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    with pytest.raises(ValueError, match="protocol_version must be a positive int"):
        OrionDepthEvalRequest(
            export_dir=export_dir,
            hidden_cond=_hidden(),
            hidden_uncond=_hidden(),
            protocol_version=True,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 3. Evidence-echo handshake on the success path
# ---------------------------------------------------------------------------


def test_matching_echo_passes(tmp_path, monkeypatch):
    """A matching echo succeeds and records the observed version."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, protocol_version_echo=PROTOCOL_VERSION),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert result.error is OrionError.OK
    assert result.protocol_version_observed == PROTOCOL_VERSION


def test_mismatched_echo_fails_with_protocol_mismatch(tmp_path, monkeypatch):
    """A present-but-differing echo fails closed with ERR_PROTOCOL_MISMATCH."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        # CLI speaks an older (or newer) version than the runner.
        _fake_run(returncode=0, protocol_version_echo=PROTOCOL_VERSION + 999),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is False
    assert result.error is OrionError.ERR_PROTOCOL_MISMATCH
    assert "protocol version mismatch" in result.error_detail
    assert str(PROTOCOL_VERSION) in result.error_detail
    # No phantom outputs on a mismatch.
    assert result.output_cond is None
    assert result.tokens_cond is None
    # No compile ledger advance either (a mismatch means the binary is wrong).
    assert result.compile_count == 0


def test_mismatched_echo_does_not_advance_ledger(tmp_path, monkeypatch):
    """A protocol-mismatch failure must not record phantom compiles."""
    from voxtream.backends.orion.ledger import CompileLedger

    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(
            returncode=0,
            compile_count=4,
            protocol_version_echo=PROTOCOL_VERSION + 1,
        ),
    )
    ledger = CompileLedger.create(planned=20, threshold=90)
    result = OrionRunner(ledger=ledger).eval_depth_frame(_make_request(tmp_path))
    assert result.error is OrionError.ERR_PROTOCOL_MISMATCH
    assert ledger.successful == 0


def test_mismatched_echo_does_not_persist_evidence(tmp_path, monkeypatch):
    """A protocol-mismatch failure must not persist the mismatched evidence JSON."""
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(
            returncode=0,
            protocol_version_echo=PROTOCOL_VERSION + 2,
        ),
    )
    result = OrionRunner(evidence_dir=evidence_dir).eval_depth_frame(
        _make_request(tmp_path)
    )
    assert result.error is OrionError.ERR_PROTOCOL_MISMATCH
    assert result.evidence_path is None
    assert not any(evidence_dir.iterdir())


def test_missing_echo_is_legacy_warning_not_failure(tmp_path, monkeypatch, caplog):
    """A missing echo is treated as legacy back-compat: warn, do not fail."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, protocol_version_echo=None),  # no echo
    )
    with caplog.at_level(logging.WARNING, logger="voxtream.backends.orion.runner"):
        result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert result.error is OrionError.OK
    assert result.protocol_version_observed is None
    # A warning must have been emitted naming the legacy path.
    assert any(
        "legacy" in rec.message.lower() and "protocol_version" in rec.message.lower()
        for rec in caplog.records
    )


def test_non_int_echo_is_treated_as_legacy(tmp_path, monkeypatch):
    """A malformed (non-int) echo is tolerated like a missing one (legacy)."""
    def fake_run(argv, **kwargs):  # noqa: ANN001
        output_dir = Path(_argv_value(argv, "--output"))
        output_dir.mkdir(parents=True, exist_ok=True)
        np.full(HIDDEN_SHAPE, 3.0, dtype=np.float16).tofile(
            output_dir / "final_norm_cond.fp16.bin"
        )
        np.full(HIDDEN_SHAPE, 4.0, dtype=np.float16).tofile(
            output_dir / "final_norm_uncond.fp16.bin"
        )
        # Malformed echo: a string instead of an int.
        Path(_argv_value(argv, "--evidence")).write_text(
            json.dumps({"compile_count": 0, "timing_ms": {}, "protocol_version": "1"})
        )
        return subprocess.CompletedProcess(
            args=argv, returncode=0, stdout=b"", stderr=b""
        )

    monkeypatch.setattr("voxtream.backends.orion.runner.subprocess.run", fake_run)
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert result.protocol_version_observed is None


def test_zero_echo_is_treated_as_legacy(tmp_path, monkeypatch):
    """An echo of 0 (invalid: versions are positive) is tolerated as legacy."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, protocol_version_echo=0),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    # 0 is not a positive int -> treated as legacy, not as a mismatch.
    assert result.success is True
    assert result.protocol_version_observed is None


# ---------------------------------------------------------------------------
# 4. Recommended action
# ---------------------------------------------------------------------------


def test_recommended_action_for_protocol_mismatch_is_request_fail():
    """ERR_PROTOCOL_MISMATCH is non-retryable (binary is wrong/incompatible)."""
    assert (
        recommended_action(OrionError.ERR_PROTOCOL_MISMATCH)
        is OrionErrorAction.REQUEST_FAIL
    )


# ---------------------------------------------------------------------------
# 5. Failure paths do not surface protocol_version_observed
# ---------------------------------------------------------------------------


def test_protocol_version_observed_is_none_on_non_protocol_failure(tmp_path, monkeypatch):
    """A non-protocol failure (e.g. ERR_EVAL_FAILED) reports no observed version."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=2, protocol_version_echo=PROTOCOL_VERSION),
    )
    result = OrionRunner().eval_depth_frame(_make_request(tmp_path))
    assert result.success is False
    assert result.error is OrionError.ERR_EVAL_FAILED
    assert result.protocol_version_observed is None
