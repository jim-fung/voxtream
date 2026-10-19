"""Tests for ORX-402 (IOSurface / resource leak accounting).

Pure-Python, no ANE. Verifies the PRD ORX-402 acceptance gate: "Success,
failure, cancellation, and worker death return to a measured resource baseline."

The runner-mocking pattern mirrors ``tests/test_orion_runner.py``: a
monkeypatched ``subprocess.run`` (detected via the runner's
``_subprocess_is_mocked`` snapshot of the real ``subprocess.run``) stands in
for the Orion binary, so the accountant is exercised against the real
:meth:`OrionRunner.eval_depth_frame` lifecycle — temp-dir create/remove in a
finally, subprocess track/release around the invoke, and ANE surface counts
folded out of the evidence JSON.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.errors import OrionError
from voxtream.backends.orion.leaks import (
    ResourceAccountant,
    ResourceBaseline,
    ResourceLeak,
    ResourceLeakError,
)
from voxtream.backends.orion.runner import (
    HIDDEN_SHAPE,
    OrionDepthEvalRequest,
    OrionRunner,
)
from voxtream.backends.orion.state import NUM_CODEBOOK_STEPS

# ---------------------------------------------------------------------------
# Fixtures / helpers (mirror tests/test_orion_runner.py conventions)
# ---------------------------------------------------------------------------


def _hidden(fill: float = 0.0) -> np.ndarray:
    """A valid ``[1, 1024, 1, 32]`` fp16 hidden-state tensor."""
    return np.full(HIDDEN_SHAPE, fill, dtype=np.float16)


def _argv_value(argv: list[str], flag: str) -> str:
    """Return the token following ``flag`` in an argv list."""
    idx = argv.index(flag)
    return argv[idx + 1]


def _make_request(tmp_path: Path) -> OrionDepthEvalRequest:
    """Build a valid request whose export_dir exists under ``tmp_path``."""
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    return OrionDepthEvalRequest(
        export_dir=export_dir,
        hidden_cond=_hidden(1.0),
        hidden_uncond=_hidden(2.0),
        max_compiles=3,
        orion_binary=Path("/nonexistent/orion"),
    )


def _fake_run(
    *,
    returncode: int = 0,
    surfaces_live: int | None = None,
    write_outputs: bool = True,
):
    """Build a ``subprocess.run`` replacement (mirrors test_orion_runner).

    On a zero exit it writes the expected output tensors/tokens and an evidence
    JSON into the paths the runner passed via argv. When ``surfaces_live`` is
    not None the evidence JSON carries ``resources.surfaces_live`` so the
    accountant's host-side mirror is exercised.
    """

    def fake_run(argv, **kwargs):  # noqa: ANN001 - matches subprocess.run signature
        if returncode == 0 and write_outputs:
            output_dir = Path(_argv_value(argv, "--output"))
            output_dir.mkdir(parents=True, exist_ok=True)
            np.full(HIDDEN_SHAPE, 3.0, dtype=np.float16).tofile(
                output_dir / "final_norm_cond.fp16.bin"
            )
            np.full(HIDDEN_SHAPE, 4.0, dtype=np.float16).tofile(
                output_dir / "final_norm_uncond.fp16.bin"
            )
            np.arange(NUM_CODEBOOK_STEPS, dtype=np.int32).tofile(
                output_dir / "tokens_cond.bin"
            )
            evidence: dict = {"compile_count_delta": 0}
            if surfaces_live is not None:
                evidence["resources"] = {"surfaces_live": surfaces_live}
            Path(_argv_value(argv, "--evidence")).write_text(json.dumps(evidence))
        return subprocess.CompletedProcess(
            args=argv, returncode=returncode, stdout=b"", stderr=b"boom"
        )

    return fake_run


# ---------------------------------------------------------------------------
# Acceptance cases 1-4: every outcome returns to a measured baseline
# ---------------------------------------------------------------------------


def test_success_returns_to_baseline(tmp_path, monkeypatch):
    """Clean success leaves every counter at its pre-frame baseline (case 1)."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run", _fake_run(returncode=0)
    )
    accountant = ResourceAccountant()
    runner = OrionRunner(accountant=accountant)
    before = accountant.snapshot()
    result = runner.eval_depth_frame(_make_request(tmp_path))

    assert result.success is True
    # During the call the temp dir + subprocess were tracked; after the finally
    # they must be gone. Snapshot now (post-finally) and assert zero growth.
    accountant.assert_at_baseline(before, when="success")
    after = accountant.snapshot()
    assert after.temp_dirs_live == 0
    assert after.subprocesses_live == 0
    assert after == before


def test_failure_returns_to_baseline(tmp_path, monkeypatch):
    """returncode=2 -> ERR_EVAL_FAILED, still returns to baseline (case 2)."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=2, write_outputs=False),
    )
    accountant = ResourceAccountant()
    runner = OrionRunner(accountant=accountant)
    before = accountant.snapshot()
    result = runner.eval_depth_frame(_make_request(tmp_path))

    assert result.success is False
    assert result.error is OrionError.ERR_EVAL_FAILED
    accountant.assert_at_baseline(before, when="failure")
    assert accountant.snapshot() == before


def test_cancellation_returns_to_baseline(tmp_path, monkeypatch):
    """subprocess.TimeoutExpired -> ERR_TIMEOUT, still returns to baseline (case 3)."""
    def raising_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=300)

    monkeypatch.setattr("voxtream.backends.orion.runner.subprocess.run", raising_run)
    accountant = ResourceAccountant()
    runner = OrionRunner(accountant=accountant)
    before = accountant.snapshot()
    result = runner.eval_depth_frame(_make_request(tmp_path))

    assert result.success is False
    assert result.error is OrionError.ERR_TIMEOUT
    accountant.assert_at_baseline(before, when="cancel")
    assert accountant.snapshot() == before


@pytest.mark.parametrize(
    "monkey_kind",
    ["signal_killed", "file_not_found"],
)
def test_worker_death_returns_to_baseline(tmp_path, monkeypatch, monkey_kind):
    """returncode=-9 (SIGKILL) or FileNotFoundError -> ERR_WORKER_DIED, baseline (case 4)."""
    if monkey_kind == "signal_killed":
        monkeypatch.setattr(
            "voxtream.backends.orion.runner.subprocess.run",
            _fake_run(returncode=-9, write_outputs=False),
        )
    else:
        def raising_run(argv, **kwargs):
            raise FileNotFoundError(2, "No such file", argv[0])

        monkeypatch.setattr("voxtream.backends.orion.runner.subprocess.run", raising_run)

    accountant = ResourceAccountant()
    runner = OrionRunner(accountant=accountant)
    before = accountant.snapshot()
    result = runner.eval_depth_frame(_make_request(tmp_path))

    assert result.success is False
    assert result.error is OrionError.ERR_WORKER_DIED
    accountant.assert_at_baseline(before, when="worker_death")
    assert accountant.snapshot() == before


# ---------------------------------------------------------------------------
# Acceptance case 5: assert_at_baseline raises on a deliberate leak
# ---------------------------------------------------------------------------


def test_assert_at_baseline_raises_on_leaked_temp_dir(tmp_path):
    """A temp dir tracked without release is caught as a leak (case 5)."""
    accountant = ResourceAccountant()
    before = accountant.snapshot()
    # Deliberately leak: track a temp dir and never release it.
    accountant.track_temp_dir(tmp_path / "leaked", bytes_estimate=4096)

    with pytest.raises(ResourceLeakError) as excinfo:
        accountant.assert_at_baseline(before, when="success")

    err = excinfo.value
    # The leaked counter is named in the message and recorded for post-mortem.
    assert "temp_dirs_live=+1" in err.message
    assert "bytes_in_temp=+4096" in err.message
    # The delta carries the growth and the leaked-counter summary.
    assert err.delta.leaked
    assert "temp_dirs_live" in err.delta.leaked_counters
    assert "bytes_in_temp" in err.delta.leaked_counters
    # Every detected leak is appended to failures even if the caller swallows.
    assert len(accountant.failures) == 2
    assert all(isinstance(leak, ResourceLeak) for leak in accountant.failures)
    assert {leak.counter_name for leak in accountant.failures} == {
        "temp_dirs_live",
        "bytes_in_temp",
    }
    # Tolerance absorbs the leak.
    accountant2 = ResourceAccountant()
    accountant2.track_temp_dir(tmp_path / "leaked")
    accountant2.assert_at_baseline(ResourceBaseline.baseline(), tolerance=1)


# ---------------------------------------------------------------------------
# Acceptance case 6: ResourceBaseline.diff correctness
# ---------------------------------------------------------------------------


def test_diff_reports_correct_counters_and_leak_summary():
    """diff() reports expected/actual/excess per counter; leaked summary accurate (case 6)."""
    before = ResourceBaseline(
        temp_dirs_live=1,
        temp_files_live=2,
        subprocesses_live=0,
        surfaces_accounted=0,
        bytes_in_temp=100,
    )
    after = ResourceBaseline(
        temp_dirs_live=3,        # +2 (leak)
        temp_files_live=2,       #  0 (clean)
        subprocesses_live=1,     # +1 (leak)
        surfaces_accounted=0,    #  0 (clean)
        bytes_in_temp=250,       # +150 (leak)
    )
    delta = after.diff(before)

    # Per-counter expected/actual/excess.
    assert delta.temp_dirs_live.expected == 1
    assert delta.temp_dirs_live.actual == 3
    assert delta.temp_dirs_live.excess == 2
    assert delta.temp_files_live.excess == 0
    assert delta.bytes_in_temp.excess == 150

    # Summary properties.
    assert delta.leaked is True
    assert delta.leaked_counters == [
        "temp_dirs_live",
        "subprocesses_live",
        "bytes_in_temp",
    ]

    # A clean diff (snapshot vs itself) reports no leak.
    clean = before.diff(before)
    assert clean.leaked is False
    assert clean.leaked_counters == []


def test_baseline_factory_is_zero_and_matches_snapshot():
    """ResourceBaseline.baseline() with no accountant is the all-zero baseline."""
    z = ResourceBaseline.baseline()
    assert z == ResourceBaseline()
    assert z.temp_dirs_live == 0
    assert z.bytes_in_temp == 0

    # With an accountant it returns that accountant's current snapshot.
    accountant = ResourceAccountant()
    accountant.track_temp_dir(Path("/tmp/x"))
    assert ResourceBaseline.baseline(accountant).temp_dirs_live == 1


# ---------------------------------------------------------------------------
# Acceptance case 7: ANE-side surfaces folded out of the evidence JSON
# ---------------------------------------------------------------------------


def test_surfaces_from_evidence_folded_into_accounting(tmp_path, monkeypatch):
    """resources.surfaces_live in the evidence JSON reaches the accountant (case 7)."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, surfaces_live=4),
    )
    accountant = ResourceAccountant()
    runner = OrionRunner(accountant=accountant)
    before = accountant.snapshot()
    result = runner.eval_depth_frame(_make_request(tmp_path))

    assert result.success is True
    # The worker reported 4 live surfaces; that count is mirrored post-frame.
    assert accountant.snapshot().surfaces_accounted == 4
    # And surfaces_accounted grew vs the zero baseline -> the gate catches it.
    with pytest.raises(ResourceLeakError) as excinfo:
        accountant.assert_at_baseline(before, when="success")
    assert "surfaces_accounted=+4" in excinfo.value.message


def test_zero_surfaces_in_evidence_is_clean(tmp_path, monkeypatch):
    """A worker that freed all surfaces reports 0 -> no leak."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, surfaces_live=0),
    )
    accountant = ResourceAccountant()
    runner = OrionRunner(accountant=accountant)
    before = accountant.snapshot()
    runner.eval_depth_frame(_make_request(tmp_path))
    assert accountant.snapshot().surfaces_accounted == 0
    accountant.assert_at_baseline(before, when="success")  # must not raise


def test_missing_resources_key_is_clean(tmp_path, monkeypatch):
    """Evidence without a resources block leaves surfaces_accounted at 0."""
    monkeypatch.setattr(
        "voxtream.backends.orion.runner.subprocess.run",
        _fake_run(returncode=0, surfaces_live=None),
    )
    accountant = ResourceAccountant()
    runner = OrionRunner(accountant=accountant)
    before = accountant.snapshot()
    runner.eval_depth_frame(_make_request(tmp_path))
    accountant.assert_at_baseline(before, when="success")  # must not raise


# ---------------------------------------------------------------------------
# Acceptance case 8: backward-compat — OrionRunner() with no accountant
# ---------------------------------------------------------------------------


def test_runner_without_accountant_is_unchanged(tmp_path, monkeypatch):
    """No accountant = today's behavior, zero overhead (case 8)."""
    captured: dict = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = list(argv)
        output_dir = Path(_argv_value(argv, "--output"))
        output_dir.mkdir(parents=True, exist_ok=True)
        np.full(HIDDEN_SHAPE, 3.0, dtype=np.float16).tofile(
            output_dir / "final_norm_cond.fp16.bin"
        )
        np.full(HIDDEN_SHAPE, 4.0, dtype=np.float16).tofile(
            output_dir / "final_norm_uncond.fp16.bin"
        )
        Path(_argv_value(argv, "--evidence")).write_text(
            json.dumps({"compile_count_delta": 1})
        )
        return subprocess.CompletedProcess(
            args=argv, returncode=0, stdout=b"", stderr=b""
        )

    monkeypatch.setattr("voxtream.backends.orion.runner.subprocess.run", fake_run)
    # No accountant attached — identical to the pre-ORX-402 constructor.
    runner = OrionRunner()
    assert runner._accountant is None
    result = runner.eval_depth_frame(_make_request(tmp_path))
    assert result.success is True
    assert result.compile_count == 1


def test_temp_file_track_release_round_trips():
    """track_temp_file / release_temp_file are additive and idempotent."""
    accountant = ResourceAccountant()
    accountant.track_temp_file(Path("/tmp/a"), bytes_estimate=10)
    accountant.track_temp_file(Path("/tmp/b"), bytes_estimate=20)
    snap = accountant.snapshot()
    assert snap.temp_files_live == 2
    assert snap.bytes_in_temp == 30
    # Releasing a never-tracked file is a no-op.
    accountant.release_temp_file(Path("/never"))
    assert accountant.snapshot().temp_files_live == 2
    accountant.release_temp_file(Path("/tmp/a"))
    snap2 = accountant.snapshot()
    assert snap2.temp_files_live == 1
    assert snap2.bytes_in_temp == 20


def test_release_without_track_is_idempotent():
    """Releasing a dir/subprocess that was never tracked does not raise."""
    accountant = ResourceAccountant()
    accountant.release_temp_dir(Path("/never"))
    accountant.release_subprocess(9999)
    snap = accountant.snapshot()
    assert snap.temp_dirs_live == 0
    assert snap.subprocesses_live == 0


def test_assert_rejects_bad_when_label():
    accountant = ResourceAccountant()
    with pytest.raises(ValueError, match="when must be one of"):
        accountant.assert_at_baseline(ResourceBaseline.baseline(), when="bogus")
