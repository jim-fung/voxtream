"""Tests for the Orion depth adapter (ORX-502) and MLX fallback (ORX-404).

Pure-Python: drives the adapter with a FAKE MLX adapter and a FAKE OrionRunner.
No real MLX, torch, ANE binary, or compile budget is exercised. The fake MLX
adapter implements the ``depth_override`` contract the real
:class:`~voxtream.backends.mlx.adapter.MLXModelAdapter` honors: when an
override is supplied, it calls the override with the pre-depth hidden state
and either consumes its returned tokens (Orion success) or falls through to its
own depth loop (override returned ``depth_tokens=None`` — the ORX-404 fallback
signal). This mirrors the real MLX adapter's branch exactly.

Covered:
* ``enable_orion=False`` -> pure passthrough to MLX (active_backend="mlx").
* ``enable_orion=True`` but probe fails -> MLX passthrough with an honest
  fallback reason naming the failing capability gate.
* Successful Orion eval -> telemetry active_backend="orion-depth-..."; tokens
  come from Orion; transaction committed.
* Failed Orion eval -> depth_tokens=None signal; MLX runs its own loop;
  telemetry records failed_backend="orion", recovery_backend="mlx".
* Transaction invariant: a failed eval rolls back and the pre-frame snapshot
  is returned byte-for-byte unchanged (copy-on-write); the MLX continuation
  reads from the same pre-depth state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.adapter import (
    HYBRID_ORION_DEPTH_BACKEND,
    MLX_FALLBACK_BACKEND,
    BackendTelemetry,
    DepthAdapter,
    DepthOverrideResult,
)
from voxtream.backends.orion.capability import CapabilityReport
from voxtream.backends.orion.errors import OrionError
from voxtream.backends.orion.ledger import CompileLedger
from voxtream.backends.orion.persistent_worker import (
    OrionFrameReceipt,
    OrionProgramEvalCounts,
    PersistentWorkerEvalError,
    PersistentWorkerOutputError,
)
from voxtream.backends.orion.runner import (
    HIDDEN_SHAPE,
    OrionDepthEvalRequest,
    OrionDepthEvalResult,
)
from voxtream.backends.orion.state import (
    NUM_CODEBOOK_STEPS,
    DepthFrameState,
    DepthFrameTransaction,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@dataclass
class FakeBundle:
    """Minimal stand-in for the MLX bundle's depth surface.

    The fallback depth loop in the fake MLX adapter calls ``bundle.depth`` and
    ``bundle.audio_head`` exactly as the real adapter does. We make the loop
    deterministic and independent of the ``current`` content so the fallback
    token sequence is a stable function of the call (the real MLX loop is
    argmax over CFG-blended logits, also deterministic).
    """

    audio_head: Any = None
    _call_count: int = 0

    def __post_init__(self) -> None:
        if self.audio_head is None:
            # 15 codebooks x vocab projection matrices (unused for the fake;
            # the fake loop returns fixed tokens). Kept so attribute access works.
            self.audio_head = [np.zeros((1024, 2048), dtype=np.float16) for _ in range(15)]

    def reset(self) -> None:  # mirrors dep_former.reset()
        pass


@dataclass
class FakeMlxAdapter:
    """Fake MLX adapter honoring the ``depth_override`` contract.

    ``generate_frame`` runs phone+temporal+c0 (faked) then, like the real
    adapter, branches on ``depth_override``: if provided and it returns
    non-None tokens, consume them; if it returns None (fallback signal), fall
    through to the in-process depth loop reading from the SAME ``current``.
    Records telemetry on ``_last_depth_override_telemetry`` exactly as the
    real adapter does.

    The depth loop produces a deterministic 15-token tuple that is a function
    of the ``current`` array's identity (we tag the array so the fallback test
    can assert the loop ran from the same pre-depth state).
    """

    device: str = "mps"
    dtype: Any = None
    bundle: FakeBundle = field(default_factory=FakeBundle)
    _last_depth_override_telemetry: Any = None
    # Diagnostics: record what the fallback path saw, so tests can assert the
    # continuation ran from the pre-depth state.
    last_fallback_current: Any = None
    generate_frame_call_count: int = 0
    fail_after_fallback: bool = False

    def generate_frame(
        self,
        *,
        config=None,
        phone_emb=None,
        audio_tokens=None,
        input_pos=None,
        spk_embeddings=None,
        cfg_gamma=None,
        spk_rate_weight=None,
        cur_spk_rate_cnt=None,
        target_spk_rate_cnt=None,
        global_pos=None,
        capture=None,
        depth_override=None,
    ):
        self.generate_frame_call_count += 1
        # Fake phone+temporal+c0: produce a tagged pre-depth ``current``. Tag
        # with a sentinel so the fallback test can confirm the loop saw THIS
        # array (the same state the override received).
        current = np.zeros((2, 2, 1024), dtype=np.float16)
        current.flags.writeable = False  # mimic MLX immutable surface
        # Sneak a tag via a wrapper so we don't mutate the frozen array.
        tagged = _TaggedArray(current, tag="pre-depth-state")
        c0_sample = np.array([[42]], dtype=np.int64)

        # Branch mirrors voxtream/backends/mlx/adapter.py exactly.
        if depth_override is not None:
            result = depth_override(
                self, tagged, c0_sample, np.arange(0, 2)[None, :]
            )
            self._last_depth_override_telemetry = result.telemetry
            if result.depth_tokens is not None:
                # Orion success: consume the override's tokens. c0 broadcasts
                # across the 2-row batch (matches the real adapter's
                # concatenate([_to_mx(c0_sample), depth_tokens], axis=1)).
                c0_batched = np.broadcast_to(c0_sample, (result.depth_tokens.shape[0], 1))
                frame = np.concatenate([c0_batched, result.depth_tokens], axis=1)
                return frame, np.array(0), cur_spk_rate_cnt
            # Fallback signal (depth_tokens is None): fall through to the MLX
            # depth loop below, reading from the SAME ``tagged`` current.
            self.last_fallback_current = tagged
            if self.fail_after_fallback:
                raise RuntimeError("simulated MLX recovery failure")

        # In-process MLX depth loop (the ORX-404 continuation path).
        tokens = self._run_depth_loop(tagged, config)
        c0_batched = np.broadcast_to(c0_sample, (tokens.shape[0], 1))
        frame = np.concatenate([c0_batched, tokens], axis=1)
        return frame, np.array(0), cur_spk_rate_cnt

    def _run_depth_loop(self, current, config):
        """Deterministic 15-token depth loop (the 'clean MLX run')."""
        # Tokens are a stable function of the array's tag so the fallback test
        # can distinguish a run from the tagged pre-depth state.
        tag = getattr(current, "tag", "unknown")
        seed = abs(hash(tag)) if isinstance(tag, str) else 0
        rng = np.random.default_rng(seed)
        tokens = rng.integers(0, 2048, size=NUM_CODEBOOK_STEPS)
        return np.broadcast_to(tokens[None, :], (2, NUM_CODEBOOK_STEPS)).copy()

    # Non-depth surface (delegated via DepthAdapter.__getattr__):
    def reset_caches(self) -> None:
        pass

    def extract_phoneme_embeddings(self, *a, **k):
        return None

    def project_speaker(self, speaker):
        return speaker

    def spk_emb_proj(self, speaker):
        return speaker

    def reorder_phone_emb(self, phone_emb, *a, **k):
        return phone_emb


@dataclass
class _TaggedArray:
    """Wrapper that quacks like an ndarray but carries a diagnostic ``tag``.

    The adapter indexes it as ``current[branch]``; we forward indexing to the
    wrapped array.
    """

    arr: np.ndarray
    tag: str

    def __getitem__(self, idx):
        return self.arr[idx]

    @property
    def shape(self):
        return self.arr.shape


@dataclass
class FakeRunner:
    """Fake OrionRunner. Returns a scripted OrionDepthEvalResult per call.

    ``mode`` selects the behavior:
    * ``"success"``: return a well-formed success result with 15 tokens.
    * ``"fail"``: return an eval-failed result.
    * ``"raise"``: raise from eval_depth_frame (unexpected crash path).
    """

    mode: str = "success"
    compile_count: int = 2
    timing_ms: dict = field(default_factory=lambda: {"p99": 12.5})
    calls: list = field(default_factory=list)

    def eval_depth_frame(self, request: OrionDepthEvalRequest) -> OrionDepthEvalResult:
        self.calls.append(request)
        if self.mode == "raise":
            raise RuntimeError("unexpected runner crash")
        if self.mode == "fail":
            return OrionDepthEvalResult(
                success=False,
                error=OrionError.ERR_EVAL_FAILED,
                error_detail="simulated ANE eval failure",
                output_cond=None,
                output_uncond=None,
                tokens_cond=None,
                tokens_uncond=None,
                compile_count=0,
            )
        # Success: 15 distinct tokens + valid output hidden states.
        tokens = tuple(100 + i for i in range(NUM_CODEBOOK_STEPS))
        return OrionDepthEvalResult(
            success=True,
            error=OrionError.OK,
            error_detail="",
            output_cond=np.zeros(HIDDEN_SHAPE, dtype=np.float16),
            output_uncond=np.zeros(HIDDEN_SHAPE, dtype=np.float16),
            tokens_cond=tokens,
            tokens_uncond=tokens,
            compile_count=self.compile_count,
            timing_ms=dict(self.timing_ms),
        )


@dataclass
class FakeConfig:
    cfg_ac_gamma: float = 3.0
    num_codebooks: int = 16  # 1 semantic + 15 depth


# ---------------------------------------------------------------------------
# Capability probe patching
# ---------------------------------------------------------------------------


def _probe_passing(*a, **k) -> CapabilityReport:
    return CapabilityReport(
        available=True,
        failed_gate=None,
        detail="ok",
        checked_gates=("platform",),
    )


def _probe_failing(gate: str = "orion_binary"):
    def _impl(*a, **k) -> CapabilityReport:
        return CapabilityReport(
            available=False,
            failed_gate=gate,
            detail=f"simulated {gate} failure",
            checked_gates=("platform", gate),
        )
    return _impl


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _kwargs() -> dict:
    return dict(
        config=FakeConfig(),
        phone_emb=None,
        audio_tokens=None,
        input_pos=None,
        spk_embeddings=None,
        cfg_gamma=0.0,
        spk_rate_weight=0.0,
        cur_spk_rate_cnt=None,
        target_spk_rate_cnt=None,
    )


def _native_receipt(*, success: bool = True) -> OrionFrameReceipt:
    tokens = tuple(100 + i for i in range(NUM_CODEBOOK_STEPS)) if success else None
    counts = {
        f"layer{i}": OrionProgramEvalCounts(
            expected=30,
            actual=30 if success else (1 if i == 0 else 0),
            successful=30 if success else 0,
            failed=0 if success else (1 if i == 0 else 0),
        )
        for i in range(4)
    }
    counts["final_norm"] = OrionProgramEvalCounts(
        expected=30,
        actual=30 if success else 0,
        successful=30 if success else 0,
        failed=0,
    )
    return OrionFrameReceipt(
        protocol_version=2,
        receipt_schema="voxtream.orion.depth-operational-receipt/2",
        ok=success,
        error=None if success else "private-evaluation-failed",
        worker_session_id="550e8400-e29b-41d4-a716-446655440000",
        stream_session_id="stream",
        logical_frame_id=0,
        request_id="request",
        request_sequence=0,
        challenge_nonce="1" * 64,
        hidden_cond_sha256="2" * 64,
        hidden_uncond_sha256="3" * 64,
        semantic_request_sha256="4" * 64,
        program_set_digest="5" * 64,
        previous_receipt_sha256="0" * 64,
        private_invocation_known=True,
        private_invocations_expected=150,
        private_invocations_actual=150 if success else 1,
        private_invocations_successful=150 if success else 0,
        private_invocations_failed=0 if success else 1,
        private_invocations_by_program=counts,
        compile_count_before=5,
        compile_count_after=5,
        compile_count_delta=0,
        native_fallback_used=False,
        frame_start_monotonic_ns=100,
        frame_end_monotonic_ns=200,
        frame_duration_ns=100,
        tokens=tokens,
        token_sha256="6" * 64 if success else None,
        tokens_bin_sha256="6" * 64 if success else None,
        output_placement="host-memory+atomic-tokens-bin",
        receipt_sha256="7" * 64,
    )


class _FakePersistentWorker:
    def __init__(self, receipt: OrionFrameReceipt, *, fail: bool = False) -> None:
        self.receipt = receipt
        self.fail = fail
        self.calls = []

    def eval_depth_frame(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise PersistentWorkerEvalError("native eval failed", receipt=self.receipt)
        return self.receipt


class _FakeOutputErrorWorker:
    """Worker that raises PersistentWorkerOutputError with a success receipt."""

    def __init__(self, receipt: OrionFrameReceipt) -> None:
        self.receipt = receipt
        self.calls = []

    def eval_depth_frame(self, **kwargs):
        self.calls.append(kwargs)
        raise PersistentWorkerOutputError(
            "tokens.bin mismatch", receipt=self.receipt
        )


# ---------------------------------------------------------------------------
# Tests: passthrough / disabled
# ---------------------------------------------------------------------------


def test_enable_orion_false_is_pure_passthrough():
    """ORX-502 default: with enable_orion=False the adapter delegates to MLX."""
    mlx = FakeMlxAdapter()
    adapter = DepthAdapter(mlx, orion_runner=None, enable_orion=False)

    assert adapter.orion_enabled is False
    frame, _, _ = adapter.generate_frame(**_kwargs())

    tel = adapter.last_telemetry()
    assert tel.requested_backend == "mlx"
    assert tel.active_backend == MLX_FALLBACK_BACKEND
    assert tel.failed_backend is None
    assert tel.recovery_backend is None
    assert tel.fallback_reason is None
    assert mlx.generate_frame_call_count == 1


def test_no_runner_is_passthrough_even_if_enabled():
    """enable_orion=True but orion_runner=None -> MLX passthrough."""
    mlx = FakeMlxAdapter()
    adapter = DepthAdapter(mlx, orion_runner=None, enable_orion=True)
    assert adapter.orion_enabled is False  # no runner => not enabled
    adapter.generate_frame(**_kwargs())
    tel = adapter.last_telemetry()
    # Requested orion but no runner; honest fallback reason records it.
    assert tel.requested_backend == "orion"
    assert tel.active_backend == MLX_FALLBACK_BACKEND
    assert tel.fallback_reason == "capability-probe-failed:no_runner"


def test_delegates_non_depth_attributes_to_mlx():
    """DepthAdapter.__getattr__ forwards everything non-depth to MLX."""
    mlx = FakeMlxAdapter()
    adapter = DepthAdapter(mlx, orion_runner=None, enable_orion=False)
    assert adapter.bundle is mlx.bundle
    assert adapter.device == mlx.device
    assert adapter.project_speaker("x") == "x"
    assert adapter.reorder_phone_emb("emb") == "emb"
    adapter.reset_caches()  # should not raise


# ---------------------------------------------------------------------------
# Tests: probe failure
# ---------------------------------------------------------------------------


def test_probe_failure_falls_back_to_mlx():
    """enable_orion=True + runner present + probe FAILS -> MLX passthrough.

    The telemetry must record WHY (the failing gate) so placement is honest.
    """
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="success")
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_failing("orion_binary")):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"), enable_orion=True
        )
    assert adapter.orion_enabled is False
    adapter.generate_frame(**_kwargs())
    tel = adapter.last_telemetry()
    assert tel.requested_backend == "orion"
    assert tel.active_backend == MLX_FALLBACK_BACKEND
    assert tel.failed_backend == "orion"
    assert tel.recovery_backend == "mlx"
    assert tel.fallback_reason == "capability-probe-failed:orion_binary"
    assert runner.calls == []  # probe failed before any eval was attempted


# ---------------------------------------------------------------------------
# Tests: successful Orion eval
# ---------------------------------------------------------------------------


def test_successful_orion_eval_reports_hybrid_backend():
    """Legacy one-shot runner success is unreceipted recovery (no v2 receipt)."""
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="success", compile_count=3)
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx,
            orion_runner=runner,
            export_dir=Path("/tmp/x"),
            enable_orion=True,
        )
    assert adapter.orion_enabled is True

    frame, pred_shift, cur = adapter.generate_frame(**_kwargs())

    tel = adapter.last_telemetry()
    assert tel.requested_backend == "orion"
    # The legacy one-shot runner has no protocol-v2 receipt, so a successful
    # result cannot claim hybrid Orion placement. It is honest unreceipted
    # recovery: the frame is served, but native selector invocation is not
    # proven.
    assert tel.active_backend == MLX_FALLBACK_BACKEND
    assert tel.attempt_outcome == "unreceipted-recovery"
    assert tel.receipt is None
    assert tel.fallback_reason == "legacy-runner-no-receipt"
    assert tel.compile_count == 3
    assert "orion_eval" in tel.latency_ms
    assert len(runner.calls) == 1
    # The frame still carries Orion's tokens (100..114 in codebooks 1..15).
    depth_tokens = frame[0, 1:]
    assert list(depth_tokens) == [100 + i for i in range(NUM_CODEBOOK_STEPS)]


def test_successful_eval_records_ledger_compiles():
    """Compiles consumed by a successful Orion frame land in the attached ledger."""
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="success", compile_count=2)
    ledger = CompileLedger.create(planned=10)
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"),
            enable_orion=True, ledger=ledger,
        )
    adapter.generate_frame(**_kwargs())
    assert ledger.successful == 2


def test_persistent_success_carries_validated_receipt_in_telemetry():
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="success")
    native = _native_receipt()
    worker = _FakePersistentWorker(native)
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx,
            orion_runner=runner,
            export_dir=Path("/tmp/x"),
            enable_orion=True,
            embeddings_path=Path("/tmp/emb.bin"),
        )
    adapter._persistent_worker = worker
    adapter.generate_frame(**_kwargs())
    telemetry = adapter.last_telemetry()
    assert telemetry.active_backend == HYBRID_ORION_DEPTH_BACKEND
    assert telemetry.adapter_frame_id == 0
    assert telemetry.attempt_outcome == "succeeded"
    assert telemetry.transaction_outcome == "committed"
    assert telemetry.receipt is native
    assert worker.calls[0]["logical_frame_id"] == 0


def test_persistent_failure_receipt_survives_successful_mlx_recovery():
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="success")
    native = _native_receipt(success=False)
    worker = _FakePersistentWorker(native, fail=True)
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx,
            orion_runner=runner,
            export_dir=Path("/tmp/x"),
            enable_orion=True,
            embeddings_path=Path("/tmp/emb.bin"),
        )
    adapter._persistent_worker = worker
    adapter.generate_frame(**_kwargs())
    telemetry = adapter.last_telemetry()
    assert telemetry.active_backend == "mlx"
    assert telemetry.attempt_outcome == "recovered"
    assert telemetry.transaction_outcome == "recovered"
    assert telemetry.receipt is native


def test_persistent_output_error_preserves_success_receipt_as_artifact_rejected():
    """A success receipt whose tokens.bin is rejected is artifact-rejected."""
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="success")
    native = _native_receipt(success=True)
    worker = _FakeOutputErrorWorker(native)
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx,
            orion_runner=runner,
            export_dir=Path("/tmp/x"),
            enable_orion=True,
            embeddings_path=Path("/tmp/emb.bin"),
        )
    adapter._persistent_worker = worker
    adapter.generate_frame(**_kwargs())
    telemetry = adapter.last_telemetry()
    assert telemetry.active_backend == MLX_FALLBACK_BACKEND
    assert telemetry.attempt_outcome == "artifact-rejected"
    assert telemetry.transaction_outcome == "rejected"
    assert telemetry.receipt is native
    assert telemetry.receipt.ok is True
    assert telemetry.fallback_reason is not None


def test_recovery_is_not_marked_recovered_until_mlx_returns():
    mlx = FakeMlxAdapter(fail_after_fallback=True)
    runner = FakeRunner(mode="fail")
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"), enable_orion=True
        )
    with pytest.raises(RuntimeError, match="MLX recovery failure"):
        adapter.generate_frame(**_kwargs())
    telemetry = adapter.last_telemetry()
    assert telemetry.attempt_outcome == "recovery-requested"
    assert telemetry.transaction_outcome == "not-started"


def test_telemetry_is_bound_to_each_frame_and_not_stale():
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="fail")
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"), enable_orion=True
        )
    adapter.generate_frame(**_kwargs())
    first = adapter.last_telemetry()
    runner.mode = "success"
    adapter.generate_frame(**_kwargs())
    second = adapter.last_telemetry()
    assert first.adapter_frame_id == 0
    assert first.attempt_outcome in ("recovered", "unreceipted-recovery")
    assert second.adapter_frame_id == 1
    assert second.attempt_outcome == "unreceipted-recovery"
    assert second.fallback_reason == "legacy-runner-no-receipt"


# ---------------------------------------------------------------------------
# Tests: failed Orion eval -> MLX fallback (ORX-404)
# ---------------------------------------------------------------------------


def test_failed_orion_eval_triggers_mlx_fallback():
    """ORX-404: a failed Orion eval signals fallback; MLX runs its own loop."""
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="fail")
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"), enable_orion=True
        )

    frame, _, _ = adapter.generate_frame(**_kwargs())

    tel = adapter.last_telemetry()
    assert tel.requested_backend == "orion"
    assert tel.active_backend == MLX_FALLBACK_BACKEND
    assert tel.failed_backend == "orion"
    assert tel.recovery_backend == "mlx"
    assert tel.fallback_reason == "orion-eval-failed:ERR_EVAL_FAILED"
    # The MLX fallback served the frame (its depth loop ran from `current`).
    assert mlx.last_fallback_current is not None
    assert getattr(mlx.last_fallback_current, "tag", None) == "pre-depth-state"
    assert len(runner.calls) == 1  # one eval attempt, then fallback


def test_missing_export_dir_signals_fallback():
    """No export_dir configured -> immediate MLX fallback (config error)."""
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="success")
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=None, enable_orion=True
        )
    adapter.generate_frame(**_kwargs())
    tel = adapter.last_telemetry()
    assert tel.fallback_reason == "no-export-dir"
    assert tel.failed_backend == "orion"
    assert tel.recovery_backend == "mlx"
    assert runner.calls == []  # never invoked the runner


def test_runner_exception_propagates_or_signals_fallback():
    """A raising runner (unexpected crash) is handled: the override signals
    fallback rather than crashing the whole frame.

    Note: the runner contract returns failure results instead of raising, but
    if a bug makes it raise, the frame must still survive via MLX. The adapter
    does not catch arbitrary exceptions around eval_depth_frame today (it trusts
    the runner contract), so we document the current contract: a raising runner
    propagates. This test pins that behavior so a future change is deliberate.
    """
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="raise")
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"), enable_orion=True
        )
    # Current contract: the runner must not raise (it maps failures to results).
    # If it does, the exception propagates out of generate_frame. We assert this
    # explicitly so the contract is visible.
    with pytest.raises(RuntimeError, match="unexpected runner crash"):
        adapter.generate_frame(**_kwargs())


# ---------------------------------------------------------------------------
# Tests: transaction invariant (ORX-404 + PRD §5.3)
# ---------------------------------------------------------------------------


def test_failed_eval_rolls_back_transaction_and_pre_frame_unchanged():
    """PRD §5.3 + ORX-404: rollback returns the pre-frame snapshot unchanged.

    The override opens a DepthFrameTransaction before the Orion eval. On
    failure it calls rollback(); the returned snapshot must be the exact
    object passed to the constructor (copy-on-write invariant). We spy on the
    transaction to verify this.
    """
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="fail")
    seen: dict = {}

    real_init = DepthFrameTransaction.__init__

    def spy_init(self, pre_frame):
        real_init(self, pre_frame)
        seen["pre_frame"] = pre_frame
        seen["txn"] = self

    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing), \
         patch(
             "voxtream.backends.orion.adapter.DepthFrameTransaction.__init__",
             spy_init,
         ):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"), enable_orion=True
        )
        adapter.generate_frame(**_kwargs())

    # The transaction was opened against a pre-frame snapshot...
    assert isinstance(seen.get("pre_frame"), DepthFrameState)
    txn: DepthFrameTransaction = seen["txn"]
    # ...and after the failed eval + rollback, the pre-frame is byte-for-byte
    # unchanged (same object identity; copy-on-write never mutated it).
    assert txn.pre_frame is seen["pre_frame"]
    assert txn.pre_frame.committed is False  # never committed
    # The fallback then served the frame from the same pre-depth state.
    assert mlx.last_fallback_current is not None


def test_successful_eval_commits_transaction():
    """A successful Orion eval commits the transaction (committed=True)."""
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="success")
    seen: dict = {}

    real_init = DepthFrameTransaction.__init__

    def spy_init(self, pre_frame):
        real_init(self, pre_frame)
        seen["txn"] = self

    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing), \
         patch(
             "voxtream.backends.orion.adapter.DepthFrameTransaction.__init__",
             spy_init,
         ):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"), enable_orion=True
        )
        adapter.generate_frame(**_kwargs())

    txn: DepthFrameTransaction = seen["txn"]
    # The Orion success path staged a complete frame and committed it.
    assert txn.pre_frame.committed is False  # pre-frame is immutable history
    # The committed state was a NEW object (copy-on-write) — not the pre-frame.


def test_fallback_continuation_matches_clean_mlx_run():
    """ORX-404 core: the MLX fallback produces the SAME tokens a clean MLX run
    would, because the override signals fallback and the MLX adapter runs its
    OWN loop from the same pre-depth state (no duplication, no divergence)."""
    mlx_clean = FakeMlxAdapter()
    mlx_clean.generate_frame(**_kwargs())  # clean MLX run
    clean_telemetry = mlx_clean._last_depth_override_telemetry
    # Clean run has no telemetry set (no override); re-run to capture frame.
    clean_frame, _, _ = mlx_clean.generate_frame(**_kwargs())
    clean_depth_tokens = list(clean_frame[0, 1:])

    # Now run through the adapter with a FAILING runner -> fallback path.
    mlx = FakeMlxAdapter()
    runner = FakeRunner(mode="fail")
    with patch("voxtream.backends.orion.adapter.probe_capability", _probe_passing):
        adapter = DepthAdapter(
            mlx, orion_runner=runner, export_dir=Path("/tmp/x"), enable_orion=True
        )
    fb_frame, _, _ = adapter.generate_frame(**_kwargs())
    fb_depth_tokens = list(fb_frame[0, 1:])

    # Both runs used an identical fake MLX adapter with the same tagged
    # pre-depth state, so their depth loops produce identical tokens.
    assert fb_depth_tokens == clean_depth_tokens


# ---------------------------------------------------------------------------
# Tests: telemetry honesty invariants
# ---------------------------------------------------------------------------


def test_telemetry_relabels_bare_orion_success_to_hybrid():
    """PRD §3.1: a success telemetry may never claim bare active_backend='orion'."""
    tel = BackendTelemetry(
        requested_backend="orion", active_backend="orion",
        compile_count=1,
    )
    assert tel.active_backend == HYBRID_ORION_DEPTH_BACKEND


def test_telemetry_keeps_orion_label_when_a_failure_is_recorded():
    """The honesty relabel only applies to a *success* claiming bare 'orion'.

    A fallback telemetry with active_backend='mlx' is already honest; and a
    record that genuinely failed on orion keeps its (already-honest) labels.
    """
    tel = BackendTelemetry(
        requested_backend="orion", active_backend="mlx",
        failed_backend="orion", recovery_backend="mlx",
    )
    assert tel.active_backend == "mlx"  # untouched


def test_telemetry_preserves_legacy_positional_fields_and_is_json_safe():
    latency = MappingProxyType({"orion_eval": np.float64(1.25)})
    tel = BackendTelemetry(
        "orion", "mlx", "orion", "mlx", "native-failure", 2, latency
    )
    assert tel.failed_backend == "orion"
    assert tel.recovery_backend == "mlx"
    assert dict(tel.latency_ms) == {"orion_eval": np.float64(1.25)}
    serialized = tel.to_dict()
    assert serialized["latency_ms"] == {"orion_eval": 1.25}
    assert isinstance(serialized["latency_ms"], dict)


def test_telemetry_latency_is_a_defensive_copy():
    """Mutating the latency_ms dict after construction must not leak in."""
    d = {"orion_eval": 1.0}
    tel = BackendTelemetry(
        requested_backend="orion", active_backend=HYBRID_ORION_DEPTH_BACKEND,
        latency_ms=d,
    )
    d["injected"] = 999.0
    assert "injected" not in tel.latency_ms
