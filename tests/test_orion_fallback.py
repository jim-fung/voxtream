"""Tests for ORX-404 MLX rebuild continuation.

Pure-Python: uses ReferenceDepthReplay (no MLX/torch). Verifies the rebuild
protocol invariants the PRD requires: the rebuilt frame matches a clean MLX
run from the same authoritative state, failed ANE work is discarded, and the
rebuild is only attempted for failures whose policy escalates to MLX.
"""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.errors import OrionError, OrionErrorAction, recommended_action
from voxtream.backends.orion.fallback import (
    DepthFrameInputs,
    FallbackOutcome,
    MlxDepthReplay,
    MlxRebuildContinuation,
    ReferenceDepthReplay,
    should_rebuild_via_mlx,
)
from voxtream.backends.orion.state import (
    NUM_CODEBOOK_STEPS,
    DepthFrameState,
    DepthFrameTransaction,
)


def _pre_frame(frame_index: int = 5, positions: int = 8) -> DepthFrameState:
    return DepthFrameState(frame_index=frame_index, positions=positions)


def _inputs(frame_index: int = 5, positions: int = 8, **kw) -> DepthFrameInputs:
    base = dict(
        frame_index=frame_index,
        positions=positions,
        last_hidden=None,
        c0_sample=42,
        cfg_ac_gamma=3.0,
    )
    base.update(kw)
    return DepthFrameInputs(**base)


def _failed_transaction_with_staged_work(
    *, pre_frame: DepthFrameState, n_staged: int = 7
) -> DepthFrameTransaction:
    """A transaction that staged some work, then failed and rolled back."""
    import numpy as np

    txn = DepthFrameTransaction(pre_frame)
    for i in range(n_staged):
        # Stage distinct (step, branch, layer) units up to n_staged.
        step = i // 8  # 8 = 2 branches * 4 layers per step
        branch = (i // 4) % 2
        layer = i % 4
        txn.stage_step(
            step_idx=step, branch=branch, layer=layer,
            hidden_out=np.zeros(1024, dtype=np.float16),
            logits=np.zeros(2048, dtype=np.float16),
            sampled_token=step,
        )
    # Rollback discards the staging but leaves the transaction terminated.
    txn.rollback()
    return txn


def test_rebuild_matches_clean_mlx_run_from_same_state():
    """ORX-404 core: rebuild tokens == clean MLX run from the same inputs.

    Uses ERR_EVAL_FAILED with retries_exhausted=True (the orchestrator retried
    and is now escalating to MLX).
    """
    pre = _pre_frame()
    inputs = _inputs()
    failed = _failed_transaction_with_staged_work(pre_frame=pre, n_staged=11)
    continuation = MlxRebuildContinuation(replay=ReferenceDepthReplay())

    outcome = continuation.rebuild_from_failure(
        failed_transaction=failed, frame_inputs=inputs,
        failure=OrionError.ERR_EVAL_FAILED, discarded_steps=11,
        retries_exhausted=True,
    )
    # The clean MLX run from the identical inputs must produce the same tokens.
    clean = ReferenceDepthReplay().replay_frame(inputs)
    assert outcome.tokens == clean
    assert len(outcome.tokens) == NUM_CODEBOOK_STEPS
    assert outcome.committed is True
    assert outcome.reason == "mlx-rebuild-after-ERR_EVAL_FAILED"
    assert outcome.failed_transaction_steps == 11  # all staged work discarded


def test_rebuild_escalates_immediately_for_worker_replace_failures():
    """TIMEOUT / WORKER_DIED / BUDGET_EXHAUSTED rebuild without retries."""
    pre = _pre_frame()
    failed = _failed_transaction_with_staged_work(pre_frame=pre, n_staged=0)
    continuation = MlxRebuildContinuation(replay=ReferenceDepthReplay())

    for failure in (OrionError.ERR_TIMEOUT, OrionError.ERR_WORKER_DIED,
                    OrionError.ERR_BUDGET_EXHAUSTED):
        # No retries_exhausted flag needed — these escalate immediately.
        outcome = continuation.rebuild_from_failure(
            failed_transaction=DepthFrameTransaction(pre),
            frame_inputs=_inputs(),
            failure=failure,
        )
        assert outcome.committed is True


def test_rebuild_commits_directly_from_pre_frame_not_via_staging():
    """MLX rebuild commits via with_committed_tokens, NOT the ANE staging gate.

    The ANE commit path requires a complete 120-unit staging buffer; the MLX
    rebuild produces tokens WITHOUT staging ANE work (that is its purpose). So
    it must use the lower-level commit helper directly, and the failed Orion
    transaction must stay terminated and un-reopened.
    """
    pre = _pre_frame()
    failed = _failed_transaction_with_staged_work(pre_frame=pre, n_staged=3)
    assert failed._terminated is True  # rollback terminated it
    continuation = MlxRebuildContinuation(replay=ReferenceDepthReplay())

    outcome = continuation.rebuild_from_failure(
        failed_transaction=failed, frame_inputs=_inputs(),
        failure=OrionError.ERR_EVAL_FAILED, discarded_steps=3,
        retries_exhausted=True,
    )
    # The failed transaction is NOT reopened.
    assert failed._terminated is True
    # The new state is committed and carries the rebuilt tokens.
    assert outcome.new_state.committed is True
    assert outcome.new_state.frame_index == pre.frame_index
    assert outcome.new_state.positions == pre.positions + NUM_CODEBOOK_STEPS
    assert outcome.new_state.sampled_tokens == outcome.tokens
    # The committed state is a NEW object (copy-on-write), pre unchanged.
    assert outcome.new_state is not pre
    assert pre.committed is False  # pre-frame untouched


def test_rebuild_refuses_retry_class_without_exhausted_flag():
    """RETRY-class failures must be retried, not rebuilt, until exhausted."""
    pre = _pre_frame()
    failed = _failed_transaction_with_staged_work(pre_frame=pre, n_staged=0)
    continuation = MlxRebuildContinuation(replay=ReferenceDepthReplay())

    # ERR_EVAL_FAILED is RETRY — without retries_exhausted, rebuild is refused.
    with pytest.raises(ValueError, match="not the policy"):
        continuation.rebuild_from_failure(
            failed_transaction=failed, frame_inputs=_inputs(),
            failure=OrionError.ERR_EVAL_FAILED,  # no retries_exhausted flag
        )


def test_rebuild_refuses_for_request_fail_policy_failures():
    """REQUEST_FAIL / CANCEL failures must not silently become MLX success,
    even with retries_exhausted=True (they are not retry-class)."""
    pre = _pre_frame()
    failed = _failed_transaction_with_staged_work(pre_frame=pre, n_staged=0)
    continuation = MlxRebuildContinuation(replay=ReferenceDepthReplay())

    for failure in (OrionError.ERR_PLAN_INVALID, OrionError.ERR_CANCELLED):
        with pytest.raises(ValueError, match="not the policy"):
            continuation.rebuild_from_failure(
                failed_transaction=failed, frame_inputs=_inputs(),
                failure=failure, retries_exhausted=True,
            )


def test_rebuild_requires_inputs_to_match_pre_frame_state():
    """Mismatched frame_index/positions must fail loudly (no silent rebuild)."""
    pre = _pre_frame(frame_index=5, positions=8)
    failed = _failed_transaction_with_staged_work(pre_frame=pre, n_staged=0)
    continuation = MlxRebuildContinuation(replay=ReferenceDepthReplay())

    with pytest.raises(ValueError, match="frame_index"):
        continuation.rebuild_from_failure(
            failed_transaction=failed,
            frame_inputs=_inputs(frame_index=99, positions=8),  # wrong frame
            failure=OrionError.ERR_TIMEOUT,  # worker-replace: passes the gate
        )
    with pytest.raises(ValueError, match="positions"):
        continuation.rebuild_from_failure(
            failed_transaction=failed,
            frame_inputs=_inputs(frame_index=5, positions=99),  # wrong pos
            failure=OrionError.ERR_TIMEOUT,
        )


def test_rebuild_propagates_wrong_token_count():
    """A replay returning the wrong count is a runtime error, not silent commit."""
    class BadReplay:
        def replay_frame(self, inputs):
            return (1, 2, 3)  # only 3, not 15

    pre = _pre_frame()
    failed = _failed_transaction_with_staged_work(pre_frame=pre, n_staged=0)
    continuation = MlxRebuildContinuation(replay=BadReplay())

    with pytest.raises(RuntimeError, match="3 tokens"):
        continuation.rebuild_from_failure(
            failed_transaction=failed, frame_inputs=_inputs(),
            failure=OrionError.ERR_TIMEOUT,
        )


@pytest.mark.parametrize("failure,expected_default,expected_exhausted", [
    (OrionError.ERR_COMPILE_FAILED, False, True),   # RETRY -> rebuild after exhaust
    (OrionError.ERR_EVAL_FAILED, False, True),      # RETRY -> rebuild after exhaust
    (OrionError.ERR_BUDGET_EXHAUSTED, True, True),  # WORKER_REPLACE (immediate)
    (OrionError.ERR_SURFACE_INVALID, False, True),  # RETRY -> rebuild after exhaust
    (OrionError.ERR_PLAN_INVALID, False, False),    # REQUEST_FAIL (never)
    (OrionError.ERR_TIMEOUT, True, True),           # WORKER_REPLACE (immediate)
    (OrionError.ERR_WORKER_DIED, True, True),       # WORKER_REPLACE (immediate)
    (OrionError.ERR_CANCELLED, False, False),       # CANCEL (never)
])
def test_should_rebuild_via_mlx_policy(failure, expected_default, expected_exhausted):
    """The rebuild gate matches the escalation policy at each stage."""
    assert should_rebuild_via_mlx(failure) is expected_default
    assert should_rebuild_via_mlx(failure, retries_exhausted=True) is expected_exhausted


def test_mlx_depth_replay_is_a_protocol():
    """ReferenceDepthReplay satisfies the MlxDepthReplay protocol."""
    assert isinstance(ReferenceDepthReplay(), MlxDepthReplay)


def test_rebuild_outcome_records_replay_identity():
    """The outcome records which replay strategy was used (parity provenance)."""
    pre = _pre_frame()
    failed = _failed_transaction_with_staged_work(pre_frame=pre, n_staged=0)
    continuation = MlxRebuildContinuation(
        replay=ReferenceDepthReplay(), replay_identity="mlx-adapter-v1",
    )
    outcome = continuation.rebuild_from_failure(
        failed_transaction=failed, frame_inputs=_inputs(),
        failure=OrionError.ERR_TIMEOUT,
    )
    assert outcome.mlx_replay_identity == "mlx-adapter-v1"


def test_reference_replay_is_deterministic():
    """Same inputs → same tokens (the precondition for 'matches clean MLX run')."""
    inputs = _inputs(c0_sample=100, cfg_ac_gamma=3.0, frame_index=7)
    a = ReferenceDepthReplay().replay_frame(inputs)
    b = ReferenceDepthReplay().replay_frame(inputs)
    assert a == b
    # Different inputs → different tokens (so the test is not vacuous).
    other = ReferenceDepthReplay().replay_frame(_inputs(c0_sample=101))
    assert other != a
