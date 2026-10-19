"""Pure-Python tests for ORX-200/ORX-403 host-authoritative transaction state.

These verify the one-frame depth transaction boundary implemented in
``voxtream/backends/orion/state.py``:

- a full 15-step transaction commits and produces a new committed state;
- rollback returns the exact pre-frame state and discards staging;
- out-of-order staging raises;
- commit before ``is_complete()`` raises;
- copy-on-write: a partial transaction that fails and rolls back leaves the
  pre-frame snapshot byte-identical;
- a failed-then-rolled-back transaction can be followed by a successful one.

Pure Python + NumPy. No torch, no MLX, no ANE. Consumes zero compiler budget.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.state import (
    DEFAULT_CFG_ABI,
    NUM_CFG_BRANCHES,
    NUM_CODEBOOK_STEPS,
    NUM_DEPTH_LAYERS,
    DepthFrameState,
    DepthFrameTransaction,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_pre_frame(frame_index: int = 0, positions: int = 0) -> DepthFrameState:
    """A canonical pre-frame snapshot: no tokens yet, uncommitted."""
    return DepthFrameState(
        frame_index=frame_index,
        positions=positions,
        sampled_tokens=(),
        kv_cache_digest="sha256:deadbeef",
        cfg_abi=DEFAULT_CFG_ABI,
        committed=False,
    )


def stage_full_step(
    txn: DepthFrameTransaction, step_idx: int, token: int
) -> None:
    """Stage both CFG branches across all four layers for one codebook step."""
    for branch in range(NUM_CFG_BRANCHES):
        for layer in range(NUM_DEPTH_LAYERS):
            txn.stage_step(
                step_idx=step_idx,
                branch=branch,
                layer=layer,
                hidden_out=np.full((1, 1024, 1, 32), step_idx + branch + layer,
                                   dtype=np.float16),
                logits=np.full(2048, step_idx + branch, dtype=np.float16),
                sampled_token=token,
            )


def stage_full_frame(txn: DepthFrameTransaction) -> tuple[int, ...]:
    """Stage all 15 steps; return the 15-token tuple that was staged."""
    tokens = tuple(range(100, 100 + NUM_CODEBOOK_STEPS))
    for step_idx, token in enumerate(tokens):
        stage_full_step(txn, step_idx, token)
    return tokens


# ---------------------------------------------------------------------------
# DepthFrameState: frozen + validation
# ---------------------------------------------------------------------------


def test_depth_frame_state_is_frozen():
    state = make_pre_frame()
    with pytest.raises(FrozenInstanceError):
        state.positions = 999  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        state.committed = True  # type: ignore[misc]


def test_depth_frame_state_coerces_tokens_to_tuple():
    state = DepthFrameState(frame_index=0, positions=0, sampled_tokens=[1, 2, 3])
    assert state.sampled_tokens == (1, 2, 3)
    assert isinstance(state.sampled_tokens, tuple)


def test_depth_frame_state_rejects_too_many_tokens():
    with pytest.raises(ValueError):
        DepthFrameState(
            frame_index=0,
            positions=0,
            sampled_tokens=tuple(range(NUM_CODEBOOK_STEPS + 1)),
        )


def test_with_committed_tokens_advances_positions_and_marks_committed():
    pre = make_pre_frame(positions=7)
    tokens = tuple(range(NUM_CODEBOOK_STEPS))
    post = pre.with_committed_tokens(tokens)
    # New object, original untouched.
    assert post is not pre
    assert pre.committed is False
    assert pre.sampled_tokens == ()
    assert pre.positions == 7
    # Post-frame snapshot carries the full frame.
    assert post.committed is True
    assert post.sampled_tokens == tokens
    assert post.positions == 7 + NUM_CODEBOOK_STEPS
    assert post.frame_index == pre.frame_index
    assert post.cfg_abi == pre.cfg_abi


def test_with_committed_tokens_rejects_wrong_token_count():
    pre = make_pre_frame()
    with pytest.raises(ValueError):
        pre.with_committed_tokens(tuple(range(NUM_CODEBOOK_STEPS - 1)))


# ---------------------------------------------------------------------------
# Full commit path
# ---------------------------------------------------------------------------


def test_full_transaction_commits_and_produces_committed_state():
    pre = make_pre_frame(frame_index=3, positions=12)
    txn = DepthFrameTransaction(pre)

    tokens = stage_full_frame(txn)

    assert txn.is_complete() is True
    assert len(txn.staged_steps) == NUM_CODEBOOK_STEPS * NUM_CFG_BRANCHES * NUM_DEPTH_LAYERS

    committed = txn.commit(tokens)

    # New object; pre-frame snapshot untouched.
    assert committed is not pre
    assert pre.committed is False
    assert pre.sampled_tokens == ()
    assert pre.positions == 12

    # Committed snapshot carries the authoritative frame.
    assert committed.committed is True
    assert committed.frame_index == 3
    assert committed.positions == 12 + NUM_CODEBOOK_STEPS
    assert committed.sampled_tokens == tokens
    assert len(committed.sampled_tokens) == NUM_CODEBOOK_STEPS
    assert committed.cfg_abi == DEFAULT_CFG_ABI


def test_commit_returns_new_state_not_mutation_of_pre_frame():
    pre = make_pre_frame()
    pre_id = id(pre)
    txn = DepthFrameTransaction(pre)
    tokens = stage_full_frame(txn)
    committed = txn.commit(tokens)
    # The pre-frame object is literally the same object, unchanged.
    assert id(txn.pre_frame) == pre_id
    assert txn.pre_frame is pre
    assert committed is not pre


# ---------------------------------------------------------------------------
# Rollback path
# ---------------------------------------------------------------------------


def test_rollback_returns_exact_pre_frame_and_discards_staging():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    # Stage a few steps, then simulate a failure.
    stage_full_step(txn, step_idx=0, token=100)
    stage_full_step(txn, step_idx=1, token=101)
    assert len(txn.staged_steps) > 0

    returned = txn.rollback()

    # Same identity (copy-on-write: we never copied or replaced it).
    assert returned is pre
    assert txn.pre_frame is pre
    # Staging cleared.
    assert len(txn.staged_steps) == 0
    assert txn.is_complete() is False


def test_terminated_transaction_refuses_further_staging_and_commit():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    stage_full_step(txn, step_idx=0, token=100)
    txn.rollback()
    with pytest.raises(ValueError):
        txn.stage_step(1, 0, 0, np.zeros(8), np.zeros(8), 101)
    with pytest.raises(ValueError):
        txn.commit(tuple(range(NUM_CODEBOOK_STEPS)))


def test_committed_transaction_refuses_further_staging_and_commit():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    tokens = stage_full_frame(txn)
    txn.commit(tokens)
    with pytest.raises(ValueError):
        txn.stage_step(0, 0, 0, np.zeros(8), np.zeros(8), 100)
    with pytest.raises(ValueError):
        txn.commit(tokens)


# ---------------------------------------------------------------------------
# Staging validation
# ---------------------------------------------------------------------------


def test_staging_out_of_order_step_raises():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    # First stage must be step 0.
    with pytest.raises(ValueError, match="out of order"):
        txn.stage_step(1, 0, 0, np.zeros(8), np.zeros(8), 100)


def test_staging_skipping_step_raises():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    stage_full_step(txn, step_idx=0, token=100)
    # Next must be step 1; step 2 is out of order.
    with pytest.raises(ValueError, match="out of order"):
        txn.stage_step(2, 0, 0, np.zeros(8), np.zeros(8), 102)


def test_staging_rejects_invalid_branch_and_layer():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    with pytest.raises(ValueError, match="branch"):
        txn.stage_step(0, 2, 0, np.zeros(8), np.zeros(8), 100)
    with pytest.raises(ValueError, match="branch"):
        txn.stage_step(0, -1, 0, np.zeros(8), np.zeros(8), 100)
    with pytest.raises(ValueError, match="layer"):
        txn.stage_step(0, 0, NUM_DEPTH_LAYERS, np.zeros(8), np.zeros(8), 100)
    with pytest.raises(ValueError, match="layer"):
        txn.stage_step(0, 0, -1, np.zeros(8), np.zeros(8), 100)


def test_staging_rejects_non_numpy_inputs():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    with pytest.raises(TypeError):
        txn.stage_step(0, 0, 0, [1.0, 2.0], np.zeros(8), 100)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        txn.stage_step(0, 0, 0, np.zeros(8), [1.0, 2.0], 100)  # type: ignore[arg-type]


def test_staging_copies_arrays_so_caller_cannot_mutate_evidence():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    hidden = np.array([1.0, 2.0], dtype=np.float16)
    logits = np.array([3.0, 4.0], dtype=np.float16)
    txn.stage_step(0, 0, 0, hidden, logits, 100)
    # Mutate caller buffers after staging.
    hidden[0] = 999.0
    logits[0] = 999.0
    record = txn.staged_steps[(0, 0, 0)]
    assert record.hidden_out[0] == 1.0
    assert record.logits[0] == 3.0


def test_staging_same_key_twice_raises():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    txn.stage_step(0, 0, 0, np.zeros(8), np.zeros(8), 100)
    with pytest.raises(ValueError, match="already staged"):
        txn.stage_step(0, 0, 0, np.zeros(8), np.zeros(8), 100)


def test_step_does_not_advance_until_all_branches_and_layers_staged():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    # Stage only one branch/layer of step 0.
    txn.stage_step(0, 0, 0, np.zeros(8), np.zeros(8), 100)
    # next_step is still 0 because step 0 is not complete.
    assert txn.next_step == 0
    # Trying to jump to step 1 must still fail.
    with pytest.raises(ValueError, match="out of order"):
        txn.stage_step(1, 0, 0, np.zeros(8), np.zeros(8), 101)
    # Complete the REMAINING slots of step 0 (avoid re-staging (0,0,0));
    # now next_step advances.
    for branch in range(NUM_CFG_BRANCHES):
        for layer in range(NUM_DEPTH_LAYERS):
            if (branch, layer) == (0, 0):
                continue  # already staged above
            txn.stage_step(
                0, branch, layer,
                np.zeros((1, 1024, 1, 32), dtype=np.float16),
                np.zeros(2048, dtype=np.float16),
                100,
            )
    assert txn.next_step == 1


# ---------------------------------------------------------------------------
# Commit-before-complete
# ---------------------------------------------------------------------------


def test_commit_before_complete_raises():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    stage_full_step(txn, step_idx=0, token=100)
    assert not txn.is_complete()
    with pytest.raises(ValueError, match="complete frame"):
        txn.commit(tuple(range(NUM_CODEBOOK_STEPS)))


def test_commit_with_wrong_token_count_after_complete_raises():
    pre = make_pre_frame()
    txn = DepthFrameTransaction(pre)
    stage_full_frame(txn)
    assert txn.is_complete()
    with pytest.raises(ValueError, match="15 sampled tokens|sampled tokens"):
        txn.commit(tuple(range(NUM_CODEBOOK_STEPS - 1)))


# ---------------------------------------------------------------------------
# Copy-on-write invariant (the ORX-403 guarantee)
# ---------------------------------------------------------------------------


def test_copy_on_write_failed_transaction_leaves_pre_frame_byte_identical():
    """ORX-403: failed ANE work cannot mutate committed positions/tokens/state."""
    pre = make_pre_frame(frame_index=5, positions=30)
    # Snapshot the authoritative fields BEFORE any ANE work.
    pre_frame_index = pre.frame_index
    pre_positions = pre.positions
    pre_tokens = pre.sampled_tokens
    pre_digest = pre.kv_cache_digest
    pre_cfg = pre.cfg_abi
    pre_committed = pre.committed
    pre_id = id(pre)

    txn = DepthFrameTransaction(pre)
    # Partial work, then a simulated failure (non-finite / parity / eval error).
    stage_full_step(txn, step_idx=0, token=100)
    stage_full_step(txn, step_idx=1, token=101)
    # ... failure occurs ...
    returned = txn.rollback()

    # The pre-frame snapshot is byte-identical: same object, same fields.
    assert returned is pre
    assert id(returned) == pre_id
    assert pre.frame_index == pre_frame_index
    assert pre.positions == pre_positions
    assert pre.sampled_tokens == pre_tokens
    assert pre.sampled_tokens == ()
    assert pre.kv_cache_digest == pre_digest
    assert pre.cfg_abi == pre_cfg
    assert pre.committed is pre_committed
    assert pre.committed is False


def test_copy_on_write_staging_does_not_mutate_pre_frame():
    """Even a successful in-flight transaction must not touch the pre-frame."""
    pre = make_pre_frame(positions=4)
    txn = DepthFrameTransaction(pre)
    # Stage half a frame.
    for step_idx in range(NUM_CODEBOOK_STEPS // 2):
        stage_full_step(txn, step_idx=step_idx, token=100 + step_idx)
    # Pre-frame is untouched mid-transaction.
    assert pre.committed is False
    assert pre.sampled_tokens == ()
    assert pre.positions == 4


# ---------------------------------------------------------------------------
# Failed-then-successful retry
# ---------------------------------------------------------------------------


def test_failed_then_rolled_back_transaction_can_be_followed_by_successful_one():
    pre = make_pre_frame(frame_index=0, positions=0)

    # First attempt: partial work, then failure -> rollback.
    txn1 = DepthFrameTransaction(pre)
    stage_full_step(txn1, step_idx=0, token=100)
    stage_full_step(txn1, step_idx=1, token=101)
    rolled_back_state = txn1.rollback()
    assert rolled_back_state is pre
    assert pre.committed is False
    assert pre.sampled_tokens == ()
    assert pre.positions == 0

    # Second attempt against the SAME intact pre-frame: full success.
    txn2 = DepthFrameTransaction(pre)
    tokens = stage_full_frame(txn2)
    assert txn2.is_complete()
    committed = txn2.commit(tokens)

    # The committed snapshot reflects the full frame, advanced positions.
    assert committed.committed is True
    assert committed.frame_index == 0
    assert committed.positions == NUM_CODEBOOK_STEPS
    assert committed.sampled_tokens == tokens
    # And the original pre-frame is STILL intact (it is history now).
    assert pre.committed is False
    assert pre.sampled_tokens == ()
    assert pre.positions == 0


def test_failed_then_rolled_back_transaction_can_commit_on_third_attempt():
    """Two consecutive failures, then success — pre-frame stays intact throughout."""
    pre = make_pre_frame(positions=20)

    for _ in range(2):
        txn = DepthFrameTransaction(pre)
        stage_full_step(txn, step_idx=0, token=100)
        txn.rollback()
        assert pre.positions == 20
        assert pre.committed is False
        assert pre.sampled_tokens == ()

    txn_ok = DepthFrameTransaction(pre)
    tokens = stage_full_frame(txn_ok)
    committed = txn_ok.commit(tokens)
    assert committed.positions == 20 + NUM_CODEBOOK_STEPS
    assert committed.committed is True
    assert pre.positions == 20  # original never moved
