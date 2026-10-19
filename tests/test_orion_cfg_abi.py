"""ORX-106: CFG ABI permutation and contamination tests.

Verifies that the sequence-packed CFG ABI fails deterministically when:
- Branch identities are swapped (cond↔uncond)
- Branch inputs are identical (CFG collapses)
- Audio head rows are permuted (wrong codebook → wrong token)
- Partial weight writes produce detectably wrong outputs

These are pure-Python tests against the cfg.py + acoustic.py contracts.
No ANE execution.
"""

from __future__ import annotations

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.acoustic import synthesize_depth_tokens
from voxtream.backends.orion.cfg import (
    SeparateEvalCfgABI,
    combine_cfg_logits,
    verify_branch_identity,
)

DIM = 1024
VOCAB = 2048
N_STEPS = 15


def _head(seed=42):
    rng = np.random.RandomState(seed)
    return rng.randn(N_STEPS, DIM, VOCAB).astype(np.float32) * 0.01


def _hidden(seed):
    rng = np.random.RandomState(seed)
    return rng.randn(DIM).astype(np.float32)


# ---------------------------------------------------------------------------
# verify_branch_identity (the contamination invariant)
# ---------------------------------------------------------------------------


def test_identical_branches_rejected():
    """Identical cond/uncond branches silently degenerate CFG — must fail."""
    h = _hidden(1)
    with pytest.raises(ValueError, match="identical"):
        verify_branch_identity(h, h)


def test_distinct_branches_accepted():
    h1 = _hidden(1)
    h2 = _hidden(2)
    verify_branch_identity(h1, h2)  # no exception


def test_wrong_shape_branches_rejected():
    with pytest.raises(ValueError, match="shape"):
        verify_branch_identity(np.zeros(DIM), np.zeros(DIM - 1))


# ---------------------------------------------------------------------------
# Swapped branches produce different tokens (contamination detection)
# ---------------------------------------------------------------------------


def test_swapped_branches_produce_different_tokens():
    """Swapping cond↔uncond changes the CFG-combined logits → different tokens."""
    head = _head()
    cond = [_hidden(i) for i in range(N_STEPS)]
    uncond = [_hidden(i + 100) for i in range(N_STEPS)]

    normal = synthesize_depth_tokens(
        hidden_cond_per_step=cond, hidden_uncond_per_step=uncond,
        audio_head=head, cfg_ac_gamma=3.0,
    )
    swapped = synthesize_depth_tokens(
        hidden_cond_per_step=uncond, hidden_uncond_per_step=cond,
        audio_head=head, cfg_ac_gamma=3.0,
    )
    # At least one token must differ when branches are swapped.
    assert normal != swapped, "swapping branches should change at least one token"


# ---------------------------------------------------------------------------
# Permuted audio_head rows (wrong codebook → different token)
# ---------------------------------------------------------------------------


def test_permuted_audio_head_rows_change_tokens():
    """Swapping two audio_head rows must produce different tokens."""
    head = _head()
    cond = [_hidden(i) for i in range(N_STEPS)]
    uncond = [_hidden(i + 100) for i in range(N_STEPS)]

    normal = synthesize_depth_tokens(
        hidden_cond_per_step=cond, hidden_uncond_per_step=uncond,
        audio_head=head, cfg_ac_gamma=3.0,
    )

    # Swap rows 0 and 1 of audio_head.
    head_swapped = head.copy()
    head_swapped[[0, 1]] = head_swapped[[1, 0]]
    permuted = synthesize_depth_tokens(
        hidden_cond_per_step=cond, hidden_uncond_per_step=uncond,
        audio_head=head_swapped, cfg_ac_gamma=3.0,
    )
    assert normal != permuted


# ---------------------------------------------------------------------------
# Gamma sensitivity (CFG guidance must matter)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gamma_a,gamma_b", [(1.0, 3.0), (2.0, 5.0), (0.5, 4.0)])
def test_different_gamma_produces_different_tokens(gamma_a, gamma_b):
    """Different guidance scales change the blend → at least one token differs."""
    head = _head()
    cond = [_hidden(i) for i in range(N_STEPS)]
    uncond = [_hidden(i + 100) for i in range(N_STEPS)]

    a = synthesize_depth_tokens(
        hidden_cond_per_step=cond, hidden_uncond_per_step=uncond,
        audio_head=head, cfg_ac_gamma=gamma_a,
    )
    b = synthesize_depth_tokens(
        hidden_cond_per_step=cond, hidden_uncond_per_step=uncond,
        audio_head=head, cfg_ac_gamma=gamma_b,
    )
    assert a != b


# ---------------------------------------------------------------------------
# SeparateEvalCfgABI contract (the oracle ABI)
# ---------------------------------------------------------------------------


def test_separate_eval_abi_rejects_wrong_branch_count():
    abi = SeparateEvalCfgABI()
    with pytest.raises(ValueError, match="2 branches"):
        abi.evaluate([_hidden(1)])  # only 1 branch


def test_separate_eval_abi_rejects_wrong_shape():
    abi = SeparateEvalCfgABI()
    wrong = np.zeros((1, 512, 1, 32), dtype=np.float16)  # wrong channels
    with pytest.raises(ValueError, match="shape"):
        abi.evaluate([wrong, wrong])


def test_combine_cfg_logits_formula():
    """The combine formula: cond*gamma + (1-gamma)*uncond."""
    cond = np.array([1.0, 2.0, 3.0], dtype=np.float16)
    uncond = np.array([0.0, 1.0, 2.0], dtype=np.float16)
    gamma = 3.0
    combined = combine_cfg_logits(cond, uncond, gamma)
    expected = cond * gamma + (1.0 - gamma) * uncond
    np.testing.assert_array_almost_equal(combined.astype(np.float32),
                                         expected.astype(np.float32))


def test_combine_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape"):
        combine_cfg_logits(np.zeros(10, dtype=np.float16),
                           np.zeros(5, dtype=np.float16), 3.0)


def test_combine_rejects_2d_input():
    with pytest.raises(ValueError, match="1-D"):
        combine_cfg_logits(np.zeros((2, 5), dtype=np.float16),
                           np.zeros((2, 5), dtype=np.float16), 3.0)
