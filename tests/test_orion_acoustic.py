"""Tests for ORX-203 host-side acoustic token synthesis.

Pure-NumPy: verifies the hidden→logits→CFG→argmax pipeline matches the
production formula (model.py:60-63, sample_acoustic_token). No ANE.
"""

from __future__ import annotations

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.acoustic import (
    AcousticTokenResult,
    synthesize_depth_tokens,
    synthesize_single_step,
)

DIM = 1024
VOCAB = 2048
N_STEPS = 15


def _audio_head(seed=42):
    rng = np.random.RandomState(seed)
    return rng.randn(N_STEPS, DIM, VOCAB).astype(np.float32) * 0.01


def _hidden(seed, fill=None):
    if fill is not None:
        return np.full(DIM, fill, dtype=np.float32)
    rng = np.random.RandomState(seed)
    return rng.randn(DIM).astype(np.float32)


def test_synthesize_15_tokens():
    head = _audio_head()
    cond = [_hidden(i) for i in range(N_STEPS)]
    uncond = [_hidden(i + 100) for i in range(N_STEPS)]
    tokens = synthesize_depth_tokens(
        hidden_cond_per_step=cond,
        hidden_uncond_per_step=uncond,
        audio_head=head,
        cfg_ac_gamma=3.0,
    )
    assert len(tokens) == N_STEPS
    assert all(isinstance(t, int) for t in tokens)
    assert all(0 <= t < VOCAB for t in tokens)


def test_synthesize_matches_manual_formula():
    """The synthesis must match hidden @ head → CFG → argmax exactly."""
    head = _audio_head()
    cond_h = _hidden(1)
    uncond_h = _hidden(2)
    # Manual computation for step 0.
    logits_cond = cond_h @ head[0]
    logits_uncond = uncond_h @ head[0]
    gamma = 3.0
    combined = logits_cond * gamma + (1.0 - gamma) * logits_uncond
    expected_token = int(np.argmax(combined))

    tokens = synthesize_depth_tokens(
        hidden_cond_per_step=[cond_h] + [_hidden(i) for i in range(1, N_STEPS)],
        hidden_uncond_per_step=[uncond_h] + [_hidden(i + 100) for i in range(1, N_STEPS)],
        audio_head=head,
        cfg_ac_gamma=gamma,
    )
    assert tokens[0] == expected_token


def test_distinct_branches_produce_distinct_tokens():
    """If cond != uncond, CFG-blended tokens differ from pure-cond tokens."""
    head = _audio_head()
    cond_h = _hidden(1)
    uncond_h = _hidden(2)
    assert not np.array_equal(cond_h, uncond_h)  # sanity

    # CFG-blended
    cfg_tokens = synthesize_depth_tokens(
        hidden_cond_per_step=[cond_h] * N_STEPS,
        hidden_uncond_per_step=[uncond_h] * N_STEPS,
        audio_head=head,
        cfg_ac_gamma=3.0,
    )
    # Pure-cond (gamma=1.0 → no uncond contribution)
    pure_tokens = synthesize_depth_tokens(
        hidden_cond_per_step=[cond_h] * N_STEPS,
        hidden_uncond_per_step=[uncond_h] * N_STEPS,
        audio_head=head,
        cfg_ac_gamma=1.0,
    )
    # With distinct branches and gamma=3.0, at least one token must differ.
    assert cfg_tokens != pure_tokens


def test_synthesize_single_step():
    head = _audio_head()
    result = synthesize_single_step(
        hidden_cond=_hidden(1),
        hidden_uncond=_hidden(2),
        audio_head_step=head[0],
        cfg_ac_gamma=3.0,
    )
    assert isinstance(result, AcousticTokenResult)
    assert 0 <= result.token < VOCAB
    assert result.finite is True
    assert result.logits_max is not None


def test_rejects_mismatched_steps():
    head = _audio_head()
    with pytest.raises(ValueError, match="cond has 15"):
        synthesize_depth_tokens(
            hidden_cond_per_step=[_hidden(i) for i in range(N_STEPS)],
            hidden_uncond_per_step=[_hidden(0)],  # only 1
            audio_head=head,
        )


def test_rejects_wrong_audio_head_shape():
    with pytest.raises(ValueError, match="audio_head has"):
        synthesize_depth_tokens(
            hidden_cond_per_step=[_hidden(0)] * N_STEPS,
            hidden_uncond_per_step=[_hidden(1)] * N_STEPS,
            audio_head=np.zeros((5, DIM, VOCAB), dtype=np.float32),  # wrong n_heads
        )


def test_fp16_hidden_works():
    """The synthesis should accept fp16 hidden states (the ANE surface dtype)."""
    head = _audio_head()
    tokens = synthesize_depth_tokens(
        hidden_cond_per_step=[_hidden(i).astype(np.float16) for i in range(N_STEPS)],
        hidden_uncond_per_step=[_hidden(i + 50).astype(np.float16) for i in range(N_STEPS)],
        audio_head=head,
    )
    assert len(tokens) == N_STEPS


def test_deterministic_same_inputs_same_tokens():
    """Same inputs → same tokens (argmax is deterministic)."""
    head = _audio_head()
    cond = [_hidden(i) for i in range(N_STEPS)]
    uncond = [_hidden(i + 100) for i in range(N_STEPS)]
    a = synthesize_depth_tokens(
        hidden_cond_per_step=cond, hidden_uncond_per_step=uncond,
        audio_head=head, cfg_ac_gamma=3.0,
    )
    b = synthesize_depth_tokens(
        hidden_cond_per_step=cond, hidden_uncond_per_step=uncond,
        audio_head=head, cfg_ac_gamma=3.0,
    )
    assert a == b
