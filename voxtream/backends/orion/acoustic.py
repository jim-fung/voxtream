"""Host-side acoustic token synthesis (ORX-203).

The Orion depth-layer graph produces final-norm hidden states for each CFG
branch. The host must convert those hidden states into 15 acoustic codebook
tokens via: hidden @ audio_head[i] → CFG combine → argmax. This module owns
that synthesis, matching the production formula in
:func:`voxtream.utils.model.sample_acoustic_token`.

The audio_head weights are exported alongside the dep_former weights in the
v16 depth export (key ``"audio_head"``, shape
``[num_codebooks-1, dep_former_dim, audio_vocab_size]``).

This is the piece that lets ORX-502 (the Orion adapter) actually serve
frames instead of falling back to MLX for every Orion success.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from voxtream.backends.orion.cfg import combine_cfg_logits


@dataclass(frozen=True)
class AcousticTokenResult:
    """One step's synthesis result (for parity traces)."""

    step: int
    token: int
    logits_max: float | None = None  # max logit value (for diagnostics)
    finite: bool = True


def synthesize_depth_tokens(
    *,
    hidden_cond_per_step: Sequence[np.ndarray],
    hidden_uncond_per_step: Sequence[np.ndarray],
    audio_head: np.ndarray,
    cfg_ac_gamma: float = 3.0,
) -> tuple[int, ...]:
    """Synthesize 15 acoustic tokens from per-step final-norm hidden states.

    Parameters
    ----------
    hidden_cond_per_step, hidden_uncond_per_step
        Each element is a ``[dep_former_dim]`` (1024) fp16/fp32 hidden state
        from the respective CFG branch at that depth step. Length must be
        ``num_codebooks - 1`` (15).
    audio_head
        ``[num_codebooks-1, dep_former_dim, audio_vocab_size]`` production
        weight from the depth export.
    cfg_ac_gamma
        Acoustic CFG guidance scale.

    Returns
    -------
    tuple[int, ...]
        The 15 sampled acoustic codebook tokens (c1..c15).
    """
    n_steps = len(hidden_cond_per_step)
    if len(hidden_uncond_per_step) != n_steps:
        raise ValueError(
            f"cond has {n_steps} steps but uncond has "
            f"{len(hidden_uncond_per_step)}"
        )
    if audio_head.ndim != 3:
        raise ValueError(f"audio_head must be 3-D; got {audio_head.shape}")
    n_heads_export, dim_export, vocab_export = audio_head.shape
    if n_heads_export != n_steps:
        raise ValueError(
            f"audio_head has {n_heads_export} codebook heads but the depth "
            f"loop has {n_steps} steps"
        )

    tokens: list[int] = []
    for step_idx in range(n_steps):
        hidden_cond = np.asarray(hidden_cond_per_step[step_idx], dtype=np.float32)
        hidden_uncond = np.asarray(hidden_uncond_per_step[step_idx], dtype=np.float32)
        if hidden_cond.shape != (dim_export,):
            raise ValueError(
                f"step {step_idx} cond hidden shape {hidden_cond.shape} != "
                f"({dim_export},)"
            )

        # hidden @ audio_head[step_idx] → [vocab] logits per branch.
        head = audio_head[step_idx]  # [dim, vocab]
        logits_cond = hidden_cond @ head
        logits_uncond = hidden_uncond @ head

        # CFG combine: cond*gamma + (1-gamma)*uncond (matches model.py:60-63).
        combined = combine_cfg_logits(logits_cond, logits_uncond, cfg_ac_gamma)

        # argmax (production sampling is greedy for acoustic tokens).
        token = int(np.argmax(combined))
        tokens.append(token)

    return tuple(tokens)


def synthesize_single_step(
    *,
    hidden_cond: np.ndarray,
    hidden_uncond: np.ndarray,
    audio_head_step: np.ndarray,
    cfg_ac_gamma: float = 3.0,
) -> AcousticTokenResult:
    """Synthesize one acoustic token from one step's hidden states.

    Useful for per-step parity tracing (ORX-205).
    """
    hidden_cond = np.asarray(hidden_cond, dtype=np.float32)
    hidden_uncond = np.asarray(hidden_uncond, dtype=np.float32)
    logits_cond = hidden_cond @ audio_head_step
    logits_uncond = hidden_uncond @ audio_head_step
    combined = combine_cfg_logits(logits_cond, logits_uncond, cfg_ac_gamma)
    token = int(np.argmax(combined))
    finite = bool(np.isfinite(combined).all())
    return AcousticTokenResult(
        step=-1,  # caller fills
        token=token,
        logits_max=float(np.max(combined)) if finite else None,
        finite=finite,
    )


__all__ = [
    "AcousticTokenResult",
    "synthesize_depth_tokens",
    "synthesize_single_step",
]
