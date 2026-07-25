"""Separate-evaluation CFG oracle for the Orion/ANE depth backend (ORX-100).

The VoXtream depth decoder is batch-doubling classifier-free guidance: branch 0
is the conditional/guided surface and branch 1 is the unconditional/generation
surface (see the depth loop in ``voxtream/backends/mlx/adapter.py``). The Orion
depth-layer graph is hardcoded batch=1, so the two CFG branches are two distinct
``[1,1024,1,32]`` evaluations. Each is projected through ``audio_head`` to logits
and then combined with the guidance formula from ``voxtream/utils/model.py:60-63``::

    logits = logits_cond * cfg_ac_gamma + (1 - cfg_ac_gamma) * logits_uncond

This module is pure Python + NumPy and consumes no ANE compiler budget. It defines
the G009-qualified baseline ABI against which channel-packed (ORX-102) and
sequence-packed (ORX-103) candidates are measured. Every candidate must preserve
the combine semantics defined here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

# Production classifier-free guidance scale for the acoustic depth path.
CFG_AC_GAMMA: float = 3.0


@dataclass(frozen=True)
class SeparateEvalCfgABI:
    """Frozen ABI contract for the two-evaluation CFG oracle.

    Branch 0 (conditional) and branch 1 (unconditional) are independent
    ``[1,1024,1,32]`` Orion surfaces. They are evaluated separately, projected
    through ``audio_head`` to logits, then combined post-head with the guidance
    formula. This is the G009-qualified baseline; faster packed candidates must
    preserve this combine point and formula.
    """

    name: str = "orion.cfg.separate-eval/1.0"
    n_branches: int = 2
    branch_names: tuple[str, ...] = ("conditional", "unconditional")
    guidance_formula: str = "cond*gamma + (1-gamma)*uncond"
    combine_point: str = "post-head logits"
    surface_shape: tuple[int, int, int, int] = (1, 1024, 1, 32)

    def evaluate(self, branch_inputs):
        """Dispatch the two CFG branches as separate evaluations.

        The defining property of the separate-evaluation strategy is that the
        conditional and unconditional branches are two distinct, independently
        packed ``surface_shape`` tensors. This method enforces that ABI
        invariant (branch count, per-branch shape, and branch distinctness) and
        returns the ordered ``(conditional, unconditional)`` pair ready for ANE
        projection through ``audio_head``.

        Actual ANE execution is out of scope for ORX-100 (compiler-only): the
        per-branch logits are produced by the caller's runtime and then handed
        to :meth:`combine`.
        """
        branches = tuple(branch_inputs)
        if len(branches) != self.n_branches:
            raise ValueError(
                f"separate-eval CFG requires {self.n_branches} branches; "
                f"got {len(branches)}"
            )
        for index, branch in enumerate(branches):
            array = np.asarray(branch)
            if array.shape != self.surface_shape:
                raise ValueError(
                    f"branch {index} shape {array.shape} != surface {self.surface_shape}"
                )
        verify_branch_identity(branches[0], branches[1])
        return branches  # (conditional, unconditional), ready for audio_head projection

    def combine(self, cond_logits, uncond_logits, gamma: float = CFG_AC_GAMMA):
        """Combine per-branch logits with the guidance formula."""
        return combine_cfg_logits(cond_logits, uncond_logits, gamma)


@runtime_checkable
class CfgABICandidate(Protocol):
    """Interface shared by every CFG evaluation strategy.

    The separate-evaluation oracle (ORX-100), channel-packed (ORX-102), and
    sequence-packed (ORX-103) candidates all implement this contract so the
    depth loop can swap strategies behind a single boundary.
    """

    name: str

    def evaluate(self, branch_inputs):
        """Run each CFG branch to its branch output (pre-combine)."""
        ...

    def combine(self, cond_logits, uncond_logits, gamma: float = CFG_AC_GAMMA):
        """Combine per-branch outputs into guided logits."""
        ...


def combine_cfg_logits(
    cond_logits: np.ndarray, uncond_logits: np.ndarray, gamma: float
) -> np.ndarray:
    """Combine conditional and unconditional logits with classifier-free guidance.

    Implements the guidance formula from ``voxtream/utils/model.py:60-63``::

        logits = logits_cond * cfg_ac_gamma + (1 - cfg_ac_gamma) * logits_uncond

    Inputs are ``[vocab]`` float16 logits (the surface the Orion graph produces
    after the ``audio_head`` projection); the result is ``[vocab]`` float16.
    Arithmetic is carried out in fp16 to match the ANE surface dtype.
    """
    cond = np.asarray(cond_logits, dtype=np.float16)
    uncond = np.asarray(uncond_logits, dtype=np.float16)
    if cond.shape != uncond.shape:
        raise ValueError(
            f"cond/uncond logits must share shape; got {cond.shape} vs {uncond.shape}"
        )
    if cond.ndim != 1:
        raise ValueError(f"logits must be 1-D [vocab]; got shape {cond.shape}")
    gamma_f16 = np.array(gamma, dtype=np.float16)
    one = np.array(1.0, dtype=np.float16)
    combined = cond * gamma_f16 + (one - gamma_f16) * uncond
    return combined.astype(np.float16)


def verify_branch_identity(fixture_cond, fixture_uncond) -> None:
    """Assert the two CFG branch fixtures are genuinely distinct.

    The separate-evaluation oracle is only correct when the conditional and
    unconditional branches carry different data. Identical or aliased branches
    silently degenerate the guidance formula (``gamma`` and ``(1-gamma)`` weight
    the same tensor, so the combine collapses to that tensor regardless of
    gamma) and must fail loudly. This is the contamination invariant for the
    ORX-106 swapped/identical-branch tests.
    """
    cond = np.asarray(fixture_cond)
    uncond = np.asarray(fixture_uncond)
    if cond.shape != uncond.shape:
        raise ValueError(
            f"branch fixtures must share shape; got {cond.shape} vs {uncond.shape}"
        )
    if np.array_equal(cond, uncond):
        raise ValueError(
            "CFG branch fixtures are identical; conditional and unconditional "
            "branches must be distinct (ORX-106 contamination invariant)"
        )


__all__ = [
    "CFG_AC_GAMMA",
    "CfgABICandidate",
    "SeparateEvalCfgABI",
    "combine_cfg_logits",
    "verify_branch_identity",
]
