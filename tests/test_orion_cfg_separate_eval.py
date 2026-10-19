"""Pure-Python tests for the ORX-100 separate-evaluation CFG oracle.

These verify the CFG guidance formula, the branch-identity contamination guard,
and the frozen ABI contract. They do NOT execute the ANE and consume no ANE
compiler budget.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.cfg import (
    CFG_AC_GAMMA,
    CfgABICandidate,
    SeparateEvalCfgABI,
    combine_cfg_logits,
    verify_branch_identity,
)
from voxtream.backends.orion.fixtures import generate_orion_layer_fixture


# ---------------------------------------------------------------------------
# combine_cfg_logits: reference-formula parity
# ---------------------------------------------------------------------------


def test_combine_gamma_one_is_pure_conditional():
    cond = np.array([2.0, -1.0, 0.5, 0.0], dtype=np.float16)
    uncond = np.array([1.0, 1.0, -0.5, 3.0], dtype=np.float16)
    out = combine_cfg_logits(cond, uncond, 1.0)
    assert out.dtype == np.float16
    assert out.shape == cond.shape
    np.testing.assert_array_equal(out, cond)


def test_combine_gamma_zero_is_pure_unconditional():
    cond = np.array([2.0, -1.0, 0.5, 0.0], dtype=np.float16)
    uncond = np.array([1.0, 1.0, -0.5, 3.0], dtype=np.float16)
    out = combine_cfg_logits(cond, uncond, 0.0)
    assert out.dtype == np.float16
    np.testing.assert_array_equal(out, uncond)


def test_combine_gamma_three_on_known_vectors():
    # gamma=3.0: cond*3 + (1-3)*uncond = 3*cond - 2*uncond
    # [2,-1,0.5] -> 3*=[6,-3,1.5]; [1,1,-0.5] -> 2*=[2,2,-1]; diff=[4,-5,2.5]
    cond = np.array([2.0, -1.0, 0.5], dtype=np.float16)
    uncond = np.array([1.0, 1.0, -0.5], dtype=np.float16)
    out = combine_cfg_logits(cond, uncond, 3.0)
    expected = np.array([4.0, -5.0, 2.5], dtype=np.float16)
    np.testing.assert_array_equal(out, expected)


def test_combine_matches_fp32_reference_within_fp16_tolerance():
    rng = np.random.default_rng(123)
    cond = rng.normal(size=64).astype(np.float16)
    uncond = rng.normal(size=64).astype(np.float16)
    gamma = 3.0
    # Reference: evaluate the same formula in fp32, then round to fp16.
    ref = (cond.astype(np.float32) * np.float32(gamma)
           + (np.float32(1.0) - np.float32(gamma)) * uncond.astype(np.float32)
           ).astype(np.float16)
    out = combine_cfg_logits(cond, uncond, gamma)
    np.testing.assert_allclose(out, ref, atol=5e-2, rtol=5e-2)


def test_combine_rejects_shape_mismatch():
    cond = np.zeros(4, dtype=np.float16)
    uncond = np.zeros(5, dtype=np.float16)
    with pytest.raises(ValueError):
        combine_cfg_logits(cond, uncond, 3.0)


def test_combine_rejects_non_1d_logits():
    cond = np.zeros((1, 4), dtype=np.float16)
    uncond = np.zeros((1, 4), dtype=np.float16)
    with pytest.raises(ValueError):
        combine_cfg_logits(cond, uncond, 3.0)


def test_combine_uses_production_gamma_default_in_abi():
    abi = SeparateEvalCfgABI()
    cond = np.array([2.0, -1.0, 0.5], dtype=np.float16)
    uncond = np.array([1.0, 1.0, -0.5], dtype=np.float16)
    via_abi = abi.combine(cond, uncond)
    via_default = combine_cfg_logits(cond, uncond, CFG_AC_GAMMA)
    np.testing.assert_array_equal(via_abi, via_default)
    assert CFG_AC_GAMMA == 3.0


# ---------------------------------------------------------------------------
# verify_branch_identity: ORX-106 contamination guard
# ---------------------------------------------------------------------------


def test_verify_branch_identity_passes_on_distinct_branches():
    a = np.arange(8, dtype=np.float16).reshape(2, 4)
    b = a + 1
    # Returns None on success.
    assert verify_branch_identity(a, b) is None


def test_verify_branch_identity_raises_on_identical_branches():
    a = np.arange(8, dtype=np.float16).reshape(2, 4)
    with pytest.raises(ValueError):
        verify_branch_identity(a, a)
    # An independent equal copy must also fail (aliases are the hazard).
    with pytest.raises(ValueError):
        verify_branch_identity(a, a.copy())


def test_verify_branch_identity_rejects_shape_mismatch():
    a = np.zeros((2, 4), dtype=np.float16)
    b = np.zeros((2, 5), dtype=np.float16)
    with pytest.raises(ValueError):
        verify_branch_identity(a, b)


# ---------------------------------------------------------------------------
# SeparateEvalCfgABI: frozen ABI contract
# ---------------------------------------------------------------------------


def test_separate_eval_abi_fields_match_contract():
    abi = SeparateEvalCfgABI()
    assert abi.name == "orion.cfg.separate-eval/1.0"
    assert abi.n_branches == 2
    assert abi.branch_names == ("conditional", "unconditional")
    assert abi.guidance_formula == "cond*gamma + (1-gamma)*uncond"
    assert abi.combine_point == "post-head logits"
    assert abi.surface_shape == (1, 1024, 1, 32)


def test_separate_eval_abi_is_frozen():
    abi = SeparateEvalCfgABI()
    with pytest.raises(FrozenInstanceError):
        abi.name = "mutated"  # type: ignore[misc]


def test_separate_eval_abi_satisfies_candidate_protocol():
    abi = SeparateEvalCfgABI()
    assert isinstance(abi, CfgABICandidate)


def test_separate_eval_abi_evaluate_rejects_identical_packed_branches():
    abi = SeparateEvalCfgABI()
    surface = np.zeros(abi.surface_shape, dtype=np.float16)
    # Identical packed branches must fail the contamination guard.
    with pytest.raises(ValueError):
        abi.evaluate([surface, surface])


def test_separate_eval_abi_evaluate_rejects_wrong_shape_and_count():
    abi = SeparateEvalCfgABI()
    bad_shape = np.zeros((1, 1024, 1, 31), dtype=np.float16)
    with pytest.raises(ValueError):
        abi.evaluate([bad_shape, bad_shape])
    too_few = np.zeros(abi.surface_shape, dtype=np.float16)
    with pytest.raises(ValueError):
        abi.evaluate([too_few])


def test_separate_eval_abi_evaluate_returns_distinct_ordered_pair():
    abi = SeparateEvalCfgABI()
    cond_surface = np.full(abi.surface_shape, 0.5, dtype=np.float16)
    uncond_surface = np.full(abi.surface_shape, -0.5, dtype=np.float16)
    branches = abi.evaluate([cond_surface, uncond_surface])
    assert len(branches) == 2
    assert branches[0] is cond_surface
    assert branches[1] is uncond_surface


# ---------------------------------------------------------------------------
# Fixture distinctness: guided vs unguided branches are genuinely different
# ---------------------------------------------------------------------------


def test_orion_layer_fixtures_distinct_across_cfg_branches():
    """The guided and unguided fixtures at the same codebook step must differ.

    ``generate_orion_layer_fixture`` keys the data offset on the scenario's
    ``cfg_branch`` (``unguided`` adds +50), so the conditional (guided) and
    unconditional (unguided) branches are genuinely distinct arrays. This is
    the correctness premise for the separate-evaluation oracle.
    """
    cond = generate_orion_layer_fixture("prefix-8-guided-step0")
    uncond = generate_orion_layer_fixture("prefix-8-unguided-step0")
    # Both branches share the depth surface layout.
    assert cond["hidden"].shape == uncond["hidden"].shape
    # The contamination guard must accept them...
    verify_branch_identity(cond["hidden"], uncond["hidden"])
    # ...and they must actually differ element-wise.
    assert not np.array_equal(cond["hidden"], uncond["hidden"])
