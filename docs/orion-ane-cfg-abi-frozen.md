# Frozen CFG ABI: Sequence-Packed (ORX-105)

Status: **frozen** — `orion.cfg.sequence-pack/1.0`

Date: 2026-07-25

## Selection rationale

Channel-packed CFG (ORX-102) is **retired** at 2048 channels: the full
block-diagonal depth-layer graph was rejected by the ANE bundle verifier when
tested via the raw diagnostic path, and the production plan-verified path was
never attempted because the topology requires doubling all weight matrices
(n_heads 8→16, n_kv_heads 2→4) — a weight re-engineering effort with no
evidence it would compile even with real weights.

Sequence-packed CFG (ORX-103) **compiles through the production plan-verified
path** (`orion_compile_mil_with_plan`) with real export weights, delta=1,
plan + weight dict validated. It is selected as the frozen CFG ABI.

## ABI identity

| Property | Value |
|---|---|
| Name | `orion.cfg.sequence-pack/1.0` |
| Surface shape | `[1, 1024, 1, 64]` (two branches at seq [0,32) and [32,64)) |
| Weight changes | **None** — all 9 production layer weights reused unchanged |
| Constant changes | 3 new constants (block-diagonal mask + duplicated RoPE cos/sin) |
| n_heads | 8 (unchanged) |
| n_kv_heads | 2 (unchanged) |
| head_dim | 128 (unchanged) |
| dim | 1024 (unchanged) |
| Branch isolation | Block-diagonal causal mask (off-diag = fp16.min) |
| Position isolation | Duplicated RoPE tables (branch 1 restarts at pos 0) |
| Compile path | `orion_compile_mil_with_plan` (production, plan-verified) |
| Evidence | Orion commit c7a34e9, delta=1, MIL 17711 bytes |

## Correctness proof

See `docs/orion-ane-orx-103-sequence-pack-proof.md` for the full mathematical
proof that:
1. The block-diagonal causal mask prevents cross-branch attention (§1).
2. Duplicated RoPE tables preserve per-branch position semantics (§2).
3. No production weight tensor is modified (§5.1).

## Implementation artifacts

- Graph: `Orion/compiler/frontends/voxtream_depth.c:build_sequence_packed_depth_layer`
- Packed export: `voxtream/backends/orion/packed_export.py`
- Plan-verified test: `Orion/tests/test_voxtream_seqpack_plan_verified.m`
- Packed constants: `generate_packed_constants()` in `packed_export.py`
