# Orion ANE CFG Resolution Decision (Epic H)

Date: 2026-07-25

Decision: **Select separate evaluation as the frozen CFG ABI for the Orion
depth path. Channel-packing and sequence-packing are explicitly rejected
for the initial ABI.**

Sign-off status: **conservative engineering decision, contingent on the
measured dependent 15-step loop (Epic I) confirming the 60 ms depth budget.**

## Context

The VoXtream depth transformer uses classifier-free guidance (CFG) with two
branches per codebook step: a guidance branch (batch 0) and a generation
branch (batch 1). Three candidate representations were considered for the
ANE ABI:

1. **Channel-pack (VXANE-H002):** Pack both branches into one IOSurface by
   doubling the channel axis [2C, ...], process in one ANE evaluation.
2. **Sequence-pack (VXANE-H003):** Pack both branches along the sequence
   axis [B*S], process in one evaluation with cross-branch causal masking.
3. **Separate evaluation (VXANE-H004):** Run two independent ANE evaluations,
   one per branch. No packing, no cross-branch risk.

## Selection Rationale

### Separate evaluation is selected because:

1. **Correctness:** Two independent evaluations cannot exhibit branch
   swapping, cross-branch attention contamination, or packing/unpacking
   errors. The two CFG branches are mathematically isolated by construction.

2. **Simplicity:** No graph modifications for channel doubling, sequence
   interleaving, or causal-mask partitioning. The existing aggregate-layer
   graph (proven through the G009 plan-verified path) runs unmodified per
   branch.

3. **Timing margin:** Single-layer plan-verified p99 is 0.477-0.543 ms
   across runs. The empirical 4-layer + final-norm chain measured 2.09-2.12
   ms p99. Projected separate-CFG depth at p99: `2.12 × 15 × 2 = 63.6 ms` —
   borderline against the 60 ms budget. At mean: ~31 ms — comfortable 1.9×
   margin. The definitive test is the actual dependent 15-step loop (Epic I).

4. **No clear packing benefit:** Channel-packing would halve the number of
   ANE evaluations (1 per step instead of 2) but requires doubling the
   channel axis to 2048, which risks exceeding the M5 ANE channel limit
   (>768 channels on sub-32 sequence is rejected by the private runtime).
   Sequence-packing requires cross-branch causal masking — a critical
   correctness risk with no proven benefit.

### Packing is rejected because:

1. **Branch contamination risk:** The PRD (§676) rates CFG branch swapping
   as a Critical risk. Channel-packing and sequence-packing both require
   graph-level modifications that could introduce cross-branch attention or
   output reordering errors.

2. **Channel limit constraint:** The M5 ANE rejects channel counts above
   768 when the sequence axis is below 32. Doubling to 2048 channels would
   violate this constraint, requiring a different graph topology.

3. **No material benefit:** The separate-evaluation mean projection (~31 ms)
   is well inside the 60 ms budget. The latency bottleneck is not the number
   of evaluations but the per-evaluation time and the host-side
   packing/synchronization overhead.

## Timing Evidence

| Measurement | Value | Source |
|---|---:|---|
| Single-layer p99 (plan-verified, run 1) | 0.543 ms | G009 qualification |
| Single-layer p99 (plan-verified, run 2) | 0.491 ms | Dual-branch run |
| 4-layer + final-norm p99 (empirical) | 2.09-2.12 ms | VOXTREAM_AGGREGATE_DEPTH=1 |
| Projected separate-CFG depth (p99) | 63.6 ms | 2.12 × 15 × 2 |
| Projected separate-CFG depth (mean est.) | ~31 ms | ~1.03 × 15 × 2 |
| Depth budget | 60 ms | PRD |

The p99 projection is borderline (63.6 ms vs 60 ms budget). This is a
projection from single-step timing, not a measured dependent loop. The
actual 15-step dependent loop (Epic I) is the decisive test. If it exceeds
60 ms at p99, the options are:

- Optimize the per-layer graph (reduce attention/MLP overhead)
- Accept mean-only qualification if the p99 misses are rare and bounded
- Archive Orion depth and retain MLX

## Frozen ABI

- **CFG representation:** Separate evaluation (two batch-1 ANE calls per
  layer per codebook step)
- **Branch identity:** Batch 0 = guidance, batch 1 = generation
- **Graph topology:** Unmodified aggregate complete-layer graph
- **Program count per step:** 4 layers × 2 branches + 1 final-norm × 2 = 10
  ANE evaluations per codebook step
- **ABI version:** `orion.cfg.separate-eval/1.0`

## Contingency

**UPDATE 2026-07-25: The dependent 15-step loop was measured and FAILED the
p99 gate.** The actual loop p99 is 70.8ms (mean 61.3ms) vs the 60ms budget.
Separate evaluation is NOT viable at p99. See
`docs/orion-ane-epic-i-result.md` for the full evidence.

This invalidates the conservative separate-evaluation selection. The options
are:
1. Pursue channel-packing (halves eval count → ~35ms projected p99, but
   requires 2048 channels and unproven correctness).
2. Optimize the per-layer graph (reduce the 2.03ms mean chain time).
3. Archive Orion depth inference and return optimization effort to MLX.

The project is at a strategic decision point.

## Remaining Epic H work (deferred)

VXANE-H002/H003 (channel-pack and sequence-pack implementations) are
deferred, not cancelled. If the dependent loop fails at p99, they may be
revisited as optimization candidates with the correctness risks explicitly
addressed.
