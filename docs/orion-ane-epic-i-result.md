# Orion ANE Epic I Result — Dependent 15-Step Depth Loop

Date: 2026-07-25

Decision: **EPIC I GATE FAILED. Separate-CFG depth loop exceeds the budget
at p99. The project is at a strategic decision point.**

## Evidence

The actual dependent 15-step × 2-branch separate-CFG depth loop was measured
on Apple M5 Pro using the weight-patched aggregate-layer path (2 ANE
compiles total: layer-0 donor + final-norm). The test
(`Orion/tests/test_voxtream_depth_loop_ane.m`) runs 30 timed samples of the
full 15-step loop with IOSurface piping between layers (no host round-trip
within a step).

### Timing Results

| Metric | Value (ms) | Budget | Result |
|---|---:|---:|---|
| Full loop mean | 61.3 | 60.0 | FAIL (barely) |
| Full loop p50 | 60.9 | — | — |
| Full loop p95 | 62.3 | — | — |
| Full loop p99 | 70.8 | 60.0 | FAIL |
| Full loop max | 74.3 | — | — |
| Frame margin (p99) | 9.2 | ≥ 20.0 | FAIL |
| Per-iteration ANE eval mean | 2.03 | — | — |
| Per-iteration ANE eval p95 | 2.12 | — | — |

### Parity

| Branch | max_abs | rel_l2 | Gate |
|---|---:|---:|---|
| batch0 (guidance) | 0.015625 | 0.000421 | Pass |
| batch1 (generation) | 0.015625 | 0.000384 | Pass |

Parity is correct; the gate failure is purely latency.

### Compile Budget

2 compiles consumed (layer-0 aggregate donor + final-norm). 3 weight-patches
(layers 1-3) consumed zero compiles. Well within the 90/process threshold.

## Analysis

The prior projection of 63.7ms (2.124ms × 15 × 2) underestimated the actual
loop overhead. The real per-iteration cost is 2.03ms mean (vs 2.124ms p99 in
the stateless chain), but the loop structure adds ~0.24ms per branch per step
from surface management and branch switching. This pushes the mean to 61.3ms
and p99 to 70.8ms.

The ANE evaluation time is data-independent (shape-fixed), so this timing is
representative of production latency with real dependent inputs. The host-side
logits/sampling/embedding costs (not measured here) would add further overhead.

## Options

1. **Channel-packing (VXANE-H002 revisit):** Pack both CFG branches into one
   [1, 2048, 1, 32] IOSurface, processing in one ANE evaluation per layer.
   This halves the evaluation count: 15 steps × 1 eval × 4 layers + 15 × 1
   final-norm = 75 evals instead of 150. Projected p99: ~35ms. Risk: the M5
   ANE rejects channels > 768 when seq < 32; seq IS 32, so 2048 channels may
   be accepted. Correctness risk: branch swapping, cross-branch attention.
   Must be proven correct before adoption.

2. **Per-layer graph optimization:** Reduce the 2.03ms mean chain time. Options
   include fusing final-norm into layer 3, reducing attention overhead, or
   optimizing the RoPE decomposition. Even a 15% reduction (to 1.72ms) would
   give ~51.6ms mean, ~60ms p99 — still borderline.

3. **Archive Orion depth inference:** Return optimization effort to MLX. The
   MLX path achieves RTF 0.411 with p99 41.20ms frame intervals — well within
   the 80ms frame budget. The ANE path would need to beat this to justify
   private-API complexity.

## Relationship to Prior Decisions

- **G009 (production-path qualification):** PASSED. The plan-verified
  multi-chunk BLOBFILE contract works correctly. This result stands.
- **VXANE-G008 (continuation decision):** The signed PROCEED decision was
  contingent on Epic I confirming the budget. Epic I failed. The continuation
  decision should be revisited.
- **CFG resolution (separate evaluation):** Invalidated by this result.
  Separate evaluation does not fit the budget at p99.

## Evidence Artifact

`benchmarks/orion-ane-depth-loop-result.json` — schema
`orion.voxtream.depth-loop-result/1.0`, 30 timed samples, per-iteration
breakdown, parity records, compile-count verification.
