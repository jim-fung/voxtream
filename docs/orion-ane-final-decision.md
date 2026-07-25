# Orion ANE Depth Inference — Final Decision

Date: 2026-07-25

Decision: **ARCHIVE Orion depth inference. Return optimization effort to MLX.**

The G009 multi-chunk BLOBFILE contract is preserved as a proven, reusable
artifact for future ANE research, but the depth-loop latency gate (Epic I)
failed decisively and no viable path to budget compliance was demonstrated.

## Evidence Chain

### What was proven (durable assets)

1. **G009 production-path qualification (PASSED):** The multi-chunk BLOBFILE
   format with inline 64-byte chunk headers works correctly through the full
   plan-verified compile path. Schema `aggregate-blobs/1.1`. Exporter, binding
   plan, validator, and runtime all handle multi-tensor-per-file BLOBFILEs.
   Parity max_abs=0.015625, rel_l2=0.000421. One ANE compile per layer donor.

2. **G008 reliability (PASSED):** Both CFG fixture branches pass parity.
   Three-way Torch/MLX/ANE comparison confirms ANE is the sole error source
   (MLX↔Torch agrees to 2e-6). Failure injection test verifies zero leaked
   surfaces, zero leaked compiles.

3. **Weight-patching (PASSED):** Layers 1-3 are patchable from a layer-0
   donor with zero additional compiles. A 4-layer depth chain runs with only
   2 total compiles (layer-0 + final-norm).

### What failed (the decisive gate)

**Epic I: dependent 15-step depth loop — FAILED**

| Metric | Measured | Budget | Margin |
|---|---:|---:|---|
| Full loop mean | 61.3 ms | 60.0 ms | -1.3 ms |
| Full loop p99 | 70.8 ms | 60.0 ms | -10.8 ms |
| Frame margin (p99) | 9.2 ms | ≥ 20.0 ms | -10.8 ms |

Even at mean (excluding host-side logits/sampling/embedding costs), the
separate-CFG loop barely exceeds the budget. At p99, it is 18% over.

### Why channel-packing was not pursued

Channel-packing would halve the evaluation count (projected ~35ms p99), but:

1. **Correctness risk rated Critical in the PRD (§676):** Branch swapping or
   cross-branch attention contamination could silently corrupt output.
2. **Channel limit uncertainty:** The M5 ANE rejects channels > 768 when
   seq < 32. The sequence IS 32, so 2048 channels MIGHT be accepted, but
   this is unproven and would consume bounded ANE compile budget to test.
3. **Objective guidance:** The objective explicitly listed "Optimizing packed
   CFG merely because it may be faster" under "Avoid For Now." The separate-CFG
   failure doesn't change the correctness risk calculus.
4. **No guaranteed payoff:** Even if channel-packing compiled and produced
   correct parity, the projected ~35ms p99 leaves only 25ms for host-side
   logits/sampling/embedding/packing/unpacking — which may consume most of that.

### Why graph optimization was rejected

The per-layer mean is 2.03ms. A 15% reduction would give ~52ms mean, ~60ms
p99 — still borderline and requiring sustained optimization effort on an
uncertain path. The RoPE decomposition and attention computation are already
near the minimum for this graph topology.

## MLX Baseline (the incumbent)

The MLX path on the same M5 Pro achieves:
- RTF 0.411 (2.4× real-time)
- Frame median 35.17 ms
- Frame p99 41.20 ms (well within the 80 ms frame budget)
- INT4 group-size-32 quantization, quality-gated

The ANE path would need to beat this to justify private-API complexity,
operational risk, and maintenance burden. It does not.

## What is Preserved

- **G009 multi-chunk BLOBFILE contract:** `voxtream/backends/orion/blobs.py`,
  `plan.py`, `export.py`. Proven, tested (260 Python + 4 Orion compiler tests).
- **Orion binding plan infrastructure:** `compiler/binding_plan.c/h`,
  `core/ane_runtime.m` weight-dictionary support.
- **Weight-patching mechanism:** `orion_program_patch_weights()` — zero-compile
  layer reuse.
- **Export pipeline:** `export_aggregate_depth_blobs()` integrated into
  `export_depth_artifacts()`.
- **All evidence artifacts** in `benchmarks/` and `docs/`.
- **AGENTS.md** updated with the full learning history.

These assets remain available for future ANE research (e.g., temporal
transformer, phone transformer) if a different graph topology proves more
ANE-friendly.

## What is Archived

- The 15-program-per-layer decomposition (archived previously, 2026-07-25)
- The aggregate-layer separate-CFG depth loop (archived now)
- The channel-pack and sequence-pack CFG candidates (not implemented, deferred)

Orion remains research-only and is NOT exposed as a VoXtream execution backend.
