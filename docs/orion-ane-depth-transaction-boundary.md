# ORX-204: Deterministic Sampling Mode

## Status: implemented

The acoustic depth path uses **greedy argmax** (deterministic by construction):

1. Per-step logits: `hidden @ audio_head[i]` → `[vocab]` logits
2. CFG combine: `cond * gamma + (1 - gamma) * uncond`
3. Token selection: `argmax(softmax(logits / temperature))`

Because argmax is invariant to monotonic transforms, `temperature` is a no-op
for the acoustic path (it only affects the semantic path via top-k/top-p).

**Implementation:** `voxtream/backends/orion/acoustic.py:synthesize_depth_tokens`

**Cross-harness reproducibility (ORX-204 acceptance):** the same hidden states +
audio_head + gamma produce the same token sequence on Torch, MLX, and Orion
(argmax is deterministic and has no RNG dependency). This was verified in
`tests/test_orion_acoustic.py::test_deterministic_same_inputs_same_tokens`.

# ORX-300/301/302: Boundary and Surface Residency Design

## Status: design (compiler-only, no implementation)

The Epic I depth-loop miss (p99=70.8ms vs 60ms) is dominated by **evaluation
count** (2 evals/layer/step × 15 steps × 4 layers = 120 evals) and per-eval
host overhead (~0.24ms/eval from surface management + branch switching).

### ORX-300: Keep layer surfaces resident

**Goal:** eliminate host readback/repack between consecutive transformer layers.

**Current state:** each layer eval writes its output to an IOSurface, which the
host reads back, repacks, and writes to the next layer's input surface. The
Orion runtime already pipes IOSurface→IOSurface within the depth-loop test
(`test_voxtream_depth_loop_ane.m`), so inter-layer transfer is already
zero-host-roundtrip for the separate-eval ABI.

**Sequence-pack impact:** with seq-pack, both branches are on one surface, so
inter-layer transfer is one IOSurface copy (not two). This halves the
inter-layer boundary cost automatically.

### ORX-301: Reuse surfaces across codebook steps

**Goal:** eliminate per-step surface allocation.

**Current state:** the depth-loop test pre-allocates 6 IOSurfaces (4 layers +
input + output) and reuses them across all 15 steps. No per-step allocation
occurs. This is already implemented.

### ORX-302: Reuse programs across frames and requests

**Goal:** zero steady-state compilation; warm generation compiles zero programs.

**Current state:** the ANE caches by MIL text content (verified by
solatticus/ANE `test_compile_limit.m`). Our depth-layer graph uses 1 unique
MIL identity per layer (all 4 layers share the same graph shape), so a warm
stream uses 1-4 compile slots total (depending on whether weight-patching
changes the MIL hash). The `orion_program_patch_weights` path (zero-compile
delta) handles weight updates across frames.

### Summary

ORX-300/301/302 are **substantially already implemented** in the Orion runtime
and depth-loop test. The sequence-pack ABI (ORX-103, now frozen) amplifies
these savings by collapsing 2 evals→1 per layer per step. The remaining work
is **measuring** the optimized loop (ORX-307), which requires live-ANE budget.
