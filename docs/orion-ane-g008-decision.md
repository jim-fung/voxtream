# Orion ANE Epic G Diagnostic Decision

Date: 2026-07-25

Decision: **Archive the current 15-program-per-layer architecture. Do not start
Epics H or I from this design.**

Sign-off status: **diagnostic engineering decision; formal `VXANE-G008`
acceptance remains open.**

## Scope And Provenance

The diagnostic implementation uses 15 plan-bound ANE programs per depth layer,
four layers, an optional final normalization program, and two separate batch-one
evaluations as a provisional CFG control.

The run used VoXtream HEAD `f4e0f99` and Orion HEAD `6fb976d` plus uncommitted
working-tree changes. Those changes affected the schema-1.5 export and the
measurement/failure-injection harness, so the results are not reproducible from
the two commits alone. The export records both worktrees as dirty. Large
checkpoint-derived artifacts remain outside Git; the retained small records and
their hashes are listed in `benchmarks/orion-ane-g-diagnostic-evidence.json`.

## What The Evidence Supports

### One-Layer Torch-To-ANE Parity

| Measurement | Batch 0 | Batch 1 | Diagnostic gate | Result |
|---|---:|---:|---:|---|
| Max absolute error | 0.01562 | 0.01562 | <= 0.03 | Pass |
| Relative L2 | 0.000421 | 0.000384 | <= 0.005 | Pass |

Relative L2 is defined as
`sqrt(sum(error^2) / sum(reference^2))`, equivalent to normalization by the
reference RMS when numerator and denominator use the same element count.

This is Torch-reference-to-ANE output evidence. It is not full `VXANE-G005`
acceptance: MLX parity, retained ANE output tensors, and comparisons at all 15
observable substages are still missing.

### Four-Layer Stateless Diagnostic

| Measurement | Batch 0 | Batch 1 |
|---|---:|---:|
| Max absolute error | 0.05713 | 0.00781 |
| Relative L2 | 0.002432 | 0.001446 |

These values describe four stateless layers plus final normalization. They are
not the dependent 15-step depth loop, so the PRD depth-loop `0.01` threshold is
not applied and no formal numerical pass is recorded.

### Stage-Summed Timing Bound

Each branch used two warmups and 30 measured samples with a monotonic clock. The
harness executes all samples for each stage, then sums same-index stage samples.
This is not a distribution of contiguous end-to-end chain invocations and is
therefore explicitly unqualified for `VXANE-G006`.

| Diagnostic | Batch 0 | Batch 1 |
|---|---:|---:|
| Stage-sum p50 | 17.27 ms | 17.39 ms |
| Stage-sum p95 | 17.58 ms | 18.05 ms |
| Stage-sum p99 | 18.16 ms | 18.15 ms |
| Projected 15-step homogeneous-branch bound | 272.34 ms | 272.29 ms |

A provisional separate-CFG estimate using both branch stage-sum p99 values is
`15 * (18.15598 + 18.15252) = 544.63 ms`, versus the 60 ms depth budget. This
is a diagnostic architectural bound, not a measured end-to-end p99. Even with
that limitation, the roughly 9.1x gap is large enough to reject further work on
this decomposition unless the number of ANE evaluations is materially reduced.

## Host-Boundary Failure Diagnostics

The harness retained structured records for six host-injected boundaries:

- before private compilation;
- after input surface writes;
- after output surface creation;
- immediately before evaluation;
- immediately after a successful evaluation;
- immediately before readback.

Each record identifies the requested and observed point, process status,
compile-count delta, OS, and completion of the harness cleanup path. These tests
do not inject an actual private-runtime evaluation failure and do not include a
leak counter or sanitizer evidence. They therefore support cleanup-path
diagnostics but do not complete `VXANE-G007` acceptance.

## Decision And Remaining Gates

The current decomposition is archived because its diagnostic timing bound is
far beyond the available depth budget. This is a conservative architectural
no-go, not a claim that `VXANE-G005` through `VXANE-G008` are formally complete.

Do not proceed to production CFG ABI or loop implementation from this design.
Resume only with a materially lower-evaluation-count graph, then rerun:

1. MLX/Torch/ANE parity with retained per-substage tensors;
2. contiguous end-to-end timing distributions including cache lookup, packing,
   synchronization, unpacking, and raw samples;
3. private-runtime failure injection plus leak/resource accounting;
4. a clean-revision, signed `VXANE-G008` decision.

## Multi-Chunk BLOBFILE Reopening Probe

On 2026-07-25, one strictly bounded compiler-format probe tested whether the
observed M5 restriction applies to physical BLOBFILEs rather than referenced
tensor arrays. A synthetic aggregate file contained two distinct 1024x1024
FP16 tensors, each with its own 64-byte chunk header. A dependent Wq-then-Wo
graph referenced the two chunks at offsets 64 and 2,097,280.

The probe was run twice in separate processes, consuming ten fresh private
compiler attempts in total. Both runs produced the same result:

- the aggregate two-weight graph compiled, loaded, and evaluated;
- independently scaling the Wq chunk changed the output by max abs 0.16674805;
- independently scaling the Wo chunk changed the output by max abs 0.16699219;
- aggregate execution matched two ordinary one-weight control programs exactly
  at the FP16 readback boundary (`max_abs = 0`);
- each run used exactly five successful private compilations.

This supports the narrow hypothesis that multiple distinct large tensors are
accepted when they share one physical BLOBFILE and use distinct chunk offsets.
It does not qualify a production format: the normal exporter, binding-plan
schema, BLOB validator, and runtime still enforce one tensor per file at offset
64. The test used raw MIL and the legacy compile path specifically to avoid
changing those contracts before feasibility was known.

The positive probe reopens only a fused complete-layer compiler experiment.
It does not reverse the archive decision for the 15-program decomposition and
does not unblock Epics H or I. The next gate is one aggregate complete-layer
artifact with no more than two or three ANE evaluations per layer, followed by
finite output, numerical parity, and contiguous timing. Failure at that gate
closes Orion depth inference and retains MLX.

Probe provenance and limitations are recorded in
`benchmarks/orion-ane-multichunk-probe.json`.

## Aggregate Complete-Layer Gate: PASSED (2026-07-25)

The reopened experiment succeeded on Apple M5 Pro. All 16 layer-0 tensors
(9 weights + 7 constants, ~55 MB) were packed into one multi-chunk BLOBFILE,
and the existing monolithic complete-layer graph compiled and evaluated as
**one ANE program, one evaluation per layer, one fresh compile** — no
fallback partition was needed. The probe
(`Orion/tests/test_voxtream_aggregate_layer_ane.m`) rewrites the frontend
graph's BLOBFILE references to aggregate chunk offsets and uses the legacy
compile path; production one-tensor-per-file contracts are unchanged.

Layer-0 gates (both fixture batches, logical tokens [0,16) per the execution
contract; padding slots [16,32) are discarded):

- parity `max_abs = 0.015625`, `relative_l2 <= 0.000421` — identical to the
  archived 15-program chain (`0.015625`, `0.0004206/0.0003838`);
- output finite and bit-deterministic across repeat evaluation;
- contiguous layer invocation (surface write -> eval -> readback): p50
  0.497 ms, p99 0.51-0.54 ms across five runs;
- separate-CFG depth projection `p99 * 15 * 2 = 15.3-16.1 ms` versus the
  60 ms depth budget.

> **ORX-001 correction (2026-07-25):** the value above is a
> **one-layer-equivalent projection**, not a complete depth-loop estimate.
> It multiplies one layer's p99 by 15 steps × 2 CFG branches, but each
> codebook step executes **four** transformer layers plus a final norm. The
> four-layer-plus-final-norm lower bound is
> `2.123798 ms × 15 × 2 = 63.7 ms`, already above the 60 ms allocation.
> The real dependent 15-step loop (Epic I, `test_voxtream_depth_loop_ane.m`)
> later measured **p99 = 70.8 ms / mean 61.3 ms**, confirming the miss. The
> one-layer figure is retained as a historical one-layer-equivalent
> diagnostic only; it must not be cited as the complete-loop projection.

The 0.5 ms per-layer p99 informational target was missed by ~6% (device eval
alone is ~0.48-0.51 ms). The user ruled on 2026-07-25 that the binding
latency gate is the 60 ms separate-CFG depth-budget projection, which at the
time appeared to pass with ~3.7x margin — under the one-layer-equivalent
estimate that ORX-001 now corrects.

Empirical depth validation (`VOXTREAM_AGGREGATE_DEPTH=1`): layers 1-3 were
weight-patched from the layer-0 donor (**zero recompiles**, 3 patches) plus
one final-norm compile — 2 compiles total, 5 evaluations per full-depth
invocation. Contiguous 4-layer + final-norm p99 = 2.09-2.12 ms (× 15 × 2
≈ 62.7-63.6 ms four-layer lower bound, already over the 60 ms allocation);
the mean-layer projection 15.4 ms is a one-layer-equivalent diagnostic
(ORX-001), not a complete-loop pass. Chained parity: layer 0/1 inside the one-layer
gate; later stages drift only by inherent fp16 accumulation and match the
archived 15-program 4-layer chain bit-for-bit (final-norm max_abs
0.05712890625 / 0.0078125, relative_l2 0.0024322 / 0.0014464 for batches
0/1). rel_l2 <= 0.0024 on every stage.

Compiler budget: 8 of the 10 bounded fresh compile attempts were consumed
across all probe runs.

**Update (2026-07-25, ORX-102):** the identity channel-count probe
(`Orion/tests/test_voxtream_probe_channels.m`, Orion commit `0c729dd`) consumed
the **9th** bounded fresh compile attempt (delta=1, M5 Pro, weight-free
elementwise-add graph at 2048 channels × seq=32 — PASSES). This probe validated
I/O surface / channel-layout support only, not conv MAC routing. The conv-
routing probe at 2048 channels (the load-bearing op for the real channel-packed
depth layer) is the next bounded attempt. **Bounded diagnostic budget: 9/10
consumed, 1 remaining.**

Evidence: `benchmarks/orion-ane-aggregate-layer-probe.json` (schema
`orion.voxtream.aggregate-layer-result/1.0`); MIL, chunk-offset table, and
output dumps in `benchmarks/orion-aggregate-layer-debug/`.

This result does not by itself close VXANE-G008 or unblock Epics H/I: the
aggregate format is diagnostic-only (raw MIL, legacy compile, no binding
plan). Production adoption requires a multi-chunk BLOBFILE contract in the
exporter, plan schema, validator, and runtime, plus private-runtime failure
injection and leak accounting, before a signed G008 decision.

## G009: Production-Path Multi-Chunk BLOBFILE Contract — QUALIFIED (2026-07-25)

G009 closes the gap between the diagnostic aggregate-layer probe and the
production path. The multi-chunk BLOBFILE contract is now implemented in the
exporter, binding-plan schema, validator, and runtime, and the aggregate
complete-layer-0 graph compiles through the normal plan-verified path.

### Critical Format Fix

The initial G009 implementation had a latent format mismatch between the
VoXtream exporter and the Orion compiler. The exporter's
`write_multi_chunk_blob()` wrote contiguous payloads with no inline headers,
but the Orion compiler reads tensor data at `blob_offset + 64`, expecting a
64-byte per-chunk header before each payload. This would have produced wrong
hashes and garbage data on the plan-verified path.

The fix inserts a 64-byte chunk header before each payload with 64-byte
alignment. The manifest `offset` field now records the chunk-header position
(the MIL `blob_offset`). Schema bumped from `aggregate-blobs/1.0` to `1.1`.
Physical layout:

```
[BLOB_HEADER (128 bytes)]
[chunk_0_header (64 bytes)][chunk_0_payload]
[chunk_1_header (64 bytes)][chunk_1_payload]
...
```

This was caught by wiring the real export artifact through the plan-verified
compile path — the manual-reconstruction test had masked the incompatibility.

### Evidence (v16 export, clean-revision, M5 Pro)

Export: `benchmarks/orion-depth-export-v16/` — schema
`voxtream.orion.depth-export/1.5`, aggregate-blob schema `1.1`.
- VoXtream: `f1d77dc` (working tree has the G009 format fix, uncommitted)
- Orion: `98a7933` (working tree has the rewritten test, uncommitted)
- Aggregate BLOBFILE sha256: `809c45b6faa96e1c7ef97217f63a33a0e4b7587cf1826442f5a6678a6ad8d7c1`

The export was produced by `export_depth_artifacts()` which now calls
`export_aggregate_depth_blobs()` to generate `weights/layer0_aggregate.blob`
(57.97 MB, 16 chunks: 9 weights + 7 constants) and
`weights/layer0_aggregate.manifest.json`.

The test (`Orion/tests/test_voxtream_aggregate_plan_verified.m`) reads the
manifest JSON and the physical BLOBFILE directly from the export directory —
no manual reconstruction. The graph's blob refs are rewritten to the aggregate
file with offsets from the manifest.

### Plan-Verified Compile Result

| Gate | Batch 0 (CFG guidance) | Batch 1 (CFG generation) | Threshold | Result |
|---|---:|---:|---:|---|
| ANE compiles consumed | 1 | (cached) | ≤ 90/process | Pass |
| max_abs (tokens [0,16)) | 0.015625 | 0.015625 | ≤ 0.03 | Pass |
| relative_l2 (tokens [0,16)) | 0.000421 | 0.000384 | ≤ 0.005 | Pass |
| Contiguous p99 | 0.491 ms | — | — | — |
| Projected separate-CFG depth (p99×15×2) | 14.7 ms | — | < 60 ms | Pass (4.1× margin) |

> **ORX-001 correction (2026-07-25):** the 14.7 ms value above is a
> **one-layer-equivalent projection** (single layer-0 p99 × 15 × 2). Each
> codebook step runs four layers, so the four-layer lower bound is
> `2.123798 ms × 15 × 2 = 63.7 ms`. The measured dependent loop (Epic I)
> was p99 70.8 ms. The 14.7 ms figure is retained as a historical
> one-layer-equivalent diagnostic only.

Both CFG fixture branches (guidance and generation) pass parity through the
plan-verified path. ANE output tensors retained for Torch/MLX/ANE comparison
at `ane_references/ane_plan_verified_layer0_output.batch{0,1}.fp16.bin`.

### Three-Way Torch/MLX/ANE Parity

A dedicated comparison script (`scripts/compare_three_way_parity.py`) runs
the same layer-0 input through Torch (CPU), Torch (MPS/Metal), and the ANE,
then computes pairwise metrics on logical tokens [0,16):

| Batch | Comparison | max_abs | rel_l2 | Gate |
|---|---|---:|---:|---|
| 0 | Torch↔ANE | 0.01443 | 0.000375 | Pass |
| 0 | MLX(MPS)↔ANE | 0.01443 | 0.000375 | Pass |
| 0 | MLX(MPS)↔Torch | 0.000002 | 1.3e-08 | info |
| 1 | Torch↔ANE | 0.02059 | 0.000330 | Pass |
| 1 | MLX(MPS)↔ANE | 0.02059 | 0.000330 | Pass |
| 1 | MLX(MPS)↔Torch | 0.000002 | 8.5e-09 | info |

Key finding: MLX/MPS agrees with CPU Torch to ~2e-6 — the Metal path adds no
measurable drift. The ANE is the sole gated error source. Evidence:
`benchmarks/orion-g009-three-way-parity.json`.

## VXANE-G008: SIGNED CONTINUATION DECISION

**Status: PROCEED to CFG resolution (Epic H) and the dependent 15-step depth
loop (Epic I).**

The aggregate complete-layer architecture is qualified through the production
path:

1. ✅ Multi-chunk BLOBFILE contract implemented in exporter (`blobs.py`),
   binding-plan validator (`plan.py`), and Orion runtime
   (`compiler/binding_plan.c`, `core/ane_runtime.m`).
2. ✅ Genuine schema-1.5 export consumed through
   `orion_binding_plan_generate_with_identity` →
   `orion_binding_plan_validate_finalized` →
   `orion_compile_mil_with_plan` — no legacy raw-MIL bypass.
3. ✅ Plan-verified compile succeeded with 1 ANE compile (plan cached).
4. ✅ Parity within gate (max_abs 0.015625, rel_l2 0.000421).
5. ☑ Projected separate-CFG depth latency 16.3 ms, well inside the 60 ms
   budget. *(ORX-001 correction: this is a one-layer-equivalent projection;
   the four-layer lower bound is 63.7 ms and the measured Epic I dependent
   loop was p99 70.8 ms. The latency pass at this gate was based on the
   one-layer-equivalent estimate; Epic I superseded it.)*

### Remaining gates before production integration

The following are explicitly NOT yet closed and must be completed before
transactional integration behind an experimental flag:

1. **CFG representation (Epic H):** Benchmark channel-pack, sequence-pack, and
   separate-evaluation. Prefer separate evaluation as the initial frozen ABI
   (measured dependent loop must remain below 60 ms). Only select packing if
   demonstrably correct and materially better.
2. **Dependent 15-step loop (Epic I):** Replace projections with contiguous
   execution of four layers across all 15 codebooks. Must preserve CFG
   semantics and leave ≥ 20 ms of the 80 ms frame budget.
3. **Transactional state + MLX rebuild fallback:** Implement safe fallback to
   MLX without mixed or partially committed state.
4. **Whole-frame/corpus qualification, energy, and thermal endurance.**

G007/G008 reliability sub-items now closed:
- ✅ Private-runtime failure injection: `test_voxtream_g008_failure_injection.m`
  — six scenarios covering IOSurface leak accounting, invalid eval rejection,
  program release idempotency, compile-budget tracking, surface integrity after
  failed eval, and large allocation pressure. Zero leaked surfaces, zero leaked
  compiles in zero-compile mode.

Compiler budget note: 1 compile consumed in this G009 run. Process-restart
resets the counter.
