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
