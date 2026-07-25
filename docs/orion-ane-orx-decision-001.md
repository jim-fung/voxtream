# ORX Decision 001: Persist Orion Depth Program (Supersede Auto-Archive)

Date: 2026-07-25
Status: **pass** (policy decision, supersedes the auto-archive branch of
`orion-ane-final-decision.md` / `VXANE-M006`)

VoXtream revision: this commit + working tree
Orion revision: `4fc81bc` (clean) at decision time
Hardware and OS: Apple M5 Pro 48 GB, macOS (build recorded in evidence)
Parent task: ORX-000 (G009 qualified), Epic I depth-loop result
(`benchmarks/orion-ane-depth-loop-result.json`)

## Question

Does the Epic I depth-loop latency miss (measured p99 = 70.8 ms vs the 60 ms
depth allocation) terminate the Orion program, as the prior `VXANE-M006`
auto-archive policy held?

## Measured failure

The real dependent 15-step × 2-CFG-branch separate-evaluation depth loop
(`Orion/tests/test_voxtream_depth_loop_ane.m`) measured, over 30 samples on
M5 Pro:

- mean 61.3 ms, p50 60.9 ms, p95 62.3 ms, **p99 70.8 ms**, max 74.3 ms
- frame margin 9.2 ms (target ≥ 20 ms)
- per-iteration ANE eval mean 2.03 ms

Parity was correct (both CFG branches pass). The miss is **latency only**;
correctness, the G009 multi-chunk contract, the production plan-verified
compile path, and three-way Torch/MLX/ANE parity are all unaffected.

## Decision

**The latency miss does not terminate the Orion program.** This decision
supersedes, per the execution PRD (`docs/orion-ane-backend-execution-prd.md`
§2, "Authority and Supersession"):

- `VXANE-M006` as the automatic outcome of a failed productization gate.
- The archive branch in the research-integration PRD §6.2 and §14.
- The committed `docs/orion-ane-final-decision.md` ARCHIVE outcome **only as
  policy** — that document's preserved assets (G009 contract, binding-plan
  infra, weight patching, export pipeline, evidence) remain the durable
  foundation and are retained.

A failed gate now creates a bounded redesign record (PRD §6.2) rather than
silently archiving Orion. This is consistent with the governing product
direction: *make the Orion backend work; a failed performance experiment
rejects that design, not the Orion objective.*

## Hypothesis (next bounded redesign)

The separate-evaluation CFG ABI is unlikely to be the final performance ABI
without boundary elimination. The leading redesign candidate is
**channel-packed CFG** (PRD §6.3 ordering item 3), which halves ANE
evaluations and removes per-branch surface switching overhead. Fallback
candidates are sequence-packing (requiring a causal/positional isolation
proof) and four-layer program fusion.

## Correctness invariants (cannot regress)

- G009 multi-chunk BLOBFILE parity (max_abs ≤ 0.03, rel_l2 ≤ 0.005 per
  layer; depth-loop rel_l2 ≤ 0.01; acoustic token agreement ≥ 0.95).
- Production plan-verified compile path (`orion_binding_plan_generate` →
  `validate_finalized` → `orion_compile_mil_with_plan`).
- Zero steady-state compilations; compile budget safety threshold 90/process.
- Host-authoritative transaction state; no failed transaction emits audio or
  advances committed positions.

## Implementation bound

ORX-100 (CFG ABI) through ORX-307 (optimized loop) before re-measuring
against the 60 ms allocation. Compiler-only tests as the default inner loop.

## Expected private compiles

≤ 3 for the CFG packed-ABI graph identity; the loop reuses cached programs
via `orion_program_patch_weights`. Pre-declared per the compile-budget
protocol (PRD §12).

## Decision

**PROCEED.** The program continues at the Experimental delivery level. The
latency miss is recorded as the first bounded redesign driver
(channel-packing + boundary reduction), not a stop condition.

## Next task

ORX-001 (evidence correction) → ORX-003 (all-layer export) → ORX-100
(production CFG ABI).
