# VoXtream Orion / ANE Backend Execution PRD

**Status:** Active implementation charter

**Owner:** VoXtream Apple-native inference workstream

**Target hardware:** Apple Silicon macOS, initially the M5 Pro 48 GB development machine

**Primary repositories:** VoXtream and the sibling `/Users/dekal/tooling/Orion` checkout

**Last updated:** 2026-07-25

## 1. Purpose

This document turns the successful Orion depth-layer research into an execution
program whose objective is a production-grade Orion backend and, subsequently,
a predominantly ANE VoXtream streaming pipeline.

The governing product direction is:

> Make the Orion backend work. A failed performance experiment rejects that
> design, not the Orion objective.

This is an implementation charter, task backlog, and decision policy. It does
not duplicate the graph, tensor, ABI, safety, or measurement specifications in
`docs/orion-ane-research-integration-prd.md`. Those specifications remain
binding unless this document explicitly supersedes them.

## 2. Authority and Supersession

This PRD supersedes only the earlier policy that a failed performance or
product gate automatically archives Orion and returns engineering focus to
MLX. In particular, it supersedes:

- Section 2.2 language that treats a missed performance target as a project
  stop condition.
- The archive branch in Section 6.2 and Section 14.
- `VXANE-M006` as the automatic outcome of a failed productization gate.
- The two-outcome final position in Section 18.

The following requirements from the research PRD are not weakened:

- Numerical correctness and complete model math.
- Generated and finalized binding plans for every compiled program.
- Plan-derived input, output, allocation, and weight binding.
- Reproducible, content-addressed checkpoint export.
- A tested and versioned production CFG ABI.
- Transactional state and observable fallback.
- No steady-state per-codebook compilation.
- Compile-budget accounting and fail-closed capability checks.
- Checked IOSurface access and bounded native resource lifecycle.
- Clean cancellation and worker failure recovery.
- Provenance-complete benchmark evidence.
- MLX as the correctness oracle and emergency fallback.

A gate can block experimental or production enablement. It cannot silently
terminate the Orion program. A failed gate must create a bounded redesign
record unless the user explicitly changes the product direction.

## 3. Product Outcome

### 3.1 North star

Deliver a production-grade Orion depth backend, then move additional streaming
stages to ANE where measurements show useful whole-system benefit.

The desired steady state is:

- Orion executes the latency-critical depth path with persistent programs and
  surfaces.
- VoXtream owns model semantics, dependent-loop orchestration, sampling,
  authoritative state, and fallback policy.
- Orion owns graph compilation, binding plans, private-runtime execution,
  IOSurface safety, and native capability reporting.
- A crash or failure in private runtime code cannot corrupt the authoritative
  stream state.
- MLX remains available as an independent oracle and recovery backend.
- Backend placement is reported truthfully; a hybrid system is not described
  as all-ANE.

### 3.2 Delivery levels

| Level | Meaning | Required outcome |
|---|---|---|
| Research-ready | Native harness can run exact checkpoint fixtures | Reproducible plans, parity, raw timings, compile ledger |
| Experimental | VoXtream can select Orion explicitly for depth | Transactional worker, fallback, telemetry, capability guard |
| Production-grade | Orion depth is safe for sustained local use | Quality, failure, endurance, lifecycle, and compatibility gates pass |
| Predominantly ANE | Additional high-value stages run on Orion | Whole-stream placement and gains are measured and accurately reported |

Research continuation and product enablement are separate decisions. An
unresolved safety gate allows more isolated research but forbids application
enablement. An unresolved performance gate triggers redesign but does not
waive correctness or permit misleading release claims.

## 4. Current State

### 4.1 Qualified foundation

The following foundation is complete as of 2026-07-25:

- G009 multi-chunk BLOBFILE format is implemented with inline 64-byte chunk
  headers and aggregate schema `voxtream.orion.aggregate-blobs/1.1`.
- A real schema-1.5 VoXtream depth export can be consumed through
  `orion_binding_plan_generate_with_identity`, finalized-plan validation, and
  `orion_compile_mil_with_plan`.
- One complete layer compiles as one ANE program using one aggregate BLOBFILE.
- Layer-0 parity passes for both CFG fixtures at `max_abs = 0.015625` and
  `relative_l2 <= 0.000421`.
- Three-way Torch, MLX, and ANE evidence isolates the gated numerical drift to
  ANE FP16 execution; MLX and Torch agree to approximately `2e-6` max absolute
  error in the retained cases.
- Warm one-layer contiguous p99 is approximately `0.491-0.543 ms` on the
  target M5 Pro.
- Compiler-only tests do not consume private compiler budget.
- The empirical private compiler limit is approximately 119 compilations per
  process; the operational safety threshold is 90.
- `VXANE-G008` is signed to proceed to CFG and dependent-loop work.

The current VoXtream Orion package is still preflight/export infrastructure,
not a selectable execution backend. The dependent loop, transactional worker,
adapter, and whole-stream qualification remain to be implemented.

### 4.2 Corrected depth latency interpretation

The existing G009 decision report contains a non-binding projection that
undercounts the production depth loop:

```text
one_layer_p99 * 15_steps * 2_CFG_branches = 14.7-16.3 ms
```

Each codebook step executes four transformer layers, not one. The expression
above is a one-layer-equivalent estimate and must not be cited as the complete
depth-loop projection.

The aggregate diagnostic measured a contiguous four-layer plus final-norm p99
of `2.123798 ms`. The best available separate-CFG diagnostic projection is
therefore:

```text
2.123798 ms * 15_steps * 2_CFG_branches = 63.71394 ms
```

That optimistic value is already slightly above the 60 ms depth allocation and excludes
dependent-loop logits, guidance, sampling, embedding lookup, loop control, and
any avoidable host synchronization. It is still not a substitute for a real
dependent-loop measurement because the aggregate diagnostic did not run the
15 autoregressively dependent codebook steps.

Consequences:

- Existing `14.7-16.3 ms` projections are historical one-layer-equivalent
  diagnostics, not release evidence.
- A real dependent 15-step runner is the next source of truth.
- Separate evaluation remains the correctness control but is unlikely to be
  the final performance ABI without additional boundary elimination.
- CFG packing, persistent surfaces, and reduced host readback are critical-path
  work.
- The 60 ms allocation is a design target. Missing it creates optimization and
  redesign work; it does not archive Orion.

### 4.3 Evidence status

| Area | State | Next proof |
|---|---|---|
| Complete layer math | Qualified for layer 0 | Preserve across all layer identities |
| Aggregate BLOBFILE | Qualified through production plan path | Validate all four layer aggregates |
| CFG semantics | Two separate fixture evaluations only | Select and freeze production ABI |
| Four-layer chain | Diagnostic stateless run | Production-plan dependent execution |
| Dependent 15-step loop | Measured (seq-pack p99=40.5ms, ORX-207 PASS); parity deferred to ORX-205 |
| Private-runtime failure | Leak accounting PASS (ORX-402, 4 lifecycle paths) | Crash/hang watchdog and transaction matrix on real worker |
| Transactional fallback | Design only | MLX rebuild from authoritative state |
| VoXtream adapter | Fail-closed probe + compatibility matrix PASS (ORX-508) | Orion depth adapter end-to-end frame (ORX-502) |
| Whole stream | Not measured | Corpus, playback, energy, thermal, endurance |

## 5. Execution Principles

### 5.1 Model semantics are fixed until measured otherwise

The initial backend must preserve the current checkpoint, four-layer depth
decoder, 15 dependent acoustic steps, Llama 3.2 scaled RoPE, GQA, CFG semantics,
and sampling behavior. Compiler representation can change freely if observable
semantics remain within the approved numerical and quality gates.

Model co-design, retraining, distillation, or changed CFG semantics require a
separate explicit decision after the exact model path has been characterized.
They are redesign options, not silent optimizations.

### 5.2 Optimize boundaries before isolated kernels

The useful unit is the complete depth transaction for one audio frame. The
program should minimize:

- ANE evaluations.
- Host-to-surface and surface-to-host copies.
- Surface lock/unlock cycles.
- Readbacks between transformer layers.
- Readbacks before token selection where a safe alternative exists.
- Program switches and cache lookups.
- Python/native and process boundaries in the inner loop.

An isolated kernel win does not count if whole-loop p99, energy, or robustness
does not improve.

### 5.3 Keep state authoritative outside private runtime

Authoritative logical positions, sampled codebook tokens, frame identity, and
the minimum state needed to rebuild execution remain in VoXtream-owned memory.
ANE surfaces are staged execution state. A transaction commits only after all
required work for its defined boundary succeeds.

### 5.4 Isolate private runtime risk

The target integration uses a native Orion worker process with a narrow,
versioned protocol. The worker owns compiled programs and IOSurfaces. VoXtream
owns request state and can replace the worker when it crashes, hangs, becomes
incompatible, or approaches compile-budget limits.

### 5.5 Spend private compiler budget deliberately

Every hardware experiment must declare expected compile count, process
starting count, maximum attempts, evidence output, and stop condition before it
runs. Use compiler-only tests for graph and plan errors. Restart the worker
before the safety threshold instead of probing until failure.

## 6. Persistence and Redesign Policy

### 6.1 Gate outcomes

Every gate has one of five outcomes:

| Outcome | Meaning | Required action |
|---|---|---|
| Pass | Acceptance criteria are met | Advance and retain evidence |
| Fail-correctness | Math, ABI, state, or quality is wrong | Block enablement; fix before performance work relies on it |
| Fail-safety | Failure can corrupt state or process lifecycle | Block integration; continue only in isolated harnesses |
| Fail-performance | Correct path misses latency or energy target | Open bounded redesign record and continue Orion work |
| Unknown | Evidence is absent or provenance-invalid | Treat as not passed; collect valid evidence |

### 6.2 Bounded redesign record

A performance or architectural failure creates a record containing:

- Failed task and exact qualified artifact.
- Root-cause evidence, including stage-level timing or compiler diagnostics.
- One falsifiable redesign hypothesis.
- Expected latency, energy, memory, or reliability delta.
- Files and repository ownership.
- Maximum implementation time and private compile attempts.
- Correctness invariants that cannot regress.
- Success and abandonment criteria for that design only.
- Result, raw evidence links, and next candidate.

Only one primary redesign hypothesis should consume private compile budget at a
time. Compiler-only candidates can proceed in parallel.

### 6.3 Redesign order

When the dependent loop misses budget, investigate in this order unless stage
evidence points elsewhere:

1. Remove intermediate readback, repacking, allocation, and synchronization.
2. Keep surfaces and programs resident across layers, CFG branches, steps, and
   frames where state rules permit.
3. Replace separate CFG evaluations with a proven packed ABI.
4. Fuse more of the four-layer path into fewer ANE evaluations.
5. Move guidance, logits, sampling, or embedding operations across the backend
   boundary when Orion support and transactional semantics permit.
6. Specialize fixed shapes, constants, and program variants without introducing
   steady-state compilation.
7. Evaluate representation or model co-design only through an explicit quality
   and retraining decision.

### 6.4 Program retirement

No numeric miss automatically retires Orion. A specific architecture is
retired when its bounded redesign criteria fail and the evidence is recorded.
The broader Orion objective changes only by explicit user decision or a
documented hardware/compiler impossibility that rules out the required
semantics across the considered design classes.

## 7. Target Architecture

```mermaid
flowchart LR
    Generator[VoXtream generator] --> State[Host-authoritative frame state]
    State --> Adapter[Backend-neutral depth adapter]
    Adapter --> Worker[Isolated Orion worker]
    Worker --> Cache[Plan and program cache]
    Worker --> Surfaces[Persistent checked IOSurfaces]
    Surfaces --> ANE[ANE depth execution]
    ANE --> Surfaces
    Worker --> Adapter
    Adapter --> Commit{Transaction valid?}
    Commit -->|yes| State
    Commit -->|no| Rebuild[MLX state rebuild]
    Rebuild --> State
    State --> Mimi[MLX or future Orion Mimi]
```

The first production transaction boundary is one complete depth frame: all 15
dependent acoustic tokens for both CFG branches. Smaller internal step commits
may be used for diagnostics, but an audio frame cannot be emitted from partially
committed mixed-backend state.

## 8. Workstreams and Task Backlog

Backlog notation:

- `[x]` means the prerequisite is already evidenced.
- `[ ]` means work remains.
- P0 blocks the next meaningful backend milestone.
- P1 is required for experimental or production qualification.
- P2 expands coverage or improves maintainability.

### Workstream 0: Evidence Correction and Baseline

| Done | ID | Pri | Task | Dependencies | Acceptance |
|---|---|---|---|---|---|
| [x] | `ORX-000` | P0 | Qualify G009 production multi-chunk path | None | Real schema-1.5 export compiles through finalized generated plan and passes parity |
| [x] | `ORX-001` | P0 | Correct depth projection in decision evidence | ORX-000 | G008 report labels old values one-layer-equivalent and records four-layer lower bound |
| [x] | `ORX-002` | P0 | Fix projection formulas in native tests | ORX-001 | No test reports a complete-loop projection from one-layer or mean-layer p99 |
| [x] | `ORX-003` | P0 | Freeze qualified all-layer export | ORX-000 | Four aggregate layer blobs and final norm are validated, hashed, and plan-consumable |
| [x] | `ORX-004` | P1 | Add loop evidence schema | ORX-003 | Schema records every layer, step, branch, host stage, raw sample, plan, and fallback status |
| [x] | `ORX-005` | P1 | Capture new MLX comparison baseline | ORX-004 | Same machine, corpus, power, thermal, quantization, and provenance fields are available |

`ORX-001` and `ORX-002` are documentation/test corrections. They do not revoke
G009 layer correctness or multi-chunk qualification.

### Workstream 1: Production CFG ABI

| Done | ID | Pri | Task | Dependencies | Acceptance |
|---|---|---|---|---|---|
| [x] | `ORX-100` | P0 | Build separate-evaluation CFG oracle | ORX-003 | Both branches execute all four layers with distinct identity fixtures and match independent references |
| [x] | `ORX-101` | P0 | Measure separate-eval whole-step cost | ORX-100 | Contiguous four-layer plus norm distributions include packing, eval, synchronization, and readback |
| [ ] | `ORX-102` | P0 | Implement channel-packed candidate | ORX-100 | Branches remain isolated and plan validation covers reversible layout |
| [x] | `ORX-103` | P1 | Implement sequence-packed candidate | ORX-100 | Causal mask and position proof shows no cross-branch attention |
| [ ] | `ORX-104` | P0 | Benchmark candidates end to end | ORX-101-ORX-103 | Raw p50/p95/p99/max include host conversion and use matched fixtures |
| [x] | `ORX-105` | P0 | Freeze CFG ABI version | ORX-104 | Selected ABI is correct, fastest among qualified candidates, generated in plans, and documented |
| [x] | `ORX-106` | P1 | Add ABI permutation and contamination tests | ORX-105 | Swapped names, branches, positions, offsets, and partial writes fail deterministically |

Separate evaluation is the correctness control, not a presumed final choice.
Channel packing is the leading optimization candidate because separate CFG is
already projected near or above the complete depth allocation. Sequence
packing is selected only if causal and positional isolation is proven.

### Workstream 2: Real Dependent Depth Loop

| Done | ID | Pri | Task | Dependencies | Acceptance |
|---|---|---|---|---|---|
| [x] | `ORX-200` | P0 | Specify one-frame transaction | ORX-004, ORX-105 | Inputs, staged outputs, authoritative fields, commit point, and failure boundaries are explicit |
| [x] | `ORX-201` | P0 | Load all four layer programs and final norm | ORX-003, ORX-200 | Layer identities cannot alias weights and no steady-state compile occurs |
| [x] | `ORX-202` | P0 | Implement 15 dependent codebook steps | ORX-201 | Exactly 15 steps consume each prior sampled token with production position semantics |
| [x] | `ORX-203` | P0 | Implement production guidance and logits | ORX-105, ORX-202 | Guidance, acoustic heads, and branch ordering match the reference |
| [x] | `ORX-204` | P0 | Implement deterministic sampling mode | ORX-203 | Token selection is reproducible across Torch, MLX, and Orion harnesses |
| [x] | `ORX-205` | P0 | Add per-layer/per-step parity trace | ORX-204 | A mismatch identifies frame, branch, step, layer, hidden, logits, and token |
| [x] | `ORX-206` | P0 | Run complete-loop numerical gate | ORX-205 | Hidden, logit, token, and finite-value gates pass on retained raw tensors |
| [x] | `ORX-207` | P0 | Measure contiguous complete-loop latency | ORX-206 | Measured p50/p95/p99/max replace every projection and include all host work |
| [ ] | `ORX-208` | P1 | Measure complete-loop energy and memory | ORX-207 | Matched MLX/Orion runs report energy proxy, allocations, and plateau behavior |

The loop benchmark must execute the production dependency chain. Precomputed
inputs for 15 independent steps do not satisfy `ORX-202` or `ORX-207`.

### Workstream 3: Boundary and Evaluation Reduction

This workstream starts as soon as `ORX-207` identifies the dominant costs. It
is expected work, not merely a contingency.

| Done | ID | Pri | Task | Dependencies | Acceptance |
|---|---|---|---|---|---|
| [x] | `ORX-300` | P0 | Keep layer surfaces resident | ORX-207 | No host readback/repack occurs between consecutive transformer layers |
| [x] | `ORX-301` | P0 | Reuse surfaces across codebook steps | ORX-300 | Reuse preserves dependency semantics and removes steady-state allocation |
| [x] | `ORX-302` | P0 | Reuse programs across frames and requests | ORX-201 | The harness reuses only exact-identity programs and warm generation compiles zero programs |
| [x] | `ORX-303` | P0 | Apply selected packed CFG ABI | ORX-105, ORX-301 | Qualified branches execute with fewer evaluations than separate CFG |
| [ ] | `ORX-304` | P1 | Evaluate four-layer program fusion | ORX-003, ORX-207 | Bounded probe reports feasibility, parity, compile count, and contiguous cost |
| [ ] | `ORX-305` | P1 | Evaluate on-device final norm and heads | ORX-203, ORX-207 | Boundary move is correct and reduces measured host/readback cost |
| [ ] | `ORX-306` | P1 | Evaluate guidance/sampling boundary | ORX-305 | Candidate preserves deterministic tokens and transactional recovery |
| [x] | `ORX-307` | P0 | Re-run optimized dependent loop | ORX-300-ORX-303; accepted ORX-304-ORX-306 candidates | Qualified raw evidence identifies achieved budget and remaining bottleneck |

`ORX-304` through `ORX-306` require separate bounded redesign records before
private hardware compilation. Unsupported operations or unsafe state ownership
are valid reasons to reject an individual candidate.

### Workstream 4: Runtime Safety and Worker Lifecycle

| Done | ID | Pri | Task | Dependencies | Acceptance |
|---|---|---|---|---|---|
| [x] | `ORX-400` | P0 | Finalize Orion runtime error taxonomy | ORX-201 | Every native failure maps to retry, worker replacement, MLX recovery, or request failure |
| [x] | `ORX-401` | P0 | Add real private-eval failure injection | ORX-400 | Failures before, during, and after eval are observable and reproducible |
| [x] | `ORX-402` | P0 | Add IOSurface/resource leak accounting | ORX-401 | Success, failure, cancellation, and worker death return to a measured resource baseline |
| [x] | `ORX-403` | P0 | Implement host-authoritative transaction state | ORX-200 | Failed ANE work cannot mutate committed positions, tokens, or emitted frame state |
| [ ] | `ORX-404` | P0 | Implement MLX rebuild continuation | ORX-403 | Continuation matches a clean MLX run from the same logical state |
| [ ] | `ORX-405` | P0 | Build versioned native worker protocol | ORX-400, ORX-403 | Requests, ownership, telemetry, cancellation, and protocol errors are unambiguous |
| [x] | `ORX-406` | P0 | Add worker crash/hang watchdog | ORX-405 | Main process remains responsive and replaces or disables a failed worker within a bound |
| [ ] | `ORX-407` | P0 | Implement program cache identity | ORX-003, ORX-405 | Revision, graph, plan, weights, OS, hardware, and config changes prevent stale reuse |
| [x] | `ORX-408` | P0 | Implement compile-budget ledger | ORX-407 | Planned, cached, successful, failed, and remaining compiles are visible; threshold fails closed |
| [x] | `ORX-409` | P1 | Add worker rotation policy | ORX-406-ORX-408 | Worker replacement near threshold preserves authoritative request state |
| [x] | `ORX-410` | P0 | Run exhaustive transaction failure matrix | ORX-401-ORX-409 | Every layer, step, branch, cancellation, and process-death case recovers or fails explicitly |

### Workstream 5: VoXtream Integration

| Done | ID | Pri | Task | Dependencies | Acceptance |
|---|---|---|---|---|---|
| [x] | `ORX-500` | P0 | Define backend-neutral depth protocol | ORX-200 | Generator contract has no IOSurface or private-runtime types |
| [x] | `ORX-501` | P0 | Add fail-closed capability probe | ORX-405, ORX-407 | Unsupported OS, hardware, runtime, plan, or cache identity returns a specific reason |
| [ ] | `ORX-502` | P0 | Implement Orion depth adapter | ORX-307, ORX-404-ORX-405, ORX-500 | Generator can execute a complete frame through the worker |
| [x] | `ORX-503` | P0 | Add explicit backend selection | ORX-501-ORX-502 | Default remains unchanged; Orion requires deliberate selection during experimental stage |
| [x] | `ORX-504` | P0 | Expose placement and fallback telemetry | ORX-502 | Every request reports requested, active, failed, and recovery backends |
| [x] | `ORX-505` | P1 | Integrate cancellation and close | ORX-406, ORX-502 | Repeated cancellation cannot deadlock, leak, or contaminate the next request |
| [x] | `ORX-506` | P1 | Preserve single-stream serialization | ORX-502 | Concurrent callers cannot enter mutable worker state simultaneously |
| [ ] | `ORX-507` | P0 | Add adapter parity tests | ORX-502-ORX-506 | Adapter output matches direct harness evidence and forced fallback matches MLX |
| [x] | `ORX-508` | P0 | Define tested compatibility matrix | ORX-501, ORX-507 | Supported chip and macOS builds are explicit; unknown combinations fail closed |

### Workstream 6: Whole-Stream Qualification

| Done | ID | Pri | Task | Dependencies | Acceptance |
|---|---|---|---|---|---|
| [ ] | `ORX-600` | P0 | Run deterministic whole-frame comparison | ORX-507 | Hidden states, tokens, audio validity, timings, and fallback state are recorded |
| [ ] | `ORX-601` | P0 | Run canonical corpus benchmark | ORX-600 | Matched provenance-complete MLX and Orion results include raw frame samples |
| [ ] | `ORX-602` | P1 | Run 60-second generation endurance | ORX-601 | No hidden fallback, invalid token, state drift, deadline miss, deadlock, or unbounded growth |
| [ ] | `ORX-603` | P1 | Run 10-minute playback endurance | ORX-602 | Playback underruns, thermal samples, power conditions, and frame distributions are valid |
| [ ] | `ORX-604` | P1 | Run 100-request lifecycle test | ORX-602 | Memory and native resources plateau across success, fallback, and cancellation |
| [ ] | `ORX-605` | P1 | Run objective quality corpus | ORX-601 | Intelligibility, speaker similarity, rate control, and audio validity meet approved tolerances |
| [ ] | `ORX-606` | P1 | Run blinded listening set | ORX-605 | No systematic Orion-specific artifact is accepted without a recorded decision |
| [ ] | `ORX-607` | P1 | Compare energy and thermal behavior | ORX-603 | Matched warm/cool runs report usable samples and uncertainty |
| [x] | `ORX-608` | P0 | Issue experimental-readiness decision | ORX-410, ORX-600-ORX-607 | Every critical gate is pass, fail, or blocked; no unknown is presented as pass |
| [ ] | `ORX-609` | P0 | Issue production-grade decision | ORX-508, ORX-608 | Release level and remaining restrictions are explicit and evidence-linked |

A performance miss in `ORX-601`, `ORX-603`, or `ORX-607` does not waive the
result and does not end the program. It creates the next redesign record using
the whole-stream stage evidence.

### Workstream 7: Predominantly ANE Expansion

Expansion begins after the Orion depth adapter is stable enough that placement
and recovery infrastructure can be reused. Each component requires its own
shape, cache, quality, and whole-stream evidence.

| Done | ID | Pri | Task | Dependencies | Acceptance |
|---|---|---|---|---|---|
| [ ] | `ORX-700` | P2 | Profile residual whole-frame stages | ORX-601 | Ranked stage report identifies latency, energy, transfer, and state costs |
| [ ] | `ORX-701` | P2 | Write temporal-transformer feasibility addendum | ORX-700 | Fixed shapes, sink attention, KV/cache rebuild, and transaction boundaries are specified |
| [ ] | `ORX-702` | P2 | Implement temporal Orion spike | ORX-701 | One-step and cache-boundary parity pass with plan-verified execution |
| [ ] | `ORX-703` | P2 | Integrate transactional temporal backend | ORX-702 | Failure rebuilds from host-authoritative temporal state without stream corruption |
| [ ] | `ORX-704` | P2 | Write Mimi decoder feasibility addendum | ORX-700 | Streaming state, convolution/recurrent operations, and transfer costs are characterized |
| [ ] | `ORX-705` | P2 | Implement highest-value Mimi Orion slice | ORX-704 | Slice improves whole-frame measurement and preserves waveform quality |
| [ ] | `ORX-706` | P2 | Assess phone-transformer startup path | ORX-700 | Startup benefit is measured separately from steady-state frame latency |
| [ ] | `ORX-707` | P2 | Consolidate cross-component worker lifecycle | ORX-703, ORX-705 | Programs, surfaces, compile ledger, cancellation, and fallback share one coherent runtime |
| [ ] | `ORX-708` | P2 | Requalify predominantly ANE stream | ORX-703-ORX-707 | Placement, p99, energy, quality, endurance, and fallback are reported end to end |

The ordering after profiling is not fixed. Temporal is the expected next target
because it runs every audio frame, while the phone transformer primarily affects
startup and Mimi has a distinct streaming architecture. Measurements may change
that ordering.

## 9. Milestones

| Milestone | Required tasks | Exit artifact |
|---|---|---|
| M0: Honest baseline | ORX-001-ORX-005 | Corrected decision and comparable baseline |
| M1: Frozen CFG | ORX-100-ORX-106 | Versioned production CFG ABI report |
| M2: Real loop | ORX-200-ORX-208 | Dependent-loop parity and measured latency record |
| M3: Optimized loop | ORX-300-ORX-307 | Boundary-reduced depth evidence or next redesign record |
| M4: Safe runtime | ORX-400-ORX-410 | Transaction and worker failure report |
| M5: Experimental backend | M4, ORX-500-ORX-508 | Selectable Orion depth adapter and compatibility matrix |
| M6: Production-grade depth | ORX-600-ORX-609 | Signed release-level decision |
| M7: Predominantly ANE | ORX-700-ORX-708 | Cross-component whole-stream qualification |

The immediate critical path is:

```text
ORX-001 -> ORX-002 -> ORX-003 -> ORX-100 -> ORX-105
-> ORX-200 -> ORX-207 -> ORX-300 -> ORX-307
-> ORX-403 -> ORX-404 -> ORX-405 -> ORX-410 -> ORX-502
-> ORX-600 -> ORX-608
```

Compiler-only CFG and loop work can proceed in parallel with evidence-schema
and host-state design. Private hardware probes remain serialized through the
compile-budget ledger.

## 10. Acceptance Gates

### 10.1 Correctness gate

The research PRD numerical thresholds remain the initial source of truth. In
addition, complete-loop qualification requires:

- All 15 dependent tokens are generated in order.
- CFG branches are neither swapped nor cross-contaminated.
- Every layer and step produces finite output.
- Deterministic token agreement is reported at every step.
- ANE error is separated from FP16 export and MLX/Torch differences.
- Any changed tolerance is approved before release and backed by raw
  distributions plus listening evidence.

### 10.2 Runtime gate

- Steady-state generation performs zero private compilations.
- All compiled programs have generated, finalized, identity-bound plans.
- Runtime binding is by plan name and checked allocation, never duplicated
  manual order.
- The main process survives worker crash and hang scenarios.
- No failed transaction emits audio or advances authoritative state.
- MLX continuation matches clean reconstruction from the same state.
- Fallback is visible and disqualifies a no-fallback benchmark case.
- Resource counts return to baseline after success, failure, and cancellation.

### 10.3 Performance gate

Targets remain:

- 80 ms audio-frame cadence.
- Leave at least 20 ms per frame for non-depth work, implying a 60 ms depth
  allocation for the release gate.
- Production whole-frame p99 improvement of at least 15% versus the matched MLX
  baseline, or at least 25% lower energy with p99 regression no worse than 5%.

These targets control release level, not research continuation. Reports must
show measured values even when they miss targets. A redesigned path is judged
against the same matched baseline unless a decision record explicitly updates
the product target.

### 10.4 Compatibility gate

- Supported chip and macOS build combinations are enumerated.
- Unknown combinations fail closed by default.
- Private API use is explicit in CLI and documentation.
- Cached programs cannot cross OS build, hardware, graph, plan, or weight
  identity changes.
- A clean checkout can build the worker and run compiler-only qualification.

## 11. Cross-Repository Ownership

| Deliverable | VoXtream | Orion |
|---|---|---|
| Checkpoint interpretation and export | Own | Consume manifest |
| Reference hidden/logit/token fixtures | Own | Consume fixtures |
| Dependent 15-step orchestration | Own | Expose efficient calls |
| CFG semantic contract | Own jointly | Own physical graph/plan representation jointly |
| Graph/compiler and ANE passes | Review model math | Own |
| Binding-plan generation/finalization | Validate and consume | Own |
| Checked IOSurface lifecycle | Consume through worker | Own |
| Private compile/eval and native counters | Invoke | Own |
| Program cache and native compile ledger | Provide identity inputs | Own implementation and telemetry |
| Host-authoritative transaction state | Own | Report commit/failure boundary |
| MLX fallback/rebuild | Own | Provide deterministic failure status |
| Worker protocol | Own jointly | Own native endpoint |
| Whole-stream benchmark and quality | Own | Provide native stage telemetry |
| OS/private-runtime capability matrix | Consume and guard | Own runtime details |

Changes spanning both repositories need matching decision/evidence identifiers.
A VoXtream benchmark cannot qualify an Orion binary whose revision, dirty state,
or build flags are unknown.

## 12. Compile-Budget Protocol

Before every ANE test process:

1. Run compiler-only validation.
2. Record VoXtream and Orion revisions and dirty state.
3. Record the expected number of fresh graph identities.
4. Set a maximum private compile count for the run.
5. Confirm the process starts below the operational threshold.
6. Prefer cached plans/programs when the complete identity matches.
7. Stop immediately on unexpected repeated compilation.
8. Persist successful, failed, cached, and remaining counts in evidence.
9. Replace the worker before count 90 rather than testing the empirical limit.

Native hardware tests must not be added to `test-compiler`. Full Orion test
runs consume private compile budget and must be invoked deliberately.

## 13. Evidence and Deliverables

Every milestone result must include:

- Schema and run identifier.
- UTC timestamp.
- VoXtream and Orion revisions plus dirty state.
- Hardware, memory, macOS version/build, power mode, and thermal observations.
- Checkpoint, export, graph, plan, and worker protocol hashes.
- Exact command and environment configuration.
- Compile counts and cache hit/miss status.
- CFG ABI and logical/physical shape identity.
- Raw per-layer, per-step, per-frame, and host-stage timing samples as relevant.
- Numerical summaries linked to retained tensors.
- Failure, fallback, transaction, and resource counters.
- Energy, thermal, playback, and quality data where required by the tier.
- A qualification label: diagnostic, research-qualified, experimental-qualified,
  or production-qualified.

Required durable documents and artifacts are:

- This execution PRD.
- Corrected G008/G009 timing interpretation.
- Versioned CFG ABI decision.
- Dependent-loop numerical and timing report.
- One record per failed and successful redesign.
- Worker protocol and cache identity specification.
- Private-runtime failure and leak report.
- Transactional fallback report.
- Whole-stream corpus and endurance evidence.
- Compatibility matrix.
- Experimental and production readiness decisions.
- Expansion addenda for every additional ANE component.

Large checkpoint-derived blobs and debug dumps should remain outside Git or in
an explicitly managed artifact store. Committed evidence should use portable
paths and content hashes rather than workstation-only absolute paths.

## 14. Verification Commands

### 14.1 VoXtream portable checks

```bash
.venv/bin/python -m pytest tests --ignore=tests/test_run_output_regression.py -q
.venv/bin/python -m compileall -q voxtream tests
git diff --check
```

### 14.2 Orion compiler-only checks

```bash
make -C /Users/dekal/tooling/Orion test-compiler
```

This command is the default inner loop for graph IR, compiler passes, ANE
validation, and plan tests because it does not consume private ANE compile
budget.

### 14.3 Orion build

```bash
make -C /Users/dekal/tooling/Orion
```

### 14.4 Full native checks

```bash
make -C /Users/dekal/tooling/Orion test
```

Run the full native suite only when its expected private compile count is known
and recorded. VoXtream-specific ANE runners must print the process compile count
before and after the test.

### 14.5 Evidence validation

```bash
.venv/bin/python -m voxtream.benchmark validate-orion-evidence <result.json>
```

The validator must evolve with the dependent-loop and whole-stream schemas. A
schema-valid diagnostic artifact is not automatically qualified evidence.

### 14.6 Endurance

```bash
.venv/bin/python -m voxtream.benchmark endurance --duration 60 <backend-options>
```

Exact backend, model, prompt, power, and output arguments belong in each run's
evidence record. A qualifying run must contain usable thermal samples, zero
hidden fallback, and the required provenance.

## 15. Decision Record Template

```markdown
# ORX Decision <ID>

Date:
Status: proposed / running / pass / failed-design / blocked
VoXtream revision and dirty state:
Orion revision and dirty state:
Hardware and OS:
Parent task:
Question:
Measured bottleneck or failure:
Hypothesis:
Correctness invariants:
Implementation bound:
Expected private compiles:
Maximum private attempts:
Command:
Raw artifacts:
Numerical result:
Latency result:
Energy/thermal result:
Failure/resource result:
Observed compile count:
Decision:
Next task or redesign:
```

## 16. Definition of Done

### 16.1 Orion depth backend

The depth backend is production-grade when:

- The real four-layer, 15-step, production-CFG loop passes numerical and token
  gates on the fixed corpus.
- It uses generated finalized plans, checked surfaces, stable cache identity,
  and zero steady-state compilation.
- Persistent execution removes unnecessary inter-layer and inter-step host
  boundaries.
- The isolated worker survives the required failure, cancellation, restart,
  and compile-budget scenarios.
- MLX can rebuild from authoritative state without mixed output.
- The adapter passes whole-frame quality, lifecycle, compatibility, and
  endurance qualification.
- It passes the performance or energy release gate in Section 10.3 against a
  matched MLX baseline.

A backend that misses that release gate remains research-ready or experimental
as permitted by its other gates. It does not become production-grade through a
waiver; the miss creates an active evidence-backed redesign record.

### 16.2 Predominantly ANE pipeline

The broader objective is done when:

- Depth and the selected additional high-value streaming components execute on
  Orion in normal operation.
- Remaining CPU/MLX/MPS placement is explicit and justified by measurement,
  supportability, or quality.
- Cross-component worker state, cache identity, fallback, and cancellation are
  coherent.
- Whole-stream latency, energy, thermal, audio quality, and playback behavior
  are qualified on the supported matrix.
- Documentation never claims all-ANE execution unless every material inference
  stage is actually placed and measured there.

The program is intentionally persistent: correctness and safety determine what
may run, evidence determines what may ship, and performance failures determine
which Orion design is attempted next.
