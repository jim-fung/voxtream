# ORX Decision 005

Date: 2026-07-26
Status: **proposed** — evidence correction and bounded redesign; no implementation or
ANE run has occurred under this record.
VoXtream revision and dirty state: `c5c685b` (working tree clean at record time).
Orion revision and dirty state: `99acc60` (working tree clean at record time).
Hardware and OS: Apple M5 Pro 48 GB; macOS Version 27.0 (Build 26A5378n),
darwin 27.0.0 arm64 (the failed artifacts' recorded platform).
Parent task: `ORX-207` — claimed sequence-packed 15-step complete depth-loop evidence.

## Question

Can the existing claimed `ORX-207` sequence-pack complete-loop evidence qualify the
production 15-token depth path or demonstrate that the 60 ms production depth budget
passes?

**No.** The Evidence Validator verdict is **FAIL-correctness / UNKNOWN**. The existing
p99 approximately 32 ms claim is only diagnostic fixed-input/layer-0-alias topology
timing — **not** a qualified dependent 15-token loop and **not** evidence that the
60 ms production depth budget passes.

## Measured bottleneck or failure

Failed artifacts:

- `benchmarks/orion-ane-seqpack-loop-evidence.json`
- `benchmarks/orion-ane-seqpack-loop-result.json`
- `/Users/dekal/tooling/Orion/tests/test_voxtream_seqpack_depth_loop_ane.m`

The artifacts report p99 `32.026193333333332 ms` over 30 samples, but that number is
invalid for the claimed production-loop gate:

1. `layer_programs[1..3] = layer_programs[0]`; the claimed four-layer path aliases
   layer 0 rather than executing four real layer programs.
2. Each of the 15 iterations reuses fixed `chain[0]`. It performs no audio-head
   projection, CFG combination, argmax/token sampling, audio-embedding lookup,
   prefix feedback, or production position progression.
3. Parity covers only layer-0 logical slots. Missing references leave `parity = true`,
   so absent references can still report a passing parity field.
4. Final norm is optional; when absent the test reads raw layer output. The seq32
   final-norm graph is evaluated on seq64 surfaces when it exists.
5. The native result declares 75 evaluations per sample when final norm exists
   (`15 × (4 + 1)`), not the claimed 60.
6. The evidence schema contains no raw step records and no validator-supported
   graph, finalized-plan, or weight identities/provenance.

This is a correctness/evidence failure, not a performance failure of a qualified
production loop. It withdraws the claimed ORX-207 completion and its p99≈32 ms
budget-pass interpretation. It neither retires Orion nor establishes that a real
separate-CFG loop misses or passes the 60 ms allocation.

## Hypothesis

**Exactly one budget-consuming hypothesis:** a **persistent worker plus
host-authoritative, stateless full-prefix recurrence using separate CFG as the first
correctness baseline** can execute one real four-layer, 15-token depth frame with
plan-verified programs while preserving the frozen semantics and producing MLX-
equivalent recurrence fixtures and ANE token/parity/finite/determinism results.

This is deliberately a correctness baseline, not a performance optimization. It
uses separate CFG only to establish an auditable production recurrence before any
packed ABI is reconsidered. It does **not** authorize seq-pack, a cache ABI, fusion,
or ANE-head offload as co-equal or follow-on budget-consuming hypotheses.

The normal PRD §6.3 dependent-loop optimization order is not being jumped. The
validator's stage-level evidence shows that the claimed loop never performed a
production recurrence at all, so items 1–7 cannot be evaluated truthfully yet. The
required correction is to establish the real baseline first. If that qualified
full-prefix baseline later misses performance, only then may a **new** bounded record
select sequence-packing after the baseline evidence establishes the causal and
positional comparison required by §6.3 item 3.

## Baseline requirements

The implementation and its compiler-free fixtures must prove all of the following
before any live-ANE execution is requested:

- Four distinct, real layer programs, each bound to its own production weights and
  finalized plan; no layer-0 aliasing or donor substitution.
- A required seq32 final norm, executed at its declared seq32 shape; no optional/raw
  final output and no seq32 graph on seq64 surfaces.
- At each active position `i`, a real full prefix containing `last_hidden`, `c0`, and
  the embeddings of previously sampled acoustic tokens; the active position advances
  according to the production schedule.
- Host-side `audio_head` projection, separate conditional/unconditional CFG,
  argmax, and sampling behavior at every codebook step, preserving the frozen CFG
  semantics.
- An `audio_embeddings [32800,1024]` feedback table used to insert each sampled token
  into the next prefix.
- All 15 dependent real tokens, not repeated fixed input surfaces or a synthetic
  chain.
- Protocol v2 with one persistent worker, while the host remains authoritative for
  state, position progression, transaction commit, and rollback.
- Production plan-verified compilation only:
  `orion_binding_plan_generate` → `validate_finalized` →
  `orion_compile_mil_with_plan`; generated finalized plans and graph/plan/weight
  identities must be recorded in validator-supported evidence.

## Correctness invariants

The hypothesis cannot weaken any of these frozen invariants:

1. **G009 thresholds:** `max_abs ≤ 0.03` and `rel_l2 ≤ 0.005` per layer;
   depth-loop `rel_l2 ≤ 0.01`; acoustic-token agreement `≥ 0.95`.
2. **Current model semantics:** the current checkpoint, four-layer depth decoder,
   and 15 dependent acoustic steps; Llama 3.2 scaled RoPE, GQA, CFG semantics, and
   sampling behavior.
3. **Plan-verified production path:** plan-derived input/output/allocation/weight
   binding with generated finalized plans.
4. **Reproducible export:** content-addressed checkpoint export and reproducible
   identities.
5. **No steady-state compilation:** no steady-state per-codebook compilation.
6. **Host-authoritative safety:** authoritative state remains outside the private
   runtime; failed transactions cannot commit, emit failed-frame audio, or advance
   committed position.
7. **MLX safety net:** MLX remains the correctness oracle and emergency fallback.
8. **Truthful placement:** hybrid placement is reported truthfully, never represented
   as a fully Orion frame.
9. **Bounded redesign:** this failure opens this bounded record; it does not archive
   or retire the Orion program.

Any proposal to weaken model semantics, the thresholds, production plan binding, or
transaction semantics requires a separate explicit decision and is not authorized by
this record.

## Implementation bound

Maximum implementation time: 3 working days before re-review. First complete the
compiler-free MLX recurrence proof and validator-supported full-recurrence fixtures.
Only if that gate passes may the Budget Gatekeeper approve one fresh-worker,
single-frame live-ANE baseline run. No timing campaign, parameter sweep, retry,
seq-pack compile, cache ABI, fusion, or head-offload experiment is in scope.

## Expected private compiles

5: four independently plan-verified production layer programs plus one required
plan-verified seq32 final-norm program, initialized once by the persistent worker and
reused for both separate-CFG branches and all 15 steps.

## Maximum private attempts

1 live-ANE single-frame baseline attempt, after compiler-free success and explicit
`voxtream-ane-budget-gatekeeper` approval. This record does not grant that approval.

## Command

Compiler-free proof first (exact test entry point to be supplied with the baseline
implementation; it must not initialize ANE or invoke an ANE compile):

```bash
cd /Users/dekal/tooling/voxtream && \
  python -m pytest tests/test_orion_full_prefix_recurrence.py -q
```

Only after the compiler-free gate passes and the Budget Gatekeeper approves the
predeclared live run, the implementation must supply a command that launches protocol
v2's persistent worker and records one complete real four-layer recurrence frame. The
command must declare the export identity, finalized-plan identities, graph identities,
weight-manifest identities, raw per-step records, and compile ledger before execution.

## Raw artifacts

Failure inputs retained for correction:

- `benchmarks/orion-ane-seqpack-loop-evidence.json`
- `benchmarks/orion-ane-seqpack-loop-result.json`
- `/Users/dekal/tooling/Orion/tests/test_voxtream_seqpack_depth_loop_ane.m`

Affected documentation/evidence requiring coordinated correction, explicitly **out of
scope for this record and not edited here**:

- `docs/orion-ane-backend-execution-prd.md` §2.1/§2.2/§9.2 references that describe
  the seq-pack loop as a pass or qualified measurement.
- The originating `ORX-207` acceptance/status row and any PRD §4.3 evidence-status
  table row that currently presents this evidence as Pass.
- `docs/orion-ane-experimental-readiness.md` and any acceptance/readiness claims that
  cite the p99≈32 ms evidence.
- The two failed JSON artifacts and the native test source above, which require new
  validator-supported schema/provenance and a real recurrence implementation.
- Matching Orion-side decision/evidence references under PRD §11; both repositories
  must use decision ID `ORX-005` for this correction.

## Numerical result

Not run. No new numerical claim is made. The prior layer-0-only parity values cannot
qualify full-recurrence correctness.

## Latency result

Not run. No performance claim is made. The reported p99≈32 ms is reclassified as
diagnostic fixed-input/layer-0-alias topology timing only, not a production budget
measurement.

## Energy/thermal result

Not run.

## Failure/resource result

Validator verdict: **FAIL-correctness / UNKNOWN** for the claimed complete-loop
evidence. Known baseline risks to resolve before live execution:

- The current per-frame subprocess model can recompile per frame; protocol v2 must
  retain one persistent worker and demonstrate no per-frame/per-codebook compilation.
- The multi-chunk donor-patch path is unproven for four independent production layer
  programs and cannot be used to hide layer aliasing.
- The export is missing the required `audio_embeddings [32800,1024]` feedback table.
- The current protocol v1 host/CLI contract is mismatched; v2 must be versioned and
  fail closed on mismatch.

A compiler-free failure of the cached-vs-full-prefix equivalence, fixture recurrence,
identity/provenance requirements, or any frozen invariant stops this record with
**blocked** or **failed-design** before ANE. During the single live attempt, any
missing real token trace, layer/plan/weight identity, parity/token/finite/determinism
failure, unexpected compilation, worker failure, or transaction-safety failure is an
abandonment result for this baseline design; no timing campaign follows.

## Observed compile count

0 under this record. The implementation has **not run ANE yet**.

## Success and abandonment criteria

**Success is staged and falsifiable:**

1. Before hardware, compiler-free MLX cached-vs-full-prefix equivalence and complete
   full-recurrence fixtures pass for all 15 dependent tokens, including active
   position progression, separate CFG, host audio-head/argmax, and
   `audio_embeddings [32800,1024]` feedback.
2. Then, and only with Budget Gatekeeper approval, one bounded single-frame ANE run
   executes the actual four-real-layer recurrence and passes every token agreement,
   G009 parity, finite-output, determinism, plan/graph/weight identity, raw-step
   provenance, no-unexpected-compile, and transaction gate.

**Abandonment is falsifiable:** failure of any compiler-free gate prevents ANE and
ends this baseline record without a hardware claim. After approval, failure of any
single-frame ANE correctness, provenance, resource, or safety gate ends this baseline
design; the p99 result may not be used as performance evidence. Only after a qualified
full-prefix baseline is correct may a performance miss open a later, separate bounded
sequence-pack candidate.

## Decision

**PROCEED with evidence correction and the one full-prefix separate-CFG correctness
baseline.** The existing seq-pack complete-loop pass claim is withdrawn pending
coordinated corrections. Orion continues; the rejected item is the unsupported
complete-loop evidence claim, not the program and not a silent retirement of any
architecture.

## Next task or redesign

Implement the compiler-free, host-authoritative stateless full-prefix recurrence
fixtures and protocol-v2 persistent-worker contract. Hand this record's 5-compile,
1-attempt live-ANE plan to `voxtream-ane-budget-gatekeeper` only after the
compiler-free success criterion is evidenced. If the qualified full-prefix baseline
later has a performance miss, file a new record before considering sequence-pack; do
not revive the present p99≈32 ms claim.
