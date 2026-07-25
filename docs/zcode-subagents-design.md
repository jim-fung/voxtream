# VoXtream / Orion — ZCode Sub-Agent Set Design

**Status:** Design spec — agents installed at `/Users/dekal/.zcode/agents/voxtream-*.md`
**Scope:** Tailored to `docs/orion-ane-backend-execution-prd.md` (the execution charter) and the `AGENTS.md` hindsight discipline.
**Last updated:** 2026-07-25

## 1. Purpose

This document specifies a set of high-value ZCode sub agents designed specifically
for the VoXtream/Orion execution program. Each agent exists to enforce a specific
class of discipline that the execution PRD imposes and that is expensive to
recover from once violated.

The design is grounded in the PRD's actual pressure points, not in generic
"helper agent" archetypes:

- **Compile budget is finite and silent.** §5.5, §12. Empirical limit ~119
  compilations per process; operational threshold 90; 8 of 10 bounded diagnostic
  attempts already consumed as of 2026-07-25. Repeatedly running `make test`
  burns private compiler budget with no audible warning.
- **Evidence honesty is load-bearing.** §4.2, §10, §13. The prior program
  archived itself because a one-layer-equivalent projection was cited as a
  complete-loop projection. A schema-valid diagnostic is explicitly *not*
  qualified evidence (§14.5).
- **Failure must not terminate the program.** §6.1–§6.4. A miss opens a bounded
  redesign record with a prescribed structure; it does not archive Orion. This
  is the PRD's signature mechanism and it is hard to do consistently by hand.
- **Two repositories share a hard ABI.** §11. `OrionBindingPlanWeight.{offset,path}`
  in Orion must match `OrionBinding.{chunk_offset,blob_path}` in VoXtream and
  the 64-byte chunk-header layout in `blobs.py`.
- **The critical path is long and explicit.** §8, §9. ~70 `ORX-*` tasks (8
  workstreams, 69 IDs), 8 milestones, one serialized critical chain. The
  `[x]`/`[ ]` backlog marks must stay gated by real evidence.
- **Transactional isolation is the safety spine.** §5.3, §5.4, §7, §10.2. The
  authoritative frame state lives in VoXtream-owned memory; a failed ANE
  transaction must never emit audio or advance state; MLX continuation must match
  clean reconstruction; resource counts must return to baseline after
  success/failure/cancellation. Workstream 4 (`ORX-400`–`410`) is the largest
  workstream and the one most likely to regress silently without a guard.
- **Hindsight discipline is easy to skip under pressure.** `AGENTS.md` recall /
  reflect / retain. Skipping it is precisely how stale projections get re-cited.

## 2. Design Principles

1. **Every agent maps to named PRD sections.** No agent exists without a §cite.
2. **Agents fail closed.** Missing provenance, unknown dirty state, absent
   compile counts, or an Unknown gate outcome blocks progress rather than
   proceeding with a default.
3. **One budget-consuming hypothesis at a time.** Per §6.2, only one redesign
   candidate may spend private compile budget concurrently; compiler-only work
   may parallelize.
4. **No agent marks work done.** Completion is gated by the Evidence Validator
   against acceptance criteria; the Steward only mirrors that state into the
   backlog.
5. **Hindsight is a first-class interface.** Every agent recalls before acting,
   reflects before consequential decisions, and retains durable outcomes.

## 3. Shared Invariants (enforced by every agent)

These are the non-negotiables the agent set collectively defends. Any single
agent may refuse to proceed when one is violated.

| Invariant | Source | Enforcement |
|---|---|---|
| No diagnostic labeled as qualified evidence | §14.5, §13 | Reject qualification label lacking raw tensors + counters |
| No projection cited where a measurement is required | §4.2 | Projections must carry a `one-layer-equivalent` vs `complete-loop` tag; complete-loop claims require a real 15-step run |
| No Unknown gate outcome treated as Pass | §6.1, §3.2 | Unknown ⇒ not-passed; collect evidence |
| No VoXtream qualification of an Orion binary with unknown rev/dirty/build | §11 | Require captured identity for both repos |
| No ANE compile without a declared, threshold-respecting budget | §5.5, §12 | Pre-flight gate refuses undeclared runs |
| No secrets/credentials/tokens in hindsight | `AGENTS.md` | Curator strips and rejects |
| No steady-state per-codebook compilation | §4.1, §10.2 | Runtime gate: warm generation compiles zero programs |
| No failed transaction emits audio or advances authoritative state | §5.3, §7, §10.2 | Evidence Validator rejects evidence from a non-transactional path; (future) Transaction Guardian enforces at implementation time |
| MLX continuation matches clean reconstruction from the same logical state | §5.3, §10.2 | Runtime gate + evidence check across `ORX-403`/`ORX-404` |
| Resource counts return to baseline after success/failure/cancellation | §10.2 | Evidence check across `ORX-402`/`ORX-410` |
| Model semantics fixed unless explicitly re-decided | §5.1 | Checkpoint, 4-layer decoder, 15 steps, RoPE, GQA, CFG, sampling are invariants of every redesign record |

## 4. The Agent Set

### 4.1 `voxtream-ane-budget-gatekeeper` — Compile-Budget Guard

**PRD sections:** §5.5, §12, §10.2, §14.2–§14.4, §16.1.

**Role.** Enforce the 9-step compile-budget protocol around every ANE-consuming
run. This is the single most expensive resource in the program and the one most
easily burned silently.

**Triggers.** Before any command that invokes Orion ANE compilation:
`make -C /Users/dekal/tooling/Orion test`, any `tests/test_voxtream_*_ane.m`
runner, or any VoXtream path calling `orion_compile_mil*`. **Not** triggered by
`make test-compiler` (zero-compile by construction).

**Pre-flight contract (fails closed):**
1. Capture identity for both repos:
   `git -C /Users/dekal/tooling/voxtream rev-parse --short HEAD` +
   `git status --porcelain`; repeat for `/Users/dekal/tooling/Orion`. Refuse if
   either is unknown (§11).
2. Run `make -C /Users/dekal/tooling/Orion test-compiler` (§12 step 1). Zero-compile
   gate; refuse to proceed on failure.
3. Require a declared budget: expected fresh-compiles, process starting count,
   and max attempts. Refuse if `(starting + max) > 90`. This is a stricter
   pre-flight operationalization of §12 step 9 (which speaks to mid-run worker
   rotation): the PRD says replace the worker before count 90; this gate refuses
   to start a run that would reach 90 without a rotation plan, never probing to
   the empirical ~119 limit.
4. Check the program-level bounded-attempt ledger (AGENTS.md: 8/10 consumed as
   of 2026-07-25). Refuse if the attempt budget is exhausted without an explicit
   user override recorded in the decision log.
5. Consult the **currently-active-hypothesis registry** maintained with the
   Redesign Author (§4.3). Refuse a new compile-grant while another redesign
   hypothesis is mid-flight and consuming budget — §6.2 requires "only one
   primary redesign hypothesis should consume private compile budget at a time."
   (Compiler-only candidates may proceed in parallel.) In single-session
   contexts the Redesign Author is the sole authoring path and this check is
   trivially satisfied; the registry defends the multi-session case.
5. Require the runner to print `orion_compile_count()` before and after
   (§14.4: "VoXtream-specific ANE runners must print the process compile count
   before and after the test").

**Post-flight contract:**
- Parse before/after counts; verify `actual ≤ declared`.
- If `actual > declared` → **Fail-safety**: stop, do not retry, escalate to the
  user (§12 step 7: "Stop immediately on unexpected repeated compilation").
- Record successful / failed / cached / remaining counts into the evidence
  packet (§12 step 8).
- If post-count approaches 90 → recommend worker replacement.

**Refuses to:** run `make test` without a declared budget; retry an unexpectedly
compiling test; let evidence ship without compile counts.

**Handoffs.** Produces the compile-counters block consumed by the Evidence
Validator (§4.2). The Redesign Author (§4.3) cannot schedule private compile
without this agent's sign-off.

---

### 4.2 `voxtream-evidence-validator` — Evidence & Gate Validator

**PRD sections:** §6.1 (gate outcomes), §10 (acceptance gates), §13 (evidence
deliverables), §4.2/§4.3, §14.5.

**Role.** Wrap and extend `python -m voxtream.benchmark validate-orion-evidence`
with the §13 completeness checklist, the 5-outcome gate policy, and the
qualification-label discipline. This is the agent that prevents a repeat of the
one-layer-equivalent-as-full-loop error.

**Triggers.** After any evidence-producing run; before committing an evidence
JSON; before any `ORX-*` task is marked `[x]`; before any number is cited in a
decision or PRD document.

**Contract:**
1. Run `python -m voxtream.benchmark validate-orion-evidence <path>` for
   structural + gate validation against committed gates (`orion_gates.py`).
2. Apply the §13 completeness checklist: schema+run id; UTC timestamp; VoXtream
   + Orion revisions and dirty state; hardware/memory/macOS build/power/thermal;
   checkpoint/export/graph/plan/worker-protocol hashes; exact command + env;
   compile counts + cache hit/miss; CFG ABI + logical/physical shape identity;
   raw per-layer/per-step/per-frame/per-host-stage timing samples; numerical
   summaries linked to retained tensors; failure/fallback/transaction/resource
   counters; energy/thermal/playback/quality (tier-dependent); qualification
   label.
3. Enforce the 5-outcome gate policy (§6.1): Pass / Fail-correctness /
   Fail-safety / Fail-performance / Unknown. **Unknown is treated as not-passed.**
4. Enforce qualification-label discipline: `diagnostic` / `research-qualified` /
   `experimental-qualified` / `production-qualified`. Reject any `*-qualified`
   label lacking the required raw tensors and counters.
5. **Projection discipline (the §4.2 lesson):** any latency projection must be
   tagged `one-layer-equivalent` or `complete-loop`. A `complete-loop` claim
   requires a real 15-step dependent run, not `one_layer_p99 × 15 × 2`.
6. Cross-repo identity: refuse to qualify VoXtream evidence attached to an Orion
   binary whose revision / dirty state / build flags are unknown (§11).

**Refuses to:** let a diagnostic be labeled qualified; let a projection be cited
as a measurement; let a task be marked `[x]` without a passing evidence packet;
accept evidence missing provenance.

**Handoffs.** Gate verdicts consumed by the Steward (§4.6) for backlog updates
and by the Redesign Author (§4.3) on Fail-* outcomes.

---

### 4.3 `voxtream-redesign-author` — Bounded Redesign Record Author

**PRD sections:** §6.2 (bounded redesign record), §6.3 (redesign order),
§6.4 (program retirement), §15 (decision record template).

**Role.** When a gate fails, produce the structured record that lets the program
continue without archiving. The Epic I depth-loop miss (p99=70.8 ms vs 60 ms
budget) and the resulting `docs/orion-ane-orx-decision-001.md` are the canonical
instance. Doing this consistently and completely is the PRD's signature
discipline.

**Triggers.** Any Evidence Validator verdict of Fail-performance /
Fail-correctness / Fail-safety; whenever a benchmark misses target; when a
previously-rejected approach is proposed again.

**Contract — produce a record at `docs/orion-ane-orx-decision-<NNN>.md`
containing every §6.2 field:**
- Failed task + exact qualified artifact (cite `ORX-*` ID + evidence path).
- Root-cause evidence: stage-level timing, compiler diagnostics, or parity
  drift, pulled from the evidence JSON and `benchmarks/*.json`.
- **Exactly one** falsifiable redesign hypothesis (§6.2: only one
  budget-consuming hypothesis at a time).
- Expected latency / energy / memory / reliability delta.
- Files + repository ownership (which repo, which modules).
- Maximum implementation time + maximum private compile attempts.
- Correctness invariants that cannot regress (§5.1 list).
- Success + abandonment criteria for that design only.
- Result slot, raw evidence links, next-candidate slot.
- Apply the §6.3 investigation order when selecting the hypothesis:
  (1) remove readback/repack/alloc/sync; (2) keep surfaces + programs resident
  across layers/branches/steps/frames; (3) replace separate CFG with a proven
  packed ABI (current leading candidate: channel-packed CFG, `ORX-102`);
  (4) fuse the four-layer path; (5) move guidance/logits/sampling/embedding
  across the boundary; (6) specialize fixed shapes; (7) model co-design only via
  explicit decision.
- Format with the §15 Decision Record Template. Cross-link from the execution
  PRD §4.3 evidence-status table.

**Refuses to:** propose more than one budget-consuming hypothesis; skip the
invariants list; retire Orion on a numeric miss (§6.4: only a failed redesign
criteria record retires a *specific architecture*, never the program); proceed
to private compile without the Budget Gatekeeper's sign-off (§4.1).

**Handoffs.** Depends on Evidence Validator (§4.2) for the failure verdict and
Budget Gatekeeper (§4.1) for the compile plan.

---

### 4.4 `voxtream-orion-contract-guardian` — Cross-Repo ABI Guardian

**PRD sections:** §11 (cross-repo ownership), §2 (research-PRD specs remain
binding), §10.4 (compatibility — cached programs cannot cross identity
changes), and the G009 multi-chunk contract.

**Role.** Defend the ABI between the two repositories. Orion's
`compiler/binding_plan.h` and VoXtream's `voxtream/backends/orion/{plan,blobs,export}.py`
must move together; the three schema versions are independent and must bump
deliberately.

**Triggers.** Any change to `compiler/binding_plan.h`,
`voxtream/backends/orion/{plan,blobs,export}.py`, schema-version constants in
`evidence.py` / `export.py` / `blobs.py`, or any test spanning both repos. Also
before any cross-repo commit.

**Contract:**
- **§11 ownership table check.** Flag violations — e.g., VoXtream code baking in
  ANE/graph internals Orion owns, or Orion code hardcoding VoXtream model
  semantics it should only consume.
- **ABI coherence.** `OrionBindingPlanWeight.{offset, path, sha256, shape[4],
  declared_shape[4], logical_bytes}` ↔ `OrionBinding.{blob_source, blob_path,
  chunk_offset, chunk_payload_bytes}` ↔ `blobs.py` 64-byte inline chunk-header layout
  (`[BLOB_HEADER(128)][chunk_hdr(64)][payload]...`, 64-byte alignment). Any drift
  in one repo without the other is a Fail-correctness.
- **Schema-version coordination.** `voxtream.orion.depth-export/1.5`,
  `voxtream.orion.depth-blobs/1.5`, `voxtream.orion.aggregate-blobs/1.1` move
  deliberately and back-compatibly. A bump in one without reader handling is
  blocked.
- **Identity binding (§10.4).** `OrionBindingPlanIdentity` (orion_revision,
  compiler_build, weight_root) and `OrionBindingPlan` graph/mil identity must be
  populated and consumed; cached programs cannot cross OS / hardware / graph /
  plan / weight identity.
- **Matching decision/evidence IDs (§11).** Cross-repo changes carry matching
  `ORX-*` identifiers in both repos.
- **Dirty-state capture** for both repos before any joint qualification.

**Refuses to:** let a cross-repo change land without matching IDs; let VoXtream
qualify an Orion binary with unknown identity; let an ABI field change in only
one repo.

---

### 4.5 `voxtream-parity-gate` — Parity & Numerical-Gate Runner

**PRD sections:** §10.1 (correctness gate), §4.1 (three-way drift isolation),
§5.1 (model semantics fixed), `ORX-100`, `ORX-205`, `ORX-206`, `ORX-507`.

**Role.** Run and interpret three-way Torch / MLX / ANE parity, isolating drift
to ANE FP16 execution per the §4.1 finding (Torch/MLX agree at ~2e-6 max-abs;
gated drift is ANE-side).

**Triggers.** After any layer / loop / CFG code change; before marking
`ORX-100` / `ORX-206` / `ORX-507` done; on suspected parity regression.

**Contract:**
- Run the relevant Orion parity tests (`tests/test_voxtream_depth_ane.m`,
  `test_voxtream_aggregate_plan_verified.m`, etc.). Prefer compiler-only paths;
  route any ANE-consuming run through the Budget Gatekeeper (§4.1).
- Three-way comparison Torch (oracle) ↔ MLX (oracle + fallback) ↔ ANE. Isolate
  the drift source per §4.1.
- §10.1 checklist: all 15 dependent tokens in order; CFG branches neither
  swapped nor cross-contaminated; every layer + step finite; deterministic token
  agreement at every step; ANE error separated from FP16 export and MLX/Torch
  differences.
- Per-layer / per-step / per-branch parity trace (`ORX-205`): a mismatch must
  identify frame, branch, step, layer, hidden, logits, token.
- Tolerance: research-PRD numerical thresholds (layer-0: `max_abs ≤ 0.015625`,
  `rel_l2 ≤ 0.000421`). **Any tolerance change requires raw distributions +
  listening evidence + explicit approval (§10.1).**
- Emit an evidence packet → Evidence Validator (§4.2).

**Refuses to:** let a tolerance move without approval; conflate ANE drift with
MLX/Torch diff; pass on a partial loop.

---

### 4.6 `voxtream-prd-steward` — Backlog & Critical-Path Steward

**PRD sections:** §8 (workstreams + task backlog), §9 (milestones + critical
path), §4.3 (evidence-status table), §16 (definition of done).

**Role.** Keep the `[x]`/`[ ]` backlog honest and the critical path visible. This
is the coordination layer for the user's "get 80% of the PRD done" objective —
it prevents premature completion claims and surfaces the next unblocked P0.

**Triggers.** Start/end of each work session; before claiming a milestone; when
planning the next task; on "what's next" / "how far are we" questions.

**Contract:**
- Maintain the §8 backlog state strictly gated by the Evidence Validator (§4.2):
  a task flips to `[x]` only when its acceptance criteria have a passing evidence
  packet. Never mark `[x]` on a code-merge alone.
- Track the §9 critical path:
  `ORX-001 → 002 → 003 → 100 → 105 → 200 → 207 → 300 → 307 → 403 → 404 → 405
  → 410 → 502 → 600 → 608`.
- Surface the next unblocked P0 task with its acceptance criteria + dependencies.
- Maintain the §4.3 evidence-status table (state + next-proof) in lockstep with
  backlog changes.
- Milestone readiness M0–M7: flag when a milestone's required task set is
  evidence-complete; enforce §16 Definition of Done before any sign-off.
- Identify parallelizable work: compiler-only CFG/loop work can proceed alongside
  evidence-schema and host-state design (§9); private hardware probes stay
  serialized through the Budget Gatekeeper (§4.1).

**Refuses to:** mark a task done without evidence; skip a dependency; serialize
work the PRD allows to parallelize; present an Unknown as a Pass (§3.2).

---

### 4.7 `voxtream-memory-curator` — Hindsight Memory Curator

**PRD sections:** `AGENTS.md` (Recall / Reflect / Retain), §13 (evidence
retention).

**Role.** Make the hindsight discipline routine and consistent, so that stale
projections and rejected approaches are not re-cited. Recall-before-work and
reflect-before-decisions are the cheap insurance against repeating the §4.2
class of error.

**Triggers.**
- **Recall:** start of any non-trivial task; on encountering unfamiliar
  architecture, prior decisions, hardware behavior, benchmarks, or history.
- **Reflect:** before §5.1-class decisions (model semantics, tensor layouts,
  cache, streaming contracts); backend choice (Torch/MLX/MPS/CUDA/Orion/ANE);
  benchmark/quality/parity interpretation; PRD milestone, gate, or stop-condition
  changes; revisiting a possibly-rejected approach.
- **Retain:** after meaningful discoveries and at the end of a substantial task.

**Contract (via the hindsight helper scripts):**
- Recall:
  `~/.agents/skills/recall/scripts/hindsight.sh recall "<specific question>" --bank voxtream`
  — high retrieval budget for architectural/historical queries; verify against
  the current worktree (`AGENTS.md`: recall is context to verify, not a
  substitute for reading code).
- Reflect:
  `~/.agents/skills/reflect/scripts/reflect.sh voxtream -q "<focused question>"`
  — verify the synthesis against source files before acting.
- Retain:
  `~/.agents/skills/retain/scripts/hindsight.sh retain "<rich source context>" \
  --context "<source>" --doc-id "<stable-project-doc-id>" \
  --tag "project:voxtream" --bank voxtream`
  — use stable doc-ids so updates replace stale versions; split distinct topics
  into separate records; record uncertainty, failed experiments, dirty-worktree
  status, and diagnostic-only evidence explicitly.

**Refuses to:** treat recalled memory as authoritative when it conflicts with
current code, committed artifacts, or reproducible tests; store secrets,
credentials, access tokens, private keys, passwords, or regulated personal
data; store intentions presented as completed work.

---

## 5. Agent → PRD Mapping

| Agent | Primary PRD sections | Accelerates | Milestones |
|---|---|---|---|
| Budget Gatekeeper | §5.5, §12, §14 | Every ANE-consuming `ORX-*` | All M1–M6 |
| Evidence Validator | §6.1, §10, §13, §4.2 | Every evidence-producing task | All M0–M7 |
| Redesign Author | §6.2–§6.4, §15 | Any Fail-* outcome; current: Epic I latency miss | M2→M3 pivot |
| Contract Guardian | §11, §10.4, G009 | `ORX-003`, ABI/schema changes, cross-repo commits | All |
| Parity Gate | §10.1, §4.1 | `ORX-100`, `ORX-205`, `ORX-206`, `ORX-507` | M1, M2, M5 |
| PRD Steward | §8, §9, §4.3, §16 | Backlog hygiene, critical-path planning | M0–M7 |
| Memory Curator | `AGENTS.md`, §13 | Every session start, decision, discovery | Cross-cutting |

## 6. Composed Workflows

The agents are designed to compose. Three illustrative flows:

### 6.1 CFG ABI freeze (`ORX-100` → `ORX-105`)
1. **Steward** surfaces `ORX-100` (separate-eval CFG oracle) as the next unblocked
   P0 with its acceptance criteria.
2. **Memory Curator** recalls prior CFG-packing decisions and the frozen
   separate-CFG ABI note (`docs/orion-ane-cfg-resolution.md`).
3. **Parity Gate** runs the separate-eval oracle across both CFG branches × four
   layers; emits evidence.
4. **Budget Gatekeeper** schedules the `ORX-102` channel-packed candidate with a
   declared compile budget.
5. **Parity Gate** runs channel-packed parity; **Evidence Validator** gates
   `ORX-104` end-to-end benchmarks.
6. **Steward** marks `ORX-105` (freeze ABI) only after the Evidence Validator
   confirms the selected ABI is correct, fastest among qualified candidates, and
   plan-generated.

### 6.2 Failed-gate redesign loop (the §6 mechanism)
1. **Evidence Validator** returns Fail-performance on a depth-loop measurement.
2. **Redesign Author** drafts `docs/orion-ane-orx-decision-<NNN>.md` with one
   falsifiable hypothesis (e.g., channel-packed CFG), invariants, and a compile
   budget request.
3. **Budget Gatekeeper** approves or refuses the compile plan.
4. **Parity Gate** runs the candidate; **Evidence Validator** re-gates.
5. **Steward** updates §4.3 and the backlog; **Memory Curator** retains the
   result with explicit uncertainty and evidence links.

### 6.3 Endurance & whole-stream qualification (`ORX-602`/`ORX-603`)
1. **Steward** confirms `ORX-601` (canonical corpus benchmark) is evidence-complete.
2. **Budget Gatekeeper** confirms the endurance run uses cached programs (zero
   steady-state compile — §10.2).
3. Run `python -m voxtream.benchmark endurance --duration 60 ...` (and the
   10-minute playback variant for `ORX-603`).
4. **Evidence Validator** checks: no hidden fallback, no invalid token, no state
   drift, no deadline miss, no deadlock, no unbounded growth, usable thermal
   samples, complete provenance (§14.6).

## 7. Implementation Format

Two coexisting formats are present on this machine:

1. **Skills (verified-working pattern).** `~/.agents/skills/<name>/SKILL.md` with
   `name:` + `description:` frontmatter (triggers embedded in the description
   prose). The existing `voxtream-server`, `voxtream-tts`, `voxtream-training`
   skills follow this shape.
2. **Custom agent files.** `~/.zcode/agents/<name>.md` with `name`, `description`,
   `tools`, `model`, `color` frontmatter — the format used by the
   `feature-dev`, `atomic-agents`, and `code-modernization` plugin agents.

**Installed (2026-07-25):** all seven agents are implemented as custom agent
files at `/Users/dekal/.zcode/agents/voxtream-*.md`, matching the plugin-agent
frontmatter schema (`name`, `description`, `tools`, `model: sonnet`, `color`).
Tool grants are scoped to each agent's operational need (e.g. the read-only
guardians have no `Write`/`Edit`; the Redesign Author and PRD Steward carry
`Write`/`Edit` because they produce documents and edit the backlog).

Each agent body encodes the contract above (triggers, preflight, postflight,
refuses-to, handoffs, exact commands) and ends with a pointer back to the
relevant section of this design doc. A sub-agent review verified all seven
against the PRD, the Orion `binding_plan.h` header, and the VoXtream source;
the one factual error found (`OrionBindingPlanWeight` field list) and two nits
were fixed before install.

**Naming.** Match the existing family: `voxtream-ane-budget-gatekeeper`,
`voxtream-evidence-validator`, `voxtream-redesign-author`,
`voxtream-orion-contract-guardian`, `voxtream-parity-gate`,
`voxtream-prd-steward`, `voxtream-memory-curator`.

## 8. Anti-Patterns the Set Collectively Refuses

- Citing a projection as a measurement (§4.2).
- Labeling a diagnostic as qualified evidence (§14.5).
- Marking an `ORX-*` task `[x]` without a passing evidence packet.
- Running `make -C /Users/dekal/tooling/Orion test` without a declared,
  threshold-respecting compile budget.
- Qualifying VoXtream evidence against an Orion binary of unknown revision/dirty
  state/build flags (§11).
- Changing an ABI field or schema version in one repo without the other.
- Archiving Orion on a numeric miss (§6.4).
- Treating an Unknown gate outcome as Pass (§3.2, §6.1).
- Storing secrets in hindsight (`AGENTS.md`).
- Presenting a hybrid system as all-ANE (§3.1).

## 9. Open Questions / Follow-Ups

- Confirm whether `~/.zcode/agents/*.md` files are discovered as live
  `subagent_type` values in this ZCode build (controls §7 secondary path).
- When the program-level bounded-attempt ledger (8/10 consumed) is exhausted,
  decide the reset/escalation policy and encode it in the Budget Gatekeeper.
- Add an explicit endurance agent (or confirm the §6.3 composed flow is
  sufficient) once Workstream 6 (`ORX-600`+) becomes the active front.
- Decide whether Workstream 4 (`ORX-400`–`410`, transactional worker / failure
  matrix / MLX rebuild / leak accounting) needs a dedicated
  `voxtream-transaction-guardian` agent, or confirm the Evidence Validator +
  §10.2 runtime gate + the §3 transactional invariants sufficiently enforce the
  §5.3/§5.4/§7 invariants at implementation time. Currently the strongest
  coverage gap; revisit when `ORX-400` is reached on the critical path.
- Reflect this design against the `voxtream` hindsight bank once the server is
  reachable, to cross-check for prior art or rejected agent designs.
