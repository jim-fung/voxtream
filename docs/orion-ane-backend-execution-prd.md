# Orion/ANE Depth Backend — Execution PRD (v2, Orion-first)

> **Status:** Orion is the **primary** depth backend on supported Apple Silicon.
> MLX is a **peer** backend (selectable; recommended default where Orion is
> unsupported or under repair).
>
> **Governing direction (unchanged from v1):** a failed performance experiment
> rejects a *design*, not the Orion objective. A miss opens a bounded redesign
> record, not a program stop.

This document supersedes the v1 PRD's "experimental / MLX-as-oracle" framing.
The v1 safety scaffolding (transaction state, compile ledger, watchdog, leak
accounting, capability probe, compatibility matrix) is **complete and retained**
(§2) — it is no longer the critical path. The new critical path is one Orion-side
change that unblocks end-to-end audio (§3).

---

## §1 Purpose & Authority

The Orion/ANE backend executes the VoXtream depth transformer (dep_former) on
the Apple Neural Engine via the private `AppleNeuralEngine.framework` runtime.
The depth transformer is the latency-critical stage of every audio frame
(15 dependent acoustic-codebook steps × 2 CFG branches across 4 transformer
layers). Orion places this stage on the ANE; phone, temporal, and Mimi stages
stay on MLX/Torch. The placement is reported truthfully per frame
(`orion-depth-mlx-phone-temporal`), never as bare `orion` (§7).

**Authority.** This PRD supersedes the v1 PRD's framing and the prior auto-
archive policy (`docs/orion-ane-final-decision.md`). It preserves every frozen
invariant from `docs/orion-ane-orx-decision-001.md` (§6). Where this document
and the research-integration PRD (`docs/orion-ane-research-integration-prd.md`)
disagree on framing, this document governs; the research PRD remains
authoritative for graph/tensor/ABI/safety/measurement specifications.

**Supersedes:** v1 experimental framing, v1 7-workstream / 69-task backlog
structure (the v1 tasks are folded into §2 as completed foundation, §3 as the
new critical path, §4 as whole-stream qualification, §5 as future expansion).

---

## §2 Status Snapshot — Foundation Complete

As of 2026-07-25, the runtime-safety and compiler foundations are **done**. The
seq-pack depth loop passes all 5 acceptance gates on real M5 Pro hardware. What
remains is end-to-end token production (§3) and whole-stream qualification (§4).

### §2.1 Measured foundation (evidence-backed, not projections)

| Capability | Evidence | Result |
|---|---|---|
| **Seq-pack 15-step dependent depth loop** | `benchmarks/orion-ane-seqpack-loop-evidence.json` | **5/5 gates PASS** — parity max_abs=0.015625, rel_l2=0.000421; deterministic (0 mismatches); finite; **p99=32.0ms** (< 60ms budget); compile-budget safe (delta=2). CFG ABI `orion.cfg.sequence-pack/1.0`. |
| G009 multi-chunk BLOBFILE export (4 layers) | `docs/orion-ane-g008-decision.md` + ORX-003 | QUALIFIED — schema `voxtream.orion.aggregate-blobs/1.1`, all 4 layer aggregates hashed and plan-consumable. |
| One-layer parity vs Torch/MLX | `benchmarks/orion-depth-export/` | max_abs=0.015625, rel_l2=0.000421 per layer. |
| Compile limit (M5 Pro) | `tests/test_m5_compile_limit.m` | **No practical limit** (1000+ tested). M4 Max was ~119, M4 Pro ~239. The 90/process safety threshold is a defensive guard, not a real bound. |

### §2.2 Completed foundation (collapsed from v1's 41 marked tasks)

These are the durable modules committed to the repo. They are the foundation on
which §3 builds; they are not re-litigated.

**CFG & loop (WS1/WS2/WS3):** separate-eval CFG oracle (ORX-100/101),
sequence-packed CFG candidate with no-cross-branch-attention proof (ORX-103),
frozen CFG ABI `orion.cfg.sequence-pack/1.0` (ORX-105), ABI permutation +
contamination tests (ORX-106), 15-step dependent loop with per-step parity
trace (ORX-201..207), surface/program residency (ORX-300..302, 307).

**Runtime safety (WS4):** error taxonomy (ORX-400), G008 native failure
injection (ORX-401), host-side resource leak accounting (ORX-402 —
`leaks.py`, 4 lifecycle paths return to baseline), host-authoritative
transaction state (ORX-403 — `state.py`, copy-on-write), real MLX rebuild
parity via the production `MLXDecoder` (ORX-404 — `mlx_replay.py`),
versioned worker protocol `PROTOCOL_VERSION=1` (ORX-405 — `runner.py`,
ERR_PROTOCOL_MISMATCH fail-closed), worker crash/hang watchdog (ORX-406 —
`watchdog.py`, bounded hard deadline), program cache identity with 7th
`config_signature` field (ORX-407), compile-budget ledger (ORX-408),
worker rotation policy (ORX-409), transaction failure matrix (ORX-410).

**Integration (WS5):** backend-neutral depth protocol (ORX-500), fail-closed
capability probe (ORX-501), explicit backend selection (ORX-503), placement +
fallback telemetry (ORX-504), cancellation + serialization guards (ORX-505/506),
compatibility matrix (ORX-508).

**Adapters built but not yet token-producing:** `adapter.py` (ORX-502 —
the `depth_override` hook + `_extract_tokens` stub wait for §3-A1), MLX rebuild
continuation (`fallback.py`).

### §2.3 Retired designs (do not reopen)

- **ORX-102 channel-packed CFG (2048 channels).** Failed at the full depth-layer
  graph via the raw compile path (`Code=10 "verifyBundleAtPath: invalid model"`).
  Root cause: synthetic weight artifact. Retired 2026-07-25. Sequence-pack
  superseded it. Do not cite ORX-102 as a working candidate.
- **ORX-208 energy/memory** (moved to §4-B8 — needs matched MLX/Orion runs).

### §2.4 Current score

- **43/60 in-scope tasks = 72%** (excluding the 9 P2 future-expansion tasks in §5).
- **Remaining critical path:** §3 (6 tasks, mostly Orion-side) + §4 (9 tasks,
  gated on §3) + §5 (9 tasks, future).

---

## §3 The Critical Path — End-to-End Token Production

**The systemic blocker.** The Orion `depth-eval` CLI runs the 15-step depth
loop and emits only the *final-norm hidden states* — not the 15 sampled acoustic
tokens. The Python adapter (`adapter.py:_extract_tokens`) already has the code
path to consume emitted tokens, but it cannot fire because the CLI never writes
them. Until the CLI emits tokens, every Orion frame falls back to MLX for token
production.

Six concrete tasks unblock end-to-end Orion audio. A1+A2 are the immediate
unblock (no new compiles). A3 is the latency win (32ms vs 70ms separate-eval).
A4-A6 are pure Python glue.

| ID | Task | Repo | Compiles | Effort |
|---|---|---|---|---|
| **A1** | `depth-eval` emits `tokens_cond.bin` / `tokens_uncond.bin`. Host-side: load `audio_head [15,1024,2050]` from `depth_weights.npz`, per-step `logits = hidden @ audio_head[step]` (Accelerate `cblas_sgemm`), CFG combine `cond*γ + (1-γ)*uncond` (γ=3.0), argmax, write 15×int32 per branch. The loop must also accept per-step distinct inputs (currently reuses fixed input). | Orion | **0** (host-side only) | ~1 day |
| **A2** | `depth-eval` accepts `--protocol-version <N>` and echoes `protocol_version` in evidence JSON. Closes the ORX-405 integration break — the current CLI rejects unknown flags with exit 1, so the runner's `--protocol-version 1` fails immediately. | Orion | **0** | ~2 hrs |
| **A3** | `depth-eval --cfg-abi seqpack` (or `depth-eval-seqpack` subcommand). Uses `orion_frontend_voxtream_depth_probe_seq_pack_adapter` (already linked into the `orion` binary), the seqpack export (`benchmarks/orion-depth-export-seqpack/`), and `[1,1024,1,64]` surfaces. 60 evals/frame (vs 120 separate-eval). | Orion | ≤3 (graph identity; M5 has headroom) | ~1.5 days |
| **A4** | `OrionRunner` consumes emitted tokens. The `_extract_tokens` stub in `adapter.py` already returns `result.tokens_cond` when present — just verify the wire contract (`tokens_cond.bin` = 15×int32 LE) matches. | VoXtream | **0** | ~2 hrs |
| **A5** | VoXtream adapter produces a real frame end-to-end through Orion (ORX-502 made real). On Orion success, the `depth_override` returns Orion tokens instead of falling back to MLX. Transaction commit + telemetry reflect `active_backend=orion-depth-mlx-phone-temporal`. | VoXtream | **0** | ~4 hrs |
| **A6** | Adapter parity test (ORX-507): Orion tokens vs MLX tokens within tolerance (max_abs gate ≤ 0.03 per layer; acoustic token agreement ≥ 0.95). Forced fallback still matches MLX. | VoXtream | **0** | ~4 hrs |

**Sequencing.** A2 must land before any runner↔CLI integration test (the
current break blocks everything). A1 + A2 unblock A4-A5. A3 is independent of
A1/A2 (a separate code path) but should land before §4 endurance (the 70ms
separate-eval loop would fail the 60ms depth budget). Route any compile-
consuming run (A3) through the `voxtream-ane-budget-gatekeeper`.

**Compile-budget note (§11).** A1, A2, A4, A5, A6 consume **zero** compiles
(host-side + Python). A3 consumes ≤3 (the seqpack graph identity; M5 Pro has
verified 1000+ compile headroom, so this is no longer scarce).

---

## §4 Workstream B — Whole-Stream Qualification

Gated on §3 (specifically A5: the adapter must produce real Orion frames before
any of these can compare Orion against MLX end-to-end). Each task names its
single biggest blocker per the v1 investigation.

| ID | v1 ref | Task | Single biggest blocker |
|---|---|---|---|
| **B1** | ORX-600 | Deterministic whole-frame comparison (hidden states, tokens, audio validity, timings, fallback state) | Needs A5. Harness exists (`compare.py`, 18 tests); needs a live run, not mocks. |
| **B2** | ORX-601 | Canonical corpus benchmark (matched MLX/Orion, raw frame samples) | Needs A5. `assets/eval/corpus.json` exists (v1.1.0, 30 cases, 12 speakers, golden subset); needs a sweep script + raw-sample capture. |
| **B3** | ORX-602 | 60-second generation endurance (0 hidden fallback, 0 invalid tokens, 0 deadline miss) | Endurance harness exists (`endurance.py`); needs an Orion-backed `SpeechGenerator`. Prior 60s MLX run exists (`benchmarks/endurance-60s.json`). |
| **B4** | ORX-603 | 10-minute playback endurance (underruns, thermal, frame distributions) | `PlaybackBuffer` exists but is **not wired** into the endurance CLI. Prior 600s MLX run had 14 deadline misses (would fail DoD). |
| **B5** | ORX-604 | 100-request lifecycle test (memory/resource plateau across success/fallback/cancel) | Building blocks exist (accountant/watchdog/ledger); needs an orchestration script. |
| **B6** | ORX-605 | Objective quality corpus (UTMOS, speaker similarity, WER, rate accuracy) | Eval pipeline exists (`utils/test/run.py`); needs a corpus.json adapter (currently drives HF datasets). |
| **B7** | ORX-606 | Blinded listening set (no systematic Orion artifact accepted without decision) | **Nothing built.** Full A/B sample generation + presentation + collection needed. |
| **B8** | ORX-207/607 | Energy/thermal comparison (matched warm/cool runs, uncertainty) | No `powermetrics` integration; current numbers are estimates. Prior endurance files are MLX-only, `peak_memory=null`, `thermal_samples=[]`. |
| **B9** | ORX-609 | Production-grade decision (release level + restrictions, evidence-linked) | Aggregator script + all-upstream PASS. |

**DoD for §4:** every critical gate (§8) is Pass, Fail, or explicitly Blocked.
No Unknown is presented as Pass. The §13 completeness checklist applies.

---

## §5 Workstream C — Future ANE Expansion (P2, out of scope)

Predominantly-ANE pipeline expansion (ORX-700..708): temporal transformer,
Mimi decoder, phone transformer. Unchanged from v1. **Explicitly future, not
abandoned.** Triggered only after §3 + §4 reach production-grade. Each item
requires its own feasibility addendum + bounded probe before integration.

---

## §6 Frozen Invariants (from ORX-001, non-negotiable)

These cannot regress under any redesign:

1. **G009 multi-chunk BLOBFILE parity:** max_abs ≤ 0.03, rel_l2 ≤ 0.005 per
   layer; depth-loop rel_l2 ≤ 0.01; acoustic token agreement ≥ 0.95.
2. **Production plan-verified compile path only:**
   `orion_binding_plan_generate` → `validate_finalized` → `orion_compile_mil_with_plan`.
   Raw `wdict()` + `rewrite_blob_refs()` is diagnostic-only.
3. **Zero steady-state compilations;** 90-compile safety threshold per process
   (defensive guard, not a real M5 limit).
4. **Host-authoritative transaction state;** no failed transaction emits audio
   or advances committed positions.
5. **MLX is a peer backend** and remains the correctness oracle for parity.
6. **Truthful backend placement reporting;** hybrid frames labeled honestly.
7. **Bounded redesign discipline;** a perf/correctness miss opens a redesign
   record (`docs/orion-ane-orx-decision-<NNN>.md`), not a program stop.

---

## §7 Architecture

Depth-only Orion placement. Phone, temporal, and Mimi decode stay on MLX/Torch
regardless of depth-backend selection. The transaction boundary is one complete
depth frame: 4 layers × 15 codebook steps × 2 CFG branches.

```
SpeechGenerator
  └─ phone/temporal (MLX/Torch) ──┐
                                  ├─ depth_override hook (ORX-502)
  └─ c0 sample ───────────────────┘        │
                                            ▼
                              DepthAdapter.select_depth_backend()
                                            │
                          ┌─────────────────┴─────────────────┐
                          ▼                                   ▼
                   OrionRunner (subprocess)            MLX depth loop
                   depth-eval CLI → ANE                 (peer backend)
                          │
                          ▼
                   DepthFrameTransaction (COW)
                   commit on success / rollback on failure
                          │
                          ▼
                   15 sampled tokens → Mimi decode → audio
```

**Selection.** `SpeechGeneratorConfig.depth_backend` (default `"mlx"`, unchanged
for now). Orion requires explicit selection during the §3/§4 campaign; once B9
issues a production-grade decision, Orion becomes the default on supported
hardware. Fail-closed: a failing capability probe raises
`OrionBackendUnavailable` with the specific gate; the caller decides retry /
fallback / surface.

---

## §8 Acceptance Gates (unchanged from v1 §10)

### §8.1 Correctness
All 15 tokens in order; CFG branches not swapped or contaminated; finite output;
deterministic token agreement across harnesses; ANE error separated from FP16
export and MLX/Torch differences; tolerance changes require approval with raw
distributions + listening evidence.

### §8.2 Runtime
Zero steady-state private compilations; generated/finalized/identity-bound plans;
main process survives worker crash/hang; no failed transaction emits audio; MLX
continuation matches clean reconstruction; fallback visible; resources return to
baseline.

### §8.3 Performance
80ms audio-frame cadence; 60ms depth allocation; whole-frame p99 improvement
≥ 15% vs MLX **or** ≥ 25% lower energy with p99 regression ≤ 5%. Targets control
release level, not research continuation; reports show measured values even on
miss.

### §8.4 Compatibility
Supported chip/macOS combinations enumerated (`docs/orion-ane-compatibility-matrix.md`);
unknown fail closed; private API use explicit; cached programs cannot cross
identity changes; clean checkout can build and run compiler-only qualification.

---

## §9 Evidence & Qualification Discipline

### §9.1 Specialist agents (implemented, not re-specified)
Four ZCode plugin agents enforce the discipline. Reference them; do not
re-implement their checks by hand.
- **`voxtream-evidence-validator`** — renders PASS/Fail verdicts against gates
  before any `[x]` mark or cited number.
- **`voxtream-prd-steward`** — gates PRD marks on validator verdicts; surfaces
  the critical path.
- **`voxtream-ane-budget-gatekeeper`** — fires closed on any ANE-compiling run
  that isn't pre-declared.
- **`voxtream-parity-gate`** — runs three-way Torch/MLX/ANE parity.
- **`voxtream-orion-contract-guardian`** — defends the cross-repo ABI.
- **`voxtream-memory-curator`** — recall/reflect/retain against the voxtream bank.
- **`voxtream-redesign-author`** — authors bounded redesign records on gate failure.

### §9.2 Qualification labels
`diagnostic` → `research-qualified` → `experimental-qualified` →
`production-qualified`. Seq-pack is currently **research-qualified** (real
measurement on a single M5 Pro). Promotion requires §4 PASS across the corpus,
not a single benchmark. Projections (per_eval × N) are **never** cited as
measurements.

### §9.3 The `[x]` rule
A task is marked `[x]` only after the Evidence Validator returns PASS on its
literal acceptance gate. Code-merge alone does not qualify.

---

## §10 Cross-Repository Ownership

| Layer | VoXtream | Orion |
|---|---|---|
| CLI commands | — | `apps/cli/commands/*` (depth-eval, depth-eval-seqpack) |
| Compiler, frontends | — | `compiler/*` |
| ANE execution, IOSurfaces | — | `core/*` |
| Adapter, runner, transaction state | `voxtream/backends/orion/*` | — |
| Fallback, benchmark harness | `voxtream/utils/benchmark/*` | — |
| Evidence schemas | `voxtream/utils/benchmark/schema.py` | — |
| Export pipeline | `voxtream/backends/orion/export.py`, `packed_export.py` | — |

Cross-repo changes need matching decision IDs and the
`voxtream-orion-contract-guardian` sign-off. A VoXtream benchmark cannot
qualify an unknown Orion binary.

---

## §11 Compile-Budget Protocol (M5 update)

- **M5 Pro: no practical limit** (1000+ tested, `tests/test_m5_compile_limit.m`).
  The M4-era anxiety is over.
- The **90-compile safety threshold per process stays** as a defensive guard
  (the `CompileLedger` fails closed at 91).
- Compiler-only tests (`make -C /Users/dekal/tooling/Orion test-compiler`) are
  free and remain the default inner loop.
- ANE-compiling runs (e.g. §3-A3) must still be pre-declared via the
  `voxtream-ane-budget-gatekeeper`, but they are no longer scarce — the gate
  confirms the declaration rather than refusing on budget grounds.

---

## §12 Decision Record Template

On any §8 gate failure, author
`docs/orion-ane-orx-decision-<NNN>.md` (template in v1 §15, retained) with:
failed task, measured failure, root cause, hypothesis, expected delta, file
ownership, implementation bound, correctness invariants, expected/max compiles,
command, raw artifacts, result. **Only one** primary redesign hypothesis may
consume private compile budget at a time.

---

## §13 Definition of Done

**Production-grade depth backend** requires all of:
1. §3 A1–A6 complete (Orion emits and consumes real tokens end-to-end).
2. §4 B1–B9 PASS (or explicitly documented Blocked, not Unknown).
3. §8 correctness, runtime, performance, compatibility gates met.
4. The §6 frozen invariants held across every change.

**A miss opens a redesign record (§12), not a program stop.** Correctness and
safety determine what may run; evidence determines what may ship; performance
failures determine which Orion design is attempted next.

---

*Document owner: VoXtream + Orion jointly. Last updated 2026-07-25 (v2 rewrite).*
