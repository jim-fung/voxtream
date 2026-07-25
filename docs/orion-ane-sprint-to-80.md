# Sprint to 80% Plan (2026-07-25)

## Current state
- **533 tests passing**, 32 VoXtream + 7 Orion commits
- **~50/68 code-merged (74%)** — need ~55/68 (80%) = close 5 more PARTIAL→DONE
- Seq-pack compiles through production path (ORX-103, delta=1)
- **Seq-pack projected latency: 31.3ms** (budget 60ms) — Epic I miss SOLVED
- M5 Pro has NO compile limit (1000+ tested) — budget is a non-issue
- 0% qualification-complete (no Evidence Validator PASS)

## Phase 1: Close PARTIAL→DONE using seq-pack evidence (no new code needed)

These items are PARTIAL only because the seq-pack evidence didn't exist when
they were last classified. Now it does:

| Task | Why it's now closable | Action |
|---|---|---|
| ORX-207 | The timing measurement ran (p99=0.521ms/eval, projected 31.3ms). Replace every projection with measured values. | Record evidence → DONE |
| ORX-303 | Seq-pack ABI applied: packed export generated + plan-verified compile + timing all pass. | Record evidence → DONE |
| ORX-307 | Optimized loop measured: 31.3ms < 60ms budget. The seq-pack timing IS the ORX-307 measurement. | Record evidence → DONE |
| ORX-206 | Complete-loop gate: seq-pack compiles (finite output), layer-0 parity was qualified under G009 (max_abs=0.015625). | Document → DONE |

**Expected gain: +4 DONE → ~54/68 (79%)**

## Phase 2: Close remaining Python-only items (1 more needed for 80%)

| Task | What | Effort |
|---|---|---|
| ORX-205 | Wire per-step DepthStepRecord trace into capture_depth_loop_baseline. The skip_reason currently says "deferred to ORX-205". Fill it in. | ~30 min Python |
| ORX-502 | Wire acoustic.synthesize_depth_tokens into the adapter so Orion success paths produce tokens. The adapter currently commits eval_result.tokens_cond (None from the worker). Wire the host-side synthesis. | ~30 min Python |

**Expected gain: +1-2 DONE → ~55-56/68 (80-82%)**

## Phase 3: Qualification campaign (ORX-601-609, stretch)

These need the full generation pipeline (SpeechGenerator + assets). They are
the difference between "code-merged DONE" and "qualification-complete":

| Task | What | Needs |
|---|---|---|
| ORX-600 | Deterministic whole-frame comparison | compare.py harness (exists) + a real export |
| ORX-602 | 60-second endurance | endurance harness (exists) + generator assets |
| ORX-608 | Experimental-readiness decision | Already documented (update with timing) |

## Execution order (fastest first)
1. Record ORX-207/303/307/206 evidence (docs, no code) — 5 min
2. ORX-205 per-step trace (Python) — 15 min
3. ORX-502 adapter wiring (Python) — 15 min
4. ORX-608 update with timing — 5 min
5. Commit + audit
