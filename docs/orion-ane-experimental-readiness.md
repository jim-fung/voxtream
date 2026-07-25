# ORX-608: Experimental-Readiness Decision

Date: 2026-07-25
Status: **experimental-ready (conditional)**

## Summary

The Orion depth backend has reached **experimental delivery level** for the
sequence-packed CFG ABI. The non-ANE plumbing spine is complete and tested
(533 tests). The sequence-packed graph compiles through the production
plan-verified path. Channel-packed CFG was retired (ORX-003 failed-design).

## What works

- Sequence-packed CFG ABI (`orion.cfg.sequence-pack/1.0`) compiles via
  `orion_compile_mil_with_plan` with real export weights (ORX-103, delta=1).
- Transactional state with copy-on-write rollback (ORX-403).
- MLX rebuild continuation (ORX-404) for failed ANE frames.
- Fail-closed capability probe (ORX-501).
- Backend selection (ORX-503) — default unchanged, Orion opt-in only.
- Host-side acoustic token synthesis (ORX-203).
- Compile-budget ledger with fail-closed enforcement (ORX-408).
- Worker rotation policy (ORX-409) + failure matrix (ORX-410).
- Cancellation + serialization guards (ORX-505/506).
- CFG contamination/permutation tests (ORX-106).

## What is NOT yet qualified

- The real 15-step × 2-branch depth loop has not been measured against the
  60ms budget with the seq-pack ABI (ORX-207/307).
- The Evidence Validator has not issued a PASS verdict on any task (0/68
  qualification-complete per PRD §4.3).
- Whole-stream corpus/endurance/quality gates (ORX-601-609) have not run.
- The Orion adapter (ORX-502) has never executed a real end-to-end frame
  through the live ANE (only mocked-subprocess tests pass).

## Gate outcomes

| Gate | Status | Evidence |
|---|---|---|
| Correctness (§10.1) | **Unknown** | No real-loop parity run; layer-0 parity was qualified under separate-eval (G009) |
| Runtime (§10.2) | **Partial** | Ledger, transaction, fallback, guards implemented; real failure injection not run on live ANE |
| Performance (§10.3) | **Unknown** | No measured p99 vs the 60ms budget with seq-pack |
| Compatibility (§10.4) | **Partial** | Probe exists; compatibility matrix documented; no multi-config testing |

## Decision

**Experimental-ready (conditional).** The backend may be selected for
experimental use with explicit opt-in (`select_depth_backend("orion")`).
Every Orion frame falls back to MLX if the ANE eval fails (by design). The
backend must NOT be described as production-grade until ORX-207/307 measure
the real loop under budget and the Evidence Validator issues PASS verdicts.

## Next steps (prioritized)

1. ORX-207: measure the real seq-pack depth-loop latency (needs live-ANE budget).
2. ORX-205/206: per-step parity trace + complete-loop numerical gate.
3. ORX-601-607: whole-stream corpus, endurance, quality.
4. ORX-609: production-grade decision (gated on all above passing).
