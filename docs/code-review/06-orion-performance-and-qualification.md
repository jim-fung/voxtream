# Orion Performance and Qualification Review

## Scope and evidence status

This report separates measured latency, arithmetic projection, diagnostic topology timing, correctness qualification, and the still-unknown production recurrence result. No live ANE, model, network, native build, or benchmark command was run.

Current source status matters:

- VoXtream HEAD `d6fab6450cf4450d466373dc1cb58cd5ea09feb0` is dirty in exporter-related files.
- Orion HEAD `4be8b241c0f15eb6ca2c1209ade65ffb66a98c1a` is dirty in native source.
- The timing JSON discussed below records older clean revisions and methods. It is historical evidence, not fresh qualification of the current dirty trees.
- ORX-005 explicitly withdrew the earlier ~32 ms seqpack production-track claim; repository guidance records the correction at [`AGENTS.md:97-112`](../../AGENTS.md#L97).

## Executive findings

| Severity | Finding | Qualification |
|---|---|---|
| **P0** | There is no qualified measurement of a real dependent 15-token recurrence loop with four distinct depth layers, final norm, audio-head projection, CFG, sampling, embedding feedback, and production plan/provenance identities. | **Unknown** |
| **P1** | The ~32.0 ms seqpack result is a fixed-input diagnostic whose ORX-005 correctness claim was withdrawn. It aliases layer 0 across layers 1–3, lacks token recurrence, and has incomplete provenance. | Diagnostic only |
| **P1** | The ~31.3 ms result is not a loop measurement; it is `0.521 ms p99 × 60` arithmetic projection from independent one-layer evaluations. | Projection only |
| **P1** | The separate-CFG loop's ~70.8 ms p99 is a useful over-budget diagnostic, but still does not establish production recurrence performance. | Diagnostic measured loop |
| **P2** | Layer-level parity and canonical plan-path evidence are useful lower-level strengths and should remain prerequisites, but they cannot be promoted into whole-loop qualification. | Strength |

## Performance model

For a real frame with 15 dependent codebook steps:

```text
T_frame = Σ(step=1..15) [
    T_prefix_prepare(step)
  + Σ(layer=0..3) T_layer(step, branches/packing)
  + T_final_norm(step)
  + T_audio_head(step)
  + T_CFG(step)
  + T_sample(step)
  + T_embedding_lookup_and_feedback(step)
] + T_protocol + T_readback + T_jitter
```

The evaluation count depends on ABI:

- separate CFG: `15 × (4 layers + final norm) × 2 branches = 150` private evaluations;
- sequence-packed CFG with CPU final norm: `15 × 4 = 60` private evaluations;
- the withdrawn seqpack diagnostic with optional ANE final norm reported `15 × (4 + 1) = 75` evaluations, not 60 ([`test_voxtream_seqpack_depth_loop_ane.m:411-415`](../../../Orion/tests/test_voxtream_seqpack_depth_loop_ane.m#L411)).

The protocol-v2 readiness contract now encodes 150 for separate mode and 60 for seqpack mode, with final norm placed on checked CPU in seqpack ([`persistent_worker.py:757-771`](../../voxtream/backends/orion/persistent_worker.py#L757)). That is a clear architecture model, but it is not itself a latency result.

## Evidence classification

```mermaid
flowchart TD
    E[Candidate evidence] --> D{Dependent token feedback?}
    D -- No --> X{What was measured?}
    X -- Independent one-layer evals --> P[Projection only: ~31.3 ms]
    X -- Fixed-input multi-stage loop --> G[Diagnostic loop: ~32 ms or ~70.8 ms]
    D -- Yes --> L{Four distinct layers + full host stages?}
    L -- No --> U[Correctness incomplete]
    L -- Yes --> I{Graph/plan/weights + clean provenance present?}
    I -- No --> U2[Qualification unknown]
    I -- Yes --> Q{Parity, determinism, p99, endurance pass?}
    Q -- Yes --> R[Production-qualified]
    Q -- No --> F[Failed qualification]

    style P fill:#fff3cd
    style G fill:#fff3cd
    style U fill:#f8d7da
    style U2 fill:#f8d7da
    style R fill:#d1e7dd
```

No reviewed evidence reaches `Production-qualified`.

## Strengths

1. **The correction is explicit.** Repository guidance plainly states that ORX-005 withdrew the “5/5 gates PASS, p99=32.0ms production-track” claim and lists the methodological defects ([`AGENTS.md:101-110`](../../AGENTS.md#L101)).
2. **Projection evidence self-labels.** `orion-ane-seqpack-timing-evidence.json` says the samples are independent one-layer evaluations, leaves gate results null, sets `passed=false`, labels itself diagnostic, and records the multiplication basis ([`orion-ane-seqpack-timing-evidence.json:1-15`](../../benchmarks/orion-ane-seqpack-timing-evidence.json#L1), [`orion-ane-seqpack-timing-evidence.json:39-65`](../../benchmarks/orion-ane-seqpack-timing-evidence.json#L39)).
3. **Layer parity numbers are concrete.** The withdrawn test did compare layer-0 logical slots against frozen references and recorded max-absolute and relative-L2 results for both packed branches ([`test_voxtream_seqpack_depth_loop_ane.m:277-388`](../../../Orion/tests/test_voxtream_seqpack_depth_loop_ane.m#L277)). These remain useful layer-0 evidence.
4. **The evidence schema supports richer qualification.** The project records per-step/branch/layer timing, host stages, whole-frame aggregates, identities, fallback, and gates in the depth-loop schema, even though the reviewed historical files leave critical fields empty/null (summarized at [`AGENTS.md:157-160`](../../AGENTS.md#L157)).
5. **Protocol-v2 can provide contiguous per-frame native durations and invocation counts.** Receipts validate arithmetic and exact counts ([`persistent_worker.py:931-999`](../../voxtream/backends/orion/persistent_worker.py#L931)); this is a strong input to future qualification once paired with real recurrence and full host timing.

## Detailed findings

### P0 — Real dependent recurrence qualification remains unknown

A production depth loop must use each sampled token to alter the next step's prefix/embedding. The historical seqpack test instead initializes or packs `chain[0]` and then repeatedly evaluates the same chain topology without audio-head projection, CFG combine, argmax, token lookup, or prefix feedback. The loop body contains only four layers, optional final norm, readback, and finiteness checks ([`test_voxtream_seqpack_depth_loop_ane.m:419-448`](../../../Orion/tests/test_voxtream_seqpack_depth_loop_ane.m#L419)).

The source comments and project guidance explicitly say the real loop still needs audio head, CFG, sampling, embeddings, and feedback ([`AGENTS.md:114-120`](../../AGENTS.md#L114)). Therefore the latency distribution of real recurrence is unknown. Data dependence may change host work, memory traffic, synchronization, readback, and jitter even if ANE kernel shape is constant.

**Recommendation:** do not set a performance gate to PASS until a contiguous, dependent, end-to-end frame is measured from authoritative input hidden states through all 15 returned tokens, with no fixed-input shortcut.

### P1 — ORX-005 withdrew the ~32 ms seqpack claim

The historical evidence file reports p99 `32.026 ms`, `passed=true`, and “research-qualified” ([`orion-ane-seqpack-loop-evidence.json:16-49`](../../benchmarks/orion-ane-seqpack-loop-evidence.json#L16)). That label is superseded by ORX-005.

The native test demonstrates why:

- only layer 0 is compiled plan-aware; layers 1–3 alias its program ([`test_voxtream_seqpack_depth_loop_ane.m:201-219`](../../../Orion/tests/test_voxtream_seqpack_depth_loop_ane.m#L201));
- final norm is optional and compiled via raw `orion_compile_mil`, not the plan-aware path ([`test_voxtream_seqpack_depth_loop_ane.m:221-244`](../../../Orion/tests/test_voxtream_seqpack_depth_loop_ane.m#L221));
- parity is only layer 0 and only logical tokens `[0,16)` in each packed branch ([`test_voxtream_seqpack_depth_loop_ane.m:317-368`](../../../Orion/tests/test_voxtream_seqpack_depth_loop_ane.m#L317));
- the timed loop does no token-generating host stages ([`test_voxtream_seqpack_depth_loop_ane.m:419-448`](../../../Orion/tests/test_voxtream_seqpack_depth_loop_ane.m#L419));
- the evidence has empty `step_records` and null graph/plan/weight identities ([`orion-ane-seqpack-loop-evidence.json:7-8`](../../benchmarks/orion-ane-seqpack-loop-evidence.json#L7), [`orion-ane-seqpack-loop-evidence.json:25-33`](../../benchmarks/orion-ane-seqpack-loop-evidence.json#L25)).

This result may still characterize fixed-input topology throughput on the recorded machine/revision. It cannot establish correctness or budget compliance for production recurrence.

### P1 — ~31.3 ms is arithmetic projection, not measured full-loop p99

The projection evidence records per-eval p99 `0.521 ms` and computes `0.521 × 60 = 31.3 ms` ([`orion-ane-seqpack-timing-evidence.json:16-23`](../../benchmarks/orion-ane-seqpack-timing-evidence.json#L16), [`orion-ane-seqpack-timing-evidence.json:61-65`](../../benchmarks/orion-ane-seqpack-timing-evidence.json#L61)). The file correctly says:

- 30 samples are independent evaluations;
- no dependent 15-step loop was measured;
- `step_records` are empty;
- parity/finite/deterministic/latency/compile gates are null;
- `passed=false` and `qualification_label=diagnostic`.

Projection omits correlated tail latency, synchronization boundaries, prefix preparation, final norm, readback, audio-head GEMV, CFG, sampling, embedding feedback, protocol, and thermal/runtime drift. It is a planning estimate only.

### P1 — Separate-loop ~70.8 ms p99 is measured but still diagnostic

Project guidance records the actual separate-eval measured loop at p99 ~70.8 ms, over the 60 ms depth budget, while noting inputs were still fixed ([`AGENTS.md:134-140`](../../AGENTS.md#L134)). This is materially stronger than the 31.3 ms projection because it measures contiguous repeated per-step work and exposes synchronization/jitter overhead.

It remains incomplete because fixed inputs do not implement dependent recurrence and the report does not show the full token-production host stages. The correct interpretation is:

- evidence that the separate-CFG architecture, as measured, missed 60 ms;
- useful calibration showing stage-sum/projection optimism;
- not a final production p99 for the completed recurrence implementation.

## Supported latency chart

Only directly recorded aggregate values and the explicitly labeled projection are shown.

```mermaid
xychart-beta
    title "Orion depth-loop latency evidence (p99 ms)"
    x-axis ["Seqpack projection", "Withdrawn seqpack diagnostic", "Separate fixed-input diagnostic", "Budget"]
    y-axis "Milliseconds" 0 --> 80
    bar [31.3, 32.03, 70.8, 60.0]
```

Interpretation:

- `31.3`: arithmetic projection, not a loop sample;
- `32.03`: measured fixed-input diagnostic, correctness qualification withdrawn;
- `70.8`: measured separate fixed-input diagnostic, over budget;
- `60.0`: target, not a measurement.

The chart intentionally does not display a real recurrence bar because that value is unknown.

## Correctness and performance gates for a valid qualification

A qualifying evidence package should require all of the following:

1. **Real dependency:** every step records sampled token, embedding row, updated prefix length/hash, and proof that step `i+1` consumed step `i` output.
2. **Four distinct layers:** unique weight identities for layers 0–3; no aliasing unless an explicit, verified patch mechanism records distinct resulting identities.
3. **Full computation:** final norm, audio-head projection, CFG combine, sampling, embedding lookup, prefix update, and returned `tokens.bin` are included in the timed boundary.
4. **Production compile path:** finalized plan verification for every native program; no raw diagnostic compile in qualification.
5. **Parity:** per-layer thresholds plus whole-loop relative-L2/token agreement against the frozen MLX baseline; mismatches localized by step and stage.
6. **Provenance:** non-null graph hash, plan hash, weight-manifest hash, binary hash, export manifest hash, repository revisions, dirty flags, hardware, OS build, power mode, and thermal observations.
7. **Steady state:** startup compiles excluded from warm latency, and every successful frame has compile delta zero.
8. **Statistics:** warmup policy, sufficient samples, p50/p95/p99/max, raw samples, confidence/quantile method, and contiguous wall-clock frame timing.
9. **Reliability:** no fallback, no deadline miss, deterministic policy stated, resource baseline restored, and receipt chain valid.
10. **Endurance:** sustained run long enough to expose thermal drift, memory/resource leaks, worker rotation, and tail amplification.

## Recommended qualification sequence

1. **Compiler-only contract gate:** all four distinct seqpack or separate programs build from complete artifacts through finalized plans.
2. **Single-step correctness:** one real step including projection/CFG/sample/embedding feedback matches MLX.
3. **15-step dependent correctness:** tokens and intermediate hashes prove recurrence; timing is collected but not yet promoted.
4. **Short latency campaign:** clean trees, pinned binary/export, raw contiguous samples; report pass/fail against 60 ms.
5. **Fallback/failure campaign:** inject failures before and after native receipt acceptance; prove no failed-frame audio/state commit.
6. **Endurance/corpus campaign:** multiple prompts/frames, thermal and tail metrics, zero steady-state compiles, resource baseline, no silent fallback.
7. **Evidence-validator sign-off:** only then replace `Unknown` with qualified PASS or FAIL.

## Limitations

- No live benchmark or model command was run; all numbers come from repository evidence and explicit project guidance.
- The ~70.8 ms value is cited from [`AGENTS.md`](../../AGENTS.md#L134); the raw result file was not identified as a standalone committed JSON during this review.
- Historical artifacts apply to their recorded revisions/hardware/methods, not automatically to the current dirty trees.
- Private-runtime receipts improve provenance but do not independently prove physical ANE placement; see the companion runtime review.
