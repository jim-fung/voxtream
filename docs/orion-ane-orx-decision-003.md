# ORX Decision 003: Channel-Packed Depth-Layer Graph (Block-Diagonal Weights)

Date: 2026-07-25
Status: **failed-design** — the M5 Pro ANE bundle verifier rejected the full
2048-channel block-diagonal depth-layer graph (delta=0, pre-counter). Per PRD
§6.4 this retires the **channel-packed CFG architecture at this dimension /
graph-shape**, not the Orion program. The leading §6.3 ordering item-3
candidate (channel-pack) is retired at 2048 channels with the full
block-diagonal depth-layer graph; the §6.3 item-3 secondary candidate
(sequence-pack, ORX-103) and item-4 (four-layer fusion, ORX-304) remain open.

VoXtream revision and dirty state: `349b2a0`; untracked
`benchmarks/endurance-600s-thermal.json`, `benchmarks/endurance-60s.json`, and
this document itself. None touch the export / plan / compile path under test.
Orion revision and dirty state: `9e83b76`; modified
`compiler/frontends/voxtream_depth.c`, `compiler/frontends/voxtream_depth.h`,
`tests/test_voxtream_probe_channels.m` — these three files **are the probe under
test** (the `depth_layer` probe kind) and must be committed or hash-recorded in
evidence per PRD §11/§13.
Hardware and OS: Apple M5 Pro 48 GB, macOS (darwin 27.0.0, arm64).
Parent task: `ORX-102` (channel-packed CFG candidate; PRD §8 Workstream 1),
itself the leading redesign hypothesis for the Epic I depth-loop miss recorded
in ORX Decision 001.

## Plain-English summary

ORX-002 proved the chip accepts a 2048-channel conv1x1 (the isolated
load-bearing op, delta=1). This decision built the actual "engine": the full
channel-packed depth-layer graph (RMSNorm → Q/K/V → RoPE → GQA → Wo → MLP) with
the two voice-guidance branches wired through **block-diagonal weights** so they
cannot mix, then ran ONE chip test. The ANE **bundle verifier** rejected the
composite graph (Code=10, `verifyBundleAtPath: invalid model`) — a different
error class than the earlier malformed-blob MIL rejection (Code=1), and a
rejection that happens **before the success counter advances** (delta=0). The
isolated 2048 conv still compiles (ORX-002 stands); the **composite graph** at
this dimension does not.

## Question

Does the M5 Pro ANE compiler accept a full channel-packed depth-layer graph
(RMSNorm → Q/K/V projections → RoPE → GQA attention → output projection →
MLP, all at 2048 channels with block-diagonal weights), given that the
isolated 2048-channel conv1x1 already compiles (ORX-002)?

**Answer: no.** The composite block-diagonal depth-layer graph at 2048 channels
is rejected by the ANE bundle verifier (Code=10). The isolated 2048 conv1x1
(ORX-002) is unaffected.

## Measured bottleneck or failure

This is a **compiler/verifier rejection**, not a latency miss. ORX Decision 001
already records the Epic I latency miss (p99 70.8 ms vs 60 ms depth allocation,
`benchmarks/orion-ane-depth-loop-result.json`); this record concerns only the
channel-packed redesign candidate advanced against that miss.

The stage-level evidence that made channel-packing the leading §6.3 candidate
is unchanged: the depth loop is dominated by evaluation count and per-eval host
overhead (per-iteration ANE eval mean 2.03 ms; ~0.24 ms per branch per step from
surface management and branch switching; IOSurface piping already removes
in-step host round-trips, so §6.3 items 1–2 are not the bottleneck). What
changed is the **feasibility** of the item-3 channel-pack geometry on M5 Pro at
the production channel count.

The rejection is specific to the **composite graph**. The isolated 2048 conv1x1
(ORX-002, delta=1) is not falsified by this record; conv MAC routing at 2048
channels still compiles. The likely cause of the composite rejection is a
SRAM/model-budget constraint or a weight-shape issue in the synthetic blobs at
the composite scale (MIL 17588 bytes vs 1142 for the isolated conv) — but this
record does not root-cause it, because the redesign order selects the next
candidate rather than authorizing a dimension sweep on a rejected geometry
(§6.4).

## Hypothesis (exactly one, §6.2)

The channel-packed depth-layer graph compiles and produces finite output at
2048 channels with block-diagonal weights (n_heads 8→16, n_kv_heads 2→4,
head_dim 128 unchanged), proving the two CFG branches can run in ONE ANE
evaluation without cross-branch contamination.

**This is the §6.3 ordering item-3 candidate** (packed CFG ABI; channel-pack
geometry). It was selected as the next probe rather than jumping to
sequence-pack or four-layer fusion because conv MAC routing at 2048 — the
load-bearing op for channel-packing — was the only untested dimension after
ORX-002's isolated-conv pass (PRD §6.3 item 3; stage evidence cited above).

## Correctness invariants (cannot regress, PRD §5.1)

The full §5.1 model-semantics invariant set is retained unchanged. This was a
diagnostic compile of a synthetic-weight-blob graph outside the production plan
path; it touches none of the invariants operationally. The four load-bearing for
this record are marked **(load-bearing)**:

- **(load-bearing)** G009 multi-chunk BLOBFILE parity
  (`max_abs ≤ 0.03`, `rel_l2 ≤ 0.005` per layer; depth-loop `rel_l2 ≤ 0.01`;
  acoustic token agreement ≥ 0.95). The probe's synthetic weight blob is
  diagnostic-only and does not flow through the G009 export contract; the
  contract and its parity gate are untouched.
- Current checkpoint, four-layer depth decoder, 15 dependent acoustic steps.
- Llama 3.2 scaled RoPE, GQA, CFG semantics, sampling behavior.
- **(load-bearing)** Plan-derived input/output/allocation/weight binding;
  generated finalized plans
  (`orion_binding_plan_generate` → `validate_finalized` →
  `orion_compile_mil_with_plan`). The probe uses the **legacy raw-MIL compile
  path** (`orion_compile_mil` with a synthetic `weight_dict`), explicitly
  marked diagnostic-only, mirroring the G008 aggregate-layer probe discipline
  and ORX-002. It does not modify, bypass, or weaken the production
  plan-verified path.
- **(load-bearing)** Content-addressed checkpoint export; reproducible
  (G009 schema `aggregate-blobs/1.1`). Unchanged.
- **(load-bearing)** No steady-state per-codebook compilation; compile-budget
  safety threshold 90/process. This probe is a one-shot diagnostic, not
  steady-state. The per-process count is unchanged (the rejection did not
  advance the counter; see Observed compile count); the program-level ledger
  is at 11/10 from ORX-002's authorized override.
- **(load-bearing)** Authoritative state outside private runtime; failed
  transactions cannot commit. The probe emits no audio, advances no positions,
  and holds no stream state.
- MLX as correctness oracle and emergency fallback. Unchanged; MLX remains the
  parity oracle for any candidate that proceeds past a feasibility probe.

The failed-design outcome does not weaken any invariant — it rejects one
geometry of one candidate, within correctness, not around it.

## Implementation bound

Build the graph + validate compiler-only (graph IR, ANE passes, MIL codegen —
all free, zero compiles). ONLY if that is clean, run ONE compile. Max 1
attempt. Stop on `compile_delta > 1` or rejection. **Met.** The bound was
honored: one attempt, delta=0, rejection. No retry, no dimension sweep
(1536/1024-packed/other), no second op class — those are explicitly **not**
authorized by this record (§6.4: a rejected architecture is retired at its
dimension, not re-probed silently).

## Expected private compiles

A priori: 1. **Observed: 0** — the ANE bundle verifier rejected the composite
graph **before the success counter advanced** (see Observed compile count), so
the 12th bounded attempt did NOT consume the ledger. The honest accounting is
"expected 1, consumed 0"; the a priori expectation of 1 was the reason this
record needed an override, but the rejection was pre-counter.

## Maximum private attempts

1.

## Command

```bash
cd /Users/dekal/tooling/Orion && \
  VOXTREAM_PROBE_KIND=depth_layer \
  VOXTREAM_PROBE_CHANNELS=2048 \
  VOXTREAM_PROBE_SEQ=32 \
  ./build/tests/test_voxtream_probe_channels
```

(The probe driver's `depth_layer` kind builds the full block-diagonal
depth-layer graph; compiler-only validation ran first, without consuming budget.)

## Raw artifacts

- Probe source: `Orion/tests/test_voxtream_probe_channels.m` (dirty, the
  `depth_layer` kind), `Orion/compiler/frontends/voxtream_depth.c` and
  `.h` (dirty, depth-layer graph builder).
- Predecessor isolated-conv pass: ORX Decision 002
  (`docs/orion-ane-orx-decision-002.md`), Orion `0c729dd`, 2048 conv1x1,
  PASSED, delta=1 — **still stands**; not falsified by this record.
- Sequence-pack correctness proof (next candidate):
  `docs/orion-ane-orx-103-sequence-pack-proof.md` — compiler-only, zero ANE
  budget; qualifies ORX-103 with **no weight re-engineering**.
- Redesign driver (latency miss): ORX Decision 001
  (`docs/orion-ane-orx-decision-001.md`) and
  `benchmarks/orion-ane-depth-loop-result.json` (Epic I, p99 70.8 ms).
- Budget ledger: `AGENTS.md` §"Compile budget" and
  `docs/orion-ane-g008-decision.md` — currently 11/10 (ORX-002's authorized
  override); this probe consumed 0 and does not change it.

## Numerical result

**FAIL (failed-design at this dimension).** Probe output (verbatim):

```
=== Orion channel-count probe (ORX-102/003) ===
  channels (d): 2048
  seq (s):      32
  kind:         depth_layer (full channel-packed layer graph)
  MIL size:     17588 bytes
  compile_count_before: 0
  compile_count_after:  0

PROBE FAIL: depth_layer @ 2048 channels @ seq=32 REJECTED by ANE compiler (delta=0)
```

Compiler error: `Error Domain=com.apple.appleneuralengine Code=10
"verifyBundleAtPath: invalid model"`.

This is the ANE **post-compile bundle verifier** rejecting the model (Code=10),
**not** the MIL compiler (Code=1 `InvalidMILProgram` that the earlier
malformed-blob rejection produced in ORX-002). The distinction matters: the
graph passed MIL codegen (17588 bytes of MIL were produced) but failed the ANE
bundle verifier that checks the compiled artifact. The isolated 2048 conv1x1
(ORX-002) compiled; the full block-diagonal depth-layer graph at this dimension
does not. The rejection is specific to the **composite graph** — likely a
SRAM/model-budget constraint or a weight-shape issue in the synthetic blobs at
composite scale — and does **not** falsify ORX-002 (conv routing at 2048 still
compiles). It falsifies the **full channel-packed depth-layer graph at 2048
channels with block-diagonal weights**.

## Latency result

Not measured. The graph did not compile, so no latency data exists for this
geometry. The redesign driver latency (Epic I p99 70.8 ms) remains open and is
addressed by whichever candidate next reaches ORX-104.

## Energy/thermal result

Not measured (graph did not compile).

## Failure/resource result

None beyond the verifier rejection itself. No worker anomaly, no surface leak,
no unexpected repeated compilation (PRD §12 step 7). The hard
`compile_delta > 1` guard did not trip (delta=0). The rejection is a clean,
bounded, single-attempt failure.

## Observed compile count

`compile_count_before = 0`, `compile_count_after = 0`, `compile_delta = 0`.
Per-process `orion_compile_count()` is unchanged (≪ 90 safety threshold). The
rejection happened **before the success counter advanced**, so the 12th bounded
attempt **did NOT consume budget**. Program-level bounded ledger remains
**11/10** (ORX-002's authorized override); this probe consumed 0. **Any further
live-ANE compile requires a new override** — the bounded diagnostic budget is
exhausted, and this record does not grant budget.

## Success and abandonment criteria (for this design only, §6.2)

- **Success (a priori):** the full block-diagonal depth-layer graph compiles
  and produces finite output at 2048 channels, `compile_delta = 1`, on the
  isolated probe — moving ORX-102 from "compiler-viable op class" (ORX-002) to
  "compiler-viable composite graph." **Not met.**
- **Abandonment (a priori):** `compile_delta > 1` OR any compiler/verifier
  rejection → **failed-design** at this dimension; retire channel-pack at this
  geometry and select the next §6.3 candidate via a new record. **Met.**

## Decision

**failed-design** for channel-packed CFG at 2048 channels with the full
block-diagonal depth-layer graph. The leading §6.3 ordering item-3 candidate
(channel-pack) is **retired at this dimension/graph-shape** (PRD §6.4). This
retires a **specific architecture at a specific dimension**, not the Orion
program — the program continues at the Experimental delivery level established
by ORX Decision 001.

Scope of the retirement, stated precisely so it is not over- or under-claimed:

- **Retired:** channel-packed CFG with the full block-diagonal depth-layer
  graph (RMSNorm → Q/K/V → RoPE → GQA → Wo → MLP) at 2048 channels, seq=32,
  on M5 Pro, via the legacy raw-MIL diagnostic path with synthetic blobs.
- **NOT retired:** the Orion program; the channel-packed CFG candidate class
  at other dimensions or other (non-composite) graph shapes; ORX-002's
  isolated 2048 conv1x1 result (still passes); the §6.3 redesign order itself.
- **NOT root-caused** here: the composite-rejection cause (SRAM/model-budget
  vs synthetic weight-shape) is left open. Resolving it would be a separate
  diagnostic, not a silent re-probe of the retired geometry — and it is not
  the recommended next step given that a correctness-proven, cheaper-to-
  implement alternative exists within item 3.

## Next task or redesign

Select the next §6.3 candidate. The §6.3 ordering is **not** jumped: item 3
(packed CFG ABI) has two geometries, and only the channel-pack geometry is
retired. The **sequence-pack** geometry (`ORX-103`) is the next item-3
candidate, and it is the recommended next step because:

1. It is **correctness-proven** without any live-ANE compile
   (`docs/orion-ane-orx-103-sequence-pack-proof.md`, compiler-only, zero ANE
   budget). Its decision rule (§"Decision rule for ORX-104") states
   sequence-pack is SELECTED if "channel-pack fails its probe" — **this is now
   the case.**
2. It requires **no weight re-engineering** — only a new block-diagonal causal
   mask constant and a per-branch (duplicated) RoPE cos/sin constant set, plus
   frontend plumbing. The channel-pack failure was a composite-graph rejection
   that sequence-pack sidesteps by growing the sequence axis rather than the
   channel axis.
3. It is **lower correctness risk** than channel-pack (no weight mutation, no
   reversible-layout proof needed) per the ORX-103 proof §5.3.

The fallback after sequence-pack is **four-layer program fusion** (`ORX-304`,
§6.3 item 4), which PRD §8 notes requires its own bounded redesign record
before private hardware compilation.

**Open ORX Decision 004** for sequence-pack (`ORX-103`) implementation.
Decision 004 must (a) carry its own one-hypothesis record, (b) declare
expected/maximum compile counts, (c) inherit the full §5.1 invariant set, and
(d) obtain a fresh Budget-Gatekeeper override — the bounded diagnostic budget
is at 11/10 and this probe consumed 0, so the ledger state is unchanged but
still exhausted.

## Authority and cross-links

- Filed under PRD §6.2 (bounded redesign record), §6.3 (redesign order), §6.4
  (program retirement — a specific architecture retired at its dimension, not
  the program), and §15 (template).
- **§4.3 evidence-status table:** no row changes. The "CFG semantics" row
  remains "Two separate fixture evaluations only / Select and freeze production
  ABI" — a failed-design candidate does not freeze the ABI; it advances
  selection to the next candidate.
- **ORX-102 acceptance row** (PRD §8 Workstream 1): not satisfied and now
  blocked at this dimension. Acceptance is "Branches remain isolated and plan
  validation covers reversible layout"; the composite graph did not reach
  plan validation because it was rejected at the verifier before evaluation.
- **ORX-103 acceptance row** (PRD §8 Workstream 1): "Causal mask and position
  proof shows no cross-branch attention" — **already proven** by
  `orion-ane-orx-103-sequence-pack-proof.md`; eligible for implementation and
  benchmarking under ORX-104 per its own decision rule.
- **Cross-repo IDs (PRD §11):** decision `ORX-003` in both VoXtream
  (`docs/orion-ane-orx-decision-003.md`) and the Orion evidence trail. The
  Orion binary under test is `9e83b76` dirty (three probe files); its revision
  and dirty state must be recorded in the probe evidence.
- **ORX-002 not revoked:** this record explicitly preserves the ORX-002
  isolated-2048-conv1x1 pass (`docs/orion-ane-orx-decision-002.md`). The
  failure here is the composite graph, not the isolated op.
