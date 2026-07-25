# ORX Decision 002: User Override to Exceed the Bounded Diagnostic Compile Budget for the ORX-102 2048-Channel Conv1x1 Probe

Date: 2026-07-25
Status: **pass** — the 2048 conv1x1 probe compiled (delta = 1, M5 Pro). This
is a **feasibility result only**: it proves the ANE compiler accepts conv MAC
routing at 2048 channels. It does **not** close ORX-102 (acceptance needs a
reversible layout + branch-isolation proof on the production plan path) and
does **not** authorize production use of channel-packing.

VoXtream revision and dirty state: `cbc1be9` dirty (uncommitted: benchmark
endurance JSON, `tests/test_orion_compare.py`, `voxtream/backends/orion/compare.py`
— none touch the export/plan/compile path under test).
Orion revision and dirty state: `0c729dd` dirty — `M compiler/frontends/voxtream_depth.c`
(adds `orion_frontend_voxtream_depth_probe_conv_adapter`), `M tests/test_voxtream_probe_channels.m`
(adds the `VOXTREAM_PROBE_KIND=conv` weight-blob path). Both dirty files are
the probe under test and must be committed or their hash recorded in evidence
before the run (PRD §11, §13).
Hardware and OS: Apple M5 Pro 48 GB, macOS (darwin 27.0.0, arm64).
Parent task: `ORX-102` (channel-packed CFG candidate; PRD §8 Workstream 1).

## Question

Does the M5 Pro ANE compiler accept a 2048×2048 conv1x1 graph (the
load-bearing op for channel-packed CFG), given that:

- the 2048-channel **identity** surface compiles and evaluates
  (`Orion/tests/test_voxtream_probe_channels.m`, Orion `0c729dd`, PASSED,
  delta=1, weight-free elementwise-add at 2048ch × seq=32), **but**
- conv MAC routing at the channel-packed dimension (2048) was never tested,
  and the earlier 2048-conv rejection was a **probe artifact** — a malformed
  weight blob missing the 128-byte BLOBFILE header — now corrected and
  validated by the 1024-channel conv sanity-check pass?

The identity probe proved I/O surface / channel-layout support only. Conv MAC
routing at 2048 channels is the open question on which the channel-packed CFG
redesign (§6.3 ordering item 3, the leading candidate) stands or falls.

## Measured bottleneck or failure

This is not a latency miss; ORX Decision 001 already records that. This
record exists because the **bounded diagnostic compile budget is exhausted**
at 10/10, and the decisive experiment has not yet run.

Budget ledger, honestly accounted:

| # | Attempt | Source | Outcome |
|---|---|---|---|
| 1–8 | G008 multi-chunk + aggregate-layer probe runs | `docs/orion-ane-g008-decision.md` | consumed |
| 9 | ORX-102 identity channel-count probe, Orion `0c729dd` | `cbc1be9` ledger reconcile | PASSED, delta=1, I/O surface only |
| 10 | ORX-102 1024-channel conv sanity check | this run | PASSED, delta=1 — **budget-discipline error** |
| 11 | ORX-102 2048-channel conv probe (decisive) | this record | **NOT RUN** |

The 10th attempt was a **budget-discipline error**: a 1024-channel conv
sanity check was run instead of the approved decisive 2048-channel probe.
The 1024 pass did validate the corrected BLOBFILE-header weight-blob path
(the fix for the earlier malformed-blob artifact), but it consumed the last
bounded attempt without answering the load-bearing question. The earlier
2048-conv rejection was not a compiler rejection of the op class — it was a
malformed weight blob missing the 128-byte BLOBFILE header (`bytes[0]=0x01`,
`[4]=0x02`, `[64:68]=deadbeef`, `[68]=0x01`, le32 payload size at [72], le32
data offset=128 at [80]); the corrected path now produces a valid single-tensor
BLOBFILE and the 1024 conv compiled against it.

Per-process `orion_compile_count()` is at 1, far below the 90/process safety
threshold and the ~119 empirical limit (PRD §4.1, §5.5, §12). The 10-attempt
bounded ledger is a **program-level accounting** discipline, separate from the
per-process 90/119 limits. The program-level ledger is exhausted; the
per-process headroom is large. The override authorizes one program-level
attempt beyond the ledger, not a relaxation of the per-process safety threshold.

**User override (dekal, 2026-07-25):** one additional bounded compile is
authorized to run the decisive 2048 conv probe. This is the only budget-
consuming probe authorized by this record (§6.2 one-hypothesis rule).

## Hypothesis

**Exactly one budget-consuming hypothesis (PRD §6.2):** the M5 Pro ANE
compiler accepts a 2048×2048 conv1x1 graph with a valid single-tensor
BLOBFILE weight blob at seq=32, falsifying the prior rejection (which was a
weight-blob artifact, not an op-class rejection).

This is the §6.3 ordering item 3 feasibility gate for the channel-packed CFG
candidate. The stage-level evidence that justifies this as the next probe
(rather than jumping to sequence-packing or graph fusion):

- The depth-loop miss is dominated by **evaluation count and per-eval host
  overhead** (Epic I: per-iteration ANE eval mean 2.03 ms; loop adds ~0.24 ms
  per branch per step from surface management and branch switching; total
  p99 70.8 ms vs 60 ms). Channel-packing halves evaluations (150 → 75) and
  removes per-branch surface switching — the measured dominant cost. This is
  §6.3 item 3, not item 1/2 (readback/residency are not the bottleneck here:
  IOSurface piping already removes in-step host round-trips).
- The identity probe (`0c729dd`) already proved the **I/O surface** accepts
  2048 channels at seq=32. The only untested dimension is conv MAC routing at
  2048 — exactly what this probe tests.
- Sequence-packing (`ORX-103`) is the fallback only if causal/positional
  isolation is proven (PRD §6.3 item 3 caveat; `orion-ane-orx-103-sequence-pack-proof.md`).
  It is not selected by this record.

This probe tests **compiler acceptance of the op class only**, not numerical
correctness, not branch isolation, and not end-to-end latency. A pass moves
ORX-102 from "compiler-unknown" to "compiler-viable"; it does not satisfy
ORX-102's acceptance row ("Branches remain isolated and plan validation covers
reversible layout").

## Correctness invariants (cannot regress, PRD §5.1)

The full §5.1 model-semantics invariant set is retained unchanged by this
diagnostic hypothesis. The probe touches none of them — it compiles a
synthetic weight-blob conv graph outside the production plan path. The four
the user named as load-bearing for this record are marked **(load-bearing)**;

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
  marked diagnostic-only, mirroring the G008 aggregate-layer probe discipline.
  It does not modify, bypass, or weaken the production plan-verified path.
- **(load-bearing)** Content-addressed checkpoint export; reproducible
  (G009 schema `aggregate-blobs/1.1`). Unchanged.
- **(load-bearing)** No steady-state per-codebook compilation; compile-budget
  safety threshold 90/process. This probe is a one-shot diagnostic, not
  steady-state. The per-process count is 1 (≪90); the override is
  program-level ledger only.
- **(load-bearing)** Authoritative state outside private runtime; failed
  transactions cannot commit. The probe emits no audio, advances no
  positions, and holds no stream state.
- MLX as correctness oracle and emergency fallback. Unchanged; MLX remains
  the parity oracle for any future channel-packed candidate that proceeds
  past this feasibility probe.

Any future step that would weaken one of these (e.g., adopting channel-packing
without a branch-isolation proof, or routing production weights through the
legacy compile path) is a §5.1 **separate explicit decision**, not a silent
continuation of this probe.

## Implementation bound

1 fresh compile (the 2048 conv probe), maximum 1 attempt. **Stop immediately
on `compile_delta > 1` or on compiler rejection** — the probe test enforces
this as a hard guard (`if (compile_delta > 1) return 1;`). No retry, no
parameter sweep, no second op class. If the probe rejects, the candidate is
rejected at this dimension and the next §6.3 candidate is selected via a new
record — this record does not authorize probing 1536, 1024-packed, or any
other dimension.

## Expected private compiles

1 (program-level; the per-process `orion_compile_count()` is expected to
advance from 1 to at most 2 on success, 1 on rejection — well inside the
90/process threshold).

## Maximum private attempts

1.

## Command

```bash
cd /Users/dekal/tooling/Orion && \
  VOXTREAM_PROBE_KIND=conv \
  VOXTREAM_PROBE_CHANNELS=2048 \
  VOXTREAM_PROBE_SEQ=32 \
  ./build/tests/test_voxtream_probe_channels
```

Prerequisites before running (PRD §12, §13): commit or hash-record the two
dirty Orion files (`voxtream_depth.c`, `test_voxtream_probe_channels.m`);
confirm a fresh worker process; record `compile_count_before` from the
test's own print. This record must be handed to
`voxtream-ane-budget-gatekeeper` for approval before the compile runs — this
document authorizes the override at the program level but does not itself
grant the compile.

## Raw artifacts

- Probe source: `Orion/tests/test_voxtream_probe_channels.m` (dirty),
  `Orion/compiler/frontends/voxtream_depth.c` (dirty, conv adapter at the
  `orion_frontend_voxtream_depth_probe_conv_adapter` symbol).
- Predecessor identity probe evidence: Orion commit `0c729dd`
  (2048ch × seq=32 identity, PASSED, delta=1).
- Predecessor 1024 conv sanity check: PASSED, delta=1 (the budget-discipline
  error; not separately committed — accounted here).
- Budget ledger: `AGENTS.md` §"Compile budget" and
  `docs/orion-ane-g008-decision.md` §"Aggregate Complete-Layer Gate"
  (currently 9/10; must be reconciled to 10/10 + this override).
- Failed-evidence source for the redesign driver:
  `benchmarks/orion-ane-depth-loop-result.json` (Epic I, p99 70.8 ms).

## Numerical result

**PASS.** Probe output (verbatim):

```
=== Orion channel-count probe (ORX-102) ===
  channels (d): 2048
  seq (s):      32
  kind:         conv (d×d linear projection)
  MIL size:     1142 bytes
  compile_count_before: 0
  compile_count_after:  1

PROBE PASS: conv @ 2048 channels @ seq=32 COMPILED (delta=1)
  -> Channel-packed CFG at this dimension is COMPILER-VIABLE for this op class.
```

`compile_delta = 1` (within the hard guard of ≤ 1). The 2048×2048 conv1x1
graph compiled against a valid single-tensor BLOBFILE weight blob. This
**falsifies the prior rejection** (which was a malformed-weight-blob
artifact, not an op-class limit).

## Latency result

Not measured by this probe. A compile-acceptance pass enables the ORX-102
implementation work, whose latency is measured separately under ORX-104
(end-to-end candidate benchmark) against the 60 ms depth allocation.

## Energy/thermal result

Not measured by this probe.

## Failure/resource result

None. No worker anomaly, no surface leak, no unexpected repeated compilation
(PRD §12 step 7). The hard `compile_delta > 1` guard did not trip.

## Observed compile count

`compile_count_before = 0`, `compile_count_after = 1`, `compile_delta = 1`.
Per-process count is now at 1 (≪ 90 safety threshold). Program-level bounded
ledger is now **10/10 + 1 override = 11 consumed**; the bounded diagnostic
budget is exhausted and any further compile requires a new override record.

## Decision

**pass.** The M5 Pro ANE compiler accepts a 2048×2048 conv1x1 with a valid
single-tensor BLOBFILE at seq=32. This is a feasibility result only:
- It does **not** close ORX-102 (acceptance = "Branches remain isolated and
  plan validation covers reversible layout").
- It does **not** authorize production use of channel-packing.
- It **does** remove the compiler-viability blocker on the channel-packed
  CFG candidate, the leading §6.3 redesign hypothesis for the Epic I
  70.8 ms depth-loop miss.

## Next task or redesign

Implement the channel-packed CFG candidate on the **production plan-verified
path**: a reversible layout (block-diagonal weights so the two CFG branches
cannot mix) plus a branch-isolation proof (analogous to
`orion-ane-orx-103-sequence-pack-proof.md` but for the channel axis), then
benchmark under ORX-104 against the 60 ms depth allocation. The first
production-shape compile of that candidate is a **separate** budget-consuming
decision (new override required — the bounded diagnostic budget is now
exhausted), not a continuation of this probe.

## Authority and cross-links

- This record is filed under PRD §6.2 (bounded redesign record) and §15
  (template). The budget override is authorized under PRD §5.5 ("Spend
  private compiler budget deliberately") and §12 (compile-budget protocol)
  as an explicit user exception to the program-level ledger, recorded here
  rather than applied silently. The per-process 90/119 safety thresholds are
  **not** overridden.
- **§4.3 evidence-status table:** no row changes. The "CFG semantics" row
  remains "Two separate fixture evaluations only / Select and freeze
  production ABI" — this probe does not freeze the ABI. The budget override
  is a process event, not an evidence-state change.
- **ORX-102 acceptance row** (PRD §8 Workstream 1): referenced, not
  satisfied. Acceptance is "Branches remain isolated and plan validation
  covers reversible layout"; this probe is a compiler-feasibility sub-step
  that must precede that work.
- **Cross-repo IDs (PRD §11):** this is decision `ORX-002` in both VoXtream
  (`docs/orion-ane-orx-decision-002.md`) and the Orion evidence trail. The
  Orion binary under test is `0c729dd` dirty; its revision and dirty state
  must be recorded in the probe evidence before the run.
- **Ledger reconciliation required (out of scope for this record):**
  `AGENTS.md` §"Compile budget" and `docs/orion-ane-g008-decision.md` currently
  state 9/10; they must be updated to 10/10 (1024 conv sanity check) plus
  this authorized 11th attempt before or alongside the probe run. This is the
  budget-gatekeeper's ledger, not this record's claim.
