# ORX-200: One-Frame Depth Transaction Boundary Specification

Date: 2026-07-25
Status: **specification established** — implementation in `voxtream/backends/orion/state.py`
Parent task: ORX-200 (specify one-frame transaction)
Acceptance: *Inputs, staged outputs, authoritative fields, commit point, and failure boundaries are explicit.*

## Purpose

Define the first production transaction boundary for the Orion/ANE depth
backend: one complete depth frame. This spec operationalizes two governing
requirements from the execution PRD:

- **§5.3 — Keep state authoritative outside private runtime.** "Authoritative
  logical positions, sampled codebook tokens, frame identity, and the minimum
  state needed to rebuild execution remain in VoXtream-owned memory. ANE
  surfaces are staged execution state. A transaction commits only after all
  required work for its defined boundary succeeds."
- **§7 — Target Architecture.** "The first production transaction boundary is
  one complete depth frame: all 15 dependent acoustic tokens for both CFG
  branches. Smaller internal step commits may be used for diagnostics, but an
  audio frame cannot be emitted from partially committed mixed-backend state."

The host-side API this spec governs lives in
`voxtream/backends/orion/state.py` and is implemented by `DepthFrameState`
(the authoritative snapshot) and `DepthFrameTransaction` (the staging area).
ORX-403 (host-authoritative transaction state) is enforced by the same code:
failed ANE work cannot mutate committed positions, tokens, or emitted frame
state.

## Frame geometry

One audio frame is the product of three dimensions:

| Dimension | Count | Notes |
|---|---|---|
| Transformer layers | 4 | `DEPTH_SPEC.num_layers` (`voxtream/backends/interface.py`) |
| Dependent codebook steps | 15 | PRD §7 |
| CFG branches | 2 | conditional (0), unconditional (1); see `voxtream/backends/orion/cfg.py` |

A complete frame therefore stages **4 × 15 × 2 = 120** units of ANE work. The
KV cache resets once per frame. From codebook step 2 onward both CFG branches
receive the **same** sampled token; they diverge only via KV-cache history.
The full frame runs on an 80 ms cadence.

## Transaction boundary

A transaction spans exactly one depth frame. It opens against a pre-frame
`DepthFrameState` and either:

1. **commits** — all 120 staged units succeed, the final 15 sampled tokens are
   known, and a NEW committed `DepthFrameState` is constructed; or
2. **rolls back** — any failure (ANE eval error, non-finite output, parity
   mismatch, cancellation, worker death) discards all staged work and returns
   the pre-frame snapshot unchanged.

No intermediate commit exists at the production boundary. Per-step commits may
be used for diagnostics, but **no audio is emitted before commit** and a frame
cannot be assembled from partially committed mixed-backend state (PRD §7).

### Mermaid (mirrors PRD §7)

```mermaid
flowchart LR
    Pre[Pre-frame DepthFrameState] --> Txn[DepthFrameTransaction]
    Txn -->|stage_step x120| Stage[Staging buffer]
    Stage --> Complete{is_complete?}
    Complete -->|no, failure| Rollback[rollback]
    Rollback --> Pre
    Complete -->|yes| Commit[commit]
    Commit --> Post[Committed DepthFrameState]
    Post --> Emit[Emit audio frame]
```

## Inputs

The transaction opens from a pre-frame `DepthFrameState` carrying the
authoritative inputs:

| Field | Type | Role |
|---|---|---|
| `frame_index` | `int` | Monotonic frame counter; identifies the frame about to be produced. |
| `positions` | `int` | Depth-step position counter feeding the KV cache. Advanced by 15 on commit. |
| `sampled_tokens` | `tuple[int, ...]` | Tokens sampled so far this frame, in order. Empty at frame start. |
| `kv_cache_digest` | `str \| None` | Optional diagnostic digest of the backend KV cache. The cache itself lives in the backend. |
| `cfg_abi` | `str` | CFG ABI name in effect (e.g. `orion.cfg.separate-eval/1.0`). |
| `committed` | `bool` | `False` while a transaction is open against this snapshot. |

The KV cache *handle* is held by the backend; only the digest is mirrored here
so a failed transaction never has to touch private-runtime state to recover.

## Staged outputs

Each call to `DepthFrameTransaction.stage_step(step_idx, branch, layer,
hidden_out, logits, sampled_token)` records one unit of ANE work into the
**staging buffer** (a mutable dict owned by the transaction), keyed by
`(step_idx, branch, layer)`. Staged per unit:

| Field | Type | Notes |
|---|---|---|
| `hidden_out` | `np.ndarray` | Per-step hidden state; copied on stage so later caller mutation cannot alter evidence. |
| `logits` | `np.ndarray` | Per-step (per-branch) logits, pre- or post-CFG-combine as produced by the runtime. |
| `sampled_token` | `int` | The token selected at this step. From step 2 onward both branches share this value. |

Staged outputs are **not** authoritative. They exist for parity traces and for
the commit-time construction of the authoritative token tuple. They are
discarded on rollback.

## Authoritative fields

Only the `DepthFrameState` is authoritative. The fields a commit may advance:

| Field | Pre-frame | Post-commit |
|---|---|---|
| `frame_index` | `N` | `N` (identifies this frame) |
| `positions` | `P` | `P + 15` |
| `sampled_tokens` | `()` or partial | full 15-tuple |
| `kv_cache_digest` | digest at open | carried verbatim |
| `cfg_abi` | ABI in effect | carried verbatim |
| `committed` | `False` | `True` |

A committed snapshot is immutable history. The pre-frame snapshot passed to
the transaction is **never mutated** — copy-on-write guarantees it remains a
valid rollback target for the lifetime of the transaction (see "Copy-on-write"
below).

## Commit point

`DepthFrameTransaction.commit(sampled_tokens)` is the sole commit point. It
succeeds only when:

1. `is_complete()` is True — all 120 units (15 steps × 2 branches × 4 layers)
   have staged without error; AND
2. `sampled_tokens` is exactly 15 tokens.

On success it returns a NEW `DepthFrameState` (built via
`DepthFrameState.with_committed_tokens`) with `committed=True`, the full
15-token tuple, and `positions` advanced by 15. The original pre-frame
snapshot is untouched. **No audio is emitted before commit.**

`commit()` raises `ValueError` if the transaction is terminated, staging is
incomplete, or the token count is wrong. A raised commit does not mutate the
pre-frame state; the caller may `rollback()` and retry.

## Failure boundaries

Any of the following triggers `rollback()`, which clears the staging buffer
and returns the pre-frame snapshot unchanged:

- ANE evaluation error (worker error, IOSurface fault, compiler/runtime
  rejection).
- Non-finite output (`NaN` / `inf` in `hidden_out` or `logits`).
- Parity mismatch against the MLX oracle (ORX-404 boundary).
- Cancellation or worker death (ORX-406 watchdog).
- Any exception raised by the runtime between `stage_step` calls.

`rollback()` returns the exact `DepthFrameState` handed to the constructor
(same identity, same value). After rollback the transaction is terminated and
refuses further `stage_step` or `commit` calls; the caller opens a fresh
transaction for the next attempt.

### MLX rebuild continuation (ORX-404)

When a transaction rolls back, the authoritative state is intact but the
backend KV cache may be in an indeterminate state. ORX-404 reconstructs the KV
cache **from the pre-frame `DepthFrameState`** and re-runs the frame on MLX.
Because the pre-frame snapshot carries `positions`, `sampled_tokens`, and the
KV digest, the MLX rebuild continuation matches a clean MLX run from the same
logical state. The Orion surface is never the source of truth for rebuild.

## Copy-on-write

Copy-on-write is the mechanism that satisfies ORX-403 ("failed ANE work cannot
mutate committed positions, tokens, or emitted frame state"). It is enforced
structurally, not by convention:

1. `DepthFrameState` is a **frozen dataclass**. Any in-place assignment raises
   `FrozenInstanceError`. `__post_init__` coerces `sampled_tokens` to a tuple
   and validates length/positions, so even construction cannot leave a
   half-built snapshot.
2. `DepthFrameTransaction` holds the pre-frame snapshot by reference and
   **never calls a mutating API on it**. Staging writes go to the
   transaction's own `_staged` dict.
3. `with_committed_tokens` (used by `commit`) builds the post-frame snapshot
   with `dataclasses.replace`, which constructs a new frozen instance.
4. `stage_step` copies the caller's `hidden_out` / `logits` arrays so later
   caller mutation cannot retroactively alter staged evidence.
5. A terminated transaction (post-commit or post-rollback) refuses further
   `stage_step` / `commit` so a stale reference cannot reopen the boundary.

The net invariant, verified by `tests/test_orion_transaction_state.py`: hold a
reference to the pre-frame snapshot, run a partial transaction that fails and
rolls back, and the snapshot is byte-identical (`committed` still `False`,
`sampled_tokens` still empty, same object identity).

## Reference

- Governing requirements: PRD §5.3, §7
  (`docs/orion-ane-backend-execution-prd.md`).
- Implementation: `voxtream/backends/orion/state.py` — `DepthFrameState`,
  `DepthFrameTransaction`, `StagedStep`, geometry constants.
- CFG ABI: `voxtream/backends/orion/cfg.py` — `SeparateEvalCfgABI`,
  `combine_cfg_logits`.
- Tests: `tests/test_orion_transaction_state.py` (pure Python + NumPy, zero
  ANE budget).
- Related tasks: ORX-201 (load layer programs), ORX-202 (15 dependent steps),
  ORX-203 (guidance/logits), ORX-403 (this state surface), ORX-404 (MLX
  rebuild continuation).
