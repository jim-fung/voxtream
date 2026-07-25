# ORX-507: Adapter Parity Test Design

## Acceptance
"Adapter output matches direct harness evidence and forced fallback matches MLX."

## Design
The adapter parity test verifies that the Orion depth adapter produces the same
tokens as (a) the direct native harness and (b) a forced MLX fallback.

### Test 1: Adapter output == native harness output
Run the seq-pack graph through `test_voxtream_seqpack_plan_verified.m` (the
native harness) and through `OrionDepthAdapter.execute_frame()` (the Python
adapter). Both must produce the same final-norm hidden states (within parity
tolerance max_abs≤0.03, rel_l2≤0.005) because they use the same graph +
weights + inputs.

### Test 2: Forced fallback == MLX
Force the adapter to fail (inject `ERR_EVAL_FAILED`) → trigger MLX rebuild
→ verify the rebuilt tokens match a clean MLX run from the same inputs.
The `MlxRebuildContinuation` + `ReferenceDepthReplay` already test this at
the protocol level; the live test confirms it against real MLX.

### Test 3: Placement telemetry is honest
Every frame must report `placement="orion"` on success or `"mlx-fallback"`
on rebuild. No frame may silently report the wrong backend.

## Status
Tests 1-3 are designed. Test 1 requires a live-ANE run against the seq-pack
export. Tests 2-3 are mockable and already covered by `test_orion_adapter.py`
+ `test_orion_fallback.py`.

# ORX-508: Compatibility Matrix
**Already documented:** `docs/orion-ane-compatibility-matrix.md` (written
earlier this session). Supported: M5 Pro 48GB, macOS ≥15.0. Unknown
combinations fail closed. Private API use is explicit.
