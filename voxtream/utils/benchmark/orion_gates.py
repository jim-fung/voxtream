"""Committed Orion numerical gate definitions (PRD §10.2).

These thresholds are the single auditable source of truth for Orion depth-layer
parity and latency gates.  They are referenced by
:func:`voxtream.utils.benchmark.evidence.validate_orion_chain_result` so that
Orion diagnostic artifacts cannot silently drift past a gate.

**Important:** the one-layer thresholds are PRD §10.2 *proposal values* that
require calibration against Torch/MLX FP16 on real checkpoint fixtures before
they can be enforced as hard gates.  The depth-loop (four-layer) gate is left
as ``None`` because no committed threshold exists yet — stages without a gate
are reported as warnings, not errors.
"""

from __future__ import annotations

# Depth-loop time budget.  The complete depth loop (4 layers × 15 codebook
# steps × 2 CFG branches) must leave at least this many ms of the 80 ms frame
# budget for temporal generation, Mimi decode, orchestration, and transport.
DEPTH_BUDGET_MS = 60

# Numerical parity gates, keyed by the gate scope recorded in Orion result JSON.
# A value of ``None`` means the gate is not yet committed — the validator will
# emit a warning instead of raising.
ORION_NUMERICAL_GATES: dict[str, dict[str, float | None]] = {
    # One-layer hidden-state parity (PRD §10.2 proposal).
    "canonical-fixture-input-hard-gate": {"max_abs": 0.03, "relative_l2": 0.005},
    # Four-layer + final-norm accumulation — no committed gate yet.
    "fp16-accumulation-envelope": {"max_abs": None, "relative_l2": None},
}

# Schemas accepted by the Orion chain-result validator.
COMPATIBLE_ORION_SCHEMAS = {
    "orion.voxtream.depth-chain-result/1.1",
    "orion.voxtream.aggregate-layer-result/1.0",
    "voxtream.orion.g-diagnostic-index/1.0",
    "voxtream.orion.multichunk-probe/1.0",
}
# NOTE: depth-loop evidence schemas (voxtream.orion.depth-loop/1.1) live in
# schema.py as COMPATIBLE_DEPTH_LOOP_SCHEMAS and are consumed by
# validate_depth_loop_evidence() in evidence.py.  Do not duplicate them here.

__all__ = [
    "COMPATIBLE_ORION_SCHEMAS",
    "DEPTH_BUDGET_MS",
    "ORION_NUMERICAL_GATES",
]
