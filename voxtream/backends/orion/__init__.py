"""Orion direct-ANE preflight for VoXtream.

This is deliberately not an ANE execution backend yet. Orion uses private
macOS APIs and each graph needs a generated binding plan and compiler-only
validation before it may be called from speech generation.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path

from voxtream.backends.interface import BackendCapabilities


ORION_ROOT = Path(__file__).resolve().parents[4] / "Orion"

# Logical token count the depth decoder produces per codebook step.
# Matches DEPTH_SPEC.max_seq_len (interface.py).
DECODE_BUCKET = 16

# Physical sequence axis the ANE private runtime requires.  The runtime
# rejects channel counts above 768 when the sequence axis is below 32, so
# logical bucket-16 is zero-padded to 32 and output tokens [16, 32) are
# discarded at readback.  Every operation is per-token or causally masked,
# so the first DECODE_BUCKET tokens are mathematically exact.  See
# blobs.py:ORION_ANE_SEQ for the same constant and its provenance.
ANE_EXECUTION_SEQ = 32


@dataclass(frozen=True)
class OrionLayerSpike:
    """ABI contract for the first fixed-shape depth-layer experiment."""

    channels: int = 1024
    sequence_bucket: int = DECODE_BUCKET
    execution_seq: int = ANE_EXECUTION_SEQ
    dtype: str = "fp16"
    input_shape: tuple[int, int, int, int] = (1, 1024, 1, DECODE_BUCKET)
    allocation_shape: tuple[int, int, int, int] = (1, 1024, 1, ANE_EXECUTION_SEQ)
    requires_packed_prefix: bool = True
    requires_alphabetical_bindings: bool = True
    requires_uniform_surface_allocations: bool = True
    requires_manual_causal_attention: bool = True


def availability(root: Path | str = ORION_ROOT) -> BackendCapabilities:
    root = Path(root)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return BackendCapabilities("orion", False, "Direct ANE requires Apple Silicon macOS.")
    if not root.is_dir():
        return BackendCapabilities("orion", False, f"Orion checkout not found: {root}")
    if not (root / "Makefile").is_file():
        return BackendCapabilities("orion", False, f"Invalid Orion checkout: {root}")
    return BackendCapabilities(
        "orion",
        True,
        "Preflight only: generate a validated fixed-shape MIL binding plan before execution.",
    )


__all__ = ["ANE_EXECUTION_SEQ", "DECODE_BUCKET", "ORION_ROOT", "OrionLayerSpike", "availability"]
