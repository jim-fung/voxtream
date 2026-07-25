"""Backend-neutral transformer contracts.

Audio codec, prompt handling, and sampling deliberately stay outside this
interface. A backend owns only continuous transformer inference and its KV
state, so a frame crosses framework boundaries at most once in each direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TransformerSpec:
    name: str
    num_layers: int
    num_heads: int
    num_kv_heads: int
    dim: int
    hidden_dim: int
    max_seq_len: int


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    available: bool
    detail: str = ""


class DecoderBackend(Protocol):
    """Embedding-free Llama decoder used by phone, temporal, and depth paths."""

    def reset(self) -> None: ...

    def decode(self, hidden, positions=None, attention_mask=None, use_cache=True): ...


class DepthBackend(Protocol):
    """Backend-neutral depth-frame transaction (ORX-500).

    A depth backend produces the 15 dependent acoustic codebook tokens for one
    audio frame from the logical frame inputs. The contract is deliberately
    free of IOSurface / private-runtime types so MLX, Torch, and the Orion
    adapter all satisfy it: the generator crosses the backend boundary at most
    once per frame in each direction.

    Implementations MUST be transactional (PRD §5.3, ORX-403): a failed frame
    cannot emit audio or advance committed positions. The Orion adapter
    enforces this via :class:`OrionRunner` + :class:`DepthFrameTransaction`:
    on Orion failure the adapter rolls back the transaction and returns a
    fallback signal that causes the MLX adapter to run its own depth loop from
    the same pre-depth state — byte-identical to a clean MLX run. MLX is
    inherently transactional because each frame is a clean forward pass.

    Inputs (logical, host-owned):
        last_hidden  — post-speaker-projection hidden ``(B, dim)`` (B=2 for CFG)
        c0_sample    — the semantic token seeding the depth loop
        positions    — depth-step position counter for the KV cache
        cfg_ac_gamma — the acoustic CFG scale in effect

    Outputs:
        tokens       — the 15 acoustic tokens ``(c1..c15)``, committed
        placement    — which backend actually served the frame (telemetry)
    """

    def generate_depth_frame(
        self,
        *,
        last_hidden,
        c0_sample: int,
        positions: int,
        cfg_ac_gamma: float,
    ):
        """Return ``(tokens, placement)`` for one depth frame.

        ``tokens`` is a 15-element sequence of committed acoustic codebook
        tokens. ``placement`` reports which backend served the frame
        (e.g. ``"orion"`` or ``"mlx-fallback"``) so the generator can surface
        fallback telemetry honestly (ORX-504).
        """
        ...


PHONE_SPEC = TransformerSpec(
    name="phone_former",
    num_layers=6,
    num_heads=8,
    num_kv_heads=2,
    dim=1024,
    hidden_dim=4096,
    max_seq_len=2048,
)

TEMPORAL_SPEC = TransformerSpec(
    name="temp_former",
    num_layers=12,
    num_heads=16,
    num_kv_heads=4,
    dim=1024,
    hidden_dim=4096,
    max_seq_len=625,
)

DEPTH_SPEC = TransformerSpec(
    name="dep_former",
    num_layers=4,
    num_heads=8,
    num_kv_heads=2,
    dim=1024,
    hidden_dim=8192,
    max_seq_len=16,
)
