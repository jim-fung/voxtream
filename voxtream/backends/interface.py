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
