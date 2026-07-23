"""Real-checkpoint loading for the MLX transformer spike."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from voxtream.backends.interface import (
    DEPTH_SPEC,
    PHONE_SPEC,
    TEMPORAL_SPEC,
    TransformerSpec,
)
from voxtream.backends.mlx.decoder import MLXDecoder

__all__ = [
    "DEPTH_SPEC",
    "PHONE_SPEC",
    "TEMPORAL_SPEC",
    "load_decoder",
    "load_depth_decoder",
    "load_phone_decoder",
    "load_temporal_decoder",
    "load_depth_head",
]


def load_decoder(
    weights_path: Path | str,
    spec: TransformerSpec,
    *,
    dtype: mx.Dtype = mx.float32,
) -> MLXDecoder:
    """Load a named transformer directly from the VoXtream safetensors file."""
    decoder = MLXDecoder(spec)
    all_weights = mx.load(str(weights_path))
    prefix = f"{spec.name}."
    selected = [(key[len(prefix) :], value.astype(dtype)) for key, value in all_weights.items() if key.startswith(prefix)]
    decoder.load_weights(selected, strict=True)
    return decoder


def load_depth_decoder(weights_path: Path | str, *, dtype: mx.Dtype = mx.float32) -> MLXDecoder:
    return load_decoder(weights_path, DEPTH_SPEC, dtype=dtype)


def load_phone_decoder(weights_path: Path | str, *, dtype: mx.Dtype = mx.float32) -> MLXDecoder:
    return load_decoder(weights_path, PHONE_SPEC, dtype=dtype)


def load_temporal_decoder(
    weights_path: Path | str, *, dtype: mx.Dtype = mx.float32
) -> MLXDecoder:
    return load_decoder(weights_path, TEMPORAL_SPEC, dtype=dtype)


def load_depth_head(weights_path: Path | str, *, dtype: mx.Dtype = mx.float32) -> mx.array:
    weights = mx.load(str(weights_path))
    return weights["audio_head"].astype(dtype)
