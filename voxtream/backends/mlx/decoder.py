"""Embedding-free Llama 3.2 decoder in MLX.

Parameter names intentionally mirror the PyTorch checkpoint. This lets MLX
load the selected safetensors keys without a conversion or transpose pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from voxtream.backends.interface import TransformerSpec


@dataclass
class MLXKVCache:
    keys: list[mx.array | None]
    values: list[mx.array | None]

    @classmethod
    def create(cls, num_layers: int) -> "MLXKVCache":
        return cls([None] * num_layers, [None] * num_layers)

    def reset(self) -> None:
        self.keys[:] = [None] * len(self.keys)
        self.values[:] = [None] * len(self.values)


class RMSNorm(nn.Module):
    """Checkpoint-compatible RMSNorm; Torchtune names the scale ``scale``."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.scale = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.scale, self.eps)


class Attention(nn.Module):
    def __init__(self, spec: TransformerSpec):
        super().__init__()
        self.num_heads = spec.num_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.dim // spec.num_heads
        self.q_proj = nn.Linear(spec.dim, spec.dim, bias=False)
        self.k_proj = nn.Linear(spec.dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.dim, self.num_kv_heads * self.head_dim, bias=False)
        self.output_proj = nn.Linear(spec.dim, spec.dim, bias=False)

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        cache: MLXKVCache | None,
        layer: int,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        batch, tokens, _ = x.shape
        q = self.q_proj(x).reshape(batch, tokens, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, tokens, self.num_kv_heads, self.head_dim)
        q = _apply_rope(q, positions)
        k = _apply_rope(k, positions)
        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))

        if cache is not None and cache.keys[layer] is not None:
            k = mx.concatenate([cache.keys[layer], k], axis=2)
            v = mx.concatenate([cache.values[layer], v], axis=2)
        if cache is not None:
            cache.keys[layer] = k
            cache.values[layer] = v

        scale = self.head_dim**-0.5
        if attention_mask is not None:
            if attention_mask.shape[-1] != k.shape[2]:
                raise ValueError(
                    "attention_mask key length must match the active MLX KV length "
                    f"({attention_mask.shape[-1]} != {k.shape[2]})"
                )
            mask = attention_mask[:, None, :, :]
        elif tokens > 1:
            key_len = k.shape[2]
            prior = key_len - tokens
            allowed = mx.arange(key_len)[None, :] <= (
                prior + mx.arange(tokens)[:, None]
            )
            mask = allowed[None, None, :, :]
        else:
            mask = None

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=scale, mask=mask
        )
        out = mx.transpose(out, (0, 2, 1, 3)).reshape(batch, tokens, -1)
        return self.output_proj(out)


class MLP(nn.Module):
    def __init__(self, spec: TransformerSpec):
        super().__init__()
        self.w1 = nn.Linear(spec.dim, spec.hidden_dim, bias=False)
        self.w2 = nn.Linear(spec.hidden_dim, spec.dim, bias=False)
        self.w3 = nn.Linear(spec.dim, spec.hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class Layer(nn.Module):
    def __init__(self, spec: TransformerSpec):
        super().__init__()
        self.attn = Attention(spec)
        self.mlp = MLP(spec)
        self.sa_norm = RMSNorm(spec.dim, eps=1e-5)
        self.mlp_norm = RMSNorm(spec.dim, eps=1e-5)

    def __call__(self, x, positions, cache, layer, attention_mask=None):
        x = x + self.attn(
            self.sa_norm(x), positions, cache, layer, attention_mask
        )
        return x + self.mlp(self.mlp_norm(x))

    def forward_functional(
        self,
        x: mx.array,
        positions: mx.array,
        cached_k: mx.array,
        cached_v: mx.array,
        attention_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Pure forward: cached K/V passed and returned as arrays (compile-safe)."""
        h = self.sa_norm(x)
        attn = self.attn
        batch, tokens, _ = h.shape
        q = attn.q_proj(h).reshape(batch, tokens, attn.num_heads, attn.head_dim)
        k = attn.k_proj(h).reshape(batch, tokens, attn.num_kv_heads, attn.head_dim)
        v = attn.v_proj(h).reshape(batch, tokens, attn.num_kv_heads, attn.head_dim)
        q = _apply_rope(q, positions)
        k = _apply_rope(k, positions)
        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))

        k = mx.concatenate([cached_k, k], axis=2)
        v = mx.concatenate([cached_v, v], axis=2)

        scale = attn.head_dim**-0.5
        if attention_mask is not None:
            mask = attention_mask[:, None, :, :]
        elif tokens > 1:
            key_len = k.shape[2]
            prior = key_len - tokens
            allowed = mx.arange(key_len)[None, :] <= (
                prior + mx.arange(tokens)[:, None]
            )
            mask = allowed[None, None, :, :]
        else:
            mask = None

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=scale, mask=mask
        )
        out = mx.transpose(out, (0, 2, 1, 3)).reshape(batch, tokens, -1)
        x = x + attn.output_proj(out)
        x = x + self.mlp(self.mlp_norm(x))
        return x, k, v


class MLXDecoder(nn.Module):
    """Llama decoder whose checkpoint keys match ``{former}.*`` suffixes."""

    def __init__(self, spec: TransformerSpec):
        super().__init__()
        self.spec = spec
        self.layers = [Layer(spec) for _ in range(spec.num_layers)]
        self.norm = RMSNorm(spec.dim, eps=1e-5)
        self.cache = MLXKVCache.create(spec.num_layers)

    def reset(self) -> None:
        self.cache.reset()

    def decode(
        self,
        hidden: mx.array,
        positions: mx.array | None = None,
        attention_mask: mx.array | None = None,
        *,
        use_cache: bool = True,
    ) -> mx.array:
        """Decode continuous embeddings with optional explicit boolean attention."""
        if positions is None:
            start = 0
            if use_cache and self.cache.keys[0] is not None:
                start = self.cache.keys[0].shape[2]
            positions = mx.arange(start, start + hidden.shape[1])[None, :]
        for index, layer in enumerate(self.layers):
            cache = self.cache if use_cache else None
            hidden = layer(hidden, positions, cache, index, attention_mask)
        return self.norm(hidden)


def _llama3_scaled_inv_freq(
    half_dim: int,
    base: float = 500_000.0,
    scale_factor: float = 32.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    old_context_len: float = 8192.0,
) -> mx.array:
    """Port of Torchtune's Llama3ScaledRoPE frequency scaling."""
    freqs = 1.0 / (base ** (mx.arange(half_dim, dtype=mx.float32) / half_dim))
    wavelen = (2.0 * mx.pi) / freqs
    low_wavelen = old_context_len / low_freq_factor
    high_wavelen = old_context_len / high_freq_factor
    scaled = freqs / scale_factor
    smooth = (old_context_len / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    blended = (1.0 - smooth) * scaled + smooth * freqs
    return mx.where(
        wavelen < high_wavelen,
        freqs,
        mx.where(wavelen > low_wavelen, scaled, blended),
    )


def _apply_rope(x: mx.array, positions: mx.array, base: float = 500_000.0) -> mx.array:
    """Llama 3.2's scaled, interleaved RoPE with explicit positions."""
    half = x.shape[-1] // 2
    inv_freq = _llama3_scaled_inv_freq(half, base=base)
    angles = positions.astype(mx.float32)[..., None] * inv_freq
    cos = mx.cos(angles)[:, :, None, :]
    sin = mx.sin(angles)[:, :, None, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = mx.stack([even * cos - odd * sin, odd * cos + even * sin], axis=-1)
    return rotated.reshape(x.shape).astype(x.dtype)
