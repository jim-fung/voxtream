"""Streaming MLX decode path for the Mimi audio codec.

Only the decode-path components are ported: quantizer lookup, upsample,
decoder transformer, and SEANet decoder.  Encode remains on Torch.

Layout convention: MLX uses [B, L, C] (channels last) throughout.
The PyTorch/Moshi checkpoint uses [B, C, L] (channels first) for conv
weights, so every conv weight must be transposed at load time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Weight-layout helpers
# ---------------------------------------------------------------------------

def _conv1d_w(w_pt: mx.array) -> mx.array:
    """PyTorch [C_out, C_in, k] → MLX [C_out, k, C_in]."""
    return mx.transpose(w_pt, (0, 2, 1))


def _convtr_w(w_pt: mx.array) -> mx.array:
    """PyTorch [C_in, C_out, k] → MLX [C_out, k, C_in]."""
    return mx.transpose(w_pt, (1, 2, 0))


# ---------------------------------------------------------------------------
# Streaming causal Conv1d  (stride 1, causal)
# ---------------------------------------------------------------------------

@dataclass
class StreamingConv1d:
    weight: mx.array          # [C_out, k, C_in]
    bias: mx.array | None     # [C_out]
    kernel: int
    _state: mx.array | None = None   # [B, k-1, C_in]

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, C_in]
        k = self.kernel
        if self._state is None:
            pad = mx.zeros((x.shape[0], k - 1, x.shape[2]), dtype=x.dtype)
        else:
            pad = self._state
        full = mx.concatenate([pad, x], axis=1)       # [B, k-1+T, C_in]
        out = mx.conv1d(full, self.weight, stride=1, padding=0)
        if self.bias is not None:
            out = out + self.bias
        self._state = full[:, -(k - 1):, :] if k > 1 else None
        return out

    def reset(self) -> None:
        self._state = None


# ---------------------------------------------------------------------------
# Streaming ConvTranspose1d with overlap-add  (stride s, kernel k)
# ---------------------------------------------------------------------------

@dataclass
class StreamingConvTr1d:
    weight: mx.array          # [C_out, k, C_in]
    bias: mx.array | None     # [C_out]
    stride: int
    kernel: int
    _partial: mx.array | None = None   # [B, k-s, C_out]

    def __call__(self, x: mx.array) -> mx.array:
        s, k = self.stride, self.kernel
        T = x.shape[1]
        raw = mx.conv_transpose1d(x, self.weight, stride=s, padding=0)
        if self.bias is not None:
            raw = raw + self.bias
        out_len = T * s
        if self._partial is None:
            self._partial = mx.zeros((x.shape[0], k - s, raw.shape[2]), dtype=x.dtype)
        # Add previous partial to the first k-s output samples
        head = raw[:, :k - s, :] + self._partial
        tail = raw[:, k - s:out_len, :]
        out = mx.concatenate([head, tail], axis=1)       # [B, out_len, C_out]
        # New partial: last k-s samples of raw
        if self.bias is not None:
            self._partial = raw[:, out_len:out_len + (k - s), :] - self.bias
        else:
            self._partial = raw[:, out_len:out_len + (k - s), :]
        return out

    def reset(self) -> None:
        self._partial = None


# ---------------------------------------------------------------------------
# SEANet ResnetBlock  (ELU → Conv1d k3 dil → ELU → Conv1d k1 + skip)
# ---------------------------------------------------------------------------

class SeanetResnetBlock:
    """ELU → Conv1d(k=3) → ELU → Conv1d(k=1) + identity skip.

    Matches Torch SEANetResnetBlock: block = [ELU, Conv1d(k3), ELU, Conv1d(k1)],
    shortcut = Identity.
    """

    def __init__(self, conv1: StreamingConv1d, conv2: StreamingConv1d):
        self.conv1 = conv1
        self.conv2 = conv2

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv1(nn.elu(x))
        h = self.conv2(nn.elu(h))
        return x + h

    def reset(self) -> None:
        self.conv1.reset()
        self.conv2.reset()


# ---------------------------------------------------------------------------
# SEANet Decoder stage (ConvTr + optional ResnetBlock, preceded by ELU)
# ---------------------------------------------------------------------------

class SeanetDecoderStage:
    """ELU → ConvTranspose1d → ResnetBlock."""

    def __init__(self, convtr: StreamingConvTr1d, block: SeanetResnetBlock):
        self.convtr = convtr
        self.block = block

    def __call__(self, x: mx.array) -> mx.array:
        x = nn.elu(x)
        x = self.convtr(x)
        x = self.block(x)
        return x

    def reset(self) -> None:
        self.convtr.reset()
        self.block.reset()


# ---------------------------------------------------------------------------
# LayerNorm (with weight + bias, unlike RMSNorm)
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.bias = mx.zeros((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.var(x, axis=-1, keepdims=True)
        return self.weight * (x - mean) / mx.sqrt(var + self.eps) + self.bias


# ---------------------------------------------------------------------------
# RoPE (interleaved variant, max_period=10000)
# ---------------------------------------------------------------------------

def _rope_interleaved(x: mx.array, pos: mx.array, dim: int, max_period: int = 10000) -> mx.array:
    """Apply interleaved RoPE to [..., dim] tensor.

    x: [..., dim]  — half = dim // 2 frequency pairs
    pos: [B] or scalar — position(s)
    """
    half = dim // 2
    freqs = 1.0 / (max_period ** (mx.arange(half, dtype=mx.float32) / half))
    if pos.ndim == 0:
        angles = pos * freqs           # [half]
    else:
        angles = pos[:, None] * freqs[None, :]  # [B, half]
    cos = mx.cos(angles).astype(x.dtype)
    sin = mx.sin(angles).astype(x.dtype)
    x1 = x[..., 0::2]                  # even indices
    x2 = x[..., 1::2]                  # odd indices
    rotated = mx.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return rotated.reshape(x.shape)


# ---------------------------------------------------------------------------
# Mimi Transformer Layer
# ---------------------------------------------------------------------------

class MimiTransformerLayer(nn.Module):
    """LN → causal-Attn(RoPE, KV-cache) → LayerScale → +res → LN → GELU FFN → LS → +res.

    Tokens are processed one-at-a-time through the KV cache for strict causality.
    """

    def __init__(self, dim: int = 512, heads: int = 8, ffn: int = 2048, context: int = 250):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.context = context
        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)
        self.in_proj_weight = mx.zeros((3 * dim, dim))
        self.out_proj_weight = mx.zeros((dim, dim))
        self.linear1_weight = mx.zeros((ffn, dim))
        self.linear2_weight = mx.zeros((dim, ffn))
        self.layer_scale_1 = mx.zeros((dim,))
        self.layer_scale_2 = mx.zeros((dim,))
        self._k_cache: list[mx.array] = []
        self._v_cache: list[mx.array] = []
        self._pos: int = 0

    def _attend_one(self, x_token: mx.array) -> mx.array:
        """Process a single token: [B, dim] → [B, dim]."""
        B = x_token.shape[0]
        qkv = x_token @ self.in_proj_weight.T             # [B, 3*dim]
        q, k, v = mx.split(qkv, 3, axis=-1)               # each [B, dim]

        # Reshape to heads
        q = q.reshape(B, self.heads, self.head_dim)       # [B, heads, hd]
        k = k.reshape(B, self.heads, self.head_dim)
        v = v.reshape(B, self.heads, self.head_dim)

        # Interleaved RoPE at current position
        pos = mx.array(self._pos)
        q = _rope_interleaved(q, pos, self.head_dim)
        k = _rope_interleaved(k, pos, self.head_dim)

        # Append to cache
        self._k_cache.append(k)
        self._v_cache.append(v)
        if len(self._k_cache) > self.context:
            self._k_cache = self._k_cache[-self.context:]
            self._v_cache = self._v_cache[-self.context:]

        cached_k = mx.stack(self._k_cache, axis=1)        # [B, S, heads, hd]
        cached_v = mx.stack(self._v_cache, axis=1)

        S = cached_k.shape[1]
        scale = self.head_dim ** -0.5
        # SDPA expects [B, heads, query_len, head_dim]
        q_h = q[:, :, None, :]                              # [B, heads, 1, hd]
        k_h = mx.transpose(cached_k, (0, 2, 1, 3))         # [B, heads, S, hd]
        v_h = mx.transpose(cached_v, (0, 2, 1, 3))

        attn = mx.fast.scaled_dot_product_attention(q_h, k_h, v_h, scale=scale)
        # attn: [B, heads, 1, hd] → [B, dim]
        attn = attn[:, :, 0, :].reshape(B, self.dim)
        return attn @ self.out_proj_weight.T

    def _ffn(self, x: mx.array) -> mx.array:
        h = x @ self.linear1_weight.T                     # [B, T, ffn]
        h = nn.gelu_approx(h)
        return h @ self.linear2_weight.T                  # [B, T, dim]

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, T, dim] — process token by token for causality
        B, T, _ = x.shape
        # Pre-norm attention
        normed = self.norm1(x)                            # [B, T, dim]
        attn_outs = []
        for t in range(T):
            attn_outs.append(self._attend_one(normed[:, t, :]))
            self._pos += 1
        attn_out = mx.stack(attn_outs, axis=1)            # [B, T, dim]
        x = x + self.layer_scale_1 * attn_out
        # FFN (fully parallel across time, no causality needed)
        ffn_out = self._ffn(self.norm2(x))
        x = x + self.layer_scale_2 * ffn_out
        return x

    def reset(self) -> None:
        self._k_cache = []
        self._v_cache = []
        self._pos = 0


# ---------------------------------------------------------------------------
# Mimi Transformer (8 layers, conv_layout = BCT→BTC on enter, BTC→BCT on exit)
# ---------------------------------------------------------------------------

class MimiTransformer(nn.Module):
    def __init__(self, dim: int = 512, heads: int = 8, ffn: int = 2048,
                 layers: int = 8, context: int = 250):
        super().__init__()
        self.layers_list = [
            MimiTransformerLayer(dim, heads, ffn, context) for _ in range(layers)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, dim, T] (conv_layout, channels first)
        x = mx.transpose(x, (0, 2, 1))   # → [B, T, dim]
        for layer in self.layers_list:
            x = layer(x)
        x = mx.transpose(x, (0, 2, 1))   # → [B, dim, T]
        return x

    def reset(self) -> None:
        for layer in self.layers_list:
            layer.reset()


# ---------------------------------------------------------------------------
# Full MLX Mimi Decoder
# ---------------------------------------------------------------------------

class MLXMimiDecoder:
    """Streaming decode-only path for the Mimi audio codec on MLX.

    Per-frame: codes [B, K, 1] → audio [B, 1, 1920].
    Maintains streaming state (conv overlap-add buffers, transformer KV cache).
    """

    def __init__(
        self,
        weights_path: str | Path,
        *,
        num_codebooks: int = 16,
        dtype: mx.Dtype = mx.float16,
    ) -> None:
        self.dtype = dtype
        weights_path = Path(weights_path)
        all_w = mx.load(str(weights_path))

        # --- Quantizer ---
        dim_q = 256
        dim_latent = 512

        # rvq_first: 1 semantic codebook
        emb_sum_first = all_w["quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"]
        cu_first = all_w["quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"]
        self._codebook_0 = (emb_sum_first / mx.maximum(cu_first[:, None], 1e-5)).astype(dtype)  # [2048, 256]
        self._out_proj_0 = _conv1d_w(all_w["quantizer.rvq_first.output_proj.weight"]).astype(dtype)  # [512, 1, 256]

        # rvq_rest: acoustic codebooks (shared input/output proj).
        # Load every codebook present in the checkpoint so the active count
        # can be changed later via set_num_codebooks().
        self._codebooks_rest: list[mx.array] = []
        i = 0
        while f"quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum" in all_w:
            es = all_w[f"quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"]
            cu = all_w[f"quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"]
            self._codebooks_rest.append(
                (es / mx.maximum(cu[:, None], 1e-5)).astype(dtype)
            )
            i += 1
        self.total_codebooks = 1 + len(self._codebooks_rest)
        if not 1 <= num_codebooks <= self.total_codebooks:
            raise ValueError(
                f"num_codebooks must be in [1, {self.total_codebooks}], got {num_codebooks}"
            )
        self.active_codebooks = num_codebooks
        self._out_proj_r = _conv1d_w(all_w["quantizer.rvq_rest.output_proj.weight"]).astype(dtype)  # [512, 1, 256]

        # --- Upsample (depthwise conv-transpose, stride 2, k 4, groups 512, no bias) ---
        up_w = all_w["upsample.convtr.convtr.convtr.weight"]      # [512, 1, 4] PT
        # depthwise: each of 512 channels has a 4-tap filter
        self._upsample_weight = mx.transpose(up_w, (0, 2, 1)).reshape(512, 4).astype(dtype)  # [512, 4]
        self._upsample_partial: mx.array | None = None

        # --- Decoder transformer ---
        self.transformer = MimiTransformer(dim=512, heads=8, ffn=2048, layers=8, context=250)
        for i, layer in enumerate(self.transformer.layers_list):
            p = f"decoder_transformer.transformer.layers.{i}"
            layer.norm1.weight = all_w[f"{p}.norm1.weight"].astype(dtype)
            layer.norm1.bias = all_w[f"{p}.norm1.bias"].astype(dtype)
            layer.norm2.weight = all_w[f"{p}.norm2.weight"].astype(dtype)
            layer.norm2.bias = all_w[f"{p}.norm2.bias"].astype(dtype)
            layer.in_proj_weight = all_w[f"{p}.self_attn.in_proj_weight"].astype(dtype)
            layer.out_proj_weight = all_w[f"{p}.self_attn.out_proj.weight"].astype(dtype)
            layer.linear1_weight = all_w[f"{p}.linear1.weight"].astype(dtype)
            layer.linear2_weight = all_w[f"{p}.linear2.weight"].astype(dtype)
            layer.layer_scale_1 = all_w[f"{p}.layer_scale_1.scale"].astype(dtype)
            layer.layer_scale_2 = all_w[f"{p}.layer_scale_2.scale"].astype(dtype)

        # --- SEANet Decoder ---
        self._init_seanet_decoder(all_w, dtype)

    def _init_seanet_decoder(self, all_w: dict, dtype: mx.Dtype) -> None:
        """Build the SEANet decoder stages from checkpoint keys."""

        def mk_conv(prefix: str) -> StreamingConv1d:
            w = _conv1d_w(all_w[f"{prefix}.weight"]).astype(dtype)
            b_key = f"{prefix}.bias"
            b = all_w[b_key].astype(dtype) if b_key in all_w else None
            k = w.shape[1]
            return StreamingConv1d(weight=w, bias=b, kernel=k)

        def mk_convtr(prefix: str, stride: int) -> StreamingConvTr1d:
            w = _convtr_w(all_w[f"{prefix}.weight"]).astype(dtype)
            b_key = f"{prefix}.bias"
            b = all_w[b_key].astype(dtype) if b_key in all_w else None
            k = w.shape[1]
            return StreamingConvTr1d(weight=w, bias=b, stride=stride, kernel=k)

        def mk_block(prefix: str) -> SeanetResnetBlock:
            c1 = mk_conv(f"{prefix}.block.1.conv.conv")
            c2 = mk_conv(f"{prefix}.block.3.conv.conv")
            return SeanetResnetBlock(c1, c2)

        # [0] init Conv1d(512→1024, k7)
        self._dec_init = mk_conv("decoder.model.0.conv.conv")
        # [2] ConvTr(1024→512, k16, s8) + [3] ResBlock(512)
        stage1 = SeanetDecoderStage(
            mk_convtr("decoder.model.2.convtr.convtr", 8),
            mk_block("decoder.model.3"),
        )
        # [5] ConvTr(512→256, k12, s6) + [6] ResBlock(256)
        stage2 = SeanetDecoderStage(
            mk_convtr("decoder.model.5.convtr.convtr", 6),
            mk_block("decoder.model.6"),
        )
        # [8] ConvTr(256→128, k10, s5) + [9] ResBlock(128)
        stage3 = SeanetDecoderStage(
            mk_convtr("decoder.model.8.convtr.convtr", 5),
            mk_block("decoder.model.9"),
        )
        # [11] ConvTr(128→64, k8, s4) + [12] ResBlock(64)
        stage4 = SeanetDecoderStage(
            mk_convtr("decoder.model.11.convtr.convtr", 4),
            mk_block("decoder.model.12"),
        )
        self._dec_stages = [stage1, stage2, stage3, stage4]
        # [14] final Conv1d(64→1, k3) — preceded by ELU
        self._dec_final = mk_conv("decoder.model.14.conv.conv")

    # -------------------------------------------------------------------
    # Streaming state
    # -------------------------------------------------------------------

    def reset_streaming(self) -> None:
        self._upsample_partial = None
        self.transformer.reset()
        self._dec_init.reset()
        for s in self._dec_stages:
            s.reset()
        self._dec_final.reset()

    # -------------------------------------------------------------------
    # Decode one frame: codes [B, K, 1] → audio [B, 1, 1920]
    # -------------------------------------------------------------------

    def decode(self, codes: mx.array) -> mx.array:
        """codes: [B, K, 1] int → audio [B, 1, frame_size]."""
        if codes.shape[1] != self.active_codebooks:
            raise ValueError(
                f"expected {self.active_codebooks} codebooks, got {codes.shape[1]}"
            )
        B = codes.shape[0]
        # ---- 1. Quantizer decode (stateless) ----
        c0 = codes[:, 0, :]                                   # [B, 1]
        emb0 = self._codebook_0[c0]                           # [B, 1, 256]
        emb0 = mx.conv1d(emb0, self._out_proj_0, stride=1)   # [B, 1, 512]

        emb_r = mx.zeros((B, 1, 256), dtype=self.dtype)
        for i, cb in enumerate(self._codebooks_rest[: self.active_codebooks - 1]):
            ci = codes[:, i + 1, :]                           # [B, 1]
            emb_r = emb_r + cb[ci]                            # [B, 1, 256]
        emb_r = mx.conv1d(emb_r, self._out_proj_r, stride=1)  # [B, 1, 512]

        latent = emb0 + emb_r                                 # [B, 1, 512] at 12.5 Hz

        # ---- 2. Upsample (12.5 → 25 Hz, depthwise conv-tr) ----
        up = self._depthwise_upsample(latent)                 # [B, 2, 512]

        # ---- 3. Decoder transformer ----
        # Transformer expects [B, dim, T] (conv layout) but we have [B, T, dim]
        up_bct = mx.transpose(up, (0, 2, 1))                  # [B, 512, 2]
        t_out = self.transformer(up_bct)                      # [B, 512, 2]
        x = mx.transpose(t_out, (0, 2, 1))                   # [B, 2, 512]

        # ---- 4. SEANet decoder ----
        x = self._dec_init(x)                                # [B, 2, 1024]
        for stage in self._dec_stages:
            x = stage(x)                                     # progressively upsample
        x = nn.elu(x)
        x = self._dec_final(x)                               # [B, T_out, 1]

        return mx.transpose(x, (0, 2, 1))                    # [B, 1, T_out]

    def _depthwise_upsample(self, x: mx.array) -> mx.array:
        """Depthwise conv-transpose, stride 2, kernel 4, groups 512, no bias."""
        # x: [B, 1, 512]
        # Each channel c: input val * kernel[c] → 4 output vals
        # raw[b, :, c] = x[b, 0, c] * weight[c, :]  (outer product)
        B = x.shape[0]
        x_flat = x[:, 0, :]                                   # [B, 512]
        raw = x_flat[:, :, None] * self._upsample_weight[None, :, :]  # [B, 512, 4]
        raw = mx.transpose(raw, (0, 2, 1))                   # [B, 4, 512]

        if self._upsample_partial is None:
            self._upsample_partial = mx.zeros((B, 2, 512), dtype=x.dtype)
        out = raw[:, :2, :] + self._upsample_partial          # [B, 2, 512]
        self._upsample_partial = raw[:, 2:, :]                # [B, 2, 512]
        return out


# ---------------------------------------------------------------------------
# Torch-compatible adapter
# ---------------------------------------------------------------------------

class MLXMimiAdapter:
    """Drop-in replacement for the Torch Mimi model's decode/streaming surface.

    ``encode`` is NOT implemented — keep prompt encoding on Torch.

    Scope notes versus the Moshi ``MimiModel`` API:
    - ``streaming(batch_size)`` records the expected batch; ``decode``
      validates against it (default 1).
    - ``reset_streaming(reset_mask)`` only supports a full reset
      (``None`` or an all-True mask); selective per-batch reset raises
      ``NotImplementedError``.
    - ``to(dtype)`` is a no-op: the dtype is fixed at construction.
    """

    sample_rate = 24000
    frame_rate = 12.5
    frame_size = 1920
    channels = 1

    def __init__(
        self,
        weights_path: str | Path,
        *,
        num_codebooks: int = 16,
        dtype: mx.Dtype = mx.float16,
    ) -> None:
        self._decoder = MLXMimiDecoder(weights_path, num_codebooks=num_codebooks, dtype=dtype)
        self._streaming = False
        self._batch_size = 1
        self.total_codebooks = self._decoder.total_codebooks
        self.cardinality = 2048

    @property
    def num_codebooks(self) -> int:
        return self._decoder.active_codebooks

    def eval(self):
        return self

    def to(self, dtype):
        # Dtype is fixed at construction; kept as a chainable no-op for
        # interface compatibility with the Torch loader call sites.
        return self

    def set_num_codebooks(self, n: int) -> None:
        if not 1 <= n <= self.total_codebooks:
            raise ValueError(
                f"num_codebooks must be in [1, {self.total_codebooks}], got {n}"
            )
        self._decoder.active_codebooks = n

    def decode(self, codes):
        """Decode codes [B, K, 1] → audio [B, 1, 1920].

        Accepts mx.array, torch.Tensor, or numpy. Returns mx.array for mx
        input, numpy float32 for torch/numpy input (caller expects numpy).
        """
        if isinstance(codes, mx.array):
            if codes.shape[0] != self._batch_size:
                raise ValueError(
                    f"expected batch size {self._batch_size}, got {codes.shape[0]}"
                )
            return self._decoder.decode(codes)
        # Convert from torch/numpy → mx.array
        import torch as _torch
        if isinstance(codes, _torch.Tensor):
            codes_np = codes.detach().cpu().numpy()
        else:
            codes_np = np.asarray(codes)
        if codes_np.shape[0] != self._batch_size:
            raise ValueError(
                f"expected batch size {self._batch_size}, got {codes_np.shape[0]}"
            )
        codes_mx = mx.array(codes_np.astype(np.int32))
        audio = self._decoder.decode(codes_mx)
        mx.eval(audio)
        return np.array(audio, copy=True).astype(np.float32)

    def streaming(self, batch_size: int = 1):
        from contextlib import contextmanager

        self._batch_size = batch_size

        @contextmanager
        def _ctx():
            self._decoder.reset_streaming()
            self._streaming = True
            try:
                yield self
            finally:
                self._streaming = False

        return _ctx()

    def reset_streaming(self, reset_mask=None) -> None:
        if reset_mask is not None:
            mask = np.asarray(reset_mask)
            if not bool(mask.all()):
                raise NotImplementedError(
                    "selective per-batch reset is not supported by MLXMimiAdapter"
                )
        self._decoder.reset_streaming()

    @property
    def current_streaming(self):
        return self._streaming
