"""Native MLX transformer bundle for VoXtream.

This owns the three embedding-free transformer decoders and their surrounding
embedding/projection weights. Prompt/audio codec work deliberately remains
outside the bundle until the complete stream boundary is moved off Torch.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from voxtream.backends.mlx.loader import (
    DEPTH_SPEC,
    PHONE_SPEC,
    TEMPORAL_SPEC,
    load_decoder,
)


class MLXTransformerBundle:
    """Load and execute all checkpoint transformer-side VoXtream weights."""

    def __init__(
        self,
        weights_path: Path | str,
        *,
        dtype: mx.Dtype = mx.float16,
        quantize: int = 0,
        quantize_bits: int = 8,
    ) -> None:
        weights_path = Path(weights_path)
        self.phone_former = load_decoder(weights_path, PHONE_SPEC, dtype=dtype)
        self.temp_former = load_decoder(weights_path, TEMPORAL_SPEC, dtype=dtype)
        self.dep_former = load_decoder(weights_path, DEPTH_SPEC, dtype=dtype)
        if quantize:
            import mlx.nn as nn
            # The 15-step depth loop dominates steady-state latency and remains
            # within the numerical gate at INT4. Quantizing temporal caused
            # materially larger activation drift for negligible RTF benefit.
            nn.quantize(
                self.dep_former,
                group_size=quantize,
                bits=quantize_bits,
                class_predicate=lambda name, module: isinstance(module, nn.Linear),
            )
        weights = mx.load(str(weights_path))
        self.phone_embeddings = weights["phone_embeddings.weight"].astype(dtype)
        self.audio_embeddings = weights["audio_embeddings.weight"].astype(dtype)
        self.spk_emb_proj = weights["spk_emb_proj.weight"].astype(dtype)
        self.sem_head = weights["sem_head.weight"].astype(dtype)
        self.audio_head = weights["audio_head"].astype(dtype)
        self.dtype = dtype

    def reset(self) -> None:
        self.phone_former.reset()
        self.temp_former.reset()
        self.dep_former.reset()

    def phone(
        self,
        phone_tokens: mx.array,
        positions: mx.array,
        attention_mask: mx.array,
    ) -> mx.array:
        hidden = self.phone_embeddings[phone_tokens]
        return self.phone_former.decode(
            hidden, positions, attention_mask, use_cache=False
        )

    def temporal(
        self,
        hidden: mx.array,
        positions: mx.array,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        return self.temp_former.decode(hidden, positions, attention_mask)

    def depth(
        self,
        hidden: mx.array,
        positions: mx.array,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        return self.dep_former.decode(hidden, positions, attention_mask)

    def semantic_logits(self, hidden: mx.array) -> mx.array:
        return hidden @ self.sem_head.T

    def acoustic_logits(self, hidden: mx.array, codebook: int) -> mx.array:
        if not 1 <= codebook <= self.audio_head.shape[0]:
            raise ValueError(f"codebook must be in [1, {self.audio_head.shape[0]}]")
        return hidden @ self.audio_head[codebook - 1]

    def audio_embedding(self, tokens: mx.array, codebook: int, vocab_size: int = 2050) -> mx.array:
        return self.audio_embeddings[tokens + codebook * vocab_size]
