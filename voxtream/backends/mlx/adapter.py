"""Torch-facing adapter for the validated MLX transformer bundle.

Prompt preparation, semantic sampling, and speaker/VAD helpers remain in
Torch during this migration. This adapter moves the three autoregressive
transformers to MLX while preserving VoXtream's sink-window and
codebook-cache semantics. Audio codec decode is handled separately by
:class:`voxtream.backends.mlx.mimi.MLXMimiAdapter`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from voxtream.backends.orion.adapter import DepthOverrideResult

import mlx.core as mx
import numpy as np
import torch

from voxtream.backends.mlx.model import MLXTransformerBundle
from voxtream.config import SpeechGeneratorConfig
from voxtream.utils.model import (
    create_dynamic_la_masks,
    create_mask,
    get_mask,
    sample_semantic_token,
)


# --- Boundary-crossing telemetry (MLX-BL-001) ---
#
# Thread-safe accumulator for Torch↔NumPy↔MLX transfer instrumentation.
# Counts calls, byte volumes, and elapsed time so hot-path crossings can be
# profiled without external tooling.


@dataclass
class CrossingCounters:
    """Per-direction boundary-crossing counters."""

    to_mx_calls: int = 0
    to_mx_bytes: int = 0
    to_mx_elapsed_s: float = 0.0
    to_torch_calls: int = 0
    to_torch_bytes: int = 0
    to_torch_elapsed_s: float = 0.0


@dataclass
class CrossingTelemetry:
    """Thread-safe accumulator for boundary-crossing instrumentation.

    Call :meth:`snapshot` to get a read-only :class:`CrossingCounters`.
    Call :meth:`reset` at frame boundaries to get per-frame deltas.
    """

    _counters: CrossingCounters = field(default_factory=CrossingCounters)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record_to_mx(self, nbytes: int, elapsed: float) -> None:
        with self._lock:
            self._counters.to_mx_calls += 1
            self._counters.to_mx_bytes += nbytes
            self._counters.to_mx_elapsed_s += elapsed

    def record_to_torch(self, nbytes: int, elapsed: float) -> None:
        with self._lock:
            self._counters.to_torch_calls += 1
            self._counters.to_torch_bytes += nbytes
            self._counters.to_torch_elapsed_s += elapsed

    def snapshot(self) -> CrossingCounters:
        """Return a point-in-time copy of the current counters."""
        with self._lock:
            return CrossingCounters(
                to_mx_calls=self._counters.to_mx_calls,
                to_mx_bytes=self._counters.to_mx_bytes,
                to_mx_elapsed_s=self._counters.to_mx_elapsed_s,
                to_torch_calls=self._counters.to_torch_calls,
                to_torch_bytes=self._counters.to_torch_bytes,
                to_torch_elapsed_s=self._counters.to_torch_elapsed_s,
            )

    def reset(self) -> CrossingCounters:
        """Reset counters and return the previous values (for delta reads)."""
        with self._lock:
            prev = CrossingCounters(
                to_mx_calls=self._counters.to_mx_calls,
                to_mx_bytes=self._counters.to_mx_bytes,
                to_mx_elapsed_s=self._counters.to_mx_elapsed_s,
                to_torch_calls=self._counters.to_torch_calls,
                to_torch_bytes=self._counters.to_torch_bytes,
                to_torch_elapsed_s=self._counters.to_torch_elapsed_s,
            )
            self._counters = CrossingCounters()
            return prev


# Module-level telemetry instance, shared by the free functions.
# MLXModelAdapter exposes it via crossing_telemetry().
_global_telemetry = CrossingTelemetry()


def _approx_byte_cost(value: object) -> int:
    """Approximate the byte cost of a Torch or MLX tensor or NumPy array."""
    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    nelement = getattr(value, "nelement", None)
    element_size = getattr(value, "element_size", None)
    try:
        if callable(nelement) and callable(element_size):
            return int(nelement()) * int(element_size())
    except Exception:
        pass
    return 0


def _to_mx(tensor: torch.Tensor) -> mx.array:
    """Materialize a Torch value for the MLX runtime boundary.

    Instrumented for MLX-BL-001: records call count, bytes, and elapsed time.
    """
    nbytes = _approx_byte_cost(tensor)
    t0 = time.perf_counter()
    result = mx.array(tensor.detach().cpu().numpy())
    elapsed = time.perf_counter() - t0
    _global_telemetry.record_to_mx(nbytes, elapsed)
    return result


def _to_torch(value: mx.array, *, device: str, dtype: torch.dtype) -> torch.Tensor:
    """Materialize an MLX value for the Torch runtime boundary.

    Instrumented for MLX-BL-001: records call count, bytes, and elapsed time.
    """
    nbytes = _approx_byte_cost(value)
    t0 = time.perf_counter()
    result = torch.from_numpy(np.array(value)).to(device=device, dtype=dtype)
    elapsed = time.perf_counter() - t0
    _global_telemetry.record_to_torch(nbytes, elapsed)
    return result


@dataclass
class _TemporalSink:
    """MLX equivalent of the Torch temporal prompt-and-tail cache policy."""

    audio_window_size: int
    prompt_len: int | None = None
    prompt_phone: torch.Tensor | None = None
    prompt_audio: torch.Tensor | None = None
    phone_tail: list[torch.Tensor] | None = None
    audio_tail: list[torch.Tensor] | None = None
    pos_offset: int = 0

    def __post_init__(self) -> None:
        self.phone_tail = []
        self.audio_tail = []

    def reset(self) -> None:
        self.prompt_len = None
        self.prompt_phone = None
        self.prompt_audio = None
        self.phone_tail = []
        self.audio_tail = []
        self.pos_offset = 0

    def _mask(self, positions: torch.Tensor) -> torch.Tensor:
        assert self.prompt_len is not None
        max_seq_len = self.audio_window_size
        keys = torch.arange(max_seq_len, device=positions.device).view(1, 1, -1)
        pos = positions.unsqueeze(-1)
        causal = keys <= pos
        window = max(1, self.audio_window_size - self.prompt_len)
        start = torch.maximum(pos - (window - 1), positions.new_full((), self.prompt_len))
        return causal & ((keys < self.prompt_len) | (keys >= start))

    def _trim(self) -> None:
        assert self.prompt_len is not None
        tail_limit = min(
            self.audio_window_size // 2,
            max(0, self.audio_window_size - self.prompt_len - 1),
        )
        if tail_limit <= 0:
            self.phone_tail = []
            self.audio_tail = []
        else:
            self.phone_tail = self.phone_tail[-tail_limit:]
            self.audio_tail = self.audio_tail[-tail_limit:]

    def append(self, phone: torch.Tensor, audio: torch.Tensor) -> None:
        if self.prompt_len is None:
            return
        self.phone_tail.append(phone.detach())
        self.audio_tail.append(audio.detach())
        self._trim()

    def context(
        self,
        *,
        positions: torch.Tensor,
        phone: torch.Tensor,
        audio: torch.Tensor,
        global_pos: int | None,
        rebuild,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.prompt_len is None:
            self.prompt_len = int(positions.shape[1])
            self.prompt_phone = phone.detach()
            self.prompt_audio = audio.detach()

        local_positions = positions
        if positions.shape[1] == 1:
            if global_pos is None:
                global_pos = int(positions[0, -1].item())
            local_pos = global_pos - self.pos_offset
            if local_pos >= self.audio_window_size:
                self._trim()
                assert self.prompt_phone is not None and self.prompt_audio is not None
                if self.phone_tail:
                    cached_phone = torch.cat([self.prompt_phone, *self.phone_tail], dim=1)
                    cached_audio = torch.cat([self.prompt_audio, *self.audio_tail], dim=2)
                else:
                    cached_phone, cached_audio = self.prompt_phone, self.prompt_audio
                rebuild(cached_phone, cached_audio)
                self.pos_offset = global_pos - cached_phone.shape[1]
            local_positions = positions - self.pos_offset
        # Torch's KV cache is preallocated to 625 slots, so its mask carries
        # that full key axis. MLX only retains populated K/V entries.
        active_keys = int(local_positions.max().item()) + 1
        return local_positions, self._mask(local_positions)[..., :active_keys]


class MLXModelAdapter:
    """Drop-in frame-model surface backed by ``MLXTransformerBundle``."""

    def __init__(
        self,
        config: SpeechGeneratorConfig,
        weights_path: str,
        *,
        device: str,
        dtype: torch.dtype,
        quantize: int = 0,
        quantize_bits: int = 8,
        model_config_params: dict | None = None,
    ) -> None:
        from dataclasses import fields as _dc_fields

        from voxtream.model import ModelConfig

        self.config = config
        self.device = device
        self.dtype = dtype
        self.bundle = MLXTransformerBundle(
            weights_path,
            quantize=quantize,
            quantize_bits=quantize_bits,
        )
        if model_config_params is None:
            raise ValueError(
                "MLXModelAdapter requires model_config_params from "
                "load_generator_assets() so window/lookahead settings match "
                "the checkpoint; refusing to fall back to hardcoded values."
            )
        field_names = {f.name for f in _dc_fields(ModelConfig)}
        model_config = ModelConfig(
            **{k: v for k, v in model_config_params.items() if k in field_names}
        )
        self.model_config = model_config
        self.audio_window_size = model_config.audio_window_size
        self.phone_window_size = model_config.phone_window_size
        self.max_look_ahead = model_config.max_look_ahead
        self.num_phone_states = model_config.num_phone_states
        # Audio embedding stride: previously hardcoded as the literal 2050
        # (= mimi_vocab_size + 2 special tokens). Derive it from validated
        # model metadata so a checkpoint/config mismatch fails at load time
        # rather than silently selecting wrong embedding rows.
        self.audio_vocab_stride = int(model_config.audio_vocab_size)
        if self.audio_vocab_stride <= 0:
            raise ValueError(
                f"audio_vocab_stride must be positive, got {self.audio_vocab_stride}"
            )
        expected_table_rows = self.audio_vocab_stride * config.num_codebooks
        table_rows = int(self.bundle.audio_embeddings.shape[0])
        if table_rows != expected_table_rows:
            raise ValueError(
                "audio_embeddings table shape is incompatible with "
                f"audio_vocab_stride={self.audio_vocab_stride} and "
                f"num_codebooks={config.num_codebooks}: expected "
                f"{expected_table_rows} rows, got {table_rows}."
            )
        self.phone_former_mask = create_dynamic_la_masks(
            self.max_look_ahead, self.phone_window_size, 2048
        )
        self.temp_former_causal_mask = create_mask(
            self.audio_window_size, self.audio_window_size
        )
        self.dep_former_causal_mask = create_mask(
            config.num_codebooks, self.audio_window_size
        )
        self.sink = _TemporalSink(self.audio_window_size)
        self._batch_arange_cache: tuple[int, torch.device, torch.Tensor] | None = None
        # Telemetry stashed by an optional depth_override closure (ORX-502).
        # Stays None on the default MLX path; set when the Orion depth adapter
        # drives the depth loop and reports per-frame placement back to itself.
        self._last_depth_override_telemetry = None

    def reset_caches(self) -> None:
        self.bundle.reset()
        self.sink.reset()

    @staticmethod
    def crossing_telemetry() -> CrossingTelemetry:
        """Return the global boundary-crossing telemetry accumulator.

        MLX-BL-001: provides call counts, byte volumes, and elapsed time
        for Torch↔NumPy↔MLX transfers. Use ``snapshot()`` for cumulative
        reads or ``reset()`` at frame boundaries for per-frame deltas.
        """
        return _global_telemetry

    @staticmethod
    def crossing_snapshot() -> CrossingCounters:
        """Convenience: point-in-time copy of crossing counters."""
        return _global_telemetry.snapshot()

    @staticmethod
    def reset_crossing_telemetry() -> CrossingCounters:
        """Reset crossing counters and return the previous values."""
        return _global_telemetry.reset()

    def _batch_arange(self, batch_size: int, device: torch.device) -> torch.Tensor:
        cached = self._batch_arange_cache
        if cached is not None and cached[0] == batch_size and cached[1] == device:
            return cached[2]
        indices = torch.arange(batch_size, device=device)
        self._batch_arange_cache = (batch_size, device, indices)
        return indices

    def reorder_phone_emb(
        self, phone_emb: torch.Tensor, phoneme_embedding_indices: torch.Tensor
    ) -> torch.Tensor:
        batch, sequence, phones = phoneme_embedding_indices.shape
        batch_indices = self._batch_arange(batch, phoneme_embedding_indices.device)
        batch_indices = batch_indices.view(batch, 1, 1).expand(batch, sequence, phones)
        return phone_emb[batch_indices, phoneme_embedding_indices].sum(dim=2)

    def extract_phoneme_embeddings(
        self,
        phone_tokens: torch.Tensor,
        input_pos: torch.Tensor | None = None,
        phoneme_embedding_indices: torch.Tensor | None = None,
        prompt_len: int | None = None,
    ) -> torch.Tensor:
        if input_pos is None:
            input_pos = torch.arange(phone_tokens.shape[1], device=phone_tokens.device)[None]
        sequence = phone_tokens.shape[1] - (prompt_len or 0)
        mask_index = min(sequence // self.max_look_ahead, self.max_look_ahead - 1)
        mask = get_mask(
            self.phone_former_mask[mask_index].to(phone_tokens.device), input_pos
        )
        hidden = self.bundle.phone(_to_mx(phone_tokens), _to_mx(input_pos), _to_mx(mask))
        phone_emb = _to_torch(hidden, device=self.device, dtype=self.dtype)
        if phoneme_embedding_indices is not None:
            phone_emb = self.reorder_phone_emb(phone_emb, phoneme_embedding_indices)
        return phone_emb

    def project_speaker(self, speaker: torch.Tensor) -> mx.array:
        return _to_mx(speaker) @ self.bundle.spk_emb_proj.T

    def _audio_embeddings(self, tokens: torch.Tensor) -> mx.array:
        shifts = torch.arange(self.config.num_codebooks, device=tokens.device).view(1, -1, 1)
        # Stride is validated at adapter load against the embedding-table shape.
        shifted = tokens + self.audio_vocab_stride * shifts
        return self.bundle.audio_embeddings[_to_mx(shifted)]

    def _temporal_hidden(self, phone: torch.Tensor, audio: torch.Tensor) -> mx.array:
        audio_emb = self._audio_embeddings(audio)
        return _to_mx(phone) + mx.sum(audio_emb, axis=1)

    def _rebuild_temporal(self, phone: torch.Tensor, audio: torch.Tensor) -> None:
        positions = torch.arange(phone.shape[1], device=phone.device)[None].repeat(phone.size(0), 1)
        _, mask = self.sink.context(
            positions=positions,
            phone=phone,
            audio=audio,
            global_pos=None,
            rebuild=lambda *_: None,
        )
        self.bundle.temp_former.reset()
        self.bundle.temporal(
            self._temporal_hidden(phone, audio), _to_mx(positions), _to_mx(mask)
        )

    def generate_frame(
        self,
        *,
        config: SpeechGeneratorConfig,
        phone_emb: torch.Tensor,
        audio_tokens: torch.Tensor,
        input_pos: torch.Tensor,
        spk_embeddings: mx.array | None,
        cfg_gamma: float,
        spk_rate_weight: float,
        cur_spk_rate_cnt: torch.Tensor,
        target_spk_rate_cnt: torch.Tensor,
        global_pos: int | None = None,
        capture=None,
        depth_override: Callable[
            ["MLXModelAdapter", mx.array, mx.array, mx.array],
            "DepthOverrideResult",
        ]
        | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one phone + temporal + depth frame.

        When ``depth_override`` is None (the default) the in-process MLX depth
        loop runs unchanged. When a callable is supplied (ORX-502 Orion depth
        adapter), it replaces the depth loop: it receives ``(self, current,
        c0_sample, dep_token_positions)`` and returns a
        :class:`~voxtream.backends.orion.adapter.DepthOverrideResult` carrying
        the 15 sampled depth tokens and the override's telemetry. The caller
        (phone + temporal + c0 sampling) is identical on both paths, so an
        override is a drop-in replacement for the depth loop only.
        """
        local_pos, mask = self.sink.context(
            positions=input_pos,
            phone=phone_emb,
            audio=audio_tokens,
            global_pos=global_pos,
            rebuild=self._rebuild_temporal,
        )
        temporal = self.bundle.temporal(
            self._temporal_hidden(phone_emb, audio_tokens),
            _to_mx(local_pos),
            _to_mx(mask),
        )
        last_hidden = temporal[:, -1, :]
        c0_logits = _to_torch(
            self.bundle.semantic_logits(last_hidden), device=self.device, dtype=torch.float32
        )
        c0_sample, pred_shift, cur_spk_rate_cnt = sample_semantic_token(
            config=config,
            logits=c0_logits,
            cfg_gamma=cfg_gamma,
            cur_spk_rate_cnt=cur_spk_rate_cnt,
            target_spk_rate_cnt=target_spk_rate_cnt,
            spk_rate_weight=spk_rate_weight,
            num_states=self.num_phone_states,
            codebook_size=self.config.mimi_vocab_size + 2,
        )
        if capture is not None:
            capture("c0_logits", c0_logits)
            capture("c0_sample", c0_sample)
            capture("pred_shift", pred_shift)

        c0_embed = self.bundle.audio_embedding(_to_mx(c0_sample), 0)
        c0_embed = mx.repeat(c0_embed, temporal.shape[0], axis=0)
        if spk_embeddings is not None:
            last_hidden = last_hidden + spk_embeddings * config.spk_proj_weight
        current = mx.concatenate([last_hidden[:, None, :], c0_embed], axis=1)

        self.bundle.dep_former.reset()

        if depth_override is not None:
            # ORX-502: an external backend (Orion) owns the depth loop. The
            # hook receives the pre-depth ``current`` ([2, 2, 1024] cond/uncond)
            # and returns a DepthOverrideResult carrying the 15 sampled depth
            # tokens (as an mlx array [2, 15]) and override telemetry.
            #
            # If the override returns ``depth_tokens=None`` it is signaling
            # that Orion could not serve the frame (eval failure, missing
            # export dir, etc.) and the MLX depth loop should run instead —
            # the ORX-404 continuation. We simply fall through to the normal
            # MLX depth loop below, which reads from the same ``current`` the
            # override received. This guarantees the fallback is byte-identical
            # to a clean MLX run (zero loop duplication).
            result = depth_override(
                self,
                current,
                _to_mx(c0_sample),
                mx.arange(0, 2)[None, :],  # placeholder positions
            )
            # Always surface the override's telemetry (success or fallback).
            self._last_depth_override_telemetry = result.telemetry
            if result.depth_tokens is not None:
                frame = _to_torch(
                    mx.concatenate([_to_mx(c0_sample), result.depth_tokens], axis=1),
                    device=self.device,
                    dtype=torch.long,
                )
                return frame, pred_shift, cur_spk_rate_cnt
            # depth_tokens is None: override signaled fallback; fall through to
            # the MLX depth loop below, which runs from the same ``current``.

        cfg_ac = config.cfg_ac_gamma
        depth_step = 0
        depth_samples: list[mx.array] = []

        for codebook in range(1, config.num_codebooks):
            seq_len = current.shape[1]
            positions = mx.arange(depth_step, depth_step + seq_len)[None, :]
            depth_step += seq_len

            depth_h = self.bundle.depth(current, positions)[:, -1, :]
            logits = depth_h @ self.bundle.audio_head[codebook - 1]

            if cfg_ac is not None:
                cond = logits[0:1]
                uncond = logits[1:2]
                logits = cond * cfg_ac + (1.0 - cfg_ac) * uncond
            ci_idx = mx.argmax(logits, axis=-1)
            ci_sample = ci_idx[:, None]

            if capture is not None:
                capture(f"dep_h_{codebook}", _to_torch(depth_h, device=self.device, dtype=self.dtype))
                capture(f"ci_sample_{codebook}", _to_torch(ci_sample, device=self.device, dtype=torch.long))

            depth_samples.append(ci_sample)
            ci_embed = self.bundle.audio_embeddings[ci_sample + codebook * self.audio_vocab_stride]
            current = mx.repeat(ci_embed, temporal.shape[0], axis=0)

        if depth_samples:
            all_depth = mx.concatenate(depth_samples, axis=1)
            frame = _to_torch(
                mx.concatenate([_to_mx(c0_sample), all_depth], axis=1),
                device=self.device,
                dtype=torch.long,
            )
        else:
            frame = c0_sample.clone()

        if input_pos.shape[1] == 1:
            self.sink.append(phone_emb, audio_tokens)
        return frame, pred_shift, cur_spk_rate_cnt
