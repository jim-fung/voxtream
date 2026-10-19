import hashlib
import json
import logging
import time
from dataclasses import asdict, is_dataclass
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Generator, Iterator

import numpy as np
import torch
import torch._inductor.config
from silero_vad import load_silero_vad

torch.set_float32_matmul_precision("medium")
torch._inductor.config.fx_graph_cache = True

from voxtream.config import SpeechGeneratorConfig
from voxtream.utils.generator import (
    DTYPE_MAP,
    configure_cpu_threads,
    select_device,
)
from voxtream.utils.generator.context import FrameState, GenerationContext
from voxtream.utils.generator.helpers import autocast_ctx, empty_device_cache
from voxtream.utils.generator.prompt import prepare_prompt
from voxtream.utils.generator.runtime import (
    SpeakingRateRuntimeState,
    decode_audio_frame,
    init_current_duration_state,
    progress_metadata,
    update_indices_and_tokens,
    update_speaking_rate_history,
    update_speaking_rate_params,
)
from voxtream.utils.generator.setup import (
    load_generator_assets,
    load_generator_model,
    load_mimi_model,
    load_speaker_encoder,
)
from voxtream.utils.generator.text import (
    prepare_non_streaming_text,
    prepare_streaming_text,
)
from voxtream.utils.model import patch_kv_cache_for_cuda_graph
from voxtream.utils.sidon_se import LazySidonSE
from voxtream.utils.text.phonemizer import ESpeak


class SpeechGenerator:
    def __init__(
        self,
        config: SpeechGeneratorConfig,
        spk_rate_config: Dict[str, Dict[str, list | float]] = None,
        compile: bool = False,
        device: str | None = None,
        transformer_backend: str = "torch",
        quantize: int = 0,
        quantize_bits: int = 8,
        depth_backend: str = "default",
        orion_export_dir: str | None = None,
        orion_embeddings_path: str | None = None,
        orion_audio_head_path: str | None = None,
        orion_seqpack_export_dir: str | None = None,
    ):
        self.config = config
        self.logger = logging.getLogger("voxtream")
        self.spk_rate_config = spk_rate_config

        device = select_device(device)
        dtype = DTYPE_MAP[device]
        batch_size = 1 if config.cfg_gamma is None else 2
        if transformer_backend not in {"torch", "mlx"}:
            raise ValueError("transformer_backend must be 'torch' or 'mlx'")
        if transformer_backend == "mlx" and device != "mps":
            raise ValueError("the MLX transformer backend requires device='mps'")
        if transformer_backend == "mlx" and compile:
            raise ValueError("compile=True is not supported by the MLX backend")
        if transformer_backend != "mlx" and quantize:
            raise ValueError("quantize is only supported by the MLX backend")
        if quantize < 0:
            raise ValueError("quantize must be 0 or a positive group size")
        if quantize_bits not in {4, 8}:
            raise ValueError("quantize_bits must be 4 or 8")
        if depth_backend == "orion" and transformer_backend != "mlx":
            raise ValueError(
                "depth_backend='orion' requires transformer_backend='mlx' "
                "(Orion wraps the MLX adapter; phone/temporal stay on MLX)"
            )

        self._warn_unquantized_mlx(transformer_backend, quantize)

        self.compile = compile
        self.quantize = quantize
        self.quantize_bits = quantize_bits
        self._orion_export_dir = (
            Path(orion_export_dir).resolve() if orion_export_dir is not None else None
        )
        self._orion_seqpack_export_dir = (
            Path(orion_seqpack_export_dir).resolve()
            if orion_seqpack_export_dir is not None
            else None
        )
        self._orion_embeddings_path = (
            Path(orion_embeddings_path).resolve()
            if orion_embeddings_path is not None
            else None
        )
        self._orion_audio_head_path = (
            Path(orion_audio_head_path).resolve()
            if orion_audio_head_path is not None
            else None
        )

        if transformer_backend == "mlx":
            from voxtream.backends.mlx.adapter import MLXModelAdapter

            phone_to_token, model_config_params, model_weight_path = load_generator_assets(config)
            model = MLXModelAdapter(
                config,
                str(model_weight_path),
                device=device,
                dtype=dtype,
                quantize=quantize,
                quantize_bits=quantize_bits,
                model_config_params=model_config_params,
            )
        else:
            model, phone_to_token = load_generator_model(
                config=config,
                device=device,
                dtype=dtype,
                batch_size=batch_size,
            )

        self.model = model
        self.transformer_backend = transformer_backend
        self.requested_depth_backend = depth_backend
        self.depth_backend_selection = None
        self.depth_backend_capability = None
        self.depth_backend_selected = (
            "mlx" if transformer_backend == "mlx" else "torch"
        )
        # Orion depth backend: wrap the MLX adapter so depth frames run on the
        # ANE via the Orion subprocess. Phone/temporal stay on MLX. On any
        # Orion failure the adapter falls back to MLX depth (ORX-404).
        if depth_backend == "orion":
            from voxtream.backends.orion.selection import select_depth_backend

            selection = select_depth_backend(
                depth_backend="orion",
                mlx_adapter=model,
                export_dir=orion_export_dir,
                embeddings_path=orion_embeddings_path,
                audio_head_path=orion_audio_head_path,
                max_compiles_per_frame=20,
                fail_closed=False,  # generator must serve frames; fall back to MLX
                seqpack_export_dir=orion_seqpack_export_dir,
            )
            self.depth_backend_selection = selection
            self.depth_backend_capability = selection.capability
            self.depth_backend_selected = (
                "orion" if selection.adapter is not None else "mlx"
            )
            if selection.adapter is not None:
                self.model = selection.adapter
                self.logger.info(
                    "Orion depth backend active (hybrid: ANE depth + MLX phone/temporal)"
                )
                # Pre-warm the persistent worker (compile + first-frame ANE
                # cache warmup) so the first real audio frame isn't slow.
                try:
                    if selection.adapter.warmup():
                        self.logger.info("Orion worker warmed up")
                except Exception as exc:
                    self.logger.warning("Orion warmup failed: %s", exc)
            else:
                self.logger.warning(
                    "Orion depth backend requested but unavailable (%s); "
                    "falling back to MLX depth",
                    selection.capability.detail if selection.capability else "unknown",
                )
        if transformer_backend == "mlx":
            from voxtream.backends.mlx.mimi import MLXMimiAdapter
            from huggingface_hub import hf_hub_download
            import mlx.core as mx
            mimi_path = hf_hub_download(config.mimi_repo, config.mimi_name)
            self.mimi = MLXMimiAdapter(mimi_path, num_codebooks=config.num_codebooks, dtype=mx.float16)
        else:
            self.mimi = load_mimi_model(
                config=config,
                device=device,
                dtype=dtype,
                num_codebooks=config.num_codebooks,
            )
        mimi_prompt = load_mimi_model(
            config=config,
            device=device,
            dtype=dtype,
            num_codebooks=config.num_codebooks,
        )
        spk_enc = load_speaker_encoder(
            config=config,
            device=device,
            dtype=dtype,
        )
        sidon_se = LazySidonSE(
            device=device,
            reload_model=config.sidon_se_reload_model,
            logger=self.logger,
        )
        vad = load_silero_vad()

        self.ctx = GenerationContext(
            config=config,
            logger=self.logger,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            extract_phone_embeddings=self.model.extract_phoneme_embeddings,
            phonemizer=ESpeak(),
            phone_to_token=phone_to_token,
            phoneme_index_map=config.phoneme_index_map,
            mimi_prompt=mimi_prompt,
            spk_enc=spk_enc,
            sidon_se=sidon_se,
            vad=vad,
        )
        self._autocast_ctx = autocast_ctx(device=device, dtype=dtype)

        if transformer_backend == "mlx":
            pass
        elif self.ctx.device == "cuda":
            if compile:
                self.model._temp_former = torch.compile(
                    model=self.model._temp_former, dynamic=False, mode="max-autotune"
                )
                self.model._dep_former_init = torch.compile(
                    model=self.model._dep_former, dynamic=False, mode="max-autotune"
                )
                self.model._dep_former = torch.compile(
                    model=self.model._dep_former, dynamic=False, mode="max-autotune"
                )
            else:
                from moshi.utils.compile import CUDAGraphed

                patch_kv_cache_for_cuda_graph()
                self.model._temp_former = CUDAGraphed(self.model._temp_former)
                self.model._dep_former_init = CUDAGraphed(self.model._dep_former)
                self.model._dep_former = CUDAGraphed(self.model._dep_former)
        elif self.ctx.device == "mps":
            if compile:
                self.model._temp_former = torch.compile(
                    model=self.model._temp_former, dynamic=False, mode="default"
                )
                self.model._dep_former = torch.compile(
                    model=self.model._dep_former, dynamic=True, mode="default"
                )
        else:
            configure_cpu_threads()

        self._mimi_stream_ctx = None
        self._mimi_streaming_started = False

        # In-memory prompt cache: avoids re-encoding the same prompt audio on
        # warm requests (the PRD's ≤250 ms warm first-packet target).  Keyed by
        # (path, mtime, device, dtype, enhance_prompt, apply_vad).
        # Bounded by entry count and total bytes with LRU eviction so a
        # long-lived server cannot grow its device-resident working set
        # unboundedly (GEN-BL-001).
        from voxtream.utils.generator.prompt_cache_lru import BoundedPromptCache

        prompt_cache_entries = int(getattr(config, "prompt_cache_entries", 8) or 8)
        prompt_cache_mb = int(getattr(config, "prompt_cache_mb", 512) or 512)
        self._prompt_cache = BoundedPromptCache(
            max_entries=prompt_cache_entries,
            max_bytes=prompt_cache_mb * 1024 * 1024,
        )
        self._prompt_cache_enabled = getattr(config, "cache_prompt", False)


    @staticmethod
    def _safe_trace_detail(value: object) -> str | None:
        """Return a stable public diagnostic category without exception content."""
        if value is None:
            return None
        return "diagnostic-redacted"

    def _record_execution_completion(self, collector, idx: int, frame) -> None:
        """Capture authoritative backend outcome immediately after model return."""
        from voxtream.execution_trace import (
            ExecutionFrameCompletion,
            ExecutionReceiptFields,
        )

        if hasattr(frame, "detach"):
            frame_np = frame.detach().cpu().numpy()
        else:
            frame_np = np.asarray(frame)
        depth_rows = np.asarray(frame_np)[..., 1:].reshape(-1, 15)
        if depth_rows.shape[1] != 15:
            raise ValueError("completed frame must contain exactly 15 depth tokens")
        depth_tokens = depth_rows[0]
        depth_bytes = np.asarray(depth_tokens, dtype=np.dtype("<i4")).tobytes()
        depth_hash = hashlib.sha256(depth_bytes).hexdigest()
        telemetry = (
            self.model.last_telemetry() if hasattr(self.model, "last_telemetry") else None
        )
        if telemetry is None:
            selection_unavailable = (
                self.requested_depth_backend == "orion"
                and self.depth_backend_selection is not None
                and getattr(self.depth_backend_selection, "adapter", None) is None
            )
            if selection_unavailable:
                capability = self.depth_backend_capability
                gate = getattr(capability, "failed_gate", None) or "unavailable"
                detail = getattr(capability, "detail", None)
                reason = f"capability-probe-failed:{gate}"
                record = ExecutionFrameCompletion(
                    model_frame_index=idx,
                    adapter_frame_id=idx,
                    requested_backend="orion",
                    actual_backend="mlx",
                    attempt_count=0,
                    attempted_backend=None,
                    attempt_outcome="not-attempted",
                    error_code=reason,
                    error_detail=self._safe_trace_detail(detail),
                    transaction_outcome="not-started",
                    depth_tokens_sha256=depth_hash,
                    delayed_by_codec=idx < self.config.audio_delay_frames,
                    fallback_reason=reason,
                )
            else:
                actual = "mlx" if self.transformer_backend == "mlx" else "torch"
                record = ExecutionFrameCompletion(
                    model_frame_index=idx,
                    adapter_frame_id=None,
                    requested_backend=self.requested_depth_backend,
                    actual_backend=actual,
                    attempt_count=1,
                    attempted_backend=actual,
                    attempt_outcome="succeeded",
                    error_code=None,
                    error_detail=None,
                    transaction_outcome="not-applicable",
                    depth_tokens_sha256=depth_hash,
                    delayed_by_codec=idx < self.config.audio_delay_frames,
                )
        else:
            receipt = (
                ExecutionReceiptFields.from_receipt(telemetry.receipt)
                if telemetry.receipt is not None
                else None
            )
            if (
                receipt is not None
                and receipt.ok
                and telemetry.attempt_outcome != "artifact-rejected"
                and (
                    depth_hash != receipt.token_sha256
                    or depth_hash != receipt.tokens_bin_sha256
                )
            ):
                raise ValueError(
                    "completed Orion depth-token hash does not match validated receipt"
                )
            record = ExecutionFrameCompletion(
                model_frame_index=idx,
                adapter_frame_id=telemetry.adapter_frame_id,
                requested_backend=telemetry.requested_backend,
                actual_backend=telemetry.active_backend,
                attempt_count=telemetry.attempt_count,
                attempted_backend=telemetry.attempted_backend,
                attempt_outcome=telemetry.attempt_outcome,
                error_code=telemetry.error_code,
                error_detail=self._safe_trace_detail(telemetry.error_detail),
                transaction_outcome=telemetry.transaction_outcome,
                depth_tokens_sha256=depth_hash,
                delayed_by_codec=idx < self.config.audio_delay_frames,
                fallback_reason=telemetry.fallback_reason,
                receipt=receipt,
            )
        collector.record_completion(record)

    def _build_reproducibility_metadata(
        self, prompt_audio_path: Path, text: str | Generator[str, None, None]
    ) -> dict[str, str] | None:
        """Build redacted, content-addressed metadata for an Orion trace."""
        from voxtream.backends.orion import ORION_ROOT
        from voxtream.utils.provenance import git_is_dirty, git_revision, sha256_file

        if self.requested_depth_backend != "orion":
            return None

        def digest_json(value: object) -> str:
            encoded = json.dumps(
                value, sort_keys=True, separators=(",", ":"), default=str
            ).encode("utf-8")
            return hashlib.sha256(encoded).hexdigest()

        meta: dict[str, str] = {}
        for key, path in (
            ("prompt_audio_sha256", prompt_audio_path),
            ("orion_embeddings_sha256", getattr(self, "_orion_embeddings_path", None)),
            ("orion_audio_head_sha256", getattr(self, "_orion_audio_head_path", None)),
        ):
            if path is not None:
                try:
                    meta[key] = sha256_file(path)
                except OSError:
                    pass
        if isinstance(text, str):
            meta["request_text_sha256"] = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

        export_dir = getattr(self, "_orion_seqpack_export_dir", None) or getattr(
            self, "_orion_export_dir", None
        )
        if export_dir is not None:
            try:
                meta["depth_export_manifest_sha256"] = sha256_file(
                    export_dir / "depth_export.manifest.json"
                )
            except OSError:
                pass

        model = self.model
        anchor = getattr(model, "accepted_receipt_chain_head_sha256", None)
        if isinstance(anchor, str):
            meta["receipt_chain_anchor_sha256"] = anchor
        warmup_sha = getattr(model, "warmup_receipt_sha256", None)
        if isinstance(warmup_sha, str):
            meta["warmup_receipt_sha256"] = warmup_sha

        config = asdict(self.config) if is_dataclass(self.config) else vars(self.config)
        # Exclude only credential-bearing fields by exact name. Broad substring
        # matching would incorrectly remove model parameters like sil_token,
        # eos_token, and bos_token that affect output.
        _credential_fields = frozenset({
            "hf_token", "api_key", "apikey", "secret", "password",
            "credential", "authorization", "cookie", "private_key",
        })
        config = {
            key: value
            for key, value in config.items()
            if key.lower() not in _credential_fields
        }
        meta["generator_config_sha256"] = digest_json(config)
        if self.spk_rate_config is not None:
            meta["speaking_rate_config_sha256"] = digest_json(self.spk_rate_config)
        meta["effective_runtime_sha256"] = digest_json(
            {
                "compile": getattr(self, "compile", False),
                "device": str(self.ctx.device),
                "dtype": str(self.ctx.dtype),
                "quantize": getattr(self, "quantize", 0),
                "quantize_bits": getattr(self, "quantize_bits", 8),
                "requested_depth_backend": self.requested_depth_backend,
                "selected_depth_backend": self.depth_backend_selected,
                "transformer_backend": self.transformer_backend,
            }
        )

        voxtream_root = Path(__file__).resolve().parents[1]
        revision = git_revision(voxtream_root)
        if revision is not None:
            meta["voxtream_revision"] = revision
        if git_is_dirty(voxtream_root):
            meta["voxtream_dirty"] = "true"
        revision = git_revision(ORION_ROOT)
        if revision is not None:
            meta["orion_revision"] = revision
        if git_is_dirty(ORION_ROOT):
            meta["orion_dirty"] = "true"
        try:
            meta["orion_binary_sha256"] = sha256_file(ORION_ROOT / "orion")
        except OSError:
            pass
        return meta

    def _warn_unquantized_mlx(self, transformer_backend: str, quantize: int) -> None:
        """Warn when MLX runs without the benchmarked INT4 group-32 config.

        There are legitimate research reasons to run fp16 MLX (parity
        baselines), so this is a visibility warning, not a hard error.
        """
        if transformer_backend == "mlx" and not quantize:
            self.logger.warning(
                "MLX backend is running unquantized (quantize=0). The "
                "benchmarked production config is INT4 group-32 "
                "(VOXTREAM_QUANTIZE=32 VOXTREAM_QUANTIZE_BITS=4). "
                "Unquantized inference uses ~2-4x more memory and is "
                "slower. Set quantize=32 to silence this warning."
            )

    def _ensure_mimi_streaming(self, batch_size: int = 1) -> None:
        """
        Initialize Mimi streaming once and reuse the compiled state across streams.
        Resets streaming buffers for each new generation without reinitializing graphs.
        """
        if not self._mimi_streaming_started:
            self._mimi_stream_ctx = self.mimi.streaming(batch_size=batch_size)
            self._mimi_stream_ctx.__enter__()
            self._mimi_streaming_started = True
        else:
            self.mimi.reset_streaming()

    def close(self) -> None:
        """Release backend, codec, and cache resources idempotently.

        Safe to call multiple times. Stops Mimi streaming state, clears the
        in-memory prompt cache, and propagates close to backend adapters that
        expose one. Used by the WebSocket server lifespan teardown and as the
        ``__exit__`` target for context-manager use.
        """
        if self._mimi_streaming_started and self._mimi_stream_ctx is not None:
            try:
                self._mimi_stream_ctx.__exit__(None, None, None)
            except Exception:
                self.logger.warning("Mimi streaming teardown raised", exc_info=True)
            self._mimi_streaming_started = False
            self._mimi_stream_ctx = None
        # Clear cached device-resident prompt tensors.
        try:
            self._prompt_cache.clear()
        except Exception:
            pass
        # Propagate to backend adapters that own subprocess/worker resources.
        model_close = getattr(self.model, "close", None)
        if callable(model_close):
            try:
                model_close()
            except Exception:
                self.logger.warning("model close raised", exc_info=True)

    def __enter__(self) -> "SpeechGenerator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def generate_stream(
        self,
        prompt_audio_path: Path,
        text: str | Generator[str, None, None],
        speaking_rate: Iterator[float] = None,
        enhance_prompt: bool = None,
        apply_vad: bool = None,
        return_progress: bool = False,
        min_streaming_rtf: float = None,
        profiler=None,
        capture=None,
        execution_trace=None,
    ) -> Generator[
        tuple[np.ndarray, float] | tuple[np.ndarray, float, Dict], None, None
    ]:
        """Stream audio without changing the existing yielded tuple shapes.

        An optional ``execution_trace`` collector records model-frame completion
        and request finalization out of band.
        """
        if profiler is not None:
            profiler.mark_request_start()
        try:
            yield from self._generate_stream_impl(
                prompt_audio_path=prompt_audio_path,
                text=text,
                speaking_rate=speaking_rate,
                enhance_prompt=enhance_prompt,
                apply_vad=apply_vad,
                return_progress=return_progress,
                min_streaming_rtf=min_streaming_rtf,
                profiler=profiler,
                capture=capture,
                execution_trace=execution_trace,
            )
        except GeneratorExit:
            if execution_trace is not None:
                execution_trace.finalize("early-close")
            raise
        except BaseException as exc:
            if execution_trace is not None:
                try:
                    execution_trace.finalize(
                        "exception",
                        error_type=type(exc).__name__,
                        error_detail="diagnostic-redacted",
                    )
                except RuntimeError:
                    pass
            raise
        else:
            if execution_trace is not None:
                execution_trace.finalize("completed")
        finally:
            if profiler is not None:
                # No-op when the last frame was already ended before yield;
                # closes the in-flight frame on exceptions or early close.
                profiler.end_frame()
                profiler.mark_request_end()
            if self.config.reset_streaming_state and self._mimi_streaming_started:
                self._mimi_stream_ctx.__exit__(None, None, None)
                self._mimi_streaming_started = False

    @torch.inference_mode()
    def _generate_stream_impl(
        self,
        prompt_audio_path: Path,
        text: str | Generator[str, None, None],
        speaking_rate: Iterator[float] = None,
        enhance_prompt: bool = None,
        apply_vad: bool = None,
        return_progress: bool = False,
        min_streaming_rtf: float = None,
        profiler=None,
        capture=None,
        execution_trace=None,
    ) -> Generator[
        tuple[np.ndarray, float] | tuple[np.ndarray, float, Dict], None, None
    ]:
        # Override parameters
        enhance_prompt = (
            self.config.enhance_prompt if enhance_prompt is None else enhance_prompt
        )
        apply_vad = self.config.apply_vad if apply_vad is None else apply_vad
        if execution_trace is not None:
            from voxtream.execution_trace import ExecutionCapabilityContext

            capability = self.depth_backend_capability
            selected = self.depth_backend_selected
            execution_trace.begin_request(
                ExecutionCapabilityContext(
                    requested_backend=self.requested_depth_backend,
                    selected_backend=selected,
                    transformer_backend=self.transformer_backend,
                    capability_available=(
                        capability.available if capability is not None else None
                    ),
                    capability_failed_gate=(
                        capability.failed_gate if capability is not None else None
                    ),
                    capability_detail=(
                        self._safe_trace_detail(capability.detail)
                        if capability is not None
                        else None
                    ),
                    capability_checked_gates=(
                        capability.checked_gates if capability is not None else ()
                    ),
                    capability_orion_revision=(
                        capability.orion_revision if capability is not None else None
                    ),
                ),
                audio_delay_frames=self.config.audio_delay_frames,
                reproducibility=self._build_reproducibility_metadata(
                    prompt_audio_path, text
                ),
            )

        # Profiler helpers (zero-overhead when profiler is None)
        _noop = nullcontext()
        _stage = profiler.stage if profiler is not None else (lambda _n: _noop)
        _req_stage = (
            profiler.request_stage if profiler is not None else (lambda _n: _noop)
        )

        with _req_stage("prompt_prep"):
            prompt_key = None
            if self._prompt_cache_enabled:
                try:
                    stat = prompt_audio_path.stat()
                    prompt_key = (
                        str(prompt_audio_path),
                        stat.st_mtime_ns,
                        str(self.ctx.device),
                        str(self.ctx.dtype),
                        enhance_prompt,
                        apply_vad,
                    )
                    cached = self._prompt_cache.get(prompt_key)
                except OSError:
                    cached = None
                if cached is not None:
                    (
                        mimi_codes,
                        spk_embedding,
                        prompt_phone_tokens,
                        prompt_phone_tokens_to_embed,
                        punct_del_indices,
                    ) = cached
                else:
                    result_tuple = prepare_prompt(
                        prompt_audio_path=prompt_audio_path,
                        **self.ctx.prompt_kwargs(
                            enhance_prompt=enhance_prompt, apply_vad=apply_vad
                        ),
                    )
                    if prompt_key is not None:
                        self._prompt_cache.put(prompt_key, result_tuple)
                    (
                        mimi_codes,
                        spk_embedding,
                        prompt_phone_tokens,
                        prompt_phone_tokens_to_embed,
                        punct_del_indices,
                    ) = result_tuple
            else:
                (
                    mimi_codes,
                    spk_embedding,
                    prompt_phone_tokens,
                    prompt_phone_tokens_to_embed,
                    punct_del_indices,
                ) = prepare_prompt(
                    prompt_audio_path=prompt_audio_path,
                    **self.ctx.prompt_kwargs(
                        enhance_prompt=enhance_prompt, apply_vad=apply_vad
                    ),
                )

        phone_emb_indices = prompt_phone_tokens_to_embed

        self.model.reset_caches()
        if self.transformer_backend == "mlx":
            spk_embedding = self.model.project_speaker(spk_embedding)
        else:
            spk_embedding = self.model.spk_emb_proj(spk_embedding)

        if isinstance(text, str):
            with _req_stage("text_prep"):
                phone_tokens, phone_emb, phone_seq_len = prepare_non_streaming_text(
                    text,
                    prompt_phone_tokens,
                    punct_del_indices,
                    prompt_phone_tokens.shape[1],
                    self.ctx,
                )
            empty_text_stream = True
        else:
            phone_emb, phone_seq_len = None, 0
            phone_tokens = prompt_phone_tokens
            empty_text_stream = False

        max_seq_len = int(self.config.max_audio_length_ms / self.config.mimi_frame_ms)
        curr_pos = (
            torch.arange(0, mimi_codes.size(2))
            .unsqueeze(0)
            .to(self.ctx.device, dtype=torch.int64)
        )
        curr_pos_value = int(curr_pos[0, -1].item())

        eos_idx = max_seq_len
        sem_code: torch.Tensor = None
        phone_emb_max_idx = int(phone_emb_indices[0, -1, -1].item())
        prompt_phone_end_idx = phone_emb_max_idx

        frame_state = FrameState(
            phone_emb_indices=phone_emb_indices,
            phone_emb_max_idx=phone_emb_max_idx,
            eos_idx=eos_idx,
            state_counter={},
        )
        spk_rate_state = SpeakingRateRuntimeState(cfg_gamma=self.config.cfg_gamma)
        if speaking_rate is None:
            (
                spk_rate_state.cur_spk_rate_cnt,
                spk_rate_state.spk_rate_window_frames,
                spk_rate_state.spk_rate_history,
            ) = init_current_duration_state(
                config=self.config,
                device=self.ctx.device,
            )

        self._ensure_mimi_streaming()

        start_time = time.perf_counter()
        generated_audio_frames = 0
        audio_frame_sec = self.config.mimi_frame_ms / 1000.0

        for idx in range(max_seq_len):
            if profiler is not None:
                profiler.begin_frame(idx)
            if capture is not None:
                capture.set_frame_index(idx)
            if not empty_text_stream:
                with _stage("streaming_text"):
                    is_enough_text = False
                    while not is_enough_text and not empty_text_stream:
                        result = prepare_streaming_text(
                            text_gen=text,
                            phone_tokens=phone_tokens,
                            punct_del_indices=punct_del_indices,
                            empty_text_stream=empty_text_stream,
                            prompt_len=prompt_phone_tokens.shape[1],
                            ctx=self.ctx,
                        )
                        if result is not None:
                            (
                                phone_tokens,
                                phone_emb,
                                phone_seq_len,
                                punct_del_indices,
                                empty_text_stream,
                            ) = result

                        if (
                            not empty_text_stream
                            and phone_seq_len - frame_state.phone_emb_max_idx
                            < self.config.min_look_ahead_phones
                        ):
                            time.sleep(0.01)
                        else:
                            is_enough_text = True

            if frame_state.phone_emb_max_idx >= phone_emb.shape[1]:
                raise IndexError(
                    "Phone embedding index out of range: "
                    f"phone_emb_max_idx={frame_state.phone_emb_max_idx} "
                    f">= phone_emb.shape[1]={phone_emb.shape[1]} at frame idx={idx}."
                )
            with _stage("phone_reorder"):
                phone_emb_chunk = self.model.reorder_phone_emb(
                    phone_emb, phone_emb_indices
                )
            spk_rate_state = update_speaking_rate_params(
                speaking_rate=speaking_rate,
                speaking_rate_config=self.spk_rate_config,
                state=spk_rate_state,
                config=self.config,
                device=self.ctx.device,
                logger=self.logger,
            )

            with _stage("generate_frame"), self._autocast_ctx:
                (
                    frame,
                    pred_shift,
                    spk_rate_state.cur_spk_rate_cnt,
                ) = self.model.generate_frame(
                    config=self.config,
                    phone_emb=phone_emb_chunk,
                    audio_tokens=mimi_codes,
                    input_pos=curr_pos,
                    spk_embeddings=spk_embedding,
                    cfg_gamma=spk_rate_state.cfg_gamma,
                    spk_rate_weight=spk_rate_state.spk_rate_weight,
                    cur_spk_rate_cnt=spk_rate_state.cur_spk_rate_cnt,
                    target_spk_rate_cnt=spk_rate_state.target_spk_rate_cnt,
                    global_pos=curr_pos_value,
                    capture=capture,
                )

            if execution_trace is not None:
                self._record_execution_completion(execution_trace, idx, frame)

            pred_shift_int = int(pred_shift.item())

            spk_rate_state = update_speaking_rate_history(
                spk_rate_state,
                pred_shift_int,
            )

            if idx >= self.config.audio_delay_frames:
                with _stage("mimi_decode"):
                    audio_frame, sem_code = decode_audio_frame(
                        mimi=self.mimi,
                        frame=frame,
                        sem_code=sem_code,
                        mimi_vocab_size=self.config.mimi_vocab_size,
                    )
                gen_time = time.perf_counter() - start_time
                generated_audio_frames += 1

                if min_streaming_rtf is not None:
                    min_frame_time = audio_frame_sec * min_streaming_rtf
                    if gen_time < min_frame_time:
                        sleep_time = min_frame_time - gen_time
                        sleep_start = time.perf_counter()
                        time.sleep(sleep_time)
                        actual_sleep_time = time.perf_counter() - sleep_start
                        gen_time += actual_sleep_time

                start_time = time.perf_counter()
            else:
                sem_code = frame[:, :1]

            eos_reached = frame_state.eos_idx <= idx
            if not eos_reached:
                with _stage("index_update"):
                    mimi_codes, frame_state = update_indices_and_tokens(
                        pred_shift_int=pred_shift_int,
                        frame=frame,
                        idx=idx,
                        phone_seq_len=phone_seq_len,
                        frame_state=frame_state,
                        ctx=self.ctx,
                    )
                phone_emb_indices = frame_state.phone_emb_indices

            if idx >= self.config.audio_delay_frames:
                if execution_trace is not None:
                    execution_trace.record_emission(idx)
                if profiler is not None:
                    profiler.mark_first_frame()
                    # End inference timing before suspension at yield so slow
                    # consumers are not charged to generator frame latency.
                    profiler.end_frame()
                if return_progress:
                    yield audio_frame, gen_time, progress_metadata(
                        generated_audio_frames=generated_audio_frames,
                        audio_frame_sec=audio_frame_sec,
                        frame_state=frame_state,
                        prompt_phone_end_idx=prompt_phone_end_idx,
                        speaking_rate_enabled=speaking_rate is not None,
                        speaking_rate_state=spk_rate_state,
                    )
                else:
                    yield audio_frame, gen_time

            if eos_reached:
                break

            curr_pos = curr_pos[:, -1:] + 1
            curr_pos_value += 1
            if profiler is not None and idx < self.config.audio_delay_frames:
                profiler.end_frame()
