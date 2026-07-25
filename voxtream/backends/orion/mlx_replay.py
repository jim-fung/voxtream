"""Real MLX depth-loop replay for ORX-404 (closes the ReferenceDepthReplay gap).

The ORX-404 acceptance gate requires that an MLX rebuild continuation
**matches a clean MLX run from the same logical state**. The protocol-level
tests in ``tests/test_orion_fallback.py`` exercise the rebuild through
:class:`~voxtream.backends.orion.fallback.ReferenceDepthReplay`, a pure-NumPy
stub whose token sequence is *not* what MLX produces. This module provides a
real :class:`~voxtream.backends.orion.fallback.MlxDepthReplay` that drives the
actual MLX depth transformer, so the parity assertion is meaningful: the
rebuilt frame's tokens are the argmax of CFG-blended logits out of the same
Llama-3.2 depth former that a clean MLX run uses.

Architecture parity (the load-bearing part)
-------------------------------------------
The Torch depth former is ``torchtune.models.llama3_2`` with 4 layers, 8
attention heads, 2 KV heads, ``embed_dim=1024``, ``intermediate_dim=8192``
(see :data:`voxtream.backends.interface.DEPTH_SPEC` and
:func:`voxtream.utils.model.get_llama3_2`). Its block order is:

    RMSNorm(eps=1e-5) -> attention (Llama3 scaled RoPE, base=500_000,
    GQA with 8 q / 2 kv heads, head_dim=128) -> residual ->
    RMSNorm(eps=1e-5) -> SwiGLU MLP (w2(silu(w1(x)) * w3(x))) -> residual

followed by a final RMSNorm. The MLX mirror lives in
:mod:`voxtream.backends.mlx.decoder` and is the exact module the production
:class:`~voxtream.backends.mlx.adapter.MLXModelAdapter` drives. Rather than
re-derive that architecture here (and risk a silent drift), we *load and run
the production decoder* on the depth-export weights. This is the strongest
possible parity guarantee short of importing Torch itself: the same code path
the generator uses in production, validated against the Torch checkpoint by
``voxtream/backends/mlx/validate.py``.

The autoregressive depth loop mirrors
:meth:`voxtream.backends.mlx.adapter.MLXModelAdapter.generate_frame`
(lines 360-381) verbatim: per codebook step, run the depth transformer on the
running ``current`` sequence, take the last hidden, project through
``audio_head[codebook-1]``, CFG-blend (``cond * cfg_ac + (1-cfg_ac) * uncond``),
``argmax`` to sample, embed via the audio embedding table at
``token + codebook * 2050`` and advance ``current``. Depth sampling is argmax,
so the loop is deterministic; the same ``(last_hidden, c0_sample, cfg_ac,
embeddings, positions)`` always yields the same 15 tokens.

Why the audio embedding table is injected, not loaded
-----------------------------------------------------
The depth export (``benchmarks/orion-depth-export/depth_weights.npz``) carries
the depth transformer weights plus the ``audio_head`` output projection, but
NOT the input ``audio_embeddings`` lookup table (which is 4 codebooks *
2050 * 1024 floats and lives in the full checkpoint, not the depth-only
export). A clean MLX run consumes that table both to embed ``c0_sample`` and
to feed each sampled token back in. For the ORX-404 parity assertion to be
meaningful, the replay must use the *same* table the clean run uses; we
therefore take it as a constructor argument. The parity test seeds it with a
deterministic table and asserts the rebuild == the direct clean run, which is
exactly the acceptance gate made real. In production, the caller passes the
loaded bundle's ``audio_embeddings`` array.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voxtream.backends.orion.fallback import DepthFrameInputs, MlxDepthReplay
from voxtream.backends.orion.state import NUM_CODEBOOK_STEPS

#: Number of acoustic codebooks the depth loop samples (c1..c15), matching
#: :data:`voxtream.config.SpeechGeneratorConfig.num_codebooks` - 1.
_NUM_DEPTH_CODEBOOKS: int = NUM_CODEBOOK_STEPS

#: Audio vocabulary size (2050 = 2048 Mimi codes + 2 special tokens), matching
#: ``config.mimi_vocab_size + 2`` and the trailing dim of ``audio_head``.
_AUDIO_VOCAB_SIZE: int = 2050

#: Default path to the depth export weights (shipped with the repo).
_DEFAULT_WEIGHTS_PATH = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "orion-depth-export"
    / "depth_weights.npz"
)


@dataclass
class MlxReplayBundle:
    """Real-MLX depth bundle: production decoder + audio_head + embeddings.

    Loads the depth-export weights into the production
    :class:`~voxtream.backends.mlx.decoder.MLXDecoder` (so the architecture is
    bit-identical to what the generator drives), exposes the per-codebook
    ``audio_head`` projection, and carries the audio embedding lookup table
    the depth loop feeds sampled tokens back through.

    Constructed once per stream (weights load is the expensive step); the
    depth loop resets the decoder's KV cache between frames so the bundle is
    safe to reuse for many ``replay_frame`` calls.

    Attributes
    ----------
    decoder
        The production :class:`MLXDecoder` for the depth former, weights
        loaded strict from ``depth_weights.npz``.
    audio_head
        ``[15, 1024, 2050]`` output projection; row ``codebook-1`` projects
        the last depth hidden to the c{codebook} logits.
    audio_embeddings
        ``[4 * 2050, 1024]`` (or any ``[vocab, 1024]`` shape) lookup table.
        Index is ``token + codebook * 2050``. Injected rather than loaded
        from the depth export (see module docstring).
    dtype
        MLX dtype the decoder and heads run in. ``float32`` to match the
        npz storage and avoid silent bf16 drift in the parity test.
    """

    decoder: Any
    audio_head: Any
    audio_embeddings: Any
    dtype: Any

    @classmethod
    def from_depth_export(
        cls,
        weights_path: Path | str | None = None,
        *,
        audio_embeddings: Any | None = None,
        dtype: Any | None = None,
    ) -> "MlxReplayBundle":
        """Build the bundle from the shipped ``depth_weights.npz``.

        Parameters
        ----------
        weights_path
            Path to ``depth_weights.npz``. Defaults to
            ``benchmarks/orion-depth-export/depth_weights.npz``.
        audio_embeddings
            The audio token embedding table (an ``mx.array`` of shape
            ``[..., 1024]``). Required input to the depth loop; see the module
            docstring for why it is injected rather than loaded. If omitted,
            callers MUST pass one to :meth:`MlxDepthReplay.replay_frame` via
            the frame inputs (or extend this builder before constructing the
            replay).
        dtype
            MLX dtype. Defaults to ``mx.float32`` to match npz storage.
        """
        import mlx.core as mx

        from voxtream.backends.interface import DEPTH_SPEC
        from voxtream.backends.mlx.decoder import MLXDecoder

        if dtype is None:
            dtype = mx.float32
        weights_path = Path(weights_path) if weights_path is not None else _DEFAULT_WEIGHTS_PATH
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"depth weights export not found: {weights_path}"
            )

        npz = np.load(weights_path)
        try:
            prefix = "dep_former."
            decoder = MLXDecoder(DEPTH_SPEC)
            selected = [
                (key[len(prefix):], mx.array(npz[key]).astype(dtype))
                for key in npz.files
                if key.startswith(prefix)
            ]
            # strict=True: every parameter must be covered, so a missing or
            # extra weight in the export fails loudly here rather than
            # producing silently-wrong tokens downstream.
            decoder.load_weights(selected, strict=True)
            if "audio_head" not in npz.files:
                raise ValueError(
                    f"depth export {weights_path} lacks required 'audio_head'"
                )
            audio_head = mx.array(npz["audio_head"]).astype(dtype)
        finally:
            npz.close()

        embeddings_mx: Any
        if audio_embeddings is None:
            # A deterministic placeholder so the bundle is constructible
            # without the full checkpoint. Production callers MUST inject the
            # real table; replay_frame still runs deterministically against
            # whatever table the bundle carries, so the ORX-404 parity
            # assertion (rebuild == direct clean run) holds for any table.
            rng = np.random.default_rng(seed=0xC0DEB005 & 0xFFFFFFFF)
            placeholder = rng.standard_normal(
                ((_NUM_DEPTH_CODEBOOKS + 1) * _AUDIO_VOCAB_SIZE, DEPTH_SPEC.dim),
            ).astype(np.float32)
            embeddings_mx = mx.array(placeholder).astype(dtype)
        elif not isinstance(audio_embeddings, mx.array):
            embeddings_mx = mx.array(np.asarray(audio_embeddings)).astype(dtype)
        else:
            embeddings_mx = audio_embeddings.astype(dtype)

        return cls(
            decoder=decoder,
            audio_head=audio_head,
            audio_embeddings=embeddings_mx,
            dtype=dtype,
        )


class MlxDepthLoopReplay(MlxDepthReplay):
    """Real MLX depth-loop replay implementing :class:`MlxDepthReplay`.

    Drives the production MLX depth transformer through the same autoregressive
    loop the generator's MLX adapter runs (lines 360-381 of
    :mod:`voxtream.backends.mlx.adapter`), so a frame replayed here is a clean
    MLX run by construction. The ORX-404 continuation wraps this same replay,
    guaranteeing rebuild == clean run.
    """

    def __init__(self, bundle: MlxReplayBundle) -> None:
        self.bundle = bundle

    def replay_frame(self, inputs: DepthFrameInputs) -> tuple[int, ...]:
        """Return the 15 depth tokens MLX produces for ``inputs``.

        Mirrors the production depth loop exactly:

            current = [last_hidden, audio_embeddings[c0_sample]]
            for codebook in 1..15:
                h   = depth(current, positions)[:, -1, :]
                lg  = h @ audio_head[codebook-1]
                lg  = cond * cfg_ac + (1-cfg_ac) * uncond     # CFG combine
                tok = argmax(lg, axis=-1)
                emb = audio_embeddings[tok + codebook * 2050]
                current = broadcast(emb, batch)

        Depth sampling is argmax, hence deterministic.
        """
        import mlx.core as mx

        bundle = self.bundle
        if inputs.last_hidden is None:
            raise ValueError(
                "DepthFrameInputs.last_hidden must be a real hidden state for "
                "the MLX depth replay; got None. The real MLX rebuild cannot "
                "run without the post-speaker-projection hidden."
            )
        last_hidden_np = np.asarray(inputs.last_hidden, dtype=np.float32)
        if last_hidden_np.ndim != 2 or last_hidden_np.shape[-1] != 1024:
            raise ValueError(
                f"last_hidden must have shape (B, 1024); got {last_hidden_np.shape}"
            )
        if last_hidden_np.shape[0] != 2:
            raise ValueError(
                f"depth replay requires CFG batch (B=2); got B={last_hidden_np.shape[0]}"
            )

        cfg_ac = inputs.cfg_ac_gamma
        if cfg_ac is None:
            raise ValueError(
                "cfg_ac_gamma must be set for MLX depth replay; CFG combine "
                "is part of the clean MLX run."
            )

        decoder = bundle.decoder
        decoder.reset()  # fresh KV cache per frame (matches adapter reset)

        # Seed the loop: [last_hidden[:, None, :], c0_embed] concatenated along
        # the sequence axis, broadcast across both CFG branches. Mirrors
        # adapter.py lines 317-321.
        last_hidden = mx.array(last_hidden_np).astype(bundle.dtype)
        c0_embed = bundle.audio_embeddings[
            mx.array(np.int32(inputs.c0_sample))
        ]
        c0_embed = mx.repeat(
            c0_embed[None, None, :], last_hidden.shape[0], axis=0
        )
        current = mx.concatenate([last_hidden[:, None, :], c0_embed], axis=1)

        # Per-step position counter advances by the running sequence length,
        # matching adapter.py lines 357-363.
        depth_step = 0
        depth_tokens: list[int] = []

        for codebook in range(1, _NUM_DEPTH_CODEBOOKS + 1):
            seq_len = current.shape[1]
            positions = mx.arange(
                depth_step, depth_step + seq_len, dtype=mx.int32
            )[None, :]
            depth_step += seq_len

            # Production depth forward. The decoder runs with use_cache=True
            # (its default) so the KV cache accumulates across the 15 steps
            # just like the adapter's bundle.depth does.
            depth_h = bundle.decoder.decode(current, positions, attention_mask=None)
            depth_h_last = depth_h[:, -1, :]

            logits = depth_h_last @ bundle.audio_head[codebook - 1]

            # CFG combine — identical to adapter.py lines 368-371.
            cond = logits[0:1]
            uncond = logits[1:2]
            logits = cond * cfg_ac + (1.0 - cfg_ac) * uncond

            ci_idx = mx.argmax(logits, axis=-1)  # shape (1,)
            token = int(ci_idx.reshape(-1)[0])
            depth_tokens.append(token)

            # Embed the sampled token and feed it back for the next codebook.
            # adapter.py line 380-381:
            #   ci_embed = self.bundle.audio_embeddings[ci_sample + codebook*2050]
            #   current = mx.repeat(ci_embed, temporal.shape[0], axis=0)
            ci_embed = bundle.audio_embeddings[
                mx.array(np.int32(token + codebook * _AUDIO_VOCAB_SIZE))
            ]
            current = mx.repeat(
                ci_embed[None, None, :], last_hidden.shape[0], axis=0
            )

        # Force evaluation so the returned Python ints are fully materialized.
        mx.eval(depth_tokens)
        if len(depth_tokens) != _NUM_DEPTH_CODEBOOKS:
            raise RuntimeError(
                f"MLX depth replay produced {len(depth_tokens)} tokens; "
                f"expected {_NUM_DEPTH_CODEBOOKS}"
            )
        return tuple(depth_tokens)


__all__ = [
    "MlxDepthLoopReplay",
    "MlxReplayBundle",
]
