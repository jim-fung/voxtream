"""Numerical gates for the MLX backend.

This module is intentionally an explicit command-side validation tool rather
than a unit-test import: it needs the 1.7 GB production checkpoint and both
Torch and MLX. It compares only causal depth decoding, which is the exact
semantics used by VoXtream's codebook loop.
"""

from __future__ import annotations

import json
import argparse
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class DecoderValidation:
    transformer: str
    dtype: str
    max_abs_error: float
    mean_abs_error: float
    passed: bool
    atol: float
    rtol: float
    cached_max_abs_error: float | None = None
    cached_mean_abs_error: float | None = None
    cached_passed: bool | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PrefixValidation:
    transformer: str
    max_abs_error: float
    mean_abs_error: float
    relative_rmse: float
    passed: bool
    output_max_abs_error: float | None = None
    output_relative_rmse: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class QuantizedValidation:
    transformer: str
    bits: int
    group_size: int
    max_abs_error: float
    relative_rmse: float
    acoustic_token_agreement: float
    passed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def validate_quantized_depth(
    weights_path: Path | str,
    *,
    bits: int,
    group_size: int,
    seed: int = 29,
    max_relative_rmse: float = 0.12,
    min_token_agreement: float = 0.80,
) -> QuantizedValidation:
    """Gate quantized depth activations and downstream acoustic decisions."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    from voxtream.backends.interface import DEPTH_SPEC
    from voxtream.backends.mlx.loader import load_decoder

    if bits not in {4, 8}:
        raise ValueError("bits must be 4 or 8")
    if group_size <= 0:
        raise ValueError("group_size must be positive")

    rng = np.random.default_rng(seed)
    hidden = mx.array(
        rng.standard_normal((8, 2, DEPTH_SPEC.dim), dtype=np.float32)
    ).astype(mx.float16)
    positions = mx.array(np.broadcast_to(np.arange(2), (8, 2)))
    reference = load_decoder(weights_path, DEPTH_SPEC, dtype=mx.float16)
    candidate = load_decoder(weights_path, DEPTH_SPEC, dtype=mx.float16)
    nn.quantize(
        candidate,
        group_size=group_size,
        bits=bits,
        class_predicate=lambda _name, module: isinstance(module, nn.Linear),
    )
    ref = np.array(reference.decode(hidden, positions)).astype(np.float32)
    out = np.array(candidate.decode(hidden, positions)).astype(np.float32)
    diff = ref - out
    denominator = max(float(np.sqrt(np.mean(ref * ref))), 1e-12)
    relative_rmse = float(np.sqrt(np.mean(diff * diff)) / denominator)
    audio_head = mx.load(str(weights_path))["audio_head"].astype(mx.float16)
    ref_hidden = mx.array(ref[:, -1, :]).astype(mx.float16)
    out_hidden = mx.array(out[:, -1, :]).astype(mx.float16)
    ref_tokens = []
    out_tokens = []
    for codebook in range(audio_head.shape[0]):
        ref_tokens.append(
            np.array(mx.argmax(ref_hidden @ audio_head[codebook], axis=-1))
        )
        out_tokens.append(
            np.array(mx.argmax(out_hidden @ audio_head[codebook], axis=-1))
        )
    token_agreement = float(
        np.mean(np.stack(ref_tokens) == np.stack(out_tokens))
    )
    return QuantizedValidation(
        transformer=DEPTH_SPEC.name,
        bits=bits,
        group_size=group_size,
        max_abs_error=float(np.abs(diff).max()),
        relative_rmse=relative_rmse,
        acoustic_token_agreement=token_agreement,
        passed=(
            relative_rmse <= max_relative_rmse
            and token_agreement >= min_token_agreement
        ),
    )


def validate_depth_decoder(
    weights_path: Path | str,
    config_path: Path | str,
    *,
    seed: int = 7,
    batch_size: int = 2,
    token_count: int = 2,
    atol: float = 1e-2,
    rtol: float = 1e-3,
) -> DecoderValidation:
    """Compare real Torch and MLX depth decoders on the causal decode path."""
    import mlx.core as mx
    import numpy as np
    import torch
    from safetensors.torch import load_file

    from voxtream.backends.mlx.loader import load_depth_decoder
    from voxtream.model import Model, ModelConfig

    weights_path = Path(weights_path)
    with open(config_path) as f:
        raw_config = json.load(f)
    config_fields = {field.name for field in fields(ModelConfig)}
    torch_model = Model(
        ModelConfig(**{k: v for k, v in raw_config.items() if k in config_fields})
    ).eval()
    torch_model.load_state_dict(load_file(weights_path), strict=True)

    torch.manual_seed(seed)
    hidden = torch.randn(batch_size, token_count, 1024)
    positions = torch.arange(token_count)[None, :].expand(batch_size, -1)
    causal_mask = torch.tril(torch.ones(token_count, token_count, dtype=torch.bool))
    causal_mask = causal_mask[None, :, :].expand(batch_size, -1, -1)
    with torch.inference_mode():
        torch_output = torch_model.dep_former(
            hidden, input_pos=positions, mask=causal_mask
        ).float().numpy()

    mlx_decoder = load_depth_decoder(weights_path)
    mlx_output = np.array(
        mlx_decoder.decode(mx.array(hidden.numpy()), mx.array(positions.numpy()))
    )
    diff = np.abs(torch_output - mlx_output)
    passed = bool(np.allclose(torch_output, mlx_output, atol=atol, rtol=rtol))

    # The actual depth loop first consumes [last_h, c0_embedding], then
    # performs one-token cache decode for codebooks 2..16. Validate that
    # transition explicitly rather than treating prefill parity as sufficient.
    torch_model.dep_former.setup_caches(
        batch_size, torch.float32, decoder_max_seq_len=16
    )
    torch_model.dep_former.reset_caches()
    cached_hidden = torch.randn(batch_size, 1, 1024)
    prefix_mask = torch.zeros(batch_size, token_count, 16, dtype=torch.bool)
    for token in range(token_count):
        prefix_mask[:, token, : token + 1] = True
    next_positions = torch.full((batch_size, 1), token_count, dtype=torch.long)
    next_mask = torch.zeros(batch_size, 1, 16, dtype=torch.bool)
    next_mask[:, :, : token_count + 1] = True
    with torch.inference_mode():
        torch_model.dep_former(hidden, input_pos=positions, mask=prefix_mask)
        torch_cached = torch_model.dep_former(
            cached_hidden, input_pos=next_positions, mask=next_mask
        ).float().numpy()
    mlx_decoder.reset()
    mlx_decoder.decode(mx.array(hidden.numpy()), mx.array(positions.numpy()))
    mlx_cached = np.array(
        mlx_decoder.decode(mx.array(cached_hidden.numpy()), mx.array(next_positions.numpy()))
    )
    cached_diff = np.abs(torch_cached - mlx_cached)
    cached_passed = bool(np.allclose(torch_cached, mlx_cached, atol=atol, rtol=rtol))
    return DecoderValidation(
        transformer="dep_former",
        dtype="float32",
        max_abs_error=float(diff.max()),
        mean_abs_error=float(diff.mean()),
        passed=passed and cached_passed,
        atol=atol,
        rtol=rtol,
        cached_max_abs_error=float(cached_diff.max()),
        cached_mean_abs_error=float(cached_diff.mean()),
        cached_passed=cached_passed,
    )


def validate_decoder_loads(
    weights_path: Path | str,
) -> dict[str, tuple[int, int, int]]:
    """Strict-load every TransformerDecoder architecture from production weights.

    This is a mapping/shape gate only. Phone and temporal runtime semantics
    still require their specialised masks/sink-context integration.
    """
    from voxtream.backends.mlx.loader import (
        DEPTH_SPEC,
        PHONE_SPEC,
        TEMPORAL_SPEC,
        load_decoder,
    )

    loaded = {}
    for spec in (PHONE_SPEC, TEMPORAL_SPEC, DEPTH_SPEC):
        decoder = load_decoder(weights_path, spec)
        loaded[spec.name] = (
            decoder.spec.num_layers,
            decoder.spec.num_heads,
            decoder.spec.num_kv_heads,
        )
    return loaded


def validate_phone_and_temporal_prefixes(
    weights_path: Path | str,
    config_path: Path | str,
    *,
    seed: int = 17,
    token_count: int = 6,
    max_atol: float = 3e-2,
    max_relative_rmse: float = 5e-3,
) -> list[PrefixValidation]:
    """Validate exact Torch masks for non-cached phone and temporal prefixes.

    Long decoders compound harmless backend matmul differences, so this gate
    uses both a conservative absolute ceiling and normalized RMSE. The latter
    prevents a large activation scale from hiding a semantic mismatch.
    """
    import mlx.core as mx
    import numpy as np
    import torch
    from safetensors.torch import load_file

    from voxtream.backends.mlx.loader import (
        PHONE_SPEC,
        TEMPORAL_SPEC,
        load_decoder,
    )
    from voxtream.model import Model, ModelConfig
    from voxtream.utils.model import get_mask

    with open(config_path) as f:
        raw_config = json.load(f)
    config_fields = {field.name for field in fields(ModelConfig)}
    torch_model = Model(
        ModelConfig(**{k: v for k, v in raw_config.items() if k in config_fields})
    ).eval()
    torch_model.load_state_dict(load_file(weights_path), strict=True)

    torch.manual_seed(seed)
    results: list[PrefixValidation] = []
    cases = (
        ("phone_former", PHONE_SPEC, torch_model.phone_former, torch_model.phone_former_mask[1]),
        (
            "temp_former",
            TEMPORAL_SPEC,
            torch_model.temp_former,
            torch_model.temp_former_causal_mask,
        ),
    )
    for name, spec, torch_decoder, mask_source in cases:
        hidden = torch.randn(2, token_count, 1024)
        positions = torch.arange(token_count)[None, :].expand(2, -1)
        mask = get_mask(mask_source, positions)
        with torch.inference_mode():
            torch_output = torch_decoder(
                hidden, input_pos=positions, mask=mask
            ).float().numpy()
        mlx_decoder = load_decoder(weights_path, spec)
        mlx_output = np.array(
            mlx_decoder.decode(
                mx.array(hidden.numpy()),
                mx.array(positions.numpy()),
                mx.array(mask.numpy()),
                use_cache=False,
            )
        )
        diff = torch_output - mlx_output
        relative_rmse = float(
            np.sqrt(np.mean(diff * diff)) / np.sqrt(np.mean(torch_output * torch_output))
        )
        output_max_abs_error = None
        output_relative_rmse = None
        if name == "temp_former":
            with torch.inference_mode():
                torch_head = torch_model.sem_head(torch.from_numpy(torch_output)).numpy()
            mlx_head = np.array(mx.array(mlx_output) @ mx.array(torch_model.sem_head.weight.detach().numpy()).T)
            head_diff = torch_head - mlx_head
            output_max_abs_error = float(np.abs(head_diff).max())
            output_relative_rmse = float(
                np.sqrt(np.mean(head_diff * head_diff))
                / np.sqrt(np.mean(torch_head * torch_head))
            )
        results.append(
            PrefixValidation(
                transformer=name,
                max_abs_error=float(np.abs(diff).max()),
                mean_abs_error=float(np.abs(diff).mean()),
                relative_rmse=relative_rmse,
                passed=bool(
                    np.abs(diff).max() <= max_atol
                    and relative_rmse <= max_relative_rmse
                ),
                output_max_abs_error=output_max_abs_error,
                output_relative_rmse=output_relative_rmse,
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the real VoXtream depth transformer on MLX against Torch."
    )
    parser.add_argument("--weights", type=Path, required=True, help="VoXtream model.safetensors")
    parser.add_argument("--config", type=Path, required=True, help="VoXtream config.json")
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--quantize", type=int, default=0, metavar="GROUP_SIZE")
    parser.add_argument("--quantize-bits", type=int, choices=[4, 8], default=8)
    args = parser.parse_args()
    result = validate_depth_decoder(
        args.weights, args.config, atol=args.atol, rtol=args.rtol
    )
    output = result.to_dict()
    output["strict_loaded"] = validate_decoder_loads(args.weights)
    prefixes = validate_phone_and_temporal_prefixes(args.weights, args.config)
    output["prefixes"] = [prefix.to_dict() for prefix in prefixes]
    quantized = None
    if args.quantize:
        quantized = validate_quantized_depth(
            args.weights,
            bits=args.quantize_bits,
            group_size=args.quantize,
        )
        output["quantized_depth"] = quantized.to_dict()
    print(json.dumps(output, indent=2))
    if (
        not result.passed
        or not all(prefix.passed for prefix in prefixes)
        or (quantized is not None and not quantized.passed)
    ):
        raise SystemExit(1)
