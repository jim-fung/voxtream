"""Portable checks for optional Apple-native backend contracts."""

from voxtream.backends.interface import (
    DEPTH_SPEC,
    PHONE_SPEC,
    TEMPORAL_SPEC,
    BackendCapabilities,
    TransformerSpec,
)
from voxtream.backends.mlx import availability as mlx_availability
from voxtream.backends.orion import DECODE_BUCKET, OrionLayerSpike
from voxtream.backends.orion.plan import create_depth_layer_plan, validate_plan


def test_transformer_spec_retains_decoder_dimensions():
    spec = TransformerSpec("depth", 4, 8, 2, 1024, 8192, 16)
    assert spec.dim == 1024
    assert spec.num_heads // spec.num_kv_heads == 4


def test_mlx_availability_is_a_capability_record():
    result = mlx_availability()
    assert isinstance(result, BackendCapabilities)
    assert result.name == "mlx"


def test_orion_spike_encodes_required_decode_bucket_and_abi():
    spike = OrionLayerSpike()
    assert spike.sequence_bucket == DECODE_BUCKET == 16
    assert spike.input_shape == (1, 1024, 1, 16)
    assert spike.requires_packed_prefix
    assert spike.requires_alphabetical_bindings
    assert spike.requires_uniform_surface_allocations
    assert spike.requires_manual_causal_attention


def test_orion_depth_contract_matches_backend_spec():
    spike = OrionLayerSpike()
    assert spike.channels == DEPTH_SPEC.dim
    assert spike.sequence_bucket == DEPTH_SPEC.max_seq_len


def test_mlx_specs_match_all_three_voxtream_transformers():
    assert (PHONE_SPEC.num_layers, PHONE_SPEC.num_heads, PHONE_SPEC.num_kv_heads) == (6, 8, 2)
    assert (TEMPORAL_SPEC.num_layers, TEMPORAL_SPEC.num_heads, TEMPORAL_SPEC.num_kv_heads) == (12, 16, 4)
    assert (DEPTH_SPEC.num_layers, DEPTH_SPEC.num_heads, DEPTH_SPEC.num_kv_heads) == (4, 8, 2)


def test_decoder_protocol_accepts_masks_and_cache_controls():
    import inspect

    import pytest

    pytest.importorskip("mlx")
    from voxtream.backends.mlx.decoder import MLXDecoder

    parameters = inspect.signature(MLXDecoder.decode).parameters
    assert {"attention_mask", "use_cache"}.issubset(parameters)


def test_speech_generator_exposes_explicit_transformer_backend():
    import inspect

    from voxtream.generator import SpeechGenerator

    parameters = inspect.signature(SpeechGenerator).parameters
    assert "transformer_backend" in parameters


def test_speech_generator_rejects_unsupported_backend_options(monkeypatch):
    import pytest
    from types import SimpleNamespace

    from voxtream.generator import SpeechGenerator

    config = SimpleNamespace(cfg_gamma=None)
    monkeypatch.setattr("voxtream.generator.select_device", lambda _device: "mps")
    monkeypatch.setattr("voxtream.generator.DTYPE_MAP", {"mps": object()})

    with pytest.raises(ValueError, match="compile=True"):
        SpeechGenerator(config, device="mps", transformer_backend="mlx", compile=True)

    with pytest.raises(ValueError, match="only supported by the MLX"):
        SpeechGenerator(config, device="mps", transformer_backend="torch", quantize=32)

    with pytest.raises(ValueError, match="must be 4 or 8"):
        SpeechGenerator(config, device="mps", transformer_backend="mlx", quantize_bits=3)


def test_orion_depth_plan_is_valid_and_uses_single_uniform_surface():
    plan = create_depth_layer_plan(0)
    validate_plan(plan)
    assert plan.inputs[0].name == "hidden"
    assert plan.outputs[0].name == "hidden_out"
    assert plan.inputs[0].declared_shape == (1, 1024, 1, 16)
    assert plan.inputs[0].dtype == "float16"
    assert plan.inputs[0].layout == "packed-NCHW-prefix"


def test_orion_rejects_invalid_depth_layer():
    import pytest

    with pytest.raises(ValueError, match=r"\[0, 3\]"):
        create_depth_layer_plan(4)


def test_orion_rejects_nonfixed_bucket():
    import pytest

    with pytest.raises(ValueError, match="fixed bucket 16"):
        create_depth_layer_plan(0, bucket=32)
