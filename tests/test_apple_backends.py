"""Portable checks for optional Apple-native backend contracts."""

import pytest

pytestmark = pytest.mark.mlx

from voxtream.backends.interface import (
    DEPTH_SPEC,
    PHONE_SPEC,
    TEMPORAL_SPEC,
    BackendCapabilities,
    TransformerSpec,
)
from voxtream.backends.mlx import availability as mlx_availability
from voxtream.backends.orion import ANE_EXECUTION_SEQ, DECODE_BUCKET, OrionLayerSpike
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
    assert spike.execution_seq == ANE_EXECUTION_SEQ == 32
    assert spike.input_shape == (1, 1024, 1, 16)
    assert spike.allocation_shape == (1, 1024, 1, 32)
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


def test_mlx_unquantized_warns():
    """MLX backend without quantization must warn (the production config is INT4 g32)."""
    import logging
    from types import SimpleNamespace

    from voxtream.generator import SpeechGenerator

    # Build a minimal stub with just the logger and the method under test.
    gen = SimpleNamespace(logger=logging.getLogger("voxtream"))
    SpeechGenerator._warn_unquantized_mlx(gen, "mlx", 0)

    cap_records = gen.logger.handlers
    # Use a real caplog via a handler attached to the logger.
    captured: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record.getMessage())

    handler = _Capture(level=logging.WARNING)
    gen.logger.addHandler(handler)
    try:
        SpeechGenerator._warn_unquantized_mlx(gen, "mlx", 0)
    finally:
        gen.logger.removeHandler(handler)
    assert any("unquantized" in m for m in captured)
    del cap_records  # unused; kept reference for clarity


def test_mlx_quantized_does_not_warn():
    """MLX backend with INT4 quantization must NOT emit the unquantized warning."""
    import logging
    from types import SimpleNamespace

    from voxtream.generator import SpeechGenerator

    gen = SimpleNamespace(logger=logging.getLogger("voxtream"))
    captured: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record.getMessage())

    handler = _Capture(level=logging.WARNING)
    gen.logger.addHandler(handler)
    try:
        SpeechGenerator._warn_unquantized_mlx(gen, "mlx", 32)
        SpeechGenerator._warn_unquantized_mlx(gen, "torch", 0)
    finally:
        gen.logger.removeHandler(handler)
    assert not any("unquantized" in m for m in captured)


def test_orion_depth_plan_is_valid_and_uses_single_uniform_surface():
    plan = create_depth_layer_plan(0)
    validate_plan(plan)
    assert plan.inputs[0].name == "hidden"
    assert plan.outputs[0].name == "hidden_out"
    # Logical (declared) shape stays bucket-16 — what the model means.
    assert plan.inputs[0].declared_shape == (1, 1024, 1, 16)
    # Physical (allocation) shape is seq-32 — what the ANE surface actually is.
    assert plan.inputs[0].allocation_shape == (1, 1024, 1, 32)
    assert plan.inputs[0].packed_prefix_elements == 16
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


def test_orion_plan_rejects_allocation_below_execution_seq():
    """A plan whose allocation matches the logical bucket (the old bug) must fail."""
    import pytest
    from voxtream.backends.orion.plan import OrionBinding, OrionLayerPlan, validate_plan

    logical = (1, 1024, 1, DECODE_BUCKET)
    bad = OrionLayerPlan(
        layer=0,
        channels=1024,
        bucket=DECODE_BUCKET,
        inputs=(OrionBinding("hidden", logical, logical, packed_prefix_elements=DECODE_BUCKET),),
        outputs=(OrionBinding("hidden_out", logical, logical, packed_prefix_elements=DECODE_BUCKET),),
    )
    with pytest.raises(ValueError, match="physical execution sequence"):
        validate_plan(bad)
