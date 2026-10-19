"""MLX Mimi decoder tests.

Gated on (a) MLX being installed and (b) the Mimi checkpoint already being
present in the local HuggingFace cache. Tests skip cleanly in CI
environments without either.
"""

import json
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.mlx

mx = pytest.importorskip("mlx.core", reason="MLX not installed")

from voxtream.backends.mlx.mimi import MLXMimiAdapter, MLXMimiDecoder

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mimi_weights_path() -> str:
    from huggingface_hub import try_to_load_from_cache

    with open(REPO_ROOT / "configs" / "generator.json") as f:
        config = json.load(f)
    path = try_to_load_from_cache(config["mimi_repo"], config["mimi_name"])
    if path is None:
        pytest.skip("Mimi checkpoint not in local HuggingFace cache")
    return str(path)


@pytest.fixture(scope="module")
def weights_path() -> str:
    return _mimi_weights_path()


def _random_codes(rng: np.random.Generator, k: int = 16) -> np.ndarray:
    return rng.integers(0, 2048, size=(1, k, 1), dtype=np.int32)


def test_single_frame_shape_and_finite(weights_path):
    decoder = MLXMimiDecoder(weights_path, num_codebooks=16, dtype=mx.float32)
    decoder.reset_streaming()
    rng = np.random.default_rng(0)
    audio = decoder.decode(mx.array(_random_codes(rng)))
    mx.eval(audio)
    assert audio.shape == (1, 1, 1920)
    assert bool(mx.all(mx.isfinite(audio)))


def test_reset_streaming_restores_determinism(weights_path):
    decoder = MLXMimiDecoder(weights_path, num_codebooks=16, dtype=mx.float32)
    rng = np.random.default_rng(1)
    codes = mx.array(_random_codes(rng))

    decoder.reset_streaming()
    first = np.array(decoder.decode(codes))
    # Pollute state with other frames.
    for _ in range(3):
        decoder.decode(mx.array(_random_codes(rng)))
    decoder.reset_streaming()
    second = np.array(decoder.decode(codes))
    np.testing.assert_array_equal(first, second)


def test_long_stream_crosses_transformer_context_window(weights_path):
    """150 frames = 300 transformer tokens > 250-entry KV cache window."""
    decoder = MLXMimiDecoder(weights_path, num_codebooks=16, dtype=mx.float16)
    decoder.reset_streaming()
    rng = np.random.default_rng(2)
    for i in range(150):
        audio = decoder.decode(mx.array(_random_codes(rng)))
        assert audio.shape == (1, 1, 1920), f"frame {i} shape drifted"
    mx.eval(audio)
    assert bool(mx.all(mx.isfinite(audio)))


def test_set_num_codebooks_reconfigures_active_codebooks(weights_path):
    adapter = MLXMimiAdapter(weights_path, num_codebooks=16, dtype=mx.float32)
    rng = np.random.default_rng(3)
    adapter.reset_streaming()

    adapter.set_num_codebooks(8)
    assert adapter.num_codebooks == 8
    audio = adapter.decode(_random_codes(rng, k=8))
    assert audio.shape == (1, 1, 1920)

    with pytest.raises(ValueError, match="expected 8 codebooks"):
        adapter.decode(_random_codes(rng, k=16))

    with pytest.raises(ValueError, match=r"\[1, 32\]"):
        adapter.set_num_codebooks(64)


def test_batch_size_mismatch_raises(weights_path):
    adapter = MLXMimiAdapter(weights_path, num_codebooks=16, dtype=mx.float32)
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError, match="batch size 1"):
        adapter.decode(rng.integers(0, 2048, size=(2, 16, 1), dtype=np.int32))


def test_selective_reset_mask_not_supported(weights_path):
    adapter = MLXMimiAdapter(weights_path, num_codebooks=16, dtype=mx.float32)
    with pytest.raises(NotImplementedError):
        adapter.reset_streaming(reset_mask=[True, False])
    # Full reset with an all-true mask is accepted.
    adapter.reset_streaming(reset_mask=[True])


def test_parity_with_torch_mimi(weights_path):
    """FP32 parity must hold after the 250-token KV window starts trimming."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("moshi")
    from moshi.models import loaders

    torch_mimi = (
        loaders.get_mimi(filename=weights_path, device="cpu", num_codebooks=16)
        .eval()
        .to(dtype=torch.float32)
    )
    mlx_decoder = MLXMimiDecoder(weights_path, num_codebooks=16, dtype=mx.float32)

    rng = np.random.default_rng(5)
    mlx_decoder.reset_streaming()

    diffs = []
    signals = []
    with torch.no_grad(), torch_mimi.streaming(1):
        torch_mimi.reset_streaming()
        # Two transformer tokens per Mimi frame, so 130 frames crosses the
        # 250-token context boundary while keeping the gate reasonably fast.
        for _ in range(130):
            codes_np = _random_codes(rng)
            ref = (
                torch_mimi.decode(torch.from_numpy(codes_np.astype(np.int64)))
                .cpu()
                .numpy()
            )
            out = np.array(mlx_decoder.decode(mx.array(codes_np)))
            diffs.append((ref - out).ravel())
            signals.append(ref.ravel())

    diff = np.concatenate(diffs)
    ref = np.concatenate(signals)
    snr_db = 10 * np.log10(np.mean(ref**2) / np.mean(diff**2))
    assert snr_db > 40.0, f"MLX/Torch Mimi SNR {snr_db:.1f} dB below 40 dB"
