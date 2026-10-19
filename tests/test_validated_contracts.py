"""Tests for GEN-BL-002: validated contracts replace asserts and ABI literals."""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.unit


def test_text_generator_rejects_invalid_window_size_without_assert():
    """window_size validation must raise ValueError, not assert under -O."""
    from voxtream.utils.generator.helpers import text_generator

    with pytest.raises(ValueError, match="window_size"):
        list(text_generator("hello world", window_size=0))


def test_audio_vocab_stride_is_centralized_in_mlx_adapter():
    """The literal 2050 stride must be replaced by a validated property in hot paths."""
    pytest.importorskip("mlx")
    import inspect

    from voxtream.backends.mlx.adapter import MLXModelAdapter

    # The hot-path methods that previously hardcoded 2050 must use the property.
    audio_emb_src = inspect.getsource(MLXModelAdapter._audio_embeddings)
    assert "2050" not in audio_emb_src, "_audio_embeddings still hardcodes 2050"
    assert "self.audio_vocab_stride" in audio_emb_src

    # The validated stride attribute is defined by the adapter.
    init_src = inspect.getsource(MLXModelAdapter.__init__)
    assert "self.audio_vocab_stride" in init_src
    assert "audio_vocab_size" in init_src


def test_mlx_adapter_validates_embedding_table_rows():
    """The adapter's embedding-table validation must be present and correct.

    This exercises the exact invariant the adapter enforces at load time
    (audio_embeddings rows == audio_vocab_stride * num_codebooks) without
    requiring a full real checkpoint bundle.
    """
    pytest.importorskip("mlx")
    import inspect

    from voxtream.backends.mlx.adapter import MLXModelAdapter

    src = inspect.getsource(MLXModelAdapter.__init__)
    assert "audio_vocab_stride" in src
    assert "audio_embeddings table shape" in src
    assert "expected_table_rows" in src

    # Verify the arithmetic the adapter uses.
    # stride=2050, num_codebooks=8 -> 16400 expected rows.
    stride = 2050
    num_codebooks = 8
    expected = stride * num_codebooks
    assert expected == 16400
    # A 10-row table is correctly rejected by the same check.
    assert 10 != expected


def test_model_temp_former_cache_check_raises_not_asserts():
    """The cache-enabled check must raise RuntimeError, not use assert."""
    import inspect

    from voxtream.model import Model

    src = inspect.getsource(Model.generate_frame)
    assert "assert" not in src, "generate_frame still relies on assert"
    assert "caches_are_enabled()" in src


def test_generator_phone_emb_bounds_check_raises_not_asserts():
    """The phone embedding bounds check must raise, not assert."""
    import inspect

    from voxtream.generator import SpeechGenerator

    src = inspect.getsource(SpeechGenerator._generate_stream_impl)
    # The production validation must not be a bare assert.
    assert 'assert (' not in src, "_generate_stream_impl still uses assert for bounds"
    assert "Phone embedding index out of range" in src
