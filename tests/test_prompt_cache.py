"""Tests for the safe prompt-cache NPZ serialization (SEC-BL-001).

These verify the safe schema, identity invalidation, corruption/wrong-schema
rejection, atomic concurrent writes, and that the legacy pickle cache is never
loaded.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.utils.generator.prompt_cache import (
    CACHE_SCHEMA_VERSION,
    PromptCacheError,
    cache_path_for,
    compute_source_identity,
    legacy_cache_path_for,
    read_prompt_cache,
    write_prompt_cache,
)


def _make_identity(tmp_path: Path, *, enhance_prompt=False, apply_vad=False) -> object:
    src = tmp_path / "prompt.wav"
    src.write_bytes(b"fake-audio-bytes")
    return compute_source_identity(
        src,
        enhance_prompt=enhance_prompt,
        apply_vad=apply_vad,
        model_repo="voxtream/model",
        model_name="voxtream2",
        mimi_repo="kyutai/mimi",
        mimi_name="mimi.bin",
    )


def _arrays():
    audio_tokens = np.zeros((1, 9, 42), dtype=np.int64)
    audio_tokens[0, 0, 5] = 7
    spk_embedding = np.full((1, 192), 0.5, dtype=np.float16)
    return audio_tokens, spk_embedding


def test_write_then_read_round_trips(tmp_path):
    audio_tokens, spk_embedding = _arrays()
    identity = _make_identity(tmp_path)
    cache_path = cache_path_for(tmp_path / "prompt.wav")

    write_prompt_cache(cache_path, audio_tokens, spk_embedding, identity)
    got_tokens, got_embedding = read_prompt_cache(cache_path, identity)

    np.testing.assert_array_equal(got_tokens, audio_tokens)
    np.testing.assert_array_equal(got_embedding, spk_embedding)
    assert got_tokens.dtype == np.int64
    assert got_embedding.dtype == np.float16


def test_legacy_pickle_cache_is_not_an_object_archive(tmp_path):
    """The safe loader must reject the old pickle .prompt.npy format."""
    legacy_path = legacy_cache_path_for(tmp_path / "prompt.wav")
    # Simulate a malicious pickle object-array cache.
    malicious = np.array({"__pickle__": "would-execute"}, dtype=object)
    np.save(legacy_path, malicious, allow_pickle=True)
    safe_path = cache_path_for(tmp_path / "prompt.wav")
    identity = _make_identity(tmp_path)
    with pytest.raises(PromptCacheError):
        read_prompt_cache(safe_path, identity)  # safe path does not exist


def test_wrong_schema_version_rejected(tmp_path):
    audio_tokens, spk_embedding = _arrays()
    identity = _make_identity(tmp_path)
    cache_path = cache_path_for(tmp_path / "prompt.wav")
    write_prompt_cache(cache_path, audio_tokens, spk_embedding, identity)

    # Tamper schema version.
    with np.load(cache_path, allow_pickle=False) as npz:
        meta_bytes = npz["__metadata__"].tobytes()
    meta = json.loads(meta_bytes)
    meta["schema"] = "voxtream.prompt-cache/evil"
    blob = json.dumps(meta, sort_keys=True).encode("utf-8")
    with open(cache_path, "wb") as handle:
        np.savez(
            handle,
            audio_tokens=audio_tokens,
            spk_embedding=spk_embedding,
            __metadata__=np.frombuffer(blob, dtype=np.uint8),
        )
    with pytest.raises(PromptCacheError, match="schema"):
        read_prompt_cache(cache_path, identity)


def test_missing_required_array_rejected(tmp_path):
    audio_tokens, _ = _arrays()
    identity = _make_identity(tmp_path)
    cache_path = cache_path_for(tmp_path / "prompt.wav")
    meta = identity.to_metadata()
    meta["audio_tokens_shape"] = list(audio_tokens.shape)
    meta["spk_embedding_shape"] = [1, 192]
    meta["audio_tokens_dtype"] = "int64"
    meta["spk_embedding_dtype"] = "float16"
    blob = json.dumps(meta, sort_keys=True).encode("utf-8")
    with open(cache_path, "wb") as handle:
        np.savez(
            handle,
            audio_tokens=audio_tokens,
            __metadata__=np.frombuffer(blob, dtype=np.uint8),
        )
    with pytest.raises(PromptCacheError, match="missing required array"):
        read_prompt_cache(cache_path, identity)


def test_dtype_mismatch_rejected(tmp_path):
    audio_tokens, spk_embedding = _arrays()
    identity = _make_identity(tmp_path)
    cache_path = cache_path_for(tmp_path / "prompt.wav")
    # Write float32 embedding while metadata claims float16.
    meta = identity.to_metadata()
    meta["audio_tokens_shape"] = list(audio_tokens.shape)
    meta["spk_embedding_shape"] = list(spk_embedding.shape)
    meta["audio_tokens_dtype"] = "int64"
    meta["spk_embedding_dtype"] = "float16"
    blob = json.dumps(meta, sort_keys=True).encode("utf-8")
    with open(cache_path, "wb") as handle:
        np.savez(
            handle,
            audio_tokens=audio_tokens,
            spk_embedding=spk_embedding.astype(np.float32),
            __metadata__=np.frombuffer(blob, dtype=np.uint8),
        )
    with pytest.raises(PromptCacheError, match="dtype"):
        read_prompt_cache(cache_path, identity)


def test_stale_source_mtime_invalidated(tmp_path):
    audio_tokens, spk_embedding = _arrays()
    src = tmp_path / "prompt.wav"
    src.write_bytes(b"v1")
    identity = compute_source_identity(
        src,
        enhance_prompt=False,
        apply_vad=False,
        model_repo="r",
        model_name="n",
        mimi_repo="mr",
        mimi_name="mn",
    )
    cache_path = cache_path_for(src)
    write_prompt_cache(cache_path, audio_tokens, spk_embedding, identity)

    # Modify the source file; the cache must be invalidated.
    src.write_bytes(b"v2-different-content")
    import os, time

    # Ensure mtime_ns changes even on coarse-grained filesystems.
    os.utime(src, ns=(int(time.time() * 1e9) + 10_000_000, int(time.time() * 1e9) + 10_000_000))
    new_identity = compute_source_identity(
        src,
        enhance_prompt=False,
        apply_vad=False,
        model_repo="r",
        model_name="n",
        mimi_repo="mr",
        mimi_name="mn",
    )
    with pytest.raises(PromptCacheError):
        read_prompt_cache(cache_path, new_identity)


def test_changed_transform_options_invalidated(tmp_path):
    audio_tokens, spk_embedding = _arrays()
    identity = _make_identity(tmp_path, enhance_prompt=False, apply_vad=False)
    cache_path = cache_path_for(tmp_path / "prompt.wav")
    write_prompt_cache(cache_path, audio_tokens, spk_embedding, identity)

    different = _make_identity(tmp_path, enhance_prompt=True, apply_vad=False)
    with pytest.raises(PromptCacheError, match="stale"):
        read_prompt_cache(cache_path, different)


def test_changed_model_identity_invalidated(tmp_path):
    audio_tokens, spk_embedding = _arrays()
    identity = _make_identity(tmp_path)
    cache_path = cache_path_for(tmp_path / "prompt.wav")
    write_prompt_cache(cache_path, audio_tokens, spk_embedding, identity)

    src = tmp_path / "prompt.wav"
    different = compute_source_identity(
        src,
        enhance_prompt=False,
        apply_vad=False,
        model_repo="other/model",
        model_name="voxtream2",
        mimi_repo="kyutai/mimi",
        mimi_name="mimi.bin",
    )
    with pytest.raises(PromptCacheError, match="stale"):
        read_prompt_cache(cache_path, different)


def test_concurrent_writers_cannot_publish_partial(tmp_path):
    """Writers race; the final file must be exactly one valid cache."""
    audio_tokens, spk_embedding = _arrays()
    identity = _make_identity(tmp_path)
    cache_path = cache_path_for(tmp_path / "prompt.wav")

    errors: list[BaseException] = []

    def writer():
        try:
            for _ in range(5):
                write_prompt_cache(cache_path, audio_tokens, spk_embedding, identity)
        except BaseException as exc:  # noqa: BLE001 - record for assertion
            errors.append(exc)

    threads = [threading.Thread(target=writer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors

    got_tokens, got_embedding = read_prompt_cache(cache_path, identity)
    np.testing.assert_array_equal(got_tokens, audio_tokens)
    np.testing.assert_array_equal(got_embedding, spk_embedding)


def test_corrupt_archive_rejected(tmp_path):
    audio_tokens, spk_embedding = _arrays()
    identity = _make_identity(tmp_path)
    cache_path = cache_path_for(tmp_path / "prompt.wav")
    write_prompt_cache(cache_path, audio_tokens, spk_embedding, identity)
    cache_path.write_bytes(b"not-an-npz-archive")
    with pytest.raises(PromptCacheError, match="corrupt"):
        read_prompt_cache(cache_path, identity)


def test_metadata_records_schema_version(tmp_path):
    audio_tokens, spk_embedding = _arrays()
    identity = _make_identity(tmp_path)
    cache_path = cache_path_for(tmp_path / "prompt.wav")
    write_prompt_cache(cache_path, audio_tokens, spk_embedding, identity)
    with np.load(cache_path, allow_pickle=False) as npz:
        meta = json.loads(npz["__metadata__"].tobytes())
    assert meta["schema"] == CACHE_SCHEMA_VERSION
