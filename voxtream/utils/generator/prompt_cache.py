"""Safe prompt-cache serialization.

Replaces the legacy ``.prompt.npy`` object-array cache (which used
``np.load(..., allow_pickle=True)`` and therefore could execute arbitrary
pickled payloads) with a validated, non-object NPZ schema.

Schema versioning
-----------------
The on-disk format is ``voxtream.prompt-cache/1``. The NPZ stores the
arrays plus a small JSON metadata blob. The loader refuses:

* unknown schema versions,
* missing required arrays or metadata,
* shape/dtype mismatches,
* wrong source identity (mtime + size + content hash),
* corrupt/unreadable archives.

Atomic writes
-------------
Cache files are written to a sibling temporary file and ``os.replace``-d
into place, so a partial write cannot be observed as a readable cache.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CACHE_SCHEMA_VERSION = "voxtream.prompt-cache/1"
CACHE_SUFFIX = ".prompt.npz"
LEGACY_SUFFIX = ".prompt.npy"

_REQUIRED_ARRAYS = ("audio_tokens", "spk_embedding")
_AUDIO_TOKENS_DTYPE = np.dtype(np.int64)
_SPK_EMBED_DTYPE = np.dtype(np.float16)


@dataclass
class PromptCacheIdentity:
    """Source identity for cache invalidation.

    Captures the inputs that affect the cached prompt tensors so a stale
    cache is detected and ignored rather than silently trusted.
    """

    source_mtime_ns: int
    source_size: int
    source_sha256: str
    enhance_prompt: bool
    apply_vad: bool
    model_repo: str
    model_name: str
    mimi_repo: str
    mimi_name: str

    def to_metadata(self) -> dict[str, Any]:
        return {
            "schema": CACHE_SCHEMA_VERSION,
            "source_mtime_ns": int(self.source_mtime_ns),
            "source_size": int(self.source_size),
            "source_sha256": str(self.source_sha256),
            "enhance_prompt": bool(self.enhance_prompt),
            "apply_vad": bool(self.apply_vad),
            "model_repo": str(self.model_repo),
            "model_name": str(self.model_name),
            "mimi_repo": str(self.mimi_repo),
            "mimi_name": str(self.mimi_name),
        }


class PromptCacheError(ValueError):
    """Raised when a cache file is missing, corrupt, or stale."""


def cache_path_for(prompt_audio_path: Path) -> Path:
    """Return the safe-cache path adjacent to ``prompt_audio_path``."""
    return prompt_audio_path.parent / f"{prompt_audio_path.stem}{CACHE_SUFFIX}"


def legacy_cache_path_for(prompt_audio_path: Path) -> Path:
    """Return the legacy pickle-cache path (used only for migration/refusal)."""
    return prompt_audio_path.parent / f"{prompt_audio_path.stem}{LEGACY_SUFFIX}"


def write_prompt_cache(
    cache_path: Path,
    audio_tokens: np.ndarray,
    spk_embedding: np.ndarray,
    identity: PromptCacheIdentity,
) -> None:
    """Atomically write a safe prompt cache.

    ``spk_embedding`` is stored as float16 to match the legacy on-disk
    representation. ``audio_tokens`` is stored as int64.
    """
    audio_tokens = np.asarray(audio_tokens, dtype=_AUDIO_TOKENS_DTYPE)
    spk_embedding = np.asarray(spk_embedding, dtype=_SPK_EMBED_DTYPE)
    metadata = identity.to_metadata()
    metadata["audio_tokens_shape"] = list(audio_tokens.shape)
    metadata["spk_embedding_shape"] = list(spk_embedding.shape)
    metadata["audio_tokens_dtype"] = str(audio_tokens.dtype)
    metadata["spk_embedding_dtype"] = str(spk_embedding.dtype)
    blob = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a sibling temp file in the same directory so os.replace is atomic.
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{cache_path.stem}.",
        suffix=CACHE_SUFFIX,
        dir=str(cache_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(
                handle,
                audio_tokens=audio_tokens,
                spk_embedding=spk_embedding,
                __metadata__=np.frombuffer(blob, dtype=np.uint8),
            )
        os.replace(tmp_path, cache_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_metadata(npz: np.lib.npyio.NpzFile) -> dict[str, Any]:
    if "__metadata__" not in npz:
        raise PromptCacheError("missing __metadata__ array; not a safe prompt cache")
    raw = npz["__metadata__"].tobytes()
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PromptCacheError(f"corrupt cache metadata: {exc}") from exc
    if not isinstance(meta, dict):
        raise PromptCacheError("cache metadata is not an object")
    return meta


def read_prompt_cache(
    cache_path: Path,
    identity: PromptCacheIdentity,
) -> tuple[np.ndarray, np.ndarray]:
    """Read and validate a safe prompt cache.

    Raises :class:`PromptCacheError` for any missing, stale, corrupt,
    schema-mismatched, or shape/dtype-mismatched cache. The caller treats
    that as a cache miss and recomputes.
    """
    if not cache_path.exists():
        raise PromptCacheError(f"cache file does not exist: {cache_path}")
    try:
        with np.load(cache_path, allow_pickle=False) as npz:
            meta = _read_metadata(npz)
            if meta.get("schema") != CACHE_SCHEMA_VERSION:
                raise PromptCacheError(
                    f"unsupported cache schema: {meta.get('schema')!r}"
                )
            for key in _REQUIRED_ARRAYS:
                if key not in npz:
                    raise PromptCacheError(f"missing required array: {key}")

            expected = identity.to_metadata()
            # Identity fields that must match exactly for the cache to be valid.
            for field in (
                "source_mtime_ns",
                "source_size",
                "source_sha256",
                "enhance_prompt",
                "apply_vad",
                "model_repo",
                "model_name",
                "mimi_repo",
                "mimi_name",
            ):
                if meta.get(field) != expected[field]:
                    raise PromptCacheError(
                        f"stale cache: field {field!r} changed"
                    )

            audio_tokens = npz["audio_tokens"]
            spk_embedding = npz["spk_embedding"]

            if list(audio_tokens.shape) != meta.get("audio_tokens_shape"):
                raise PromptCacheError("audio_tokens shape mismatch")
            if list(spk_embedding.shape) != meta.get("spk_embedding_shape"):
                raise PromptCacheError("spk_embedding shape mismatch")
            if str(audio_tokens.dtype) != str(_AUDIO_TOKENS_DTYPE):
                raise PromptCacheError(
                    f"audio_tokens dtype mismatch: {audio_tokens.dtype}"
                )
            if str(spk_embedding.dtype) != str(_SPK_EMBED_DTYPE):
                raise PromptCacheError(
                    f"spk_embedding dtype mismatch: {spk_embedding.dtype}"
                )

            # Copy out of the memory-mapped archive so the file handle can close.
            audio_tokens = np.array(audio_tokens, dtype=_AUDIO_TOKENS_DTYPE)
            spk_embedding = np.array(spk_embedding, dtype=_SPK_EMBED_DTYPE)
    except (OSError, ValueError) as exc:
        # np.load raises ValueError for non-NPZ files; treat as corrupt.
        if isinstance(exc, PromptCacheError):
            raise
        raise PromptCacheError(f"corrupt cache archive: {exc}") from exc

    return audio_tokens, spk_embedding


def compute_source_identity(
    prompt_audio_path: Path,
    *,
    enhance_prompt: bool,
    apply_vad: bool,
    model_repo: str,
    model_name: str,
    mimi_repo: str,
    mimi_name: str,
) -> PromptCacheIdentity:
    """Build cache identity from the source prompt audio file."""
    import hashlib

    stat = prompt_audio_path.stat()
    h = hashlib.sha256()
    with prompt_audio_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return PromptCacheIdentity(
        source_mtime_ns=stat.st_mtime_ns,
        source_size=stat.st_size,
        source_sha256=h.hexdigest(),
        enhance_prompt=enhance_prompt,
        apply_vad=apply_vad,
        model_repo=model_repo,
        model_name=model_name,
        mimi_repo=mimi_repo,
        mimi_name=mimi_name,
    )
