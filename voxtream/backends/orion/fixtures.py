"""Deterministic, content-addressed depth inputs for backend parity tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.backends.orion import DECODE_BUCKET


FIXTURE_PATH = Path(__file__).resolve().parents[3] / "assets" / "eval" / "depth-fixtures.json"


def _tensor_sha256(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def load_depth_fixture_spec(path: Path | str = FIXTURE_PATH) -> dict:
    """Load the versioned fixture contract without importing Torch."""
    with Path(path).open() as stream:
        return json.load(stream)


def generate_depth_fixture(scenario_id: str, path: Path | str = FIXTURE_PATH) -> dict[str, np.ndarray]:
    """Generate the exact tensors specified by a named frozen scenario.

    The arithmetic progression is deliberately independent of NumPy's random
    generator implementation, so tensor hashes remain stable across hosts.
    """
    spec = load_depth_fixture_spec(path)
    scenario = next((item for item in spec["scenarios"] if item["id"] == scenario_id), None)
    if scenario is None:
        raise KeyError(f"Unknown depth fixture scenario: {scenario_id!r}")
    batch_size = spec["batch_size"]
    prefix_tokens = scenario["prefix_tokens"]
    offset = spec["seed"] + scenario["codebook_step"] * 100 + (50 if scenario["cfg_branch"] == "unguided" else 0)
    hidden = (np.arange(batch_size * prefix_tokens * DEPTH_SPEC.dim, dtype=np.float32) + offset).reshape(
        batch_size, prefix_tokens, DEPTH_SPEC.dim
    ) / DEPTH_SPEC.dim
    positions = np.broadcast_to(np.arange(prefix_tokens, dtype=np.int64), (batch_size, prefix_tokens)).copy()
    prefix_mask = np.zeros((batch_size, prefix_tokens, DECODE_BUCKET), dtype=np.bool_)
    for token in range(prefix_tokens):
        prefix_mask[:, token, : token + 1] = True
    codebook_embedding = (
        np.arange(batch_size * DEPTH_SPEC.dim, dtype=np.float32).reshape(batch_size, DEPTH_SPEC.dim)
        + offset
    ) / DEPTH_SPEC.dim
    return {
        "hidden": hidden,
        "positions": positions,
        "prefix_mask": prefix_mask,
        "codebook_embedding": codebook_embedding,
    }


def generate_orion_layer_fixture(
    scenario_id: str, path: Path | str = FIXTURE_PATH
) -> dict[str, np.ndarray]:
    """Generate a full-bucket, batch-2 logical fixture for separate ANE evaluations.

    The two batch entries are qualification cases, not one physical Orion batch.
    Each entry must be packed independently with :func:`pack_orion_hidden`.
    """
    spec = load_depth_fixture_spec(path)
    scenario = next((item for item in spec["scenarios"] if item["id"] == scenario_id), None)
    if scenario is None:
        raise KeyError(f"Unknown depth fixture scenario: {scenario_id!r}")
    batch_size = spec["batch_size"]
    offset = spec["seed"] + scenario["codebook_step"] * 100 + (
        50 if scenario["cfg_branch"] == "unguided" else 0
    )
    hidden = (
        np.arange(batch_size * DECODE_BUCKET * DEPTH_SPEC.dim, dtype=np.float32)
        + offset
    ).reshape(batch_size, DECODE_BUCKET, DEPTH_SPEC.dim) / DEPTH_SPEC.dim
    positions = np.broadcast_to(
        np.arange(DECODE_BUCKET, dtype=np.int64), (batch_size, DECODE_BUCKET)
    ).copy()
    causal_mask = np.tril(
        np.ones((batch_size, DECODE_BUCKET, DECODE_BUCKET), dtype=np.bool_)
    )
    return {"hidden": hidden, "positions": positions, "causal_mask": causal_mask}


def pack_orion_hidden(hidden: np.ndarray, *, execution_seq: int = DECODE_BUCKET) -> np.ndarray:
    """Pack logical ``[16,D]`` into zero-padded Orion ``[1,D,1,execution_seq]``."""
    array = np.asarray(hidden)
    if array.shape == (1, DECODE_BUCKET, DEPTH_SPEC.dim):
        array = array[0]
    if array.shape != (DECODE_BUCKET, DEPTH_SPEC.dim):
        raise ValueError("Orion hidden input must be one [16,1024] batch entry")
    if array.dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("Orion hidden input must be float16 or float32")
    if not np.isfinite(array).all():
        raise ValueError("Orion hidden input must be finite")
    if execution_seq < DECODE_BUCKET:
        raise ValueError("Orion execution sequence must include all logical tokens")
    packed = np.zeros((1, DEPTH_SPEC.dim, 1, execution_seq), dtype=np.float16)
    packed[0, :, 0, :DECODE_BUCKET] = array.astype(np.float16).T
    return packed


def unpack_orion_hidden(
    packed: np.ndarray, *, dtype=np.float32, execution_seq: int = DECODE_BUCKET
) -> np.ndarray:
    """Unpack and discard padded Orion slots, returning logical ``[16,D]``."""
    array = np.asarray(packed)
    expected = (1, DEPTH_SPEC.dim, 1, execution_seq)
    if array.shape != expected or array.dtype != np.float16:
        raise ValueError(f"packed Orion hidden tensor must be float16 {expected}")
    return np.ascontiguousarray(array[0, :, 0, :DECODE_BUCKET].T.astype(dtype))


def fixture_tensor_hashes(scenario_id: str, path: Path | str = FIXTURE_PATH) -> dict[str, str]:
    """Return content identities for the generated scenario tensors."""
    return {name: _tensor_sha256(array) for name, array in generate_depth_fixture(scenario_id, path).items()}
