"""Deterministic FP16 BLOBFILE export for VoXtream depth-layer weights."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.utils.provenance import sha256_file


BLOB_SCHEMA_VERSION = "voxtream.orion.depth-blobs/1.1"
BLOB_MANIFEST_NAME = "depth_blobs.manifest.json"
BLOB_HEADER_SIZE = 128
MIL_BLOB_OFFSET = 64
_CHUNK_MAGIC = b"\xef\xbe\xad\xde"


@dataclass(frozen=True)
class DepthWeightMapping:
    source_key: str
    blob_path: str
    source_shape: tuple[int, ...]
    target_shape: tuple[int, int, int, int]
    operation: str


@dataclass(frozen=True)
class DepthConstantMapping:
    name: str
    blob_path: str
    target_shape: tuple[int, int, int, int]
    semantics: str


def depth_weight_mappings() -> tuple[DepthWeightMapping, ...]:
    """Return the complete fixed mapping for all four depth layers."""
    d = DEPTH_SPEC.dim
    h = DEPTH_SPEC.hidden_dim
    kv = DEPTH_SPEC.num_kv_heads * (d // DEPTH_SPEC.num_heads)
    mappings: list[DepthWeightMapping] = []
    for layer in range(DEPTH_SPEC.num_layers):
        prefix = f"dep_former.layers.{layer}"
        blob_prefix = f"weights/layer{layer}"
        specs = (
            ("sa_norm.scale", "rms1.bin", (d,), (1, d, 1, 1), "reshape-nchw"),
            ("attn.q_proj.weight", "wq.bin", (d, d), (d, d, 1, 1), "reshape-conv1x1"),
            ("attn.k_proj.weight", "wk.bin", (kv, d), (kv, d, 1, 1), "reshape-conv1x1"),
            ("attn.v_proj.weight", "wv.bin", (kv, d), (kv, d, 1, 1), "reshape-conv1x1"),
            ("attn.output_proj.weight", "wo.bin", (d, d), (d, d, 1, 1), "reshape-conv1x1"),
            ("mlp_norm.scale", "rms2.bin", (d,), (1, d, 1, 1), "reshape-nchw"),
            ("mlp.w1.weight", "w1.bin", (h, d), (h, d, 1, 1), "reshape-conv1x1"),
            ("mlp.w2.weight", "w2.bin", (d, h), (d, h, 1, 1), "reshape-conv1x1"),
            ("mlp.w3.weight", "w3.bin", (h, d), (h, d, 1, 1), "reshape-conv1x1"),
        )
        mappings.extend(
            DepthWeightMapping(
                source_key=f"{prefix}.{suffix}",
                blob_path=f"{blob_prefix}/{filename}",
                source_shape=source_shape,
                target_shape=target_shape,
                operation=operation,
            )
            for suffix, filename, source_shape, target_shape, operation in specs
        )
    mappings.append(
        DepthWeightMapping(
            source_key="dep_former.norm.scale",
            blob_path="weights/final_norm.bin",
            source_shape=(d,),
            target_shape=(1, d, 1, 1),
            operation="reshape-nchw",
        )
    )
    return tuple(mappings)


def depth_constant_mappings() -> tuple[DepthConstantMapping, ...]:
    head_dim = DEPTH_SPEC.dim // DEPTH_SPEC.num_heads
    return (
        DepthConstantMapping(
            "rope_q",
            "constants/rope_q.bin",
            (DEPTH_SPEC.num_heads * head_dim // 2, DEPTH_SPEC.max_seq_len, 2, 2),
            "llama-3.2-scaled-interleaved-rope-row-matrices",
        ),
        DepthConstantMapping(
            "rope_k",
            "constants/rope_k.bin",
            (DEPTH_SPEC.num_kv_heads * head_dim // 2, DEPTH_SPEC.max_seq_len, 2, 2),
            "llama-3.2-scaled-interleaved-rope-row-matrices",
        ),
        DepthConstantMapping(
            "causal_mask",
            "constants/causal_mask.bin",
            (1, 1, DEPTH_SPEC.max_seq_len, DEPTH_SPEC.max_seq_len),
            "additive-causal-mask-zero-or-fp16-min",
        ),
    )


def _llama3_scaled_inv_freq(half_dim: int) -> np.ndarray:
    index = np.arange(half_dim, dtype=np.float64)
    frequencies = 1.0 / (500_000.0 ** (index / half_dim))
    wavelength = (2.0 * np.pi) / frequencies
    scaled = frequencies / 32.0
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    blended = (1.0 - smooth) * scaled + smooth * frequencies
    return np.where(
        wavelength < 2048.0,
        frequencies,
        np.where(wavelength > 8192.0, scaled, blended),
    ).astype(np.float32)


def generate_depth_constants() -> dict[str, np.ndarray]:
    """Generate fixed bucket-16 constants shared by export and Orion MIL."""
    head_dim = DEPTH_SPEC.dim // DEPTH_SPEC.num_heads
    inv_freq = _llama3_scaled_inv_freq(head_dim // 2)
    angles = np.arange(DEPTH_SPEC.max_seq_len, dtype=np.float32)[:, None] * inv_freq[None, :]
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    rotations = np.empty((DEPTH_SPEC.max_seq_len, head_dim // 2, 2, 2), dtype=np.float32)
    rotations[:, :, 0, 0] = cos
    rotations[:, :, 0, 1] = sin
    rotations[:, :, 1, 0] = -sin
    rotations[:, :, 1, 1] = cos

    def for_heads(heads: int) -> np.ndarray:
        # Graph layout is [head-pair, position, row, column].
        return np.ascontiguousarray(
            np.broadcast_to(rotations[None, ...], (heads,) + rotations.shape)
            .transpose(0, 2, 1, 3, 4)
            .reshape(heads * head_dim // 2, DEPTH_SPEC.max_seq_len, 2, 2)
            .astype(np.float16)
        )

    mask = np.full(
        (1, 1, DEPTH_SPEC.max_seq_len, DEPTH_SPEC.max_seq_len),
        np.finfo(np.float16).min,
        dtype=np.float16,
    )
    mask[0, 0, np.arange(DEPTH_SPEC.max_seq_len)[:, None], np.arange(DEPTH_SPEC.max_seq_len)[None, :]] = np.where(
        np.arange(DEPTH_SPEC.max_seq_len)[None, :] <= np.arange(DEPTH_SPEC.max_seq_len)[:, None],
        np.float16(0),
        np.float16(np.finfo(np.float16).min),
    )
    return {
        "rope_q": for_heads(DEPTH_SPEC.num_heads),
        "rope_k": for_heads(DEPTH_SPEC.num_kv_heads),
        "causal_mask": mask,
    }


def _array_sha256(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _manifest_identity(manifest: dict[str, Any]) -> str:
    payload = dict(manifest)
    payload.pop("identity_sha256", None)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def make_blob_header(payload_size: int) -> bytes:
    if payload_size <= 0 or payload_size > 0xFFFFFFFF:
        raise ValueError("BLOBFILE payload size is outside the uint32 contract")
    header = bytearray(BLOB_HEADER_SIZE)
    header[0] = 1
    header[4] = 2
    header[64:68] = _CHUNK_MAGIC
    header[68] = 1
    struct.pack_into("<I", header, 72, payload_size)
    struct.pack_into("<I", header, 80, BLOB_HEADER_SIZE)
    return bytes(header)


def convert_weight_array(array: np.ndarray, mapping: DepthWeightMapping) -> np.ndarray:
    """Convert PyTorch [out,in] weights to Orion [out,in,1,1] FP16."""
    source = np.asarray(array)
    if source.dtype != np.float32 or tuple(source.shape) != mapping.source_shape:
        raise ValueError(f"source tensor shape or dtype mismatch: {mapping.source_key}")
    if not np.isfinite(source).all():
        raise ValueError(f"source tensor must be finite: {mapping.source_key}")
    # PyTorch Linear already stores [out, in], matching Orion conv1x1 weights.
    return np.ascontiguousarray(source.reshape(mapping.target_shape).astype(np.float16))


def write_blob(path: Path | str, array: np.ndarray) -> None:
    payload = np.ascontiguousarray(array)
    if payload.dtype != np.float16 or not np.isfinite(payload).all():
        raise ValueError("BLOBFILE payload must be finite float16")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = payload.tobytes()
    path.write_bytes(make_blob_header(len(data)) + data)


def read_blob(path: Path | str, target_shape: tuple[int, ...]) -> np.ndarray:
    data = Path(path).read_bytes()
    if len(data) < BLOB_HEADER_SIZE:
        raise ValueError("BLOBFILE is shorter than its header")
    if data[0] != 1 or data[4] != 2 or data[64:68] != _CHUNK_MAGIC or data[68] != 1:
        raise ValueError("BLOBFILE header magic or version is invalid")
    payload_size = struct.unpack_from("<I", data, 72)[0]
    data_offset = struct.unpack_from("<I", data, 80)[0]
    expected_size = int(np.prod(target_shape)) * np.dtype(np.float16).itemsize
    if data_offset != BLOB_HEADER_SIZE or payload_size != expected_size:
        raise ValueError("BLOBFILE header payload declaration is invalid")
    if len(data) != data_offset + payload_size:
        raise ValueError("BLOBFILE file size does not match its payload declaration")
    result = np.frombuffer(data, dtype=np.dtype("<f2"), offset=data_offset).reshape(target_shape)
    if not np.isfinite(result).all():
        raise ValueError("BLOBFILE payload must be finite")
    return result


def export_depth_blobs(
    weights: Mapping[str, np.ndarray], output_dir: Path | str
) -> Path:
    output_dir = Path(output_dir)
    records = []
    for mapping in depth_weight_mappings():
        if mapping.source_key not in weights:
            raise ValueError(f"checkpoint lacks required Orion weight: {mapping.source_key}")
        source = np.asarray(weights[mapping.source_key])
        converted = convert_weight_array(source, mapping)
        blob_path = output_dir / mapping.blob_path
        write_blob(blob_path, converted)
        restored = read_blob(blob_path, mapping.target_shape)
        max_error = float(np.max(np.abs(restored.astype(np.float32) - source.reshape(mapping.target_shape))))
        records.append(
            {
                "source_key": mapping.source_key,
                "source_shape": list(mapping.source_shape),
                "source_dtype": "float32",
                "source_sha256": _array_sha256(source),
                "target_path": mapping.blob_path,
                "target_shape": list(mapping.target_shape),
                "target_layout": "OIHW-conv1x1" if source.ndim == 2 else "NCHW-channel-scale",
                "operation": mapping.operation,
                "transpose": False,
                "target_dtype": "float16",
                "conversion_policy": "IEEE-754-round-to-nearest",
                "max_abs_conversion_error": max_error,
                "header_version": 1,
                "header_bytes": BLOB_HEADER_SIZE,
                "payload_bytes": converted.nbytes,
                "data_offset": BLOB_HEADER_SIZE,
                "mil_offset": MIL_BLOB_OFFSET,
                "sha256": sha256_file(blob_path),
            }
        )
    constant_records = []
    constants = generate_depth_constants()
    for mapping in depth_constant_mappings():
        array = constants[mapping.name]
        if tuple(array.shape) != mapping.target_shape:
            raise ValueError(f"generated depth constant shape mismatch: {mapping.name}")
        blob_path = output_dir / mapping.blob_path
        write_blob(blob_path, array)
        constant_records.append(
            {
                "name": mapping.name,
                "target_path": mapping.blob_path,
                "target_shape": list(mapping.target_shape),
                "target_dtype": "float16",
                "semantics": mapping.semantics,
                "header_version": 1,
                "header_bytes": BLOB_HEADER_SIZE,
                "payload_bytes": array.nbytes,
                "data_offset": BLOB_HEADER_SIZE,
                "mil_offset": MIL_BLOB_OFFSET,
                "tensor_sha256": _array_sha256(array),
                "sha256": sha256_file(blob_path),
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": BLOB_SCHEMA_VERSION,
        "depth_contract": {
            "layers": DEPTH_SPEC.num_layers,
            "dim": DEPTH_SPEC.dim,
            "num_heads": DEPTH_SPEC.num_heads,
            "num_kv_heads": DEPTH_SPEC.num_kv_heads,
            "hidden_dim": DEPTH_SPEC.hidden_dim,
        },
        "weights": records,
        "constants": constant_records,
    }
    manifest["identity_sha256"] = _manifest_identity(manifest)
    path = output_dir / BLOB_MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    validate_depth_blobs(path)
    return path


def validate_depth_blobs(
    path: Path | str, *, source_weights: Mapping[str, np.ndarray] | None = None
) -> None:
    manifest_path = Path(path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != BLOB_SCHEMA_VERSION:
        raise ValueError("unsupported depth BLOBFILE manifest schema")
    if manifest.get("identity_sha256") != _manifest_identity(manifest):
        raise ValueError("depth BLOBFILE manifest identity mismatch")
    expected_contract = {
        "layers": DEPTH_SPEC.num_layers,
        "dim": DEPTH_SPEC.dim,
        "num_heads": DEPTH_SPEC.num_heads,
        "num_kv_heads": DEPTH_SPEC.num_kv_heads,
        "hidden_dim": DEPTH_SPEC.hidden_dim,
    }
    if manifest.get("depth_contract") != expected_contract:
        raise ValueError("depth BLOBFILE contract is incompatible")
    mappings = {mapping.source_key: mapping for mapping in depth_weight_mappings()}
    records = manifest.get("weights")
    if not isinstance(records, list) or len(records) != len(mappings):
        raise ValueError("depth BLOBFILE manifest has an incomplete weight inventory")
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or record.get("source_key") not in mappings:
            raise ValueError("depth BLOBFILE manifest contains an unknown weight")
        mapping = mappings[record["source_key"]]
        if mapping.source_key in seen:
            raise ValueError("depth BLOBFILE manifest contains duplicate weights")
        seen.add(mapping.source_key)
        expected = {
            "source_shape": list(mapping.source_shape),
            "source_dtype": "float32",
            "target_path": mapping.blob_path,
            "target_shape": list(mapping.target_shape),
            "target_layout": "OIHW-conv1x1" if len(mapping.source_shape) == 2 else "NCHW-channel-scale",
            "operation": mapping.operation,
            "transpose": False,
            "target_dtype": "float16",
            "conversion_policy": "IEEE-754-round-to-nearest",
            "header_version": 1,
            "header_bytes": BLOB_HEADER_SIZE,
            "data_offset": BLOB_HEADER_SIZE,
            "mil_offset": MIL_BLOB_OFFSET,
        }
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"depth BLOBFILE metadata mismatch: {mapping.source_key}")
        target = (manifest_path.parent / mapping.blob_path).resolve()
        if manifest_path.parent not in target.parents or not target.is_file():
            raise ValueError(f"depth BLOBFILE path is unavailable: {mapping.blob_path}")
        if sha256_file(target) != record.get("sha256"):
            raise ValueError(f"depth BLOBFILE hash mismatch: {mapping.source_key}")
        payload = read_blob(target, mapping.target_shape)
        if payload.nbytes != record.get("payload_bytes"):
            raise ValueError(f"depth BLOBFILE payload size mismatch: {mapping.source_key}")
        if not isinstance(record.get("source_sha256"), str) or len(record["source_sha256"]) != 64:
            raise ValueError(f"depth BLOBFILE source identity is invalid: {mapping.source_key}")
        if source_weights is not None:
            if mapping.source_key not in source_weights:
                raise ValueError(f"depth BLOBFILE source tensor is unavailable: {mapping.source_key}")
            source = np.asarray(source_weights[mapping.source_key])
            if tuple(source.shape) != mapping.source_shape or source.dtype != np.float32:
                raise ValueError(f"depth BLOBFILE source tensor metadata mismatch: {mapping.source_key}")
            if _array_sha256(source) != record["source_sha256"]:
                raise ValueError(f"depth BLOBFILE source tensor hash mismatch: {mapping.source_key}")
            expected_payload = convert_weight_array(source, mapping)
            if not np.array_equal(payload, expected_payload):
                raise ValueError(f"depth BLOBFILE payload does not match its source: {mapping.source_key}")
            expected_error = float(
                np.max(np.abs(expected_payload.astype(np.float32) - source.reshape(mapping.target_shape)))
            )
            if record.get("max_abs_conversion_error") != expected_error:
                raise ValueError(f"depth BLOBFILE conversion error mismatch: {mapping.source_key}")
        error = record.get("max_abs_conversion_error")
        if not isinstance(error, (int, float)) or error < 0 or not np.isfinite(error):
            raise ValueError(f"depth BLOBFILE conversion error is invalid: {mapping.source_key}")
    if seen != set(mappings):
        raise ValueError("depth BLOBFILE manifest has an incomplete weight inventory")

    constant_mappings = {mapping.name: mapping for mapping in depth_constant_mappings()}
    constants = manifest.get("constants")
    if not isinstance(constants, list) or len(constants) != len(constant_mappings):
        raise ValueError("depth BLOBFILE manifest has an incomplete constant inventory")
    generated = generate_depth_constants()
    seen_constants: set[str] = set()
    for record in constants:
        if not isinstance(record, dict) or record.get("name") not in constant_mappings:
            raise ValueError("depth BLOBFILE manifest contains an unknown constant")
        mapping = constant_mappings[record["name"]]
        if mapping.name in seen_constants:
            raise ValueError("depth BLOBFILE manifest contains duplicate constants")
        seen_constants.add(mapping.name)
        expected_array = generated[mapping.name]
        expected = {
            "target_path": mapping.blob_path,
            "target_shape": list(mapping.target_shape),
            "target_dtype": "float16",
            "semantics": mapping.semantics,
            "header_version": 1,
            "header_bytes": BLOB_HEADER_SIZE,
            "payload_bytes": expected_array.nbytes,
            "data_offset": BLOB_HEADER_SIZE,
            "mil_offset": MIL_BLOB_OFFSET,
            "tensor_sha256": _array_sha256(expected_array),
        }
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"depth BLOBFILE constant metadata mismatch: {mapping.name}")
        target = (manifest_path.parent / mapping.blob_path).resolve()
        if manifest_path.parent not in target.parents or not target.is_file():
            raise ValueError(f"depth BLOBFILE constant path is unavailable: {mapping.blob_path}")
        if sha256_file(target) != record.get("sha256"):
            raise ValueError(f"depth BLOBFILE constant hash mismatch: {mapping.name}")
        payload = read_blob(target, mapping.target_shape)
        if not np.array_equal(payload, expected_array):
            raise ValueError(f"depth BLOBFILE constant payload mismatch: {mapping.name}")
    if seen_constants != set(constant_mappings):
        raise ValueError("depth BLOBFILE manifest has an incomplete constant inventory")
