"""ORX-103: generate a sequence-packed export variant for plan-verified testing.

Takes the existing v16 depth export and produces a new variant where:
- The 9 production layer-0 weights are copied unchanged (they are per-token,
  so they work identically at seq=64).
- The 7 production constants are replaced by packed variants:
  - causal_mask_packed.bin: block-diagonal (2×32 lower-triangles, off-diag
    solid fp16.min) so the two CFG branches at slots [0,32) and [32,64)
    cannot attend across each other.
  - rope_{q,k}_{cos,sin}_packed.bin: duplicated [table32, table32] along the
    seq axis so branch 1's positions restart at 0.
  - rope_{q,k}_perm.bin: reused unchanged (position-independent).

The result is a new aggregate blob + manifest that the Orion seq-pack graph
can consume through the production plan-verified compile path
(orion_compile_mil_with_plan), NOT the raw diagnostic path that may have
caused the Code=10 rejections in ORX-003/004.

This is compiler-only work (generating constants + packing a blob); no ANE
compile is consumed until the final live test.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.backends.orion import DECODE_BUCKET
from voxtream.backends.orion.blobs import (
    BLOB_HEADER_SIZE,
    BLOB_MANIFEST_NAME,
    BLOB_SCHEMA_VERSION,
    MIL_BLOB_OFFSET,
    ORION_ANE_SEQ,
    MultiChunkEntry,
    MultiChunkManifest,
    MultiChunkRecord,
    depth_constant_mappings,
    depth_weight_mappings,
    generate_depth_constants,
    make_blob_header,
    write_multi_chunk_blob,
    validate_aggregate_blob,
)
from voxtream.utils.provenance import sha256_file


def generate_packed_constants() -> dict[str, np.ndarray]:
    """Generate the 5 sequence-packed constants for the seq=64 depth-layer graph.

    Returns a dict of packed constant arrays matching the shapes the
    build_sequence_packed_depth_layer graph expects:
      rope_q_cos_packed:  [1, 1024, 1, 64] — duplicated RoPE cos for Q
      rope_q_sin_packed:  [1, 1024, 1, 64] — duplicated RoPE sin for Q
      rope_k_cos_packed:  [1,  256, 1, 64] — duplicated RoPE cos for K
      rope_k_sin_packed:  [1,  256, 1, 64] — duplicated RoPE sin for K
      causal_mask_packed: [1,    1, 64, 64] — block-diagonal causal mask
    """
    base = generate_depth_constants()
    packed: dict[str, np.ndarray] = {}

    # Duplicate RoPE tables along the seq axis: [table32, table32].
    for name in ("rope_q_cos", "rope_q_sin", "rope_k_cos", "rope_k_sin"):
        arr = base[name]  # [1, width, 1, 32]
        packed[name + "_packed"] = np.ascontiguousarray(
            np.concatenate([arr, arr], axis=3)
        )

    # Block-diagonal causal mask: two 32×32 lower-triangles on the diagonal,
    # off-diagonal 32×32 blocks solid fp16.min.
    B = ORION_ANE_SEQ  # 32
    mask = np.full((1, 1, 2 * B, 2 * B), np.finfo(np.float16).min, dtype=np.float16)
    for i in range(B):
        for j in range(min(i + 1, B)):
            mask[0, 0, i, j] = np.float16(0)
            mask[0, 0, B + i, B + j] = np.float16(0)
    packed["causal_mask_packed"] = mask

    return packed


def create_packed_export(
    source_export_dir: Path | str,
    output_dir: Path | str,
    *,
    layer: int = 0,
) -> Path:
    """Create a sequence-packed export from an existing v16 export.

    Copies the source export, replaces the constant blobs with packed variants,
    and rebuilds the aggregate blob for the specified layer. The weight blobs
    (rms1, wq, wk, wv, wo, rms2, w1, w2, w3) are copied unchanged — they are
    per-token and work identically at seq=64.

    Returns the path to the new export directory.
    """
    source = Path(source_export_dir)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    # Copy the source export wholesale (weights, references, manifests).
    shutil.copytree(source, output)

    # Load the production weight arrays from the source npz.
    weights_npz = np.load(output / "depth_weights.npz")
    weight_arrays: dict[str, np.ndarray] = {k: weights_npz[k] for k in weights_npz.files}
    weights_npz.close()

    # Generate packed constants.
    packed_constants = generate_packed_constants()

    # Build the packed aggregate blob: 9 production weights + 5 packed constants
    # (the perm constants are reused from the existing export — they are
    # position-independent and already in the source aggregate).
    from voxtream.backends.orion.blobs import (
        convert_weight_array,
        write_blob,
        read_blob,
        _array_sha256,
        _AGGREGATE_BLOB_SCHEMA_VERSION,
    )

    weight_mappings = [
        m for m in depth_weight_mappings()
        if m.source_key.startswith(f"dep_former.layers.{layer}.")
    ]
    entries: list[MultiChunkEntry] = []
    source_key_map: dict[str, str] = {}

    # 9 production weights (unchanged).
    for mapping in weight_mappings:
        if mapping.source_key not in weight_arrays:
            raise ValueError(f"missing weight: {mapping.source_key}")
        source = np.asarray(weight_arrays[mapping.source_key])
        converted = convert_weight_array(source, mapping)
        chunk_name = mapping.blob_path.split("/")[-1].replace(".bin", "")
        entries.append(MultiChunkEntry(
            name=chunk_name, mil_name=chunk_name,
            target_shape=mapping.target_shape, array=converted,
        ))
        source_key_map[chunk_name] = mapping.source_key

    # 5 packed constants (replacing the production constant shapes).
    packed_constant_shapes = {
        "rope_q_cos_packed": (1, DEPTH_SPEC.dim, 1, 2 * ORION_ANE_SEQ),
        "rope_q_sin_packed": (1, DEPTH_SPEC.dim, 1, 2 * ORION_ANE_SEQ),
        "rope_k_cos_packed": (
            1, DEPTH_SPEC.num_kv_heads * (DEPTH_SPEC.dim // DEPTH_SPEC.num_heads),
            1, 2 * ORION_ANE_SEQ,
        ),
        "rope_k_sin_packed": (
            1, DEPTH_SPEC.num_kv_heads * (DEPTH_SPEC.dim // DEPTH_SPEC.num_heads),
            1, 2 * ORION_ANE_SEQ,
        ),
        "causal_mask_packed": (1, 1, 2 * ORION_ANE_SEQ, 2 * ORION_ANE_SEQ),
    }
    for name, expected_shape in packed_constant_shapes.items():
        arr = packed_constants[name]
        assert tuple(arr.shape) == expected_shape, f"{name}: {arr.shape} != {expected_shape}"
        entries.append(MultiChunkEntry(
            name=name, mil_name=name,
            target_shape=expected_shape,
            array=np.ascontiguousarray(arr.astype(np.float16)),
        ))

    # Also include the perm constants (position-independent, reused unchanged).
    base_constants = generate_depth_constants()
    for name in ("rope_q_perm", "rope_k_perm"):
        arr = base_constants[name]
        entries.append(MultiChunkEntry(
            name=name, mil_name=name,
            target_shape=tuple(arr.shape),
            array=np.ascontiguousarray(arr.astype(np.float16)),
        ))

    # Write the packed aggregate blob.
    blob_path = output / f"weights/layer{layer}_seqpack.blob"
    manifest = write_multi_chunk_blob(blob_path, entries, layer=layer)

    # Patch source_key into the chunk records.
    patched_chunks = []
    for chunk in manifest.chunks:
        patched_chunks.append(MultiChunkRecord(
            name=chunk.name, mil_name=chunk.mil_name,
            offset=chunk.offset, payload_bytes=chunk.payload_bytes,
            target_shape=chunk.target_shape, target_dtype=chunk.target_dtype,
            tensor_sha256=chunk.tensor_sha256, chunk_sha256=chunk.chunk_sha256,
            source_key=source_key_map.get(chunk.name),
        ))
    manifest = MultiChunkManifest(
        path=manifest.path, layer=manifest.layer,
        schema_version=manifest.schema_version,
        total_payload_bytes=manifest.total_payload_bytes,
        sha256=manifest.sha256, chunks=tuple(patched_chunks),
    )

    # Write the sidecar manifest.
    manifest_path = output / f"weights/layer{layer}_seqpack.manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    )

    # Validate the packed aggregate blob.
    validate_aggregate_blob(blob_path, manifest.to_dict())

    # Record the packed export variant in the depth export manifest.
    # Adding a field changes the manifest's content, so identity_sha256 must be
    # recomputed exactly as export_depth_artifacts() does (SHA-256 of compact
    # sorted JSON of the manifest minus identity_sha256). Otherwise
    # validate_depth_export_manifest() fails with an identity hash mismatch.
    from voxtream.backends.orion.export import _manifest_identity

    depth_manifest_path = output / "depth_export.manifest.json"
    depth_manifest = json.loads(depth_manifest_path.read_text())
    depth_manifest["seqpack_blob_export"] = {
        "manifest": str(manifest_path.relative_to(output)),
        "blob": f"weights/layer{layer}_seqpack.blob",
        "sha256": manifest.sha256,
        "schema_version": manifest.schema_version,
        "total_payload_bytes": manifest.total_payload_bytes,
        "chunk_count": len(manifest.chunks),
        "seq": 2 * ORION_ANE_SEQ,
        "constants": "packed (block-diagonal mask + duplicated RoPE)",
        "weights": "production unchanged (per-token, seq-independent)",
    }
    depth_manifest["identity_sha256"] = _manifest_identity(depth_manifest)
    depth_manifest_path.write_text(
        json.dumps(depth_manifest, indent=2, sort_keys=True) + "\n"
    )

    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Create a sequence-packed export variant from a v16 export."
    )
    parser.add_argument("--source", required=True, type=Path,
                       help="Source v16 export directory.")
    parser.add_argument("--output", required=True, type=Path,
                       help="Output directory for the packed export.")
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()

    result = create_packed_export(args.source, args.output, layer=args.layer)
    print(f"Packed export created: {result}")
