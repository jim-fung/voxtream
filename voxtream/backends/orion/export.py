"""Checkpoint-bound weights and references for the Orion depth-layer spike."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.backends.orion import DECODE_BUCKET, ORION_ROOT
from voxtream.backends.orion.blobs import (
    BLOB_MANIFEST_NAME,
    ORION_ANE_SEQ,
    export_aggregate_depth_blobs,
    export_depth_blobs,
    validate_aggregate_blob,
    validate_depth_blobs,
)
from voxtream.backends.orion.fixtures import (
    fixture_tensor_hashes,
    generate_depth_fixture,
    generate_orion_layer_fixture,
    pack_orion_hidden,
)
from voxtream.utils.provenance import (
    artifact_record,
    git_is_dirty,
    git_revision,
    sha256_file,
)


SCHEMA_VERSION = "voxtream.orion.depth-export/1.6"
PREVIOUS_SCHEMA_VERSION = "voxtream.orion.depth-export/1.5"
COMPATIBLE_SCHEMA_VERSIONS = {
    SCHEMA_VERSION,
    PREVIOUS_SCHEMA_VERSION,
    "voxtream.orion.depth-export/1.4",
    "voxtream.orion.depth-export/1.0",
}
LEGACY_SCHEMA_VERSION = "voxtream.orion.depth-export/1.0"
LAYER_REFERENCE_SCHEMA_VERSIONS = COMPATIBLE_SCHEMA_VERSIONS - {
    LEGACY_SCHEMA_VERSION
}
FULL_ANE_REFERENCE_SCHEMA_VERSIONS = {
    SCHEMA_VERSION,
    PREVIOUS_SCHEMA_VERSION,
}
WEIGHTS_ARCHIVE = "depth_weights.npz"
REFERENCE_ARCHIVE = "depth_reference.npz"
LAYER_REFERENCE_ARCHIVE = "depth_layer_reference.npz"
ANE_REFERENCE_DIR = "ane_references"
MANIFEST_NAME = "depth_export.manifest.json"
RUNTIME_ARTIFACTS = {
    "audio_embeddings": ("audio_embeddings.weight", "audio_embeddings.fp32.bin"),
    "audio_head": ("audio_head", "audio_head.fp32.bin"),
}
AUDIO_VOCAB_SIZE = 2050
AUDIO_CODEBOOKS = 16
REFERENCE_ARRAY_NAMES = {
    "hidden",
    "positions",
    "prefix_mask",
    "next_hidden",
    "next_positions",
    "next_mask",
    "prefix_output",
    "cached_output",
}
LAYER_REFERENCE_ARRAY_NAMES = {
    "hidden",
    "positions",
    "causal_mask",
    "packed_hidden",
    "final_norm_output",
    "packed_final_norm_output",
    *(f"layer_{layer}_input" for layer in range(DEPTH_SPEC.num_layers)),
    *(f"layer_{layer}_output" for layer in range(DEPTH_SPEC.num_layers)),
    *(f"packed_layer_{layer}_output" for layer in range(DEPTH_SPEC.num_layers)),
}


def _canonical_sha256(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _record_array(name: str, array: np.ndarray) -> dict[str, Any]:
    return {
        "name": name,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": _array_sha256(array),
    }


def _manifest_identity(manifest: dict[str, Any]) -> str:
    payload = dict(manifest)
    payload.pop("identity_sha256", None)
    return _canonical_sha256(payload)


def _source_record(path: Path | str | None) -> dict[str, Any] | None:
    return artifact_record(path) if path is not None else None


def _load_json(path: Path) -> dict[str, Any]:
    with path.open() as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _build_references(model, *, fixture_scenario: str) -> dict[str, np.ndarray]:
    import torch

    fixture = generate_depth_fixture(fixture_scenario)
    hidden = torch.from_numpy(fixture["hidden"])
    positions = torch.from_numpy(fixture["positions"])
    prefix_mask = torch.from_numpy(fixture["prefix_mask"])
    batch_size, prefix_tokens, _ = hidden.shape
    next_hidden = torch.from_numpy(fixture["codebook_embedding"][:, None, :])
    next_positions = torch.full((batch_size, 1), prefix_tokens, dtype=torch.long)
    next_mask = torch.zeros(batch_size, 1, DECODE_BUCKET, dtype=torch.bool)
    next_mask[:, :, : prefix_tokens + 1] = True

    model.dep_former.setup_caches(batch_size, torch.float32, decoder_max_seq_len=DECODE_BUCKET)
    model.dep_former.reset_caches()
    with torch.inference_mode():
        prefix_output = model.dep_former(hidden, input_pos=positions, mask=prefix_mask)
        cached_output = model.dep_former(
            next_hidden, input_pos=next_positions, mask=next_mask
        )
    return {
        "hidden": hidden.numpy(),
        "positions": positions.numpy(),
        "prefix_mask": prefix_mask.numpy(),
        "next_hidden": next_hidden.numpy(),
        "next_positions": next_positions.numpy().astype(np.int64),
        "next_mask": next_mask.numpy(),
        "prefix_output": prefix_output.float().numpy(),
        "cached_output": cached_output.float().numpy(),
    }


def _build_layer_references(model, *, fixture_scenario: str) -> dict[str, np.ndarray]:
    """Build stateless full-bucket goldens matching one Orion layer invocation."""
    import torch

    fixture = generate_orion_layer_fixture(fixture_scenario)
    hidden = torch.from_numpy(fixture["hidden"])
    positions = torch.from_numpy(fixture["positions"])
    causal_mask = torch.from_numpy(fixture["causal_mask"])
    references: dict[str, np.ndarray] = {
        "hidden": fixture["hidden"],
        "positions": fixture["positions"],
        "causal_mask": fixture["causal_mask"],
        "packed_hidden": np.stack(
            [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in fixture["hidden"]]
        ),
    }
    with torch.inference_mode():
        current = hidden
        for layer_index, layer in enumerate(model.dep_former.layers):
            references[f"layer_{layer_index}_input"] = current.float().numpy()
            try:
                current = layer(current, mask=causal_mask, input_pos=positions)
            except TypeError as exc:
                raise TypeError(
                    "depth layer forward signature must accept "
                    "(hidden, mask=..., input_pos=...)"
                ) from exc
            if current.shape != hidden.shape or current.dtype != hidden.dtype:
                raise ValueError(
                    f"depth layer {layer_index} returned {tuple(current.shape)} {current.dtype}; "
                    f"expected {tuple(hidden.shape)} {hidden.dtype}"
                )
            if not torch.isfinite(current).all():
                raise ValueError(f"depth layer {layer_index} returned non-finite values")
            logical_output = current.float().numpy()
            references[f"layer_{layer_index}_output"] = logical_output
            references[f"packed_layer_{layer_index}_output"] = np.stack(
                [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in logical_output]
            )
        final_output = model.dep_former.norm(current).float().numpy()
        references["final_norm_output"] = final_output
        references["packed_final_norm_output"] = np.stack(
            [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in final_output]
        )
    return references


def _write_ane_references(
    output_dir: Path, layer_references: Mapping[str, np.ndarray]
) -> list[dict[str, Any]]:
    reference_dir = output_dir / ANE_REFERENCE_DIR
    reference_dir.mkdir()
    names = [
        "packed_hidden",
        *(f"packed_layer_{layer}_output" for layer in range(DEPTH_SPEC.num_layers)),
        "packed_final_norm_output",
    ]
    records: list[dict[str, Any]] = []
    for name in names:
        for batch_index in range(2):
            array = np.asarray(
                layer_references[name][batch_index], dtype=np.dtype("<f2")
            )
            path = reference_dir / f"{name}.batch{batch_index}.fp16.bin"
            path.write_bytes(np.ascontiguousarray(array).tobytes())
            records.append(
                {
                    "name": name,
                    "batch_index": batch_index,
                    "path": str(path.relative_to(output_dir)),
                    "dtype": "float16-little-endian",
                    "shape": list(array.shape),
                    "sha256": sha256_file(path),
                }
            )
    return records


def export_depth_artifacts(
    *,
    checkpoint_path: Path | str,
    model_config_path: Path | str,
    generator_config_path: Path | str,
    output_dir: Path | str,
    corpus_path: Path | str | None = None,
    baseline_path: Path | str | None = None,
    fixture_scenario: str = "prefix-8-guided-step0",
) -> Path:
    """Export depth weights plus decoder-cache and stateless layer references."""
    import torch
    from safetensors.torch import load_file

    from voxtream.model import Model, ModelConfig

    fixture = generate_depth_fixture(fixture_scenario)
    batch_size, prefix_tokens, _ = fixture["hidden"].shape
    if batch_size != 2 or not 1 <= prefix_tokens < DECODE_BUCKET:
        raise ValueError("fixture violates the batch-2 prefix contract")

    checkpoint_path = Path(checkpoint_path).resolve()
    model_config_path = Path(model_config_path).resolve()
    generator_config_path = Path(generator_config_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite export directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))

    try:
        raw_config = _load_json(model_config_path)
        generator_config = _load_json(generator_config_path)
        if generator_config.get("num_codebooks") != raw_config.get("num_codebooks"):
            raise ValueError("generator and model configs must agree on num_codebooks")
        config_fields = {field.name for field in fields(ModelConfig)}
        model = Model(
            ModelConfig(**{key: value for key, value in raw_config.items() if key in config_fields})
        ).eval()
        state_dict = load_file(checkpoint_path)
        model.load_state_dict(state_dict, strict=True)

        weight_arrays: dict[str, np.ndarray] = {}
        for key in sorted(state_dict):
            if key.startswith("dep_former.") or key in {"audio_embeddings.weight", "audio_head"}:
                array = state_dict[key].detach().cpu().numpy()
                if array.dtype != np.float32 or not np.isfinite(array).all():
                    raise ValueError(f"{key} must be finite source float32")
                weight_arrays[key] = array
        if (
            "audio_embeddings.weight" not in weight_arrays
            or "audio_head" not in weight_arrays
            or not any(key.startswith("dep_former.") for key in weight_arrays)
        ):
            raise ValueError(
                "checkpoint lacks required dep_former weights, audio_embeddings.weight, "
                "or audio_head"
            )

        expected_runtime_shapes = {
            "audio_embeddings": (AUDIO_VOCAB_SIZE * AUDIO_CODEBOOKS, DEPTH_SPEC.dim),
            "audio_head": (AUDIO_CODEBOOKS - 1, DEPTH_SPEC.dim, AUDIO_VOCAB_SIZE),
        }
        runtime_artifacts: dict[str, dict[str, Any]] = {}
        for name, (source_key, filename) in RUNTIME_ARTIFACTS.items():
            array = np.ascontiguousarray(weight_arrays[source_key], dtype=np.dtype("<f4"))
            if array.shape != expected_runtime_shapes[name]:
                raise ValueError(
                    f"{source_key} shape {array.shape} != {expected_runtime_shapes[name]}"
                )
            path = staging_dir / filename
            path.write_bytes(array.tobytes())
            runtime_artifacts[name] = {
                "source_key": source_key,
                "path": filename,
                "shape": list(array.shape),
                "dtype": "float32-little-endian",
                "payload_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }

        layer_references = _build_layer_references(
            model, fixture_scenario=fixture_scenario
        )
        references = _build_references(model, fixture_scenario=fixture_scenario)
        np.savez(staging_dir / WEIGHTS_ARCHIVE, **weight_arrays)
        np.savez(staging_dir / REFERENCE_ARCHIVE, **references)
        np.savez(staging_dir / LAYER_REFERENCE_ARCHIVE, **layer_references)
        ane_references = _write_ane_references(staging_dir, layer_references)
        blob_manifest_path = export_depth_blobs(weight_arrays, staging_dir)
        aggregate_layers: list[tuple[Path, Any]] = []
        for layer in range(DEPTH_SPEC.num_layers):
            layer_manifest_path, layer_aggregate = export_aggregate_depth_blobs(
                weight_arrays, staging_dir, layer=layer
            )
            aggregate_layers.append((layer_manifest_path, layer_aggregate))

        voxtream_root = Path(__file__).resolve().parents[3]
        source = {
            "checkpoint": _source_record(checkpoint_path),
            "model_config": _source_record(model_config_path),
            "generator_config": _source_record(generator_config_path),
            "corpus": _source_record(corpus_path),
            "baseline": _source_record(baseline_path),
            "voxtream_git_revision": git_revision(voxtream_root),
            "voxtream_git_dirty": git_is_dirty(voxtream_root),
            "orion_root": str(ORION_ROOT),
            "orion_git_revision": git_revision(ORION_ROOT),
            "orion_git_dirty": git_is_dirty(ORION_ROOT),
        }
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "source": source,
            "depth_contract": {
                "transformer": DEPTH_SPEC.name,
                "layers": DEPTH_SPEC.num_layers,
                "dim": DEPTH_SPEC.dim,
                "num_heads": DEPTH_SPEC.num_heads,
                "num_kv_heads": DEPTH_SPEC.num_kv_heads,
                "hidden_dim": DEPTH_SPEC.hidden_dim,
                "max_seq_len": DEPTH_SPEC.max_seq_len,
                "decode_bucket": DECODE_BUCKET,
                "execution_sequence_tokens": ORION_ANE_SEQ,
                "source_dtype": "float32",
            },
            "weights": [
                {
                    **_record_array(key, array),
                    "source_key": key,
                    "archive": WEIGHTS_ARCHIVE,
                    "archive_key": key,
                }
                for key, array in weight_arrays.items()
            ],
            "references": {
                "execution_contract": "torch-kv-cache-decoder-only",
                "orion_consumable": False,
                "fixture_scenario": fixture_scenario,
                "fixture_tensor_hashes": fixture_tensor_hashes(fixture_scenario),
                "batch_size": batch_size,
                "prefix_tokens": prefix_tokens,
                "archive": REFERENCE_ARCHIVE,
                "arrays": [_record_array(name, array) for name, array in references.items()],
            },
            "layer_references": {
                "execution_contract": "stateless-full-bucket-one-layer",
                "orion_consumable": True,
                "fixture_scenario": fixture_scenario,
                "batch_strategy": "two-separate-batch-one-evaluations",
                "logical_layout": "BSD",
                "physical_layout": "packed-NCHW-prefix",
                "physical_dtype": "float16",
                "position_semantics": "fixed-zero-through-fifteen",
                "mask_semantics": "fixed-full-bucket-causal",
                "batch_size": batch_size,
                "logical_sequence_tokens": DECODE_BUCKET,
                "execution_sequence_tokens": ORION_ANE_SEQ,
                "padding": {
                    "input": "zero",
                    "logical_tokens": f"[0,{DECODE_BUCKET})",
                    "discard_output_tokens": f"[{DECODE_BUCKET},{ORION_ANE_SEQ})",
                    "causal_mask": "full-execution-causal",
                },
                "archive": LAYER_REFERENCE_ARCHIVE,
                "arrays": [
                    _record_array(name, array)
                    for name, array in layer_references.items()
                ],
            },
            "ane_references": ane_references,
            "runtime_artifacts": runtime_artifacts,
            "blob_export": {
                "manifest": BLOB_MANIFEST_NAME,
                "sha256": sha256_file(blob_manifest_path),
            },
            "aggregate_blob_export": {
                # Legacy layer-0 record kept verbatim for backward
                # compatibility with the G009 evidence and existing readers.
                "manifest": str(
                    aggregate_layers[0][0].relative_to(staging_dir)
                ),
                "blob": "weights/layer0_aggregate.blob",
                "sha256": aggregate_layers[0][1].sha256,
                "schema_version": aggregate_layers[0][1].schema_version,
                "total_payload_bytes": aggregate_layers[0][1].total_payload_bytes,
                # ORX-003: full per-layer inventory covering all four depth
                # layers (0..num_layers-1).  Each entry records the aggregate
                # BLOBFILE path, its sidecar manifest, file-level sha256,
                # schema version, summed payload bytes, and chunk count
                # (9 weights + 7 constants = 16 chunks per layer).
                "layers": [
                    {
                        "layer": layer,
                        "blob": f"weights/layer{layer}_aggregate.blob",
                        "manifest": str(manifest_path.relative_to(staging_dir)),
                        "sha256": aggregate_manifest.sha256,
                        "schema_version": aggregate_manifest.schema_version,
                        "total_payload_bytes": aggregate_manifest.total_payload_bytes,
                        "chunk_count": len(aggregate_manifest.chunks),
                    }
                    for layer, (
                        manifest_path,
                        aggregate_manifest,
                    ) in enumerate(aggregate_layers)
                ],
            },
        }
        manifest["identity_sha256"] = _manifest_identity(manifest)
        manifest_path = staging_dir / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        validate_all_layer_aggregates(staging_dir)
        validate_depth_export_references(manifest_path)
        staging_dir.replace(output_dir)
        return output_dir / MANIFEST_NAME
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def load_depth_export_manifest(path: Path | str) -> dict[str, Any]:
    return _load_json(Path(path))


def validate_depth_export_manifest(path: Path | str, *, verify_sources: bool = True) -> None:
    """Fail closed if the manifest, archives, or optionally sources changed.

    Set ``verify_sources=False`` only when validating relocated, archive-only
    handoff artifacts. Reference replay always verifies its source inputs.
    """
    manifest_path = Path(path).resolve()
    manifest = load_depth_export_manifest(manifest_path)
    schema_version = manifest.get("schema_version")
    if schema_version not in {
        SCHEMA_VERSION,
        PREVIOUS_SCHEMA_VERSION,
        LEGACY_SCHEMA_VERSION,
    }:
        raise ValueError("unsupported depth export manifest schema")
    has_layer_references = schema_version in {SCHEMA_VERSION, PREVIOUS_SCHEMA_VERSION}
    if manifest.get("identity_sha256") != _manifest_identity(manifest):
        raise ValueError("depth export manifest identity hash mismatch")
    expected_contract = {
        "transformer": DEPTH_SPEC.name,
        "layers": DEPTH_SPEC.num_layers,
        "dim": DEPTH_SPEC.dim,
        "num_heads": DEPTH_SPEC.num_heads,
        "num_kv_heads": DEPTH_SPEC.num_kv_heads,
        "hidden_dim": DEPTH_SPEC.hidden_dim,
        "max_seq_len": DEPTH_SPEC.max_seq_len,
        "decode_bucket": DECODE_BUCKET,
        "source_dtype": "float32",
    }
    if has_layer_references:
        expected_contract["execution_sequence_tokens"] = ORION_ANE_SEQ
    blob_export = manifest.get("blob_export")
    if has_layer_references and blob_export is None:
        raise ValueError("depth export lacks required BLOBFILE artifacts")
    if manifest.get("depth_contract") != expected_contract:
        raise ValueError("depth export contract is incompatible with Orion bucket 16")
    _validate_source_records(manifest.get("source"), verify_sources)
    if blob_export is not None:
        if not isinstance(blob_export, dict) or blob_export.get("manifest") != BLOB_MANIFEST_NAME:
            raise ValueError("depth export BLOBFILE declaration is invalid")
        blob_manifest = manifest_path.parent / BLOB_MANIFEST_NAME
        if sha256_file(blob_manifest) != blob_export.get("sha256"):
            raise ValueError("depth export BLOBFILE manifest hash mismatch")

    archives = {
        WEIGHTS_ARCHIVE: np.load(manifest_path.parent / WEIGHTS_ARCHIVE),
        REFERENCE_ARCHIVE: np.load(manifest_path.parent / REFERENCE_ARCHIVE),
    }
    if has_layer_references:
        archives[LAYER_REFERENCE_ARCHIVE] = np.load(
            manifest_path.parent / LAYER_REFERENCE_ARCHIVE
        )
    try:
        weights = manifest.get("weights")
        if not isinstance(weights, list) or not weights:
            raise ValueError("depth export lacks weights")
        expected_weight_keys: set[str] = set()
        for entry in weights:
            if not isinstance(entry, dict) or entry.get("archive") != WEIGHTS_ARCHIVE:
                raise ValueError("depth export weight archive declaration is invalid")
            key = entry.get("archive_key")
            if key != entry.get("source_key") or not isinstance(key, str) or (
                key not in {"audio_embeddings.weight", "audio_head"}
                and not key.startswith("dep_former.")
            ):
                raise ValueError("depth export contains a non-depth weight key")
            if key in expected_weight_keys:
                raise ValueError(f"duplicate archived tensor: {key}")
            expected_weight_keys.add(key)
            _validate_recorded_array(archives[WEIGHTS_ARCHIVE], key, entry)
        if (
            "audio_embeddings.weight" not in expected_weight_keys
            or "audio_head" not in expected_weight_keys
            or not any(key.startswith("dep_former.") for key in expected_weight_keys)
        ):
            raise ValueError(
                "depth export lacks required dep_former weights, audio_embeddings.weight, "
                "or audio_head"
            )
        if expected_weight_keys != set(archives[WEIGHTS_ARCHIVE].files):
            raise ValueError("depth weights archive does not match manifest")

        runtime_artifacts = manifest.get("runtime_artifacts")
        if not isinstance(runtime_artifacts, dict) or set(runtime_artifacts) != set(RUNTIME_ARTIFACTS):
            raise ValueError("depth export runtime artifact inventory is invalid")
        expected_runtime_shapes = {
            "audio_embeddings": (AUDIO_VOCAB_SIZE * AUDIO_CODEBOOKS, DEPTH_SPEC.dim),
            "audio_head": (AUDIO_CODEBOOKS - 1, DEPTH_SPEC.dim, AUDIO_VOCAB_SIZE),
        }
        export_root = manifest_path.parent.resolve()
        for name, (source_key, filename) in RUNTIME_ARTIFACTS.items():
            record = runtime_artifacts[name]
            source_array = np.asarray(archives[WEIGHTS_ARCHIVE][source_key], dtype=np.dtype("<f4"))
            target = (export_root / filename).resolve()
            expected_bytes = int(source_array.size * np.dtype("<f4").itemsize)
            if (
                not isinstance(record, dict)
                or record.get("source_key") != source_key
                or record.get("path") != filename
                or record.get("shape") != list(expected_runtime_shapes[name])
                or record.get("dtype") != "float32-little-endian"
                or record.get("payload_bytes") != expected_bytes
                or export_root not in target.parents
                or not target.is_file()
                or target.stat().st_size != expected_bytes
                or sha256_file(target) != record.get("sha256")
                or target.read_bytes() != np.ascontiguousarray(source_array).tobytes()
            ):
                raise ValueError(f"depth export runtime artifact is invalid: {name}")
        if blob_export is not None:
            validate_depth_blobs(
                manifest_path.parent / BLOB_MANIFEST_NAME,
                source_weights=archives[WEIGHTS_ARCHIVE],
            )
        if has_layer_references:
            _validate_ane_references(
                manifest.get("ane_references"),
                archives[LAYER_REFERENCE_ARCHIVE],
                manifest_path.parent,
                schema_version,
            )

        references = manifest.get("references")
        if not isinstance(references, dict) or references.get("archive") != REFERENCE_ARCHIVE:
            raise ValueError("depth export reference archive declaration is invalid")
        if has_layer_references and (
            references.get("execution_contract") != "torch-kv-cache-decoder-only"
            or references.get("orion_consumable") is not False
        ):
            raise ValueError("cached decoder references must not claim Orion compatibility")
        batch_size = references.get("batch_size")
        prefix_tokens = references.get("prefix_tokens")
        if batch_size != 2 or not isinstance(prefix_tokens, int) or not 1 <= prefix_tokens < DECODE_BUCKET:
            raise ValueError("depth export references violate the batch-2 prefix contract")
        reference_entries = references.get("arrays")
        if not isinstance(reference_entries, list):
            raise ValueError("depth export lacks reference arrays")
        reference_names = set()
        for entry in reference_entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise ValueError("depth export has an invalid reference record")
            if entry["name"] in reference_names:
                raise ValueError(f"duplicate reference tensor: {entry['name']}")
            reference_names.add(entry["name"])
            _validate_recorded_array(archives[REFERENCE_ARCHIVE], entry.get("name"), entry)
        if reference_names != REFERENCE_ARRAY_NAMES or reference_names != set(archives[REFERENCE_ARCHIVE].files):
            raise ValueError("depth reference archive does not match manifest")
        _validate_reference_shapes(archives[REFERENCE_ARCHIVE], prefix_tokens)
        fixture_scenario = references.get("fixture_scenario")
        if not isinstance(fixture_scenario, str) or references.get("fixture_tensor_hashes") != fixture_tensor_hashes(fixture_scenario):
            raise ValueError("depth export references do not identify a valid frozen fixture")
        fixture = generate_depth_fixture(fixture_scenario)
        for name in ("hidden", "positions", "prefix_mask"):
            if not np.array_equal(archives[REFERENCE_ARCHIVE][name], fixture[name]):
                raise ValueError(f"depth reference tensor diverges from frozen fixture: {name}")
        if not np.array_equal(archives[REFERENCE_ARCHIVE]["next_hidden"], fixture["codebook_embedding"][:, None, :]):
            raise ValueError("depth reference tensor diverges from frozen fixture: next_hidden")
        expected_next_positions = np.full((batch_size, 1), prefix_tokens, dtype=np.int64)
        expected_next_mask = np.zeros((batch_size, 1, DECODE_BUCKET), dtype=np.bool_)
        expected_next_mask[:, :, : prefix_tokens + 1] = True
        if not np.array_equal(archives[REFERENCE_ARCHIVE]["next_positions"], expected_next_positions):
            raise ValueError("depth reference tensor diverges from frozen fixture: next_positions")
        if not np.array_equal(archives[REFERENCE_ARCHIVE]["next_mask"], expected_next_mask):
            raise ValueError("depth reference tensor diverges from frozen fixture: next_mask")
        if has_layer_references:
            _validate_layer_references(
                manifest.get("layer_references"),
                archives[LAYER_REFERENCE_ARCHIVE],
                fixture_scenario,
            )
    finally:
        for archive in archives.values():
            archive.close()


def validate_all_layer_aggregates(export_dir: Path | str) -> None:
    """ORX-003: validate every per-layer aggregate BLOBFILE in an export dir.

    Confirms all four depth layers (0..num_layers-1) have an aggregate
    BLOBFILE on disk, re-reads each via ``read_multi_chunk_blob`` (called
    internally by ``validate_aggregate_blob``), re-hashes the file and every
    chunk, checks non-overlapping chunk layout, and cross-checks the chunk
    count, payload bytes, and file-level sha256 against both the depth export
    manifest and the per-layer sidecar manifest.

    This is compile-free numpy weight packing + hashing only; it never touches
    the ANE compiler.
    """
    export_dir = Path(export_dir).resolve()
    manifest = load_depth_export_manifest(export_dir / MANIFEST_NAME)
    aggregate_section = manifest.get("aggregate_blob_export")
    if not isinstance(aggregate_section, dict):
        raise ValueError("depth export lacks an aggregate_blob_export section")
    layers = aggregate_section.get("layers")
    if not isinstance(layers, list) or len(layers) != DEPTH_SPEC.num_layers:
        raise ValueError(
            f"aggregate_blob_export must list {DEPTH_SPEC.num_layers} layer aggregates"
        )
    if {entry.get("layer") for entry in layers} != set(range(DEPTH_SPEC.num_layers)):
        raise ValueError(
            "aggregate_blob_export layers must cover layers 0..num_layers-1 exactly once"
        )
    for entry in layers:
        layer = entry.get("layer")
        if not isinstance(layer, int) or layer not in range(DEPTH_SPEC.num_layers):
            raise ValueError(f"aggregate_blob_export has an invalid layer index: {layer!r}")
        blob_rel = entry.get("blob")
        manifest_rel = entry.get("manifest")
        if not isinstance(blob_rel, str) or not isinstance(manifest_rel, str):
            raise ValueError(f"aggregate_blob_export layer {layer} record is invalid")
        blob_path = (export_dir / blob_rel).resolve()
        layer_manifest_path = (export_dir / manifest_rel).resolve()
        if (
            export_dir not in blob_path.parents
            or export_dir not in layer_manifest_path.parents
        ):
            raise ValueError(f"aggregate layer {layer} path escapes the export directory")
        if not blob_path.is_file():
            raise ValueError(f"aggregate layer {layer} BLOBFILE is unavailable: {blob_rel}")
        if not layer_manifest_path.is_file():
            raise ValueError(
                f"aggregate layer {layer} manifest is unavailable: {manifest_rel}"
            )
        layer_manifest = _load_json(layer_manifest_path)
        # Re-read, re-hash, check contiguity and non-overlapping layout.
        validate_aggregate_blob(blob_path, layer_manifest)
        # Cross-check against the depth export manifest's recorded entry.
        if entry.get("sha256") != layer_manifest.get("sha256"):
            raise ValueError(f"aggregate layer {layer} file hash mismatch")
        if entry.get("total_payload_bytes") != layer_manifest.get("total_payload_bytes"):
            raise ValueError(f"aggregate layer {layer} payload size mismatch")
        expected_chunk_count = len(layer_manifest.get("chunks", []))
        if expected_chunk_count == 0:
            raise ValueError(f"aggregate layer {layer} has no chunks")
        if entry.get("chunk_count") != expected_chunk_count:
            raise ValueError(f"aggregate layer {layer} chunk count mismatch")


def regenerate_layer_aggregates(export_dir: Path | str) -> list[Path]:
    """Rebuild all four per-layer aggregate BLOBFILEs from a depth export.

    ORX-003 utility: given an existing export directory containing
    ``depth_weights.npz`` (e.g. ``benchmarks/orion-depth-export-v16/``), rebuild
    ``weights/layer{0..3}_aggregate.blob`` and their sidecar manifests in place.
    This is compile-free numpy weight packing + hashing only; it does not touch
    the ANE compiler and does not mutate ``depth_export.manifest.json``.

    Returns the four aggregate sidecar manifest paths in layer order.
    """
    export_dir = Path(export_dir).resolve()
    weights_archive = np.load(export_dir / WEIGHTS_ARCHIVE)
    try:
        weight_arrays = {key: weights_archive[key] for key in weights_archive.files}
    finally:
        weights_archive.close()
    manifest_paths: list[Path] = []
    for layer in range(DEPTH_SPEC.num_layers):
        manifest_path, _ = export_aggregate_depth_blobs(
            weight_arrays, export_dir, layer=layer
        )
        manifest_paths.append(manifest_path)
    return manifest_paths


def validate_depth_export_references(
    path: Path | str, *, atol: float = 1e-6, rtol: float = 1e-6
) -> None:
    """Replay the stored batch-2 prefix/cache contract with source Torch weights."""
    import torch
    from safetensors.torch import load_file

    from voxtream.model import Model, ModelConfig

    manifest_path = Path(path).resolve()
    validate_depth_export_manifest(manifest_path, verify_sources=True)
    manifest = load_depth_export_manifest(manifest_path)
    source = manifest["source"]
    checkpoint_path = Path(source["checkpoint"]["path"])
    config_path = Path(source["model_config"]["path"])
    raw_config = _load_json(config_path)
    config_fields = {field.name for field in fields(ModelConfig)}
    model = Model(
        ModelConfig(**{key: value for key, value in raw_config.items() if key in config_fields})
    ).eval()
    model.load_state_dict(load_file(checkpoint_path), strict=True)

    with np.load(manifest_path.parent / REFERENCE_ARCHIVE) as reference:
        hidden = torch.from_numpy(reference["hidden"])
        positions = torch.from_numpy(reference["positions"])
        prefix_mask = torch.from_numpy(reference["prefix_mask"])
        next_hidden = torch.from_numpy(reference["next_hidden"])
        next_positions = torch.from_numpy(reference["next_positions"])
        next_mask = torch.from_numpy(reference["next_mask"])
        batch_size = int(hidden.shape[0])
        model.dep_former.setup_caches(
            batch_size, torch.float32, decoder_max_seq_len=DECODE_BUCKET
        )
        model.dep_former.reset_caches()
        with torch.inference_mode():
            prefix_output = model.dep_former(hidden, input_pos=positions, mask=prefix_mask)
            cached_output = model.dep_former(
                next_hidden, input_pos=next_positions, mask=next_mask
            )
        _assert_reference_close("prefix_output", prefix_output.numpy(), reference["prefix_output"], atol, rtol)
        _assert_reference_close("cached_output", cached_output.numpy(), reference["cached_output"], atol, rtol)
    if manifest.get("schema_version") in {SCHEMA_VERSION, PREVIOUS_SCHEMA_VERSION}:
        _prepare_stateless_layer_replay(model)
        with np.load(manifest_path.parent / LAYER_REFERENCE_ARCHIVE) as reference:
            current = torch.from_numpy(reference["hidden"])
            positions = torch.from_numpy(reference["positions"])
            causal_mask = torch.from_numpy(reference["causal_mask"])
            with torch.inference_mode():
                for layer_index, layer in enumerate(model.dep_former.layers):
                    _assert_reference_close(
                        f"layer_{layer_index}_input",
                        current.float().numpy(),
                        reference[f"layer_{layer_index}_input"],
                        atol,
                        rtol,
                    )
                    current = layer(current, mask=causal_mask, input_pos=positions)
                    _assert_reference_close(
                        f"layer_{layer_index}_output",
                        current.float().numpy(),
                        reference[f"layer_{layer_index}_output"],
                        atol,
                        rtol,
                    )
                final_output = model.dep_former.norm(current)
            _assert_reference_close(
                "final_norm_output",
                final_output.float().numpy(),
                reference["final_norm_output"],
                atol,
                rtol,
            )


def _assert_reference_close(
    name: str, actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float
) -> None:
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        max_error = float(np.abs(actual - expected).max())
        raise ValueError(f"stored {name} does not reproduce from the checkpoint (max error {max_error})")


def _prepare_stateless_layer_replay(model) -> None:
    """Clear decoder KV state before replaying cache-independent layer goldens."""
    model.dep_former.reset_caches()


def _validate_recorded_array(archive, key: str | None, record: dict[str, Any]) -> None:
    if not key or key not in archive:
        raise ValueError(f"missing archived tensor: {key}")
    array = archive[key]
    if list(array.shape) != record.get("shape") or str(array.dtype) != record.get("dtype"):
        raise ValueError(f"archived tensor metadata mismatch: {key}")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"archived tensor must be finite: {key}")
    if _array_sha256(array) != record.get("sha256"):
        raise ValueError(f"archived tensor hash mismatch: {key}")


def _validate_ane_references(
    records: Any, archive, export_dir: Path, schema_version: str
) -> None:
    names = {
        *(f"packed_layer_{layer}_output" for layer in range(DEPTH_SPEC.num_layers)),
        "packed_final_norm_output",
    }
    batches = (0,)
    if schema_version == SCHEMA_VERSION:
        names.add("packed_hidden")
        batches = (0, 1)
    expected_inventory = {(name, batch) for name in names for batch in batches}
    if not isinstance(records, list) or len(records) != len(expected_inventory):
        raise ValueError("depth export ANE reference inventory is invalid")

    inventory: set[tuple[str, int]] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("depth export ANE reference inventory is invalid")
        name = record.get("name")
        batch = record.get("batch_index")
        if (
            not isinstance(name, str)
            or name not in names
            or type(batch) is not int
            or batch not in batches
        ):
            raise ValueError("depth export ANE reference inventory is invalid")
        key = (name, batch)
        if key in inventory:
            raise ValueError("depth export ANE reference inventory is invalid")
        inventory.add(key)
        canonical_path = f"{ANE_REFERENCE_DIR}/{name}.batch{batch}.fp16.bin"
        if record.get("path") != canonical_path:
            raise ValueError(f"depth export ANE reference path is invalid: {name}")
    if inventory != expected_inventory:
        raise ValueError("depth export ANE reference inventory is invalid")

    export_dir = export_dir.resolve()
    for record in records:
        name = record["name"]
        batch = record["batch_index"]
        expected_array = np.asarray(archive[name][batch], dtype=np.dtype("<f2"))
        target = (export_dir / record["path"]).resolve()
        if (
            export_dir not in target.parents
            or not target.is_file()
            or record.get("dtype") != "float16-little-endian"
            or record.get("shape") != list(expected_array.shape)
            or sha256_file(target) != record.get("sha256")
            or target.read_bytes() != np.ascontiguousarray(expected_array).tobytes()
        ):
            raise ValueError(f"depth export ANE reference is invalid: {name}")


def _validate_reference_shapes(archive, prefix_tokens: int) -> None:
    expected = {
        "hidden": ((2, prefix_tokens, DEPTH_SPEC.dim), np.dtype("float32")),
        "positions": ((2, prefix_tokens), np.dtype("int64")),
        "prefix_mask": ((2, prefix_tokens, DECODE_BUCKET), np.dtype("bool")),
        "next_hidden": ((2, 1, DEPTH_SPEC.dim), np.dtype("float32")),
        "next_positions": ((2, 1), np.dtype("int64")),
        "next_mask": ((2, 1, DECODE_BUCKET), np.dtype("bool")),
        "prefix_output": ((2, prefix_tokens, DEPTH_SPEC.dim), np.dtype("float32")),
        "cached_output": ((2, 1, DEPTH_SPEC.dim), np.dtype("float32")),
    }
    for name, (shape, dtype) in expected.items():
        array = archive[name]
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"depth reference tensor has incompatible shape or dtype: {name}")


def _validate_layer_references(
    record: Any, archive, fixture_scenario: str
) -> None:
    expected_contract = {
        "execution_contract": "stateless-full-bucket-one-layer",
        "orion_consumable": True,
        "fixture_scenario": fixture_scenario,
        "batch_strategy": "two-separate-batch-one-evaluations",
        "logical_layout": "BSD",
        "physical_layout": "packed-NCHW-prefix",
        "physical_dtype": "float16",
        "position_semantics": "fixed-zero-through-fifteen",
        "mask_semantics": "fixed-full-bucket-causal",
        "batch_size": 2,
        "logical_sequence_tokens": DECODE_BUCKET,
        "execution_sequence_tokens": ORION_ANE_SEQ,
        "padding": {
            "input": "zero",
            "logical_tokens": f"[0,{DECODE_BUCKET})",
            "discard_output_tokens": f"[{DECODE_BUCKET},{ORION_ANE_SEQ})",
            "causal_mask": "full-execution-causal",
        },
        "archive": LAYER_REFERENCE_ARCHIVE,
    }
    if not isinstance(record, dict) or any(
        record.get(key) != value for key, value in expected_contract.items()
    ):
        raise ValueError("depth layer reference execution contract is invalid")
    entries = record.get("arrays")
    if not isinstance(entries, list):
        raise ValueError("depth export lacks layer reference arrays")
    names: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError("depth export has an invalid layer reference record")
        name = entry["name"]
        if name in names:
            raise ValueError(f"duplicate layer reference tensor: {name}")
        names.add(name)
        _validate_recorded_array(archive, name, entry)
    if names != LAYER_REFERENCE_ARRAY_NAMES or names != set(archive.files):
        raise ValueError("depth layer reference archive does not match manifest")

    logical_shape = (2, DECODE_BUCKET, DEPTH_SPEC.dim)
    packed_shape = (2, 1, DEPTH_SPEC.dim, 1, ORION_ANE_SEQ)
    fixture = generate_orion_layer_fixture(fixture_scenario)
    for name in ("hidden", "positions", "causal_mask"):
        if not np.array_equal(archive[name], fixture[name]):
            raise ValueError(f"depth layer reference diverges from frozen fixture: {name}")
    if archive["hidden"].shape != logical_shape or archive["hidden"].dtype != np.float32:
        raise ValueError("depth layer logical input shape or dtype is invalid")
    if archive["packed_hidden"].shape != packed_shape or archive["packed_hidden"].dtype != np.float16:
        raise ValueError("depth layer packed input shape or dtype is invalid")
    expected_packed = np.stack(
        [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in archive["hidden"]]
    )
    if not np.array_equal(archive["packed_hidden"], expected_packed):
        raise ValueError("depth layer packed input does not match logical input")
    previous = archive["hidden"]
    for layer in range(DEPTH_SPEC.num_layers):
        layer_input = archive[f"layer_{layer}_input"]
        layer_output = archive[f"layer_{layer}_output"]
        packed_output = archive[f"packed_layer_{layer}_output"]
        if (
            layer_input.shape != logical_shape
            or layer_input.dtype != np.float32
            or layer_output.shape != logical_shape
            or layer_output.dtype != np.float32
            or packed_output.shape != packed_shape
            or packed_output.dtype != np.float16
        ):
            raise ValueError(f"depth layer {layer} reference shape or dtype is invalid")
        if not np.array_equal(layer_input, previous):
            raise ValueError(f"depth layer {layer} input does not chain from prior output")
        expected_packed = np.stack(
            [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in layer_output]
        )
        if not np.array_equal(packed_output, expected_packed):
            raise ValueError(f"depth layer {layer} packed output is invalid")
        previous = layer_output
    final_output = archive["final_norm_output"]
    packed_final_output = archive["packed_final_norm_output"]
    if final_output.shape != logical_shape or final_output.dtype != np.float32:
        raise ValueError("depth final normalization reference shape or dtype is invalid")
    if packed_final_output.shape != packed_shape or packed_final_output.dtype != np.float16:
        raise ValueError("depth final normalization packed shape or dtype is invalid")
    expected_packed = np.stack(
        [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in final_output]
    )
    if not np.array_equal(packed_final_output, expected_packed):
        raise ValueError("depth final normalization packed output is invalid")


def _validate_source_records(source: Any, verify_sources: bool) -> None:
    if not isinstance(source, dict):
        raise ValueError("depth export lacks source provenance")
    required = {"checkpoint", "model_config", "generator_config"}
    if not required.issubset(source):
        raise ValueError("depth export lacks required source provenance")
    if any(source.get(name) is None for name in required):
        raise ValueError("depth export has null required source provenance")
    for name, record in source.items():
        if record is None:
            continue
        if name not in {"checkpoint", "model_config", "generator_config", "corpus", "baseline"}:
            continue
        if not isinstance(record, dict) or not isinstance(record.get("path"), str) or not isinstance(record.get("sha256"), str):
            raise ValueError(f"depth export has invalid {name} provenance")
        if verify_sources:
            path = Path(record["path"])
            if not path.is_file():
                raise ValueError(f"recorded {name} is unavailable: {path}")
            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"recorded {name} hash mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint-bound Orion depth fixtures.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--generator-config", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--fixture-scenario", default="prefix-8-guided-step0",
        help="Named deterministic depth fixture used to construct replay inputs.",
    )
    parser.add_argument(
        "--verify-references",
        action="store_true",
        help="replay an existing manifest instead of creating an export",
    )
    parser.add_argument(
        "--verify-archives",
        action="store_true",
        help="verify a relocated export without requiring its recorded source files",
    )
    args = parser.parse_args()
    if args.verify_references and args.verify_archives:
        parser.error("--verify-references and --verify-archives are mutually exclusive")
    if args.verify_references:
        validate_depth_export_references(args.output_dir / MANIFEST_NAME)
        print(args.output_dir / MANIFEST_NAME)
        return
    if args.verify_archives:
        validate_depth_export_manifest(args.output_dir / MANIFEST_NAME, verify_sources=False)
        print(args.output_dir / MANIFEST_NAME)
        return
    missing = [
        option
        for option, value in (("--checkpoint", args.checkpoint), ("--model-config", args.model_config), ("--generator-config", args.generator_config))
        if value is None
    ]
    if missing:
        parser.error(f"{' '.join(missing)} required unless --verify-references is used")
    manifest = export_depth_artifacts(
        checkpoint_path=args.checkpoint,
        model_config_path=args.model_config,
        generator_config_path=args.generator_config,
        output_dir=args.output_dir,
        corpus_path=args.corpus,
        baseline_path=args.baseline,
        fixture_scenario=args.fixture_scenario,
    )
    validate_depth_export_manifest(manifest)
    print(manifest)


if __name__ == "__main__":
    main()
