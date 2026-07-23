"""Checkpoint-bound F32 handoff artifacts for the Orion depth-layer spike.

This module deliberately exports no BLOBFILEs and does not invoke Orion. It
freezes the exact depth checkpoint state and batch-2 decode references needed
before private-ANE compilation can be evaluated safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.backends.orion import DECODE_BUCKET, ORION_ROOT
from voxtream.backends.orion.fixtures import fixture_tensor_hashes, generate_depth_fixture
from voxtream.utils.provenance import (
    artifact_record,
    git_is_dirty,
    git_revision,
    sha256_file,
)


SCHEMA_VERSION = "voxtream.orion.depth-export/1.0"
WEIGHTS_ARCHIVE = "depth_weights.npz"
REFERENCE_ARCHIVE = "depth_reference.npz"
MANIFEST_NAME = "depth_export.manifest.json"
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
    """Export F32 depth weights and deterministic Torch prefix/cache references."""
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
            if key.startswith("dep_former.") or key == "audio_head":
                array = state_dict[key].detach().cpu().numpy()
                if array.dtype != np.float32 or not np.isfinite(array).all():
                    raise ValueError(f"{key} must be finite source float32")
                weight_arrays[key] = array
        if "audio_head" not in weight_arrays or not any(
            key.startswith("dep_former.") for key in weight_arrays
        ):
            raise ValueError("checkpoint lacks required dep_former weights or audio_head")

        references = _build_references(
            model, fixture_scenario=fixture_scenario
        )
        np.savez(staging_dir / WEIGHTS_ARCHIVE, **weight_arrays)
        np.savez(staging_dir / REFERENCE_ARCHIVE, **references)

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
                "fixture_scenario": fixture_scenario,
                "fixture_tensor_hashes": fixture_tensor_hashes(fixture_scenario),
                "batch_size": batch_size,
                "prefix_tokens": prefix_tokens,
                "archive": REFERENCE_ARCHIVE,
                "arrays": [_record_array(name, array) for name, array in references.items()],
            },
        }
        manifest["identity_sha256"] = _manifest_identity(manifest)
        manifest_path = staging_dir / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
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
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported depth export manifest schema")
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
    if manifest.get("depth_contract") != expected_contract:
        raise ValueError("depth export contract is incompatible with Orion bucket 16")
    _validate_source_records(manifest.get("source"), verify_sources)

    archives = {
        WEIGHTS_ARCHIVE: np.load(manifest_path.parent / WEIGHTS_ARCHIVE),
        REFERENCE_ARCHIVE: np.load(manifest_path.parent / REFERENCE_ARCHIVE),
    }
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
                key != "audio_head" and not key.startswith("dep_former.")
            ):
                raise ValueError("depth export contains a non-depth weight key")
            if key in expected_weight_keys:
                raise ValueError(f"duplicate archived tensor: {key}")
            expected_weight_keys.add(key)
            _validate_recorded_array(archives[WEIGHTS_ARCHIVE], key, entry)
        if "audio_head" not in expected_weight_keys or not any(
            key.startswith("dep_former.") for key in expected_weight_keys
        ):
            raise ValueError("depth export lacks required dep_former weights or audio_head")
        if expected_weight_keys != set(archives[WEIGHTS_ARCHIVE].files):
            raise ValueError("depth weights archive does not match manifest")

        references = manifest.get("references")
        if not isinstance(references, dict) or references.get("archive") != REFERENCE_ARCHIVE:
            raise ValueError("depth export reference archive declaration is invalid")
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
    finally:
        for archive in archives.values():
            archive.close()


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


def _assert_reference_close(
    name: str, actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float
) -> None:
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        max_error = float(np.abs(actual - expected).max())
        raise ValueError(f"stored {name} does not reproduce from the checkpoint (max error {max_error})")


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
