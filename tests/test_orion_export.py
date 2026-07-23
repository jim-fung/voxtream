"""Portable integrity tests for the offline Orion depth export contract."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.backends.orion import DECODE_BUCKET
from voxtream.backends.orion import export as orion_export
from voxtream.backends.orion.fixtures import fixture_tensor_hashes, generate_depth_fixture
from voxtream.backends.orion.export import (
    MANIFEST_NAME,
    REFERENCE_ARCHIVE,
    REFERENCE_ARRAY_NAMES,
    SCHEMA_VERSION,
    WEIGHTS_ARCHIVE,
    _array_sha256,
    _manifest_identity,
    validate_depth_export_manifest,
)
from voxtream.utils.provenance import artifact_record


def _record(name: str, array: np.ndarray) -> dict:
    return {
        "name": name,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": _array_sha256(array),
    }


def _write_manifest(path, manifest) -> None:
    manifest["identity_sha256"] = _manifest_identity(manifest)
    path.write_text(json.dumps(manifest))


def _fixture(tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    model_config = tmp_path / "model.json"
    generator_config = tmp_path / "generator.json"
    checkpoint.write_bytes(b"checkpoint")
    model_config.write_text("{}")
    generator_config.write_text("{}")
    weight = np.ones((2, 2), dtype=np.float32)
    audio_head = np.ones((15, 2, 2), dtype=np.float32)
    fixture_scenario = "prefix-8-guided-step0"
    fixture = generate_depth_fixture(fixture_scenario)
    references = {
        "hidden": fixture["hidden"],
        "positions": fixture["positions"],
        "prefix_mask": fixture["prefix_mask"],
        "next_hidden": fixture["codebook_embedding"][:, None, :],
        "next_positions": np.full((2, 1), 8, dtype=np.int64),
        "next_mask": np.concatenate(
            (np.ones((2, 1, 9), dtype=np.bool_), np.zeros((2, 1, 7), dtype=np.bool_)),
            axis=2,
        ),
        "prefix_output": np.zeros((2, 8, DEPTH_SPEC.dim), dtype=np.float32),
        "cached_output": np.zeros((2, 1, DEPTH_SPEC.dim), dtype=np.float32),
    }
    np.savez(
        tmp_path / WEIGHTS_ARCHIVE,
        **{"dep_former.norm.scale": weight, "audio_head": audio_head},
    )
    np.savez(tmp_path / REFERENCE_ARCHIVE, **references)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "checkpoint": artifact_record(checkpoint),
            "model_config": artifact_record(model_config),
            "generator_config": artifact_record(generator_config),
            "corpus": None,
            "baseline": None,
        },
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
                **_record("dep_former.norm.scale", weight),
                "source_key": "dep_former.norm.scale",
                "archive": WEIGHTS_ARCHIVE,
                "archive_key": "dep_former.norm.scale",
            },
            {
                **_record("audio_head", audio_head),
                "source_key": "audio_head",
                "archive": WEIGHTS_ARCHIVE,
                "archive_key": "audio_head",
            },
        ],
        "references": {
            "fixture_scenario": fixture_scenario,
            "fixture_tensor_hashes": fixture_tensor_hashes(fixture_scenario),
            "batch_size": 2,
            "prefix_tokens": 8,
            "archive": REFERENCE_ARCHIVE,
            "arrays": [_record(name, array) for name, array in references.items()],
        },
    }
    path = tmp_path / MANIFEST_NAME
    _write_manifest(path, manifest)
    return path


def _manifest(path):
    return json.loads(path.read_text())


def test_manifest_identity_ignores_identity_field(tmp_path):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    assert _manifest_identity(manifest) == manifest["identity_sha256"]


def test_validate_depth_export_manifest_accepts_content_addressed_fixture(tmp_path):
    validate_depth_export_manifest(_fixture(tmp_path))


def test_validate_depth_export_manifest_rejects_modified_source(tmp_path):
    path = _fixture(tmp_path)
    checkpoint = path.parent / "model.safetensors"
    checkpoint.write_bytes(b"replaced checkpoint")
    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        validate_depth_export_manifest(path)


@pytest.mark.parametrize("source_name", ["checkpoint", "model_config", "generator_config"])
def test_validate_depth_export_manifest_requires_replay_sources(tmp_path, source_name):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    del manifest["source"][source_name]
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="required source"):
        validate_depth_export_manifest(path)


@pytest.mark.parametrize("source_name", ["checkpoint", "model_config", "generator_config"])
def test_validate_depth_export_manifest_rejects_null_replay_sources(tmp_path, source_name):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    manifest["source"][source_name] = None
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="null required"):
        validate_depth_export_manifest(path)


@pytest.mark.parametrize("source_name", ["corpus", "baseline"])
def test_validate_depth_export_manifest_verifies_optional_sources(tmp_path, source_name):
    path = _fixture(tmp_path)
    source = path.parent / f"{source_name}.json"
    source.write_text("original")
    manifest = _manifest(path)
    manifest["source"][source_name] = artifact_record(source)
    _write_manifest(path, manifest)
    source.write_text("changed")
    with pytest.raises(ValueError, match=f"{source_name} hash mismatch"):
        validate_depth_export_manifest(path)


def test_validate_depth_export_manifest_can_validate_relocated_archives(tmp_path):
    path = _fixture(tmp_path)
    (path.parent / "model.safetensors").unlink()
    validate_depth_export_manifest(path, verify_sources=False)


def test_validate_depth_export_manifest_rejects_tensor_hash_mismatch(tmp_path):
    path = _fixture(tmp_path)
    with np.load(path.parent / REFERENCE_ARCHIVE) as archive:
        references = {key: archive[key] for key in archive.files}
    references["hidden"] = np.ones_like(references["hidden"])
    np.savez(path.parent / REFERENCE_ARCHIVE, **references)
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_depth_export_manifest(path)


@pytest.mark.parametrize("name", ["next_positions", "next_mask"])
def test_validate_depth_export_manifest_rejects_bad_cache_contract(tmp_path, name):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    with np.load(path.parent / REFERENCE_ARCHIVE) as archive:
        references = {key: archive[key] for key in archive.files}
    references[name] = np.zeros_like(references[name])
    np.savez(path.parent / REFERENCE_ARCHIVE, **references)
    for entry in manifest["references"]["arrays"]:
        if entry["name"] == name:
            entry.update(_record(name, references[name]))
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="diverges from frozen fixture"):
        validate_depth_export_manifest(path)


def test_validate_depth_export_manifest_rejects_missing_depth_weights(tmp_path):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    manifest["weights"] = manifest["weights"][1:]
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="dep_former"):
        validate_depth_export_manifest(path)


def test_validate_depth_export_manifest_rejects_extra_archive_tensor(tmp_path):
    path = _fixture(tmp_path)
    np.savez(
        path.parent / WEIGHTS_ARCHIVE,
        **{
            "dep_former.norm.scale": np.ones((2, 2), dtype=np.float32),
            "audio_head": np.ones((15, 2, 2), dtype=np.float32),
            "unexpected": np.ones(1, dtype=np.float32),
        },
    )
    with pytest.raises(ValueError, match="does not match manifest"):
        validate_depth_export_manifest(path)


def test_validate_depth_export_manifest_rejects_bad_archive_declaration(tmp_path):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    manifest["weights"][0]["archive"] = REFERENCE_ARCHIVE
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="archive declaration"):
        validate_depth_export_manifest(path)


def test_validate_depth_export_manifest_rejects_nonfinite_tensor(tmp_path):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    with np.load(path.parent / WEIGHTS_ARCHIVE) as archive:
        weights = {key: archive[key] for key in archive.files}
    weights["dep_former.norm.scale"][0, 0] = np.nan
    np.savez(path.parent / WEIGHTS_ARCHIVE, **weights)
    manifest["weights"][0].update(_record("dep_former.norm.scale", weights["dep_former.norm.scale"]))
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="must be finite"):
        validate_depth_export_manifest(path)


def test_validate_depth_export_manifest_rejects_bad_contract(tmp_path):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    manifest["depth_contract"]["layers"] = 3
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="contract"):
        validate_depth_export_manifest(path)


def test_validate_depth_export_manifest_rejects_invalid_references(tmp_path):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    manifest["references"]["batch_size"] = 1
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="batch-2"):
        validate_depth_export_manifest(path)

    manifest = _manifest(path)
    manifest["references"]["batch_size"] = 2
    manifest["references"]["arrays"] = manifest["references"]["arrays"][:-1]
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="does not match manifest"):
        validate_depth_export_manifest(path)


def test_verify_references_cli_needs_only_output_dir(tmp_path, monkeypatch, capsys):
    output_dir = tmp_path / "export"
    output_dir.mkdir()
    manifest_path = output_dir / MANIFEST_NAME
    monkeypatch.setattr(orion_export, "validate_depth_export_references", lambda path: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["voxtream-orion-export", "--output-dir", str(output_dir), "--verify-references"],
    )
    orion_export.main()
    assert capsys.readouterr().out.strip() == str(manifest_path)


def test_verify_archives_cli_uses_portable_validation(tmp_path, monkeypatch, capsys):
    output_dir = tmp_path / "export"
    output_dir.mkdir()
    manifest_path = output_dir / MANIFEST_NAME
    validated = []
    monkeypatch.setattr(
        orion_export,
        "validate_depth_export_manifest",
        lambda path, *, verify_sources: validated.append((path, verify_sources)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["voxtream-orion-export", "--output-dir", str(output_dir), "--verify-archives"],
    )
    orion_export.main()
    assert validated == [(manifest_path, False)]
    assert capsys.readouterr().out.strip() == str(manifest_path)


def test_reference_array_names_are_complete():
    assert REFERENCE_ARRAY_NAMES == {
        "hidden",
        "positions",
        "prefix_mask",
        "next_hidden",
        "next_positions",
        "next_mask",
        "prefix_output",
        "cached_output",
    }
