"""Portable integrity tests for the offline Orion depth export contract."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.backends.orion import DECODE_BUCKET
from voxtream.backends.orion import export as orion_export
from voxtream.backends.orion import blobs
from voxtream.backends.orion.blobs import ORION_ANE_SEQ
from voxtream.backends.orion.blobs import export_aggregate_depth_blobs
from voxtream.backends.orion.fixtures import (
    fixture_tensor_hashes,
    generate_depth_fixture,
    generate_orion_layer_fixture,
    pack_orion_hidden,
)
from voxtream.backends.orion.export import (
    LAYER_REFERENCE_ARCHIVE,
    LAYER_REFERENCE_ARRAY_NAMES,
    MANIFEST_NAME,
    LEGACY_SCHEMA_VERSION,
    PREVIOUS_SCHEMA_VERSION,
    REFERENCE_ARCHIVE,
    REFERENCE_ARRAY_NAMES,
    SCHEMA_VERSION,
    WEIGHTS_ARCHIVE,
    _array_sha256,
    _manifest_identity,
    _validate_ane_references,
    _validate_layer_references,
    validate_all_layer_aggregates,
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
        "schema_version": LEGACY_SCHEMA_VERSION,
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


def test_current_manifest_requires_blob_export(tmp_path):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    manifest["schema_version"] = SCHEMA_VERSION
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="lacks required BLOBFILE"):
        validate_depth_export_manifest(path)


def test_previous_manifest_schema_is_not_accepted_as_current(tmp_path):
    path = _fixture(tmp_path)
    manifest = _manifest(path)
    manifest["schema_version"] = "voxtream.orion.depth-export/1.1"
    _write_manifest(path, manifest)
    with pytest.raises(ValueError, match="unsupported"):
        validate_depth_export_manifest(path)


def _ane_fixture(tmp_path, schema_version=SCHEMA_VERSION):
    arrays = _build_valid_layer_arrays("prefix-8-guided-step0")
    archive_path = tmp_path / LAYER_REFERENCE_ARCHIVE
    np.savez(archive_path, **arrays)
    names = [
        *(f"packed_layer_{layer}_output" for layer in range(DEPTH_SPEC.num_layers)),
        "packed_final_norm_output",
    ]
    batches = range(1)
    if schema_version == SCHEMA_VERSION:
        names.insert(0, "packed_hidden")
        batches = range(2)
    reference_dir = tmp_path / orion_export.ANE_REFERENCE_DIR
    reference_dir.mkdir()
    records = []
    for name in names:
        for batch in batches:
            data = np.ascontiguousarray(
                np.asarray(arrays[name][batch], dtype=np.dtype("<f2"))
            ).tobytes()
            relative_path = f"ane_references/{name}.batch{batch}.fp16.bin"
            target = tmp_path / relative_path
            target.write_bytes(data)
            records.append(
                {
                    "name": name,
                    "batch_index": batch,
                    "path": relative_path,
                    "dtype": "float16-little-endian",
                    "shape": list(arrays[name][batch].shape),
                    "sha256": orion_export.sha256_file(target),
                }
            )
    return archive_path, records


def _validate_ane_fixture(tmp_path, archive_path, records, schema_version=SCHEMA_VERSION):
    with np.load(archive_path) as archive:
        _validate_ane_references(records, archive, tmp_path, schema_version)


def test_current_ane_reference_inventory_is_valid(tmp_path):
    archive_path, records = _ane_fixture(tmp_path)
    _validate_ane_fixture(tmp_path, archive_path, records)


def test_previous_schema_ane_reference_inventory_is_compatible(tmp_path):
    archive_path, records = _ane_fixture(tmp_path, PREVIOUS_SCHEMA_VERSION)
    assert all(record["batch_index"] == 0 for record in records)
    assert all(record["name"] != "packed_hidden" for record in records)
    _validate_ane_fixture(tmp_path, archive_path, records, PREVIOUS_SCHEMA_VERSION)


@pytest.mark.parametrize("replacement", [None, "not-a-record"])
def test_current_ane_reference_rejects_malformed_record(tmp_path, replacement):
    archive_path, records = _ane_fixture(tmp_path)
    records[0] = replacement
    with pytest.raises(ValueError, match="inventory"):
        _validate_ane_fixture(tmp_path, archive_path, records)


def test_current_ane_reference_rejects_duplicate(tmp_path):
    archive_path, records = _ane_fixture(tmp_path)
    records[-1] = dict(records[0])
    with pytest.raises(ValueError, match="inventory"):
        _validate_ane_fixture(tmp_path, archive_path, records)


@pytest.mark.parametrize("batch", [True, False, 2, -1, "0", 0.0])
def test_current_ane_reference_rejects_invalid_batch_before_indexing(tmp_path, batch):
    archive_path, records = _ane_fixture(tmp_path)
    records[0]["batch_index"] = batch
    with pytest.raises(ValueError, match="inventory"):
        _validate_ane_fixture(tmp_path, archive_path, records)


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/packed_hidden.batch0.fp16.bin",
        "ane_references/../packed_hidden.batch0.fp16.bin",
        "ane_references/./packed_hidden.batch0.fp16.bin",
        "ane_references//packed_hidden.batch0.fp16.bin",
        "packed_hidden.batch0.fp16.bin",
    ],
)
def test_current_ane_reference_rejects_noncanonical_path(tmp_path, path):
    archive_path, records = _ane_fixture(tmp_path)
    records[0]["path"] = path
    with pytest.raises(ValueError, match="path is invalid"):
        _validate_ane_fixture(tmp_path, archive_path, records)


@pytest.mark.parametrize("mismatch", ["hash", "content"])
def test_current_ane_reference_rejects_hash_or_content_mismatch(tmp_path, mismatch):
    archive_path, records = _ane_fixture(tmp_path)
    target = tmp_path / records[0]["path"]
    if mismatch == "hash":
        records[0]["sha256"] = "0" * 64
    else:
        target.write_bytes(b"corrupt")
        records[0]["sha256"] = orion_export.sha256_file(target)
    with pytest.raises(ValueError, match="ANE reference is invalid"):
        _validate_ane_fixture(tmp_path, archive_path, records)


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


def test_layer_reference_contract_binds_logical_and_packed_tensors(tmp_path):
    scenario = "prefix-8-guided-step0"
    fixture = generate_orion_layer_fixture(scenario)
    arrays = {
        "hidden": fixture["hidden"],
        "positions": fixture["positions"],
        "causal_mask": fixture["causal_mask"],
        "packed_hidden": np.stack(
            [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in fixture["hidden"]]
        ),
    }
    previous = fixture["hidden"]
    for layer in range(DEPTH_SPEC.num_layers):
        arrays[f"layer_{layer}_input"] = previous
        output = previous + np.float32(layer + 1)
        arrays[f"layer_{layer}_output"] = output
        arrays[f"packed_layer_{layer}_output"] = np.stack(
            [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in output]
        )
        previous = output
    arrays["final_norm_output"] = previous / np.float32(2)
    arrays["packed_final_norm_output"] = np.stack(
        [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in arrays["final_norm_output"]]
    )
    path = tmp_path / LAYER_REFERENCE_ARCHIVE
    np.savez(path, **arrays)
    record = {
        "execution_contract": "stateless-full-bucket-one-layer",
        "orion_consumable": True,
        "fixture_scenario": scenario,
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
            "logical_tokens": "[0,16)",
            "discard_output_tokens": "[16,32)",
            "causal_mask": "full-execution-causal",
        },
        "archive": LAYER_REFERENCE_ARCHIVE,
        "arrays": [_record(name, array) for name, array in arrays.items()],
    }
    with np.load(path) as archive:
        _validate_layer_references(record, archive, scenario)

    arrays["packed_layer_2_output"] = arrays["packed_layer_2_output"].copy()
    arrays["packed_layer_2_output"][0, 0, 0, 0, 0] += np.float16(1)
    np.savez(path, **arrays)
    record["arrays"] = [_record(name, array) for name, array in arrays.items()]
    with np.load(path) as archive, pytest.raises(ValueError, match="packed output"):
        _validate_layer_references(record, archive, scenario)

    arrays["packed_layer_2_output"] = np.stack(
        [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in arrays["layer_2_output"]]
    )
    arrays["packed_final_norm_output"] = arrays["packed_final_norm_output"].copy()
    arrays["packed_final_norm_output"][0, 0, 0, 0, 0] += np.float16(1)
    np.savez(path, **arrays)
    record["arrays"] = [_record(name, array) for name, array in arrays.items()]
    with np.load(path) as archive, pytest.raises(
        ValueError, match="final normalization packed output"
    ):
        _validate_layer_references(record, archive, scenario)


def test_layer_reference_names_cover_every_layer_and_final_norm():
    assert "final_norm_output" in LAYER_REFERENCE_ARRAY_NAMES
    assert "packed_final_norm_output" in LAYER_REFERENCE_ARRAY_NAMES
    for layer in range(DEPTH_SPEC.num_layers):
        assert f"layer_{layer}_input" in LAYER_REFERENCE_ARRAY_NAMES
        assert f"layer_{layer}_output" in LAYER_REFERENCE_ARRAY_NAMES
        assert f"packed_layer_{layer}_output" in LAYER_REFERENCE_ARRAY_NAMES


def test_stateless_layer_replay_resets_decoder_caches():
    class DepthFormer:
        reset_count = 0

        def reset_caches(self):
            self.reset_count += 1

    model = type("Model", (), {"dep_former": DepthFormer()})()
    orion_export._prepare_stateless_layer_replay(model)
    assert model.dep_former.reset_count == 1


def test_ane_reference_export_covers_both_batch_entries(tmp_path):
    arrays = _build_valid_layer_arrays("prefix-8-guided-step0")
    records = orion_export._write_ane_references(tmp_path, arrays)
    assert len(records) == 2 * (DEPTH_SPEC.num_layers + 2)
    assert {(record["name"], record["batch_index"]) for record in records} == {
        *(("packed_hidden", batch) for batch in range(2)),
        *((f"packed_layer_{layer}_output", batch) for layer in range(DEPTH_SPEC.num_layers) for batch in range(2)),
        *(("packed_final_norm_output", batch) for batch in range(2)),
    }
    for record in records:
        path = tmp_path / record["path"]
        expected = np.asarray(
            arrays[record["name"]][record["batch_index"]], dtype=np.dtype("<f2")
        )
        assert path.read_bytes() == np.ascontiguousarray(expected).tobytes()


def _build_valid_layer_arrays(scenario):
    fixture = generate_orion_layer_fixture(scenario)
    arrays = {
        "hidden": fixture["hidden"],
        "positions": fixture["positions"],
        "causal_mask": fixture["causal_mask"],
        "packed_hidden": np.stack(
            [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in fixture["hidden"]]
        ),
    }
    previous = fixture["hidden"]
    for layer in range(DEPTH_SPEC.num_layers):
        arrays[f"layer_{layer}_input"] = previous
        output = previous + np.float32(layer + 1)
        arrays[f"layer_{layer}_output"] = output
        arrays[f"packed_layer_{layer}_output"] = np.stack(
            [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in output]
        )
        previous = output
    arrays["final_norm_output"] = previous / np.float32(2)
    arrays["packed_final_norm_output"] = np.stack(
        [pack_orion_hidden(entry, execution_seq=ORION_ANE_SEQ) for entry in arrays["final_norm_output"]]
    )
    return arrays


def _build_layer_record(arrays, scenario):
    return {
        "execution_contract": "stateless-full-bucket-one-layer",
        "orion_consumable": True,
        "fixture_scenario": scenario,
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
            "logical_tokens": "[0,16)",
            "discard_output_tokens": "[16,32)",
            "causal_mask": "full-execution-causal",
        },
        "archive": LAYER_REFERENCE_ARCHIVE,
        "arrays": [_record(name, array) for name, array in arrays.items()],
    }


def test_layer_reference_rejects_wrong_shape(tmp_path):
    scenario = "prefix-8-guided-step0"
    arrays = _build_valid_layer_arrays(scenario)
    arrays["layer_1_output"] = np.zeros((2, 8, 512), dtype=np.float32)
    path = tmp_path / LAYER_REFERENCE_ARCHIVE
    np.savez(path, **arrays)
    record = _build_layer_record(arrays, scenario)
    with np.load(path) as archive, pytest.raises(ValueError, match="shape or dtype"):
        _validate_layer_references(record, archive, scenario)


def test_layer_reference_rejects_wrong_dtype(tmp_path):
    scenario = "prefix-8-guided-step0"
    arrays = _build_valid_layer_arrays(scenario)
    arrays["layer_2_output"] = arrays["layer_2_output"].astype(np.float64)
    path = tmp_path / LAYER_REFERENCE_ARCHIVE
    np.savez(path, **arrays)
    record = _build_layer_record(arrays, scenario)
    with np.load(path) as archive, pytest.raises(ValueError, match="shape or dtype"):
        _validate_layer_references(record, archive, scenario)


def test_layer_reference_rejects_nonfinite_layer_output(tmp_path):
    scenario = "prefix-8-guided-step0"
    arrays = _build_valid_layer_arrays(scenario)
    arrays["layer_0_output"] = arrays["layer_0_output"].copy()
    arrays["layer_0_output"][0, 0, 0] = np.nan
    path = tmp_path / LAYER_REFERENCE_ARCHIVE
    np.savez(path, **arrays)
    record = _build_layer_record(arrays, scenario)
    with np.load(path) as archive, pytest.raises(ValueError, match="must be finite"):
        _validate_layer_references(record, archive, scenario)


# ---------------------------------------------------------------------------
# ORX-003: aggregate BLOBFILEs for all four depth layers
# ---------------------------------------------------------------------------


def _orx003_small_mappings():
    """One small weight per layer + final_norm, mirroring the real inventory."""
    layer_mappings = tuple(
        blobs.DepthWeightMapping(
            source_key=f"dep_former.layers.{layer}.attn.q_proj.weight",
            blob_path=f"weights/layer{layer}/wq.bin",
            source_shape=(4, 4),
            target_shape=(4, 4, 1, 1),
            operation="reshape-conv1x1",
        )
        for layer in range(DEPTH_SPEC.num_layers)
    )
    final_norm = blobs.DepthWeightMapping(
        source_key="dep_former.norm.scale",
        blob_path="weights/final_norm.bin",
        source_shape=(4,),
        target_shape=(1, 4, 1, 1),
        operation="reshape-nchw",
    )
    return layer_mappings + (final_norm,)


def test_orx003_exports_and_validates_all_four_layer_aggregates(tmp_path, monkeypatch):
    """ORX-003: export_aggregate_depth_blobs for layers 0..3 + validator."""
    monkeypatch.setattr(blobs, "depth_weight_mappings", _orx003_small_mappings)
    monkeypatch.setattr(blobs, "depth_constant_mappings", lambda: ())

    weights = {
        f"dep_former.layers.{layer}.attn.q_proj.weight": np.ones(
            (4, 4), dtype=np.float32
        )
        for layer in range(DEPTH_SPEC.num_layers)
    }

    # Export all four layer aggregates (compile-free weight packing).
    aggregate_layers = []
    for layer in range(DEPTH_SPEC.num_layers):
        manifest_path, agg_manifest = export_aggregate_depth_blobs(
            weights, tmp_path, layer=layer
        )
        aggregate_layers.append((manifest_path, agg_manifest))
        assert (tmp_path / f"weights/layer{layer}_aggregate.blob").is_file()
        assert (
            tmp_path / f"weights/layer{layer}_aggregate.manifest.json"
        ).is_file()
        # Each layer has one chunk here (one weight, no constants).
        assert len(agg_manifest.chunks) == 1

    # Build a minimal depth_export.manifest.json carrying the ORX-003
    # aggregate_blob_export section: legacy layer-0 keys + the layers inventory.
    aggregate_section = {
        "manifest": str(aggregate_layers[0][0].relative_to(tmp_path)),
        "blob": "weights/layer0_aggregate.blob",
        "sha256": aggregate_layers[0][1].sha256,
        "schema_version": aggregate_layers[0][1].schema_version,
        "total_payload_bytes": aggregate_layers[0][1].total_payload_bytes,
        "layers": [
            {
                "layer": layer,
                "blob": f"weights/layer{layer}_aggregate.blob",
                "manifest": str(manifest_path.relative_to(tmp_path)),
                "sha256": agg_manifest.sha256,
                "schema_version": agg_manifest.schema_version,
                "total_payload_bytes": agg_manifest.total_payload_bytes,
                "chunk_count": len(agg_manifest.chunks),
            }
            for layer, (manifest_path, agg_manifest) in enumerate(aggregate_layers)
        ],
    }
    (tmp_path / MANIFEST_NAME).write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "aggregate_blob_export": aggregate_section})
    )

    # Clean validation must pass.
    validate_all_layer_aggregates(tmp_path)

    # Reject a wrong layer count.
    bad = json.loads((tmp_path / MANIFEST_NAME).read_text())
    bad["aggregate_blob_export"]["layers"] = bad["aggregate_blob_export"]["layers"][:3]
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="must list 4 layer aggregates"):
        validate_all_layer_aggregates(tmp_path)

    # Reject a corrupted blob (file-level hash mismatch caught by
    # validate_aggregate_blob, which re-reads and re-hashes the file).
    (tmp_path / MANIFEST_NAME).write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "aggregate_blob_export": aggregate_section})
    )
    bad_blob = tmp_path / "weights/layer2_aggregate.blob"
    data = bytearray(bad_blob.read_bytes())
    data[-1] ^= 1
    bad_blob.write_bytes(data)
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_all_layer_aggregates(tmp_path)


def test_orx003_validator_rejects_missing_layer_blob(tmp_path, monkeypatch):
    """A missing aggregate BLOBFILE for any layer must fail validation."""
    monkeypatch.setattr(blobs, "depth_weight_mappings", _orx003_small_mappings)
    monkeypatch.setattr(blobs, "depth_constant_mappings", lambda: ())
    weights = {
        f"dep_former.layers.{layer}.attn.q_proj.weight": np.ones(
            (4, 4), dtype=np.float32
        )
        for layer in range(DEPTH_SPEC.num_layers)
    }
    aggregate_layers = [
        export_aggregate_depth_blobs(weights, tmp_path, layer=layer)
        for layer in range(DEPTH_SPEC.num_layers)
    ]
    aggregate_section = {
        "layers": [
            {
                "layer": layer,
                "blob": f"weights/layer{layer}_aggregate.blob",
                "manifest": str(mpath.relative_to(tmp_path)),
                "sha256": agg.sha256,
                "schema_version": agg.schema_version,
                "total_payload_bytes": agg.total_payload_bytes,
                "chunk_count": len(agg.chunks),
            }
            for layer, (mpath, agg) in enumerate(aggregate_layers)
        ],
    }
    (tmp_path / MANIFEST_NAME).write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "aggregate_blob_export": aggregate_section})
    )
    (tmp_path / "weights/layer3_aggregate.blob").unlink()
    with pytest.raises(ValueError, match="BLOBFILE is unavailable"):
        validate_all_layer_aggregates(tmp_path)
