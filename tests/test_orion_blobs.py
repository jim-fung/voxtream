"""Portable tests for the Orion FP16 BLOBFILE export contract."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from voxtream.backends.orion import blobs
from voxtream.backends.orion.blobs import (
    BLOB_HEADER_SIZE,
    BLOB_MANIFEST_NAME,
    MIL_BLOB_OFFSET,
    ORION_ANE_SEQ,
    DepthWeightMapping,
    convert_weight_array,
    depth_constant_mappings,
    depth_weight_mappings,
    export_depth_blobs,
    make_blob_header,
    generate_depth_constants,
    read_blob,
    validate_depth_blobs,
    write_blob,
)
from voxtream.backends.orion.fixtures import (
    generate_orion_layer_fixture,
    pack_orion_hidden,
    unpack_orion_hidden,
)


def _small_mapping() -> DepthWeightMapping:
    return DepthWeightMapping(
        source_key="dep_former.layers.0.attn.k_proj.weight",
        blob_path="weights/layer0/wk.bin",
        source_shape=(2, 3),
        target_shape=(2, 3, 1, 1),
        operation="reshape-conv1x1",
    )


def test_depth_weight_inventory_covers_all_layer_weights():
    mappings = depth_weight_mappings()
    assert len(mappings) == 37
    assert len({mapping.source_key for mapping in mappings}) == 37
    assert len({mapping.blob_path for mapping in mappings}) == 37
    assert mappings[0].source_key == "dep_former.layers.0.sa_norm.scale"
    assert mappings[-1].source_key == "dep_former.norm.scale"
    assert mappings[-1].blob_path == "weights/final_norm.bin"
    kv_dim = 2 * (1024 // 8)
    k = next(mapping for mapping in mappings if mapping.source_key.endswith("layers.0.attn.k_proj.weight"))
    assert k.source_shape == (kv_dim, 1024)
    assert k.target_shape == (kv_dim, 1024, 1, 1)


def test_linear_orientation_reshapes_without_transpose():
    mapping = _small_mapping()
    source = np.arange(6, dtype=np.float32).reshape(2, 3)
    converted = convert_weight_array(source, mapping)
    assert converted.shape == (2, 3, 1, 1)
    np.testing.assert_array_equal(converted[:, :, 0, 0], source.astype(np.float16))
    np.testing.assert_array_equal(converted[:, :, 0, 0], [[0, 1, 2], [3, 4, 5]])


def test_depth_constants_match_scaled_interleaved_rope_reference():
    constants = generate_depth_constants()
    mappings = {mapping.name: mapping for mapping in depth_constant_mappings()}
    for name, mapping in mappings.items():
        assert constants[name].shape == mapping.target_shape

    index = np.arange(64, dtype=np.float32)
    frequencies = 1.0 / np.power(np.float32(500_000.0), index / np.float32(64.0))
    wavelength = np.float32(2.0 * np.pi) / frequencies
    smooth = (np.float32(8192.0) / wavelength - np.float32(1.0)) / np.float32(3.0)
    expected_frequency = np.where(
        wavelength < np.float32(2048.0),
        frequencies,
        np.where(
            wavelength > np.float32(8192.0),
            frequencies / np.float32(32.0),
            (np.float32(1.0) - smooth) * frequencies / np.float32(32.0)
            + smooth * frequencies,
        ),
    )
    pairs = np.stack(
        [np.linspace(-0.75, 0.25, 64), np.linspace(0.5, -0.5, 64)], axis=1
    ).astype(np.float32)
    cos = constants["rope_q_cos"][0, :128, 0, :].astype(np.float32)
    sin = constants["rope_q_sin"][0, :128, 0, :].astype(np.float32)
    perm = constants["rope_q_perm"][:128, :128, 0, 0].astype(np.float64)
    expected_perm = np.zeros((128, 128), dtype=np.float64)
    for pair_index in range(64):
        expected_perm[pair_index * 2, pair_index * 2 + 1] = -1
        expected_perm[pair_index * 2 + 1, pair_index * 2] = 1
    np.testing.assert_array_equal(perm, expected_perm)
    for position in (0, 1, 2, 8, 15, 16, 31):
        # y = x * cos + (perm @ x) * sin must equal MLX's interleaved
        # [even*cos-odd*sin, odd*cos+even*sin] formulation.
        x = pairs.reshape(-1).astype(np.float64)
        swapped = np.stack((-pairs[:, 1], pairs[:, 0]), axis=1).reshape(-1)
        y = x * cos[:, position].astype(np.float64) + swapped * sin[:, position].astype(np.float64)
        angle = np.float32(position) * expected_frequency
        expected = np.stack(
            [
                pairs[:, 0] * np.cos(angle) - pairs[:, 1] * np.sin(angle),
                pairs[:, 1] * np.cos(angle) + pairs[:, 0] * np.sin(angle),
            ],
            axis=1,
        ).reshape(-1)
        np.testing.assert_allclose(y, expected, atol=2e-3, rtol=2e-3)

    for head in range(8):
        np.testing.assert_array_equal(
            constants["rope_q_cos"][0, head * 128 : (head + 1) * 128],
            constants["rope_q_cos"][0, :128],
        )
        np.testing.assert_array_equal(
            constants["rope_q_perm"][
                head * 128 : (head + 1) * 128, head * 128 : (head + 1) * 128
            ],
            constants["rope_q_perm"][:128, :128],
        )
    for head in range(2):
        np.testing.assert_array_equal(
            constants["rope_k_cos"][0, head * 128 : (head + 1) * 128],
            constants["rope_k_cos"][0, :128],
        )
        np.testing.assert_array_equal(
            constants["rope_k_perm"][
                head * 128 : (head + 1) * 128, head * 128 : (head + 1) * 128
            ],
            constants["rope_k_perm"][:128, :128],
        )

    mask = constants["causal_mask"][0, 0]
    assert np.all(mask[np.tril_indices(32)] == 0)
    assert np.all(mask[np.triu_indices(32, 1)] == np.finfo(np.float16).min)


def test_orion_hidden_packing_is_explicit_batch_one_nchw():
    fixture = generate_orion_layer_fixture("prefix-8-guided-step0")
    assert fixture["hidden"].shape == (2, 16, 1024)
    first = pack_orion_hidden(fixture["hidden"][0])
    second = pack_orion_hidden(fixture["hidden"][1])
    assert first.shape == second.shape == (1, 1024, 1, 16)
    assert first.dtype == second.dtype == np.float16
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(
        unpack_orion_hidden(first, dtype=np.float16),
        fixture["hidden"][0].astype(np.float16),
    )
    assert first[0, 7, 0, 3] == np.float16(fixture["hidden"][0, 3, 7])


def test_orion_execution_packing_zero_pads_and_discards_extra_slots():
    fixture = generate_orion_layer_fixture("prefix-8-guided-step0")
    packed = pack_orion_hidden(fixture["hidden"][0], execution_seq=ORION_ANE_SEQ)
    assert packed.shape == (1, 1024, 1, ORION_ANE_SEQ)
    assert np.count_nonzero(packed[..., 16:]) == 0
    packed[..., 16:] = np.float16(7)
    np.testing.assert_array_equal(
        unpack_orion_hidden(packed, dtype=np.float16, execution_seq=ORION_ANE_SEQ),
        fixture["hidden"][0].astype(np.float16),
    )


def test_gqa_grouping_maps_four_query_heads_to_each_kv_head():
    query = (np.arange(8 * 16 * 128, dtype=np.float64) / 16384).reshape(8, 16, 128)
    keys = np.empty((2, 16, 128), dtype=np.float32)
    keys[0] = 1.0
    keys[1] = 2.0
    grouped_q = query.reshape(2, 4, 16, 128)
    grouped_k = keys.reshape(2, 1, 16, 128)
    scores = np.sum(
        grouped_q[..., :, None, :] * grouped_k[..., None, :, :], axis=-1
    )
    for query_head in range(8):
        kv_head = query_head // 4
        expected = np.sum(
            query[query_head, :, None, :] * keys[kv_head, None, :, :], axis=-1
        )
        np.testing.assert_array_equal(scores[kv_head, query_head % 4], expected)


def test_blob_inventory_matches_orion_frontend_paths():
    exported = {
        mapping.blob_path for mapping in depth_weight_mappings() if "layer0/" in mapping.blob_path
    }
    exported.update(mapping.blob_path for mapping in depth_constant_mappings())
    expected = {
        "weights/layer0/rms1.bin",
        "weights/layer0/wq.bin",
        "weights/layer0/wk.bin",
        "weights/layer0/wv.bin",
        "weights/layer0/wo.bin",
        "weights/layer0/rms2.bin",
        "weights/layer0/w1.bin",
        "weights/layer0/w2.bin",
        "weights/layer0/w3.bin",
        "constants/rope_q_cos.bin",
        "constants/rope_q_sin.bin",
        "constants/rope_q_perm.bin",
        "constants/rope_k_cos.bin",
        "constants/rope_k_sin.bin",
        "constants/rope_k_perm.bin",
        "constants/causal_mask.bin",
    }
    assert exported == expected
    final_norm = next(
        mapping for mapping in depth_weight_mappings()
        if mapping.source_key == "dep_former.norm.scale"
    )
    assert final_norm.blob_path == "weights/final_norm.bin"


def test_blob_header_matches_orion_contract():
    header = make_blob_header(12)
    assert len(header) == BLOB_HEADER_SIZE
    assert header[0] == 1
    assert header[4] == 2
    assert header[64:68] == b"\xef\xbe\xad\xde"
    assert header[68] == 1
    assert struct.unpack_from("<I", header, 72)[0] == 12
    assert struct.unpack_from("<I", header, 80)[0] == BLOB_HEADER_SIZE
    assert MIL_BLOB_OFFSET == 64


def test_blob_round_trip_and_header_rejection(tmp_path):
    path = tmp_path / "weight.bin"
    expected = np.arange(6, dtype=np.float16).reshape(2, 3, 1, 1)
    write_blob(path, expected)
    np.testing.assert_array_equal(read_blob(path, expected.shape), expected)

    data = bytearray(path.read_bytes())
    struct.pack_into("<I", data, 80, 64)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="payload declaration"):
        read_blob(path, expected.shape)


def test_blob_payload_is_little_endian_on_disk(tmp_path):
    path = tmp_path / "weight.bin"
    values = np.array([1.0, -2.0], dtype=np.dtype(">f2"))
    write_blob(path, values)
    assert path.read_bytes()[BLOB_HEADER_SIZE:] == values.astype("<f2").tobytes()


def test_export_manifest_records_conversion_and_detects_tampering(tmp_path, monkeypatch):
    mapping = _small_mapping()
    monkeypatch.setattr(blobs, "depth_weight_mappings", lambda: (mapping,))
    source = np.array([[0.1, -0.2, 0.3], [1.0, -2.0, 3.0]], dtype=np.float32)
    manifest_path = export_depth_blobs({mapping.source_key: source}, tmp_path)
    assert manifest_path == tmp_path / BLOB_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    record = manifest["weights"][0]
    assert record["transpose"] is False
    assert record["target_layout"] == "OIHW-conv1x1"
    assert record["mil_offset"] == 64
    assert record["data_offset"] == 128
    assert record["payload_bytes"] == source.size * 2
    assert 0 <= record["max_abs_conversion_error"] < 0.001
    assert {record["name"] for record in manifest["constants"]} == {
        "rope_q_cos",
        "rope_q_sin",
        "rope_q_perm",
        "rope_k_cos",
        "rope_k_sin",
        "rope_k_perm",
        "causal_mask",
    }
    validate_depth_blobs(manifest_path, source_weights={mapping.source_key: source})

    blob_path = tmp_path / mapping.blob_path
    data = bytearray(blob_path.read_bytes())
    data[-1] ^= 1
    blob_path.write_bytes(data)
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_depth_blobs(manifest_path)


def test_validation_binds_blob_to_source_tensor(tmp_path, monkeypatch):
    mapping = _small_mapping()
    monkeypatch.setattr(blobs, "depth_weight_mappings", lambda: (mapping,))
    source = np.arange(6, dtype=np.float32).reshape(mapping.source_shape)
    manifest_path = export_depth_blobs({mapping.source_key: source}, tmp_path)
    changed = source.copy()
    changed[0, 0] = 10
    with pytest.raises(ValueError, match="source tensor hash mismatch"):
        validate_depth_blobs(manifest_path, source_weights={mapping.source_key: changed})


def test_export_rejects_missing_required_weight(tmp_path, monkeypatch):
    mapping = _small_mapping()
    monkeypatch.setattr(blobs, "depth_weight_mappings", lambda: (mapping,))
    with pytest.raises(ValueError, match="lacks required Orion weight"):
        export_depth_blobs({}, tmp_path)


def test_conversion_rejects_wrong_shape_and_nonfinite_values():
    mapping = _small_mapping()
    with pytest.raises(ValueError, match="shape or dtype"):
        convert_weight_array(np.zeros((3, 2), dtype=np.float32), mapping)
    bad = np.zeros(mapping.source_shape, dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        convert_weight_array(bad, mapping)
