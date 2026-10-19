"""Portable tests for the Orion FP16 BLOBFILE export contract."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest


pytestmark = pytest.mark.unit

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


# ---------------------------------------------------------------------------
# G009: Multi-chunk BLOBFILE contract tests
# ---------------------------------------------------------------------------

from voxtream.backends.orion.blobs import (  # noqa: E402
    _CHUNK_HEADER_SIZE,
    _align64,
    MultiChunkEntry,
    MultiChunkManifest,
    MultiChunkRecord,
    export_aggregate_depth_blobs,
    read_multi_chunk_blob,
    validate_aggregate_blob,
    write_multi_chunk_blob,
)
from voxtream.backends.orion.plan import (  # noqa: E402
    OrionBinding,
    OrionLayerPlan,
    validate_plan,
)


def _make_chunks(n: int = 3) -> list[MultiChunkEntry]:
    """Build N small deterministic fp16 tensors for multi-chunk tests."""
    entries = []
    for i in range(n):
        shape = (4, 4 + i, 1, 1)
        array = np.full(shape, (i + 1) * 0.125, dtype=np.float16)
        entries.append(MultiChunkEntry(
            name=f"tensor_{i}", mil_name=f"tensor_{i}",
            target_shape=shape, array=array,
        ))
    return entries


class TestMultiChunkBlob:
    """Tests for the G009 multi-chunk BLOBFILE format."""

    def test_multi_chunk_round_trip(self, tmp_path):
        """Write 3 tensors, read back, assert equality and manifest correctness."""
        entries = _make_chunks(3)
        blob_path = tmp_path / "aggregate.blob"
        manifest = write_multi_chunk_blob(blob_path, entries, layer=0)

        assert manifest.layer == 0
        assert len(manifest.chunks) == 3
        # Each chunk is preceded by a 64-byte per-chunk header; the manifest
        # offset records the chunk-header position (the MIL blob_offset) and
        # payload data lives at offset + 64.  Chunk headers are 64-byte
        # aligned, so alignment padding may appear between chunks.
        expected_offset = BLOB_HEADER_SIZE
        total_payload = 0
        for chunk in manifest.chunks:
            assert chunk.offset == expected_offset
            expected_offset = _align64(
                chunk.offset + _CHUNK_HEADER_SIZE + chunk.payload_bytes
            )
            total_payload += chunk.payload_bytes
        assert manifest.total_payload_bytes == total_payload

        # Read back and verify tensor equality.
        read_back = read_multi_chunk_blob(blob_path, manifest)
        assert len(read_back) == 3
        for entry in entries:
            assert np.array_equal(read_back[entry.name], entry.array)

    def test_multi_chunk_rejects_corrupted_payload(self, tmp_path):
        """A flipped byte in a chunk's payload must raise a hash mismatch."""
        entries = _make_chunks(3)
        blob_path = tmp_path / "aggregate.blob"
        manifest = write_multi_chunk_blob(blob_path, entries, layer=0)

        # Corrupt one byte in chunk 1's payload (past the per-chunk header).
        data = bytearray(blob_path.read_bytes())
        chunk1 = manifest.chunks[1]
        data[chunk1.offset + _CHUNK_HEADER_SIZE] ^= 0xFF
        blob_path.write_bytes(data)

        with pytest.raises(ValueError, match="payload hash mismatch"):
            read_multi_chunk_blob(blob_path, manifest)

    def test_multi_chunk_rejects_overlapping_offsets(self, tmp_path):
        """Manifest with overlapping chunk offsets must fail validation."""
        entries = _make_chunks(2)
        blob_path = tmp_path / "aggregate.blob"
        manifest = write_multi_chunk_blob(blob_path, entries, layer=0)

        # Tamper: make chunk 1's offset overlap chunk 0's span
        # [offset, offset + 64 + payload_bytes).
        bad_section = manifest.to_dict()
        bad_section["chunks"][1]["offset"] = bad_section["chunks"][0]["offset"] + 4
        with pytest.raises(ValueError, match="overlaps"):
            validate_aggregate_blob(blob_path, bad_section)

    def test_multi_chunk_rejects_gap_between_chunks(self, tmp_path):
        """Non-contiguous chunk layout (gap) must fail validation."""
        entries = _make_chunks(2)
        blob_path = tmp_path / "aggregate.blob"
        manifest = write_multi_chunk_blob(blob_path, entries, layer=0)

        # Tamper: insert a gap by shifting chunk 1's offset past chunk 0's
        # full span [offset, offset + 64 + payload_bytes).
        bad_section = manifest.to_dict()
        chunk0 = bad_section["chunks"][0]
        span_end = chunk0["offset"] + _CHUNK_HEADER_SIZE + chunk0["payload_bytes"]
        bad_section["chunks"][1]["offset"] = span_end + 64
        with pytest.raises(ValueError, match="gap"):
            validate_aggregate_blob(blob_path, bad_section)

    def test_aggregate_manifest_binds_chunk_identity(self, tmp_path, monkeypatch):
        """export_aggregate_depth_blobs must produce chunk records with
        source_key, valid offset, and correct hashes for every weight."""
        # Use the small mapping to avoid needing the full checkpoint.
        mapping = blobs.DepthWeightMapping(
            source_key="dep_former.layers.0.attn.q_proj.weight",
            blob_path="weights/layer0/wq.bin",
            source_shape=(4, 4),
            target_shape=(4, 4, 1, 1),
            operation="reshape-conv1x1",
        )
        monkeypatch.setattr(blobs, "depth_weight_mappings", lambda: (mapping,))
        monkeypatch.setattr(blobs, "depth_constant_mappings", lambda: ())

        weights = {"dep_former.layers.0.attn.q_proj.weight": np.ones((4, 4), dtype=np.float32)}
        manifest_path, agg_manifest = export_aggregate_depth_blobs(weights, tmp_path, layer=0)

        assert manifest_path.exists()
        assert len(agg_manifest.chunks) == 1
        chunk = agg_manifest.chunks[0]
        assert chunk.source_key == "dep_former.layers.0.attn.q_proj.weight"
        assert chunk.offset >= BLOB_HEADER_SIZE
        assert chunk.payload_bytes > 0
        # File-level hash matches.
        assert agg_manifest.sha256 == blobs.sha256_file(tmp_path / "weights/layer0_aggregate.blob")


class TestAggregatePlanValidation:
    """Tests for aggregate-BLOBFILE binding in plan.py."""

    def test_plan_rejects_mixed_single_and_aggregate_bindings(self):
        """A plan mixing blob_source types must fail validation."""
        logical = (1, 1024, 1, 16)
        physical = (1, 1024, 1, 32)
        from voxtream.backends.orion import DECODE_BUCKET

        bad_plan = OrionLayerPlan(
            layer=0,
            channels=1024,
            bucket=DECODE_BUCKET,
            inputs=(
                OrionBinding("hidden", logical, physical,
                             packed_prefix_elements=DECODE_BUCKET,
                             blob_source="aggregate",
                             blob_path="weights/layer0.blob",
                             chunk_offset=128,
                             chunk_payload_bytes=1024),
                OrionBinding("hidden_b", logical, physical,
                             packed_prefix_elements=DECODE_BUCKET,
                             blob_source="single",
                             blob_path="weights/other.bin"),
            ),
            outputs=(
                OrionBinding("hidden_out", logical, physical,
                             packed_prefix_elements=DECODE_BUCKET),
            ),
        )
        with pytest.raises(ValueError, match="mixes blob_source types"):
            validate_plan(bad_plan)

    def test_plan_aggregate_chunk_offsets_are_non_overlapping(self):
        """A valid aggregate plan with non-overlapping offsets must pass."""
        logical = (1, 1024, 1, 16)
        physical = (1, 1024, 1, 32)
        from voxtream.backends.orion import DECODE_BUCKET

        good_plan = OrionLayerPlan(
            layer=0,
            channels=1024,
            bucket=DECODE_BUCKET,
            inputs=(
                OrionBinding("hidden", logical, physical,
                             packed_prefix_elements=DECODE_BUCKET,
                             blob_source="aggregate",
                             blob_path="weights/layer0.blob",
                             chunk_offset=128,
                             chunk_payload_bytes=2097152),
            ),
            outputs=(
                OrionBinding("hidden_out", logical, physical,
                             packed_prefix_elements=DECODE_BUCKET,
                             blob_source="aggregate",
                             blob_path="weights/layer0.blob",
                             chunk_offset=128 + _CHUNK_HEADER_SIZE + 2097152,
                             chunk_payload_bytes=2097152),
            ),
        )
        # Should not raise.
        validate_plan(good_plan)

    def test_plan_rejects_overlapping_aggregate_offsets(self):
        """Two aggregate bindings with overlapping offsets must fail."""
        logical = (1, 1024, 1, 16)
        physical = (1, 1024, 1, 32)
        from voxtream.backends.orion import DECODE_BUCKET

        bad_plan = OrionLayerPlan(
            layer=0,
            channels=1024,
            bucket=DECODE_BUCKET,
            inputs=(
                OrionBinding("hidden", logical, physical,
                             packed_prefix_elements=DECODE_BUCKET,
                             blob_source="aggregate",
                             blob_path="weights/layer0.blob",
                             chunk_offset=128,
                             chunk_payload_bytes=2097152),
            ),
            outputs=(
                OrionBinding("hidden_out", logical, physical,
                             packed_prefix_elements=DECODE_BUCKET,
                             blob_source="aggregate",
                             blob_path="weights/layer0.blob",
                             chunk_offset=1000,  # overlaps the input chunk
                             chunk_payload_bytes=2097152),
            ),
        )
        with pytest.raises(ValueError, match="overlaps"):
            validate_plan(bad_plan)
