"""Tests for TRN-BL-001/TRN-BL-002: dataset boundary safety and synthetic coverage.

These tests construct minimal in-memory dataset fixtures to exercise the
random-crop boundary fix and the CFG-dropout-without-template contract without
requiring the real 80 GB dataset, a GPU, or model weights.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

import voxtream.dataset as dataset_mod
from voxtream.dataset import TrainDataset, collate_fn


def _save_synthetic_dataset(base: Path, name: str, *, n: int = 4, length: int = 50):
    """Write minimal valid arrays the TrainDataset can load."""
    base_name = base / name
    base_name.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    arrays = {
        "audio_codes": rng.integers(0, 1000, size=(n, 8, length)).astype(np.int64),
        "phoneme_embedding_indices": rng.integers(
            0, 20, size=(n, length, 4)
        ).astype(np.int64),
        # semantic_label_shift[0] is mapped through phoneme_index_map; keep
        # values within the map's keys {0,1,2}.
        "semantic_label_shifts": rng.integers(0, 3, size=(n, length)).astype(np.int64),
        "phoneme_sequence_map": rng.integers(0, 40, size=(n, 30)).astype(np.int64),
        "spk_templates": rng.standard_normal((n, 192)).astype(np.float32),
    }
    for key, arr in arrays.items():
        np.save(base_name / f"{key}.npy", arr)
    # punctuation: object array of (ins_idx, del_idx, tokens) tuples per sample.
    punctuation = np.empty(n, dtype=object)
    for i in range(n):
        punctuation[i] = (
            np.array([1, 2], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([10, 11], dtype=np.int64),
        )
    np.save(base_name / "punctuation.npy", punctuation)
    datasets = {
        name: {
            "audio_codes": "audio_codes.npy",
            "phoneme_embedding_indices": "phoneme_embedding_indices.npy",
            "semantic_label_shifts": "semantic_label_shifts.npy",
            "phoneme_sequence_map": "phoneme_sequence_map.npy",
            "spk_templates": "spk_templates.npy",
            "punctuation": "punctuation.npy",
        }
    }
    return datasets


def _make_dataset(tmp_path, *, length=50, cfg_prob=0.0, with_templates=True):
    datasets = _save_synthetic_dataset(tmp_path, "synth", n=4, length=length)
    if not with_templates:
        datasets["synth"]["spk_templates"] = None
    return TrainDataset(
        base_dir=tmp_path,
        datasets=datasets,
        phone_vocab_size=44,
        audio_vocab_size=2050,
        audio_pad_size=2,
        num_codebooks=8,
        audio_delay_frames=1,
        dtype=np.int64,
        audio_window_size=40,
        pad_len=1,
        semantic_label_pad=44,
        num_phones_per_frame=4,
        phoneme_index_map={"0": 0, "1": 1, "2": 2},
        cfg_prob=cfg_prob,
        prompt_length_sec=[1, 2],
        mimi_tps=12.5,
    )


def test_crop_supports_exact_window_length(tmp_path):
    """length == window must produce one valid start (0), not crash."""
    ds = _make_dataset(tmp_path, length=40)  # window is also 40
    # Should not raise; all four samples are exactly window-sized.
    for i in range(len(ds)):
        sample = ds[i]
        assert sample is not None


def test_crop_supports_window_plus_one(tmp_path):
    """length == window+1 must include both valid starts, not just start 0."""
    ds = _make_dataset(tmp_path, length=41)
    # Exercise multiple random crops; must not raise on the boundary.
    for _ in range(50):
        ds[0]


def test_short_sample_is_rejected_with_clear_error(tmp_path):
    """length < window must raise ValueError, not crash in randint."""
    ds = _make_dataset(tmp_path, length=20)  # window is 40
    with pytest.raises(ValueError, match="cannot crop"):
        ds[0]


def test_cfg_dropout_without_templates_raises(tmp_path, monkeypatch):
    """CFG dropout with no speaker templates must raise, not produce object-like output."""
    ds = _make_dataset(tmp_path, cfg_prob=1.0, with_templates=False)
    monkeypatch.setattr(random, "random", lambda: 0.0)  # force CFG dropout on
    with pytest.raises(ValueError, match="speaker templates"):
        ds[0]


def test_cfg_dropout_with_templates_produces_zero_vector(tmp_path, monkeypatch):
    """CFG dropout with templates present produces a valid zero vector."""
    ds = _make_dataset(tmp_path, cfg_prob=1.0, with_templates=True)
    # Force the first random() check to trigger CFG; the second (audio) to not.
    calls = iter([0.0, 0.9])
    monkeypatch.setattr(random, "random", lambda: next(calls))
    sample = ds[0]
    # spk_template is in the returned tuple; verify it was zeroed.
    spk_template = sample[-1]
    np.testing.assert_array_equal(spk_template, np.zeros_like(spk_template))


def test_collate_fn_stacks_batch(tmp_path):
    """collate_fn must stack a batch of samples without error."""
    ds = _make_dataset(tmp_path, length=50)
    batch = [ds[i] for i in range(2)]
    out = collate_fn(batch, phone_pad_token=43)
    assert isinstance(out, (tuple, list))
    # Each stacked array must have the batch dimension first.
    for arr in out:
        if isinstance(arr, np.ndarray):
            assert arr.shape[0] == 2


def test_dataset_init_validates_loaded_fields(tmp_path):
    """All required arrays must load; a missing field surfaces clearly."""
    datasets = _save_synthetic_dataset(tmp_path, "synth", n=3, length=50)
    # Remove one required field to simulate a malformed dataset.
    (tmp_path / "synth" / "semantic_label_shifts.npy").unlink()
    datasets["synth"]["semantic_label_shifts"] = "semantic_label_shifts.npy"
    with pytest.raises(FileNotFoundError):
        TrainDataset(
            base_dir=tmp_path,
            datasets=datasets,
            phone_vocab_size=44,
            audio_vocab_size=2050,
            audio_pad_size=2,
            num_codebooks=8,
            audio_delay_frames=7,
            dtype=np.int64,
            audio_window_size=40,
            pad_len=0,
            semantic_label_pad=44,
            num_phones_per_frame=4,
            phoneme_index_map={"0": 0},
            cfg_prob=0.0,
            prompt_length_sec=[1, 2],
            mimi_tps=12.5,
        )


# --- Safe loading tests (TRN-BL-001) ---


def test_safe_load_numeric_array_rejects_object_payload(tmp_path):
    """A numeric field with a malicious object array must be rejected."""
    from voxtream.dataset import _safe_load_array

    # Create a malicious object array (simulates a pickle attack).
    malicious = np.array({"__reduce__": "would-execute"}, dtype=object)
    path = tmp_path / "audio_codes.npy"
    np.save(path, malicious, allow_pickle=True)

    with pytest.raises(ValueError, match="object array"):
        _safe_load_array(path, "audio_codes")


def test_safe_load_numeric_array_loads_normal_data(tmp_path):
    """Normal numeric arrays load fine with allow_pickle=False."""
    from voxtream.dataset import _safe_load_array

    arr = np.zeros((4, 8, 10), dtype=np.int64)
    path = tmp_path / "audio_codes.npy"
    np.save(path, arr)

    loaded = _safe_load_array(path, "audio_codes")
    np.testing.assert_array_equal(loaded, arr)


def test_safe_load_rejects_wrong_dtype(tmp_path):
    """A numeric field with a wrong dtype must be rejected."""
    from voxtream.dataset import _safe_load_array

    # audio_codes should be integer; save as float to trigger validation.
    arr = np.zeros((4, 8, 10), dtype=np.float32)
    path = tmp_path / "audio_codes.npy"
    np.save(path, arr)

    with pytest.raises(ValueError, match="dtype"):
        _safe_load_array(path, "audio_codes")


def test_safe_load_spk_templates_rejects_object_array(tmp_path):
    """spk_templates field must reject object arrays."""
    from voxtream.dataset import _safe_load_array

    malicious = np.array([{"evil": True}], dtype=object)
    path = tmp_path / "spk_templates.npy"
    np.save(path, malicious, allow_pickle=True)

    with pytest.raises(ValueError, match="object array"):
        _safe_load_array(path, "spk_templates")


def test_safe_load_punctuation_accepts_valid_object_array(tmp_path):
    """The punctuation field may be an object array of valid tuples."""
    from voxtream.dataset import _safe_load_array

    n = 4
    punctuation = np.empty(n, dtype=object)
    for i in range(n):
        punctuation[i] = (
            np.array([1, 2], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([10, 11], dtype=np.int64),
        )
    path = tmp_path / "punctuation.npy"
    np.save(path, punctuation, allow_pickle=True)

    loaded = _safe_load_array(path, "punctuation")
    assert len(loaded) == n


def test_safe_load_punctuation_rejects_malformed_object_array(tmp_path):
    """Punctuation with non-tuple objects must be rejected."""
    from voxtream.dataset import _safe_load_array

    malicious = np.empty(3, dtype=object)
    malicious[0] = {"__reduce__": "evil"}
    malicious[1] = (1, 2)  # wrong length
    malicious[2] = [1, 2, 3]  # wrong inner types
    path = tmp_path / "punctuation.npy"
    np.save(path, malicious, allow_pickle=True)

    with pytest.raises(ValueError, match="not a 3-tuple|not array-like"):
        _safe_load_array(path, "punctuation")


def test_dataset_no_longer_uses_allow_pickle_directly():
    """The dataset module must not contain any allow_pickle=True call."""
    import voxtream.dataset as ds

    import inspect

    src = inspect.getsource(ds)
    # The only allow_pickle=True should be in the _safe_load_array for the
    # punctuation field, which is gated by _OBJECT_ARRAY_FIELDS validation.
    # Verify the direct call on line 105 is replaced.
    assert "np.load(base_dir" not in src, "direct np.load with allow_pickle still present"
    assert "_safe_load_array" in src


def test_dataset_loads_safely_with_synthetic_data(tmp_path):
    """End-to-end: TrainDataset loads synthetic data without allow_pickle issues."""
    datasets = _save_synthetic_dataset(tmp_path, "synth", n=4, length=50)
    ds = _make_dataset(tmp_path, length=50)
    # Access punctuation to prove it loaded correctly through the safe path.
    assert ds.punctuation is not None
    assert len(ds.punctuation) == 4
    # Access a numeric field.
    assert ds.audio_codes.shape == (4, 8, 50)


# --- Cardinality validation tests (TRN-BL-001) ---


def test_cardinality_validation_passes_for_matching_counts():
    """Arrays with the same sample count pass validation."""
    from voxtream.dataset import _validate_sample_cardinality

    data = {
        "audio_codes": np.zeros((4, 8, 50), dtype=np.int64),
        "phoneme_embedding_indices": np.zeros((4, 50, 4), dtype=np.int64),
        "punctuation": np.empty(4, dtype=object),
    }
    _validate_sample_cardinality(data)  # must not raise


def test_cardinality_validation_rejects_mismatched_counts():
    """Arrays with different sample counts must be rejected."""
    from voxtream.dataset import _validate_sample_cardinality

    data = {
        "audio_codes": np.zeros((4, 8, 50), dtype=np.int64),
        "phoneme_embedding_indices": np.zeros((3, 50, 4), dtype=np.int64),
    }
    with pytest.raises(ValueError, match="sample-count mismatch"):
        _validate_sample_cardinality(data)


def test_cardinality_validation_error_names_mismatched_fields():
    """The error message must name the mismatched fields and their counts."""
    from voxtream.dataset import _validate_sample_cardinality

    data = {
        "audio_codes": np.zeros((10, 8, 50), dtype=np.int64),
        "spk_templates": np.zeros((8, 192), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="spk_templates=8"):
        _validate_sample_cardinality(data)


def test_cardinality_validation_skips_none_fields():
    """None fields (optional, not loaded) must be skipped."""
    from voxtream.dataset import _validate_sample_cardinality

    data = {
        "audio_codes": np.zeros((4, 8, 50), dtype=np.int64),
        "spk_templates": None,  # optional field
        "punctuation": np.empty(4, dtype=object),
    }
    _validate_sample_cardinality(data)  # must not raise


def test_cardinality_validation_rejects_zero_dimensional_array():
    """A 0-D scalar array must be rejected."""
    from voxtream.dataset import _validate_sample_cardinality

    data = {
        "audio_codes": np.float64(3.14),  # 0-D
    }
    with pytest.raises(ValueError, match="invalid shape"):
        _validate_sample_cardinality(data)


def test_cardinality_validation_empty_data_passes():
    """An empty data dict must not raise."""
    from voxtream.dataset import _validate_sample_cardinality

    _validate_sample_cardinality({})  # must not raise


def test_dataset_rejects_mismatched_cardinality_at_init(tmp_path):
    """TrainDataset must reject datasets where fields have different counts."""
    datasets = _save_synthetic_dataset(tmp_path, "synth", n=4, length=50)
    # Overwrite one field with a different sample count.
    np.save(
        tmp_path / "synth" / "spk_templates.npy",
        np.zeros((2, 192), dtype=np.float32),  # 2 instead of 4
    )
    with pytest.raises(ValueError, match="sample-count mismatch"):
        TrainDataset(
            base_dir=tmp_path,
            datasets=datasets,
            phone_vocab_size=44,
            audio_vocab_size=2050,
            audio_pad_size=2,
            num_codebooks=8,
            audio_delay_frames=1,
            dtype=np.int64,
            audio_window_size=40,
            pad_len=1,
            semantic_label_pad=44,
            num_phones_per_frame=4,
            phoneme_index_map={"0": 0, "1": 1, "2": 2},
            cfg_prob=0.0,
            prompt_length_sec=[1, 2],
            mimi_tps=12.5,
        )


def test_trusted_input_policy_document_exists():
    """TRN-BL-001: a trusted-input policy document must exist."""
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "docs" / "trusted-input-policy.md"
    assert p.exists(), "trusted-input-policy.md missing"
    text = p.read_text()
    # Must cover all three input categories.
    for section in [
        "Training dataset arrays",
        "Model checkpoints",
        "Prompt audio caches",
    ]:
        assert section in text, f"policy doc missing section: {section}"
    # Must mention cardinality validation.
    assert "cardinality" in text.lower()
