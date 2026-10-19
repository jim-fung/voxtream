"""Tests for the evaluation corpus (VXRT-B001) and golden capture (VXRT-B003).

These tests run without torch/moshi — they validate corpus loading, schema,
and the golden-capture serialization. Golden capture tests that need torch
are in the smoke-test layer (VXRT-C009).
"""

import json
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.utils.eval import (
    Corpus,
    EvalCase,
    GoldenCapture,
    Speaker,
    compare_golden,
    load_corpus,
)


_REPO_ROOT = Path(__file__).resolve().parents[1]
_CORPUS_PATH = _REPO_ROOT / "assets" / "eval" / "corpus.json"


# ---------------------------------------------------------------------------
# Corpus loading (B001)
# ---------------------------------------------------------------------------


class TestCorpusLoading:
    def test_load_corpus_from_default_path(self):
        corpus = load_corpus()
        assert isinstance(corpus, Corpus)
        assert corpus.version == "1.1.0"

    def test_corpus_has_all_expected_speakers(self):
        corpus = load_corpus()
        expected = {
            "english_male",
            "english_female",
            "chinese_female",
            "hindi_male",
            "spanish_male",
            "arabic_female",
            "french_female",
            "german_male",
            "japanese_male",
            "russian_female",
            "portuguese_male",
            "swedish_female",
        }
        assert set(corpus.speakers.keys()) == expected

    def test_corpus_speaker_fields(self):
        corpus = load_corpus()
        sp = corpus.speakers["english_male"]
        assert isinstance(sp, Speaker)
        assert sp.language == "en"
        assert sp.prompt_audio.endswith("english_male.wav")

    def test_corpus_texts_are_nonempty(self):
        corpus = load_corpus()
        assert len(corpus.texts) > 0
        for key, text in corpus.texts.items():
            assert isinstance(text, str)
            assert len(text.strip()) > 0, f"text '{key}' is empty"

    def test_corpus_cases_reference_valid_keys(self):
        corpus = load_corpus()
        for case in corpus.cases:
            assert case.speaker.name in corpus.speakers
            assert isinstance(case, EvalCase)
            assert case.text_mode in ("streaming", "non_streaming")

    def test_corpus_streaming_cases_have_rates(self):
        corpus = load_corpus()
        for case in corpus.cases:
            if case.is_streaming:
                assert case.speaking_rate is not None
                assert 1.0 <= case.speaking_rate <= 7.0

    def test_corpus_non_streaming_cases_have_no_rate(self):
        corpus = load_corpus()
        for case in corpus.cases:
            if not case.is_streaming:
                assert case.speaking_rate is None

    def test_golden_subset_ids_exist(self):
        corpus = load_corpus()
        case_ids = {c.id for c in corpus.cases}
        for gid in corpus.golden_subset:
            assert gid in case_ids, f"golden_subset id '{gid}' not in cases"

    def test_golden_cases_returns_correct_entries(self):
        corpus = load_corpus()
        golden = corpus.golden_cases()
        assert len(golden) == len(corpus.golden_subset)
        golden_ids = {c.id for c in golden}
        assert golden_ids == set(corpus.golden_subset)

    def test_rate_levels_cover_full_range(self):
        corpus = load_corpus()
        assert corpus.rate_levels == [1, 2, 3, 4, 5, 6, 7]

    def test_speaking_rate_iterator(self):
        corpus = load_corpus()
        streaming = [c for c in corpus.cases if c.is_streaming][0]
        it = streaming.speaking_rate_iterator()
        assert it is not None
        # Should produce the same value indefinitely.
        vals = [next(it) for _ in range(5)]
        assert all(v == streaming.speaking_rate for v in vals)

    def test_non_streaming_rate_iterator_is_none(self):
        corpus = load_corpus()
        ns = [c for c in corpus.cases if not c.is_streaming][0]
        assert ns.speaking_rate_iterator() is None

    def test_corpus_covers_multiple_languages(self):
        corpus = load_corpus()
        langs = {c.speaker.language for c in corpus.cases}
        assert len(langs) >= 6

    def test_corpus_includes_edge_cases(self):
        corpus = load_corpus()
        edge_ids = {
            "EN-M-EDGE-NOPUNCT",
            "EN-F-EDGE-REPEAT",
            "EN-M-EDGE-TRAILING",
        }
        case_ids = {c.id for c in corpus.cases}
        assert edge_ids.issubset(case_ids)


# ---------------------------------------------------------------------------
# Golden capture (B003) — metadata-only path (no torch needed)
# ---------------------------------------------------------------------------


class TestGoldenCaptureMetadata:
    """Tests that exercise GoldenCapture using numpy-only fake tensors."""

    def _make_capture(self, store_arrays=False):
        cap = GoldenCapture(store_arrays=store_arrays)

        class FakeTensor:
            """Minimal stand-in that GoldenCapture.capture accepts."""

            def __init__(self, name):
                self._name = name

            def detach(self):
                return self

            def cpu(self):
                return self

            def is_floating_point(self):
                return True

            def numpy(self):
                return np.array([1.0, 2.0, 3.0], dtype=np.float32)

            @property
            def shape(self):
                return (3,)

            @property
            def dtype(self):
                return "torch.float32"

        return cap, FakeTensor

    def test_capture_records_probe(self):
        cap, FT = self._make_capture()
        cap.capture("test_probe", FT("a"))
        assert len(cap.probes) == 1
        p = cap.probes[0]
        assert p.name == "test_probe"
        assert p.shape == (3,)
        assert p.tensor_hash != ""

    def test_capture_is_a_callback(self):
        cap, FT = self._make_capture()
        cap("test_probe", FT("a"))
        assert len(cap.probes) == 1

    def test_capture_multiple_probes(self):
        cap, FT = self._make_capture()
        for i in range(5):
            cap.capture(f"probe_{i}", FT(str(i)))
        assert len(cap.probes) == 5
        names = [p.name for p in cap.probes]
        assert names == [f"probe_{i}" for i in range(5)]

    def test_frame_index_tracking(self):
        cap, FT = self._make_capture()
        cap.set_frame_index(0)
        cap.capture("f0", FT("a"))
        cap.set_frame_index(1)
        cap.capture("f1", FT("b"))
        assert cap.probes[0].frame_index == 0
        assert cap.probes[1].frame_index == 1

    def test_reset_clears_probes(self):
        cap, FT = self._make_capture()
        cap.capture("a", FT("a"))
        cap.reset()
        assert len(cap.probes) == 0

    def test_metadata_serialization(self):
        cap, FT = self._make_capture()
        cap.capture("x", FT("a"))
        meta = cap.metadata()
        assert len(meta) == 1
        assert meta[0]["name"] == "x"
        assert meta[0]["shape"] == [3]
        assert "hash" in meta[0]

    def test_save_manifest(self, tmp_path):
        cap, FT = self._make_capture(store_arrays=False)
        cap.capture("probe1", FT("a"))
        path = tmp_path / "golden"
        cap.save(path)
        manifest_path = path.with_suffix(".manifest.json")
        assert manifest_path.exists()
        with open(manifest_path) as f:
            data = json.load(f)
        assert data["num_probes"] == 1
        assert data["probes"][0]["name"] == "probe1"


class TestGoldenCompare:
    def test_compare_matching_traces(self, tmp_path):
        cap = GoldenCapture(store_arrays=True)

        class FT:
            def __init__(self, arr):
                self._arr = arr

            def detach(self):
                return self

            def cpu(self):
                return self

            def is_floating_point(self):
                return True

            def numpy(self):
                return self._arr.astype(np.float32)

            @property
            def shape(self):
                return self._arr.shape

            @property
            def dtype(self):
                return "torch.float32"

        arr1 = np.random.randn(4).astype(np.float32)
        arr2 = np.random.randn(4).astype(np.float32)
        cap.capture("a", FT(arr1))
        cap.capture("b", FT(arr2))

        ref_path = tmp_path / "ref"
        cap.save(ref_path)

        cap2 = GoldenCapture(store_arrays=True)
        cap2.capture("a", FT(arr1))
        cap2.capture("b", FT(arr2))

        result = compare_golden(ref_path, cap2)
        assert result["match"] is True
        assert result["num_compared"] == 2

    def test_compare_mismatching_traces(self, tmp_path):
        cap = GoldenCapture(store_arrays=True)

        class FT:
            def __init__(self, arr):
                self._arr = arr

            def detach(self):
                return self

            def cpu(self):
                return self

            def is_floating_point(self):
                return True

            def numpy(self):
                return self._arr.astype(np.float32)

            @property
            def shape(self):
                return self._arr.shape

            @property
            def dtype(self):
                return "torch.float32"

        arr1 = np.array([1.0, 2.0], dtype=np.float32)
        arr2 = np.array([3.0, 4.0], dtype=np.float32)
        cap.capture("a", FT(arr1))

        ref_path = tmp_path / "ref"
        cap.save(ref_path)

        cap2 = GoldenCapture(store_arrays=True)
        cap2.capture("a", FT(arr2))
        result = compare_golden(ref_path, cap2)
        assert result["match"] is False
        assert len(result["mismatches"]) == 1
        assert result["mismatches"][0]["name"] == "a"

    def test_compare_length_mismatch(self, tmp_path):
        cap = GoldenCapture(store_arrays=False)

        class FT:
            def __init__(self, arr):
                self._arr = arr

            def detach(self):
                return self

            def cpu(self):
                return self

            def is_floating_point(self):
                return True

            def numpy(self):
                return self._arr.astype(np.float32)

            @property
            def shape(self):
                return (2,)

            @property
            def dtype(self):
                return "torch.float32"

        cap.capture("a", FT(np.array([1.0, 2.0])))
        cap.capture("b", FT(np.array([3.0, 4.0])))
        ref_path = tmp_path / "ref"
        cap.save(ref_path)

        cap2 = GoldenCapture(store_arrays=False)
        cap2.capture("a", FT(np.array([1.0, 2.0])))
        result = compare_golden(ref_path, cap2)
        assert result["match"] is False
        assert result["num_reference"] == 2
        assert result["num_candidate"] == 1

    def test_compare_rejects_probe_identity_mismatch(self, tmp_path):
        cap = GoldenCapture(store_arrays=False)

        class FT:
            def detach(self): return self
            def cpu(self): return self
            def is_floating_point(self): return True
            def numpy(self): return np.array([1.0], dtype=np.float32)
            @property
            def shape(self): return (1,)
            @property
            def dtype(self): return "torch.float32"

        cap.capture("semantic", FT())
        ref_path = tmp_path / "ref"
        cap.save(ref_path)
        candidate = GoldenCapture(store_arrays=False)
        candidate.capture("acoustic", FT())
        result = compare_golden(ref_path, candidate)
        assert result["match"] is False
        assert result["mismatches"][0]["identity_matches"] is False
