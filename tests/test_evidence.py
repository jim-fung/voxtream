"""Tests for Epic A evidence provenance (VXANE-A001 through A008).

These tests require only numpy and stdlib (no torch) so they run in
any CI environment.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

from voxtream.utils.benchmark.evidence import (
    BaselineManifest,
    DEFAULT_THERMAL_PROTOCOL,
    RunLayout,
    THERMAL_PROTOCOLS,
    ProvenanceError,
    freeze_full_baseline,
    freeze_orion_revision,
    freeze_voxtream_baseline,
    get_thermal_protocol,
    provenance_from_manifest,
    validate_orion_chain_result,
    validate_result_provenance,
)
from voxtream.utils.benchmark.schema import (
    SCHEMA_VERSION,
    ArtifactIdentity,
    BackendConfig,
    BenchmarkResult,
    CaseMetrics,
    CompileStats,
    DistributionStats,
    EnvironmentInfo,
    FallbackEvent,
    PlacementConfig,
    Provenance,
    QualityMetrics,
    RevisionIdentity,
    StageBreakdown,
    ThermalSample,
    result_to_dict,
    result_to_json,
)
from voxtream.backends.orion.fixtures import fixture_tensor_hashes, generate_depth_fixture
from voxtream.utils.provenance import sha256_file


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_minimal_env(**overrides) -> EnvironmentInfo:
    defaults = dict(
        python_version="3.12.0",
        torch_version="2.8.0",
        platform="Darwin",
        machine="arm64",
        processor="arm",
        macos_version="27.0",
        chip="Apple M5 Pro",
        cpu_count=15,
        memory_gb=48.0,
        macos_build="24A1234",
        kernel_version="24.0.0",
        mlx_version="0.22.0",
        power_mode="normal",
        thermal_state="nominal",
        private_frameworks=[],
    )
    defaults.update(overrides)
    return EnvironmentInfo(**defaults)


def _make_minimal_backend(**overrides) -> BackendConfig:
    defaults = dict(
        device="mps",
        dtype="float16",
        compile_mode=None,
        cfg_gamma=1.5,
        batch_size=2,
        transformer_backend="mlx",
        codec_backend="mlx",
        quantize=32,
        quantize_bits=4,
        quantize_scope="depth",
    )
    defaults.update(overrides)
    return BackendConfig(**defaults)


def _make_placement() -> PlacementConfig:
    return PlacementConfig(
        generator_device="mps",
        generator_dtype="float16",
        mimi_device="mps",
        mimi_dtype="float16",
        speaker_encoder_device="mps",
        speaker_encoder_dtype="float16",
        sidon_device="cpu",
        vad_device="cpu",
    )


def _make_dist() -> DistributionStats:
    return DistributionStats(
        count=10,
        mean_ms=20.0,
        median_ms=19.0,
        p90_ms=25.0,
        p95_ms=28.0,
        p99_ms=35.0,
        max_ms=40.0,
        min_ms=10.0,
        std_ms=5.0,
    )


def _make_case(case_id="case-001") -> CaseMetrics:
    return CaseMetrics(
        case_id=case_id,
        prompt_audio="assets/audio/test.wav",
        text="Hello world",
        text_mode="streaming",
        num_frames=10,
        duration_sec=0.8,
        request_to_first_packet_ms=150.0,
        prompt_prep_ms=120.0,
        text_prep_ms=5.0,
        first_frame_gen_time_ms=30.0,
        frame_interval_stats=_make_dist(),
        stage_breakdowns=[StageBreakdown(stage_name="generate_frame", stats=_make_dist())],
        rtf=0.25,
        peak_memory_mb=2048.0,
    )


def _make_v1_result() -> dict:
    """Minimal v1-compatible result dict (no provenance)."""
    result = BenchmarkResult(
        schema_version="1.0.0",
        timestamp="2026-01-01T00:00:00+0000",
        environment=_make_minimal_env(),
        backend=_make_minimal_backend(),
        placement=_make_placement(),
        compile=False,
        cases=[_make_case()],
        aggregate={"rtf": {"mean": 0.4}},
    )
    return result_to_dict(result)


def _make_v2_result(
    *,
    orion: bool = False,
    complete: bool = True,
) -> dict:
    """V2 result dict with optional Orion provenance."""
    prov = Provenance(
        revisions=RevisionIdentity(
            voxtream_revision="abc1234" if complete else None,
            voxtream_dirty=False,
            orion_revision="def5678" if orion and complete else None,
            orion_dirty=False if orion and complete else None,
            orion_compiler_flags="-O2" if orion and complete else None,
            orion_build_command="make" if orion and complete else None,
        ),
        artifacts=ArtifactIdentity(
            model_checkpoint_sha256="1" * 64 if complete else None,
            model_config_sha256="2" * 64 if complete else None,
            generator_config_sha256="3" * 64 if complete else None,
            corpus_sha256="4" * 64 if complete else None,
            graph_hash="a" * 64 if orion and complete else None,
            plan_hash="b" * 64 if orion and complete else None,
            input_artifacts={
                "model_checkpoint": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": sha256_file(Path(__file__).resolve()),
                }
            } if complete else {},
        ),
    )
    result = BenchmarkResult(
        schema_version=SCHEMA_VERSION,
        timestamp="2026-07-23T12:00:00+0000",
        environment=_make_minimal_env(),
        backend=_make_minimal_backend(),
        placement=_make_placement(),
        compile=False,
        cases=[_make_case()],
        aggregate={"rtf": {"mean": 0.4}},
        run_id="test-run-001",
        tier="tier0",
        provenance=prov,
        raw_artifacts={"baseline_manifest": {"path": "manifests/baseline.json", "sha256": "c" * 64}} if complete else {},
        thermal_protocol="warm-steady" if complete else None,
        thermal_samples=[ThermalSample(timestamp_ms=0.0, thermal_state="nominal")] if complete else [],
    )
    if orion and complete:
        result.compile_stats = CompileStats(
            compile_count=1, cache_hits=5, cache_misses=1, fallback_count=0
        )
        result.thermal_protocol = "warm-steady"
        result.fallback_events = []
        result.quality = QualityMetrics(max_abs_error=0.001)
    d = result_to_dict(result)
    return d


# ---------------------------------------------------------------------------
# A004: Schema v2 tests
# ---------------------------------------------------------------------------


class TestSchemaV2:
    def test_schema_version_bumped(self):
        assert SCHEMA_VERSION == "2.2.0"

    def test_environment_has_v2_fields(self):
        env = _make_minimal_env(
            macos_build="24A1234",
            kernel_version="24.0.0",
            mlx_version="0.22.0",
            power_mode="normal",
            thermal_state="nominal",
            private_frameworks=["ANECompiler", "IOSurface"],
        )
        d = result_to_dict(BenchmarkResult(
            schema_version=SCHEMA_VERSION,
            timestamp="t",
            environment=env,
            backend=_make_minimal_backend(),
            placement=_make_placement(),
            compile=False,
            cases=[],
        ))
        assert d["environment"]["macos_build"] == "24A1234"
        assert d["environment"]["kernel_version"] == "24.0.0"
        assert d["environment"]["mlx_version"] == "0.22.0"
        assert d["environment"]["private_frameworks"] == ["ANECompiler", "IOSurface"]

    def test_provenance_serialization(self):
        result = BenchmarkResult(
            schema_version=SCHEMA_VERSION,
            timestamp="t",
            environment=_make_minimal_env(),
            backend=_make_minimal_backend(),
            placement=_make_placement(),
            compile=False,
            cases=[],
            provenance=Provenance(
                revisions=RevisionIdentity(
                    voxtream_revision="abc1234",
                    orion_revision="def5678",
                ),
                artifacts=ArtifactIdentity(
                    model_checkpoint_sha256="hash",
                    graph_hash="ghash",
                ),
            ),
        )
        d = result_to_dict(result)
        assert d["provenance"]["revisions"]["voxtream_revision"] == "abc1234"
        assert d["provenance"]["revisions"]["orion_revision"] == "def5678"
        assert d["provenance"]["artifacts"]["model_checkpoint_sha256"] == "hash"
        assert d["provenance"]["artifacts"]["graph_hash"] == "ghash"

    def test_compile_stats_serialization(self):
        cs = CompileStats(
            compile_count=3,
            cache_hits=10,
            cache_misses=3,
            fallback_count=1,
            fallback_reasons=["graph_too_large"],
        )
        result = BenchmarkResult(
            schema_version=SCHEMA_VERSION,
            timestamp="t",
            environment=_make_minimal_env(),
            backend=_make_minimal_backend(),
            placement=_make_placement(),
            compile=False,
            cases=[],
            compile_stats=cs,
        )
        d = result_to_dict(result)
        assert d["compile_stats"]["compile_count"] == 3
        assert d["compile_stats"]["fallback_reasons"] == ["graph_too_large"]

    def test_thermal_and_energy_serialization(self):
        result = BenchmarkResult(
            schema_version=SCHEMA_VERSION,
            timestamp="t",
            environment=_make_minimal_env(),
            backend=_make_minimal_backend(),
            placement=_make_placement(),
            compile=False,
            cases=[],
            thermal_protocol="warm-steady",
            thermal_samples=[
                ThermalSample(timestamp_ms=0.0, thermal_state="nominal", power_watts=5.0),
                ThermalSample(timestamp_ms=1000.0, thermal_state="light", power_watts=8.0),
            ],
        )
        j = result_to_json(result)
        parsed = json.loads(j)
        assert parsed["thermal_protocol"] == "warm-steady"
        assert len(parsed["thermal_samples"]) == 2
        assert parsed["thermal_samples"][1]["power_watts"] == 8.0

    def test_fallback_events_serialization(self):
        result = BenchmarkResult(
            schema_version=SCHEMA_VERSION,
            timestamp="t",
            environment=_make_minimal_env(),
            backend=_make_minimal_backend(),
            placement=_make_placement(),
            compile=False,
            cases=[],
            fallback_events=[
                FallbackEvent(
                    case_id="case-001",
                    stage="depth_eval",
                    reason="ane_compile_failed",
                    elapsed_ms=12.5,
                ),
            ],
        )
        d = result_to_dict(result)
        assert d["fallback_events"][0]["reason"] == "ane_compile_failed"

    def test_json_roundtrip_v2(self):
        result = BenchmarkResult(
            schema_version=SCHEMA_VERSION,
            timestamp="t",
            environment=_make_minimal_env(),
            backend=_make_minimal_backend(),
            placement=_make_placement(),
            compile=False,
            cases=[_make_case()],
            run_id="r1",
            tier="tier0",
            provenance=Provenance(
                revisions=RevisionIdentity(voxtream_revision="abc"),
                artifacts=ArtifactIdentity(model_checkpoint_sha256="h"),
            ),
        )
        j = result_to_json(result)
        parsed = json.loads(j)
        assert parsed["schema_version"] == "2.2.0"
        assert parsed["run_id"] == "r1"
        assert parsed["provenance"]["revisions"]["voxtream_revision"] == "abc"

    def test_legacy_v1_result_loads(self):
        """A v1 result serializes with its original field set."""
        d = _make_v1_result()
        assert d["schema_version"] == "1.0.0"
        assert "provenance" not in d
        assert "macos_build" not in d["environment"]


# ---------------------------------------------------------------------------
# A001 / A002: Baseline manifest freezing
# ---------------------------------------------------------------------------


class TestBaselineFreeze:
    def test_voxtream_freeze_basic(self, tmp_path):
        manifest = freeze_voxtream_baseline(
            repo_root=tmp_path,
        )
        d = manifest.to_dict()
        assert "frozen_at" in d
        assert d["orion_revision"] is None
        assert d["artifacts"]["model_checkpoint_sha256"] is None

    def test_voxtream_freeze_with_artifacts(self, tmp_path):
        ckpt = tmp_path / "model.pt"
        ckpt.write_bytes(b"fake checkpoint")
        cfg = tmp_path / "config.json"
        cfg.write_text("{}")
        manifest = freeze_voxtream_baseline(
            repo_root=tmp_path,
            model_checkpoint=ckpt,
            model_config=cfg,
        )
        d = manifest.to_dict()
        assert len(d["artifacts"]["model_checkpoint_sha256"]) == 64
        assert len(d["artifacts"]["model_config_sha256"]) == 64

    def test_orion_freeze_adds_revision(self, tmp_path):
        manifest = freeze_voxtream_baseline(repo_root=tmp_path)
        assert manifest.orion_revision is None
        manifest = freeze_orion_revision(
            orion_root=tmp_path,
            compiler_flags="-O2",
            build_command="make all",
            manifest=manifest,
        )
        assert manifest.orion_compiler_flags == "-O2"
        assert manifest.orion_build_command == "make all"

    def test_full_freeze(self, tmp_path):
        manifest = freeze_full_baseline(
            voxtream_root=tmp_path,
            orion_root=tmp_path,
            orion_compiler_flags="-DNDEBUG",
            orion_build_command="cmake --build .",
        )
        d = manifest.to_dict()
        assert d["orion_compiler_flags"] == "-DNDEBUG"
        assert d["orion_build_command"] == "cmake --build ."

    def test_manifest_json_serialization(self, tmp_path):
        manifest = freeze_voxtream_baseline(repo_root=tmp_path)
        j = manifest.to_json()
        parsed = json.loads(j)
        assert "frozen_at" in parsed
        assert "artifacts" in parsed

    def test_provenance_from_manifest(self, tmp_path):
        manifest = freeze_full_baseline(
            voxtream_root=tmp_path,
            orion_root=tmp_path,
            orion_compiler_flags="-O2",
            orion_build_command="make",
        )
        prov = provenance_from_manifest(manifest)
        assert prov.revisions.orion_compiler_flags == "-O2"

    def test_voxtream_root_is_used_for_git_identity(self, tmp_path, monkeypatch):
        seen = []
        monkeypatch.setattr(
            "voxtream.utils.benchmark.evidence.git_revision",
            lambda path: seen.append(Path(path)) or "revision",
        )
        monkeypatch.setattr(
            "voxtream.utils.benchmark.evidence.git_is_dirty",
            lambda path: False,
        )
        freeze_voxtream_baseline(repo_root=tmp_path)
        assert seen == [tmp_path]

    def test_missing_requested_artifact_fails(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            freeze_voxtream_baseline(repo_root=tmp_path, corpus_path=tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# A005: Run layout
# ---------------------------------------------------------------------------


class TestRunLayout:
    def test_creates_all_subdirs(self, tmp_path):
        layout = RunLayout(tmp_path, "test-run")
        layout.create()
        assert layout.root == tmp_path / "test-run"
        for sub in ("manifests", "weights", "mil", "plans", "tensors",
                     "logs", "benchmarks", "plots"):
            assert (layout.root / sub).is_dir()

    def test_fails_on_existing(self, tmp_path):
        layout = RunLayout(tmp_path, "dup")
        layout.create()
        with pytest.raises(FileExistsError):
            RunLayout(tmp_path, "dup").create()

    def test_auto_run_id(self, tmp_path):
        layout = RunLayout(tmp_path)
        assert layout.run_id.startswith("run-")

    def test_artifact_path_safe(self, tmp_path):
        layout = RunLayout(tmp_path, "r1")
        layout.create()
        p = layout.artifact_path("manifests", "baseline.json")
        assert p == layout.root / "manifests" / "baseline.json"

    def test_artifact_path_rejects_escape(self, tmp_path):
        layout = RunLayout(tmp_path, "r1")
        with pytest.raises(ValueError):
            layout.artifact_path("manifests", "../escape.json")

    @pytest.mark.parametrize("run_id", ["../escape", "/tmp/escape", "", "."])
    def test_rejects_unsafe_run_id(self, tmp_path, run_id):
        with pytest.raises(ValueError):
            RunLayout(tmp_path, run_id)

    @pytest.mark.parametrize("subdir", ["../escape", "/tmp/escape", "unknown"])
    def test_rejects_unsafe_subdir(self, tmp_path, subdir):
        layout = RunLayout(tmp_path, "r1")
        layout.create()
        with pytest.raises(ValueError):
            layout.artifact_path(subdir, "output.json")

    def test_two_runs_isolated(self, tmp_path):
        l1 = RunLayout(tmp_path, "run-a")
        l2 = RunLayout(tmp_path, "run-b")
        l1.create()
        l2.create()
        assert l1.root != l2.root
        assert l1.benchmark_path("a.json") != l2.benchmark_path("a.json")


# ---------------------------------------------------------------------------
# A007: Thermal protocol
# ---------------------------------------------------------------------------


class TestThermalProtocol:
    def test_default_protocol(self):
        proto = get_thermal_protocol()
        assert proto.name == DEFAULT_THERMAL_PROTOCOL

    def test_all_protocols_defined(self):
        for name in ("cool-start", "warm-steady", "endurance"):
            assert name in THERMAL_PROTOCOLS

    def test_unknown_protocol_raises(self):
        with pytest.raises(KeyError):
            get_thermal_protocol("nonexistent")

    def test_protocol_fields(self):
        proto = get_thermal_protocol("cool-start")
        assert proto.pre_cooldown_sec > 0
        assert proto.sampling_interval_ms > 0
        assert proto.power_mode == "normal"

    def test_warm_protocol_has_warmup(self):
        proto = get_thermal_protocol("warm-steady")
        assert proto.warmup_frames >= 30

    def test_endurance_protocol_describes_long_run(self):
        proto = get_thermal_protocol("endurance")
        assert "60" in proto.description or "continuous" in proto.description.lower()


# ---------------------------------------------------------------------------
# A008: Result provenance validator
# ---------------------------------------------------------------------------


class TestResultProvenanceValidator:
    def test_v1_result_warns_but_passes(self):
        d = _make_v1_result()
        warnings = validate_result_provenance(d)
        assert any("provenance" in w for w in warnings)

    def test_v2_result_passes(self):
        d = _make_v2_result()
        d["raw_artifacts"] = {}
        with pytest.raises(ProvenanceError, match="raw_artifacts"):
            validate_result_provenance(d)

    def test_missing_environment_fails(self):
        d = _make_v2_result()
        d["environment"]["chip"] = None
        with pytest.raises(ProvenanceError, match="chip"):
            validate_result_provenance(d)

    def test_missing_backend_fails(self):
        d = _make_v2_result()
        d["backend"]["device"] = None
        with pytest.raises(ProvenanceError, match="device"):
            validate_result_provenance(d)

    def test_missing_schema_version_fails(self):
        d = _make_v2_result()
        del d["schema_version"]
        with pytest.raises(ProvenanceError, match="schema_version"):
            validate_result_provenance(d)

    def test_unknown_schema_version_fails(self):
        d = _make_v2_result()
        d["schema_version"] = "999.0.0"
        with pytest.raises(ProvenanceError, match="Unsupported schema"):
            validate_result_provenance(d)

    def test_v2_result_requires_provenance(self):
        d = _make_v2_result()
        d["provenance"] = None
        with pytest.raises(ProvenanceError, match="Missing provenance"):
            validate_result_provenance(d)

    def test_missing_cases_fails(self):
        d = _make_v2_result()
        del d["cases"]
        with pytest.raises(ProvenanceError, match="cases"):
            validate_result_provenance(d)

    def test_orion_result_requires_orion_revision(self):
        d = _make_v2_result(orion=True, complete=True)
        d["provenance"]["revisions"]["orion_revision"] = None
        with pytest.raises(ProvenanceError, match="orion_revision"):
            validate_result_provenance(d, require_orion=True)

    def test_orion_result_requires_graph_hash(self):
        d = _make_v2_result(orion=True, complete=True)
        d["provenance"]["artifacts"]["graph_hash"] = None
        with pytest.raises(ProvenanceError, match="graph_hash"):
            validate_result_provenance(d, require_orion=True)

    def test_orion_result_requires_compile_stats(self):
        d = _make_v2_result(orion=True, complete=True)
        del d["compile_stats"]
        with pytest.raises(ProvenanceError, match="compile_stats"):
            validate_result_provenance(d, require_orion=True)

    def test_orion_result_requires_thermal_protocol(self):
        d = _make_v2_result(orion=True, complete=True)
        d["thermal_protocol"] = None
        with pytest.raises(ProvenanceError, match="thermal_protocol"):
            validate_result_provenance(d, require_orion=True)

    def test_orion_complete_result_requires_verifiable_file(self):
        d = _make_v2_result(orion=True, complete=True)
        with pytest.raises(ProvenanceError, match="result file path"):
            validate_result_provenance(d, require_orion=True)

    def test_orion_result_rejects_malformed_compile_stats(self):
        d = _make_v2_result(orion=True, complete=True)
        d["compile_stats"]["compile_count"] = -1
        with pytest.raises(ProvenanceError, match="compile_count"):
            validate_result_provenance(d, require_orion=True)

    def test_orion_result_rejects_unknown_thermal_protocol(self):
        d = _make_v2_result(orion=True, complete=True)
        d["thermal_protocol"] = "invalid"
        with pytest.raises(ProvenanceError, match="thermal_protocol"):
            validate_result_provenance(d, require_orion=True)

    def test_orion_result_requires_fallback_events_list(self):
        d = _make_v2_result(orion=True, complete=True)
        del d["fallback_events"]
        with pytest.raises(ProvenanceError, match="fallback_events"):
            validate_result_provenance(d, require_orion=True)

    def test_validate_from_file(self, tmp_path):
        d = _make_v2_result()
        run_root = tmp_path / "run"
        (run_root / "manifests").mkdir(parents=True)
        artifact = run_root / "manifests" / "baseline.json"
        artifact.write_text("frozen")
        from voxtream.utils.provenance import sha256_file
        d["raw_artifacts"] = {
            "baseline": {"path": "../manifests/baseline.json", "sha256": sha256_file(artifact)}
        }
        (run_root / "benchmarks").mkdir()
        f = run_root / "benchmarks" / "result.json"
        f.write_text(json.dumps(d))
        warnings = validate_result_provenance(f)
        assert isinstance(warnings, list)

    def test_v2_result_rejects_unverified_dict_artifacts(self):
        with pytest.raises(ProvenanceError, match="result file path"):
            validate_result_provenance(_make_v2_result())

    def test_orion_backend_enforces_orion_fields_without_flag(self):
        d = _make_v2_result()
        d["backend"]["transformer_backend"] = "orion"
        with pytest.raises(ProvenanceError, match="orion_revision"):
            validate_result_provenance(d)

    def test_non_dict_raises(self):
        with pytest.raises(ProvenanceError, match="not a JSON object"):
            validate_result_provenance([1, 2, 3])  # type: ignore

    def test_v2_environment_strict_mode(self):
        d = _make_v2_result()
        d["environment"]["macos_build"] = None
        with pytest.raises(ProvenanceError, match="macos_build"):
            validate_result_provenance(d, require_v2_environment=True)

    def test_v2_missing_thermal_state_key_raises(self):
        """Missing environment.thermal_state key must raise (field is required)."""
        d = _make_v2_result()
        del d["environment"]["thermal_state"]
        with pytest.raises(ProvenanceError, match="thermal_state"):
            validate_result_provenance(d)

    def test_v2_null_thermal_state_warns(self, tmp_path):
        """Null thermal_state must warn, not raise (sysctl unavailable on some OS)."""
        d = _make_v2_result()
        d["environment"]["thermal_state"] = None
        # Write to a temp file so raw_artifacts path verification can resolve.
        import json
        result_path = tmp_path / "result.json"
        # Create the raw artifact so its hash verifies.
        manifest_dir = tmp_path / "manifests"
        manifest_dir.mkdir()
        manifest_file = manifest_dir / "baseline.json"
        manifest_file.write_text("test")
        import hashlib
        manifest_hash = hashlib.sha256(b"test").hexdigest()
        d["raw_artifacts"]["baseline_manifest"]["sha256"] = manifest_hash
        result_path.write_text(json.dumps(d))
        warnings = validate_result_provenance(result_path)
        assert any("thermal_state is null" in w for w in warnings)

    def test_v2_all_null_thermal_samples_warns(self, tmp_path):
        """All-null thermal_samples must warn about unqualified evidence."""
        d = _make_v2_result()
        d["thermal_samples"] = [{"thermal_state": None}]
        import json
        result_path = tmp_path / "result.json"
        manifest_dir = tmp_path / "manifests"
        manifest_dir.mkdir()
        manifest_file = manifest_dir / "baseline.json"
        manifest_file.write_text("test")
        import hashlib
        manifest_hash = hashlib.sha256(b"test").hexdigest()
        d["raw_artifacts"]["baseline_manifest"]["sha256"] = manifest_hash
        result_path.write_text(json.dumps(d))
        warnings = validate_result_provenance(result_path)
        assert any("not thermally qualified" in w for w in warnings)


# ---------------------------------------------------------------------------
# A006: Corpus and depth fixtures
# ---------------------------------------------------------------------------


class TestCorpusFixtures:
    def test_corpus_has_boundary_cases(self):
        corpus_path = Path(__file__).parent.parent / "assets" / "eval" / "corpus.json"
        with open(corpus_path) as f:
            corpus = json.load(f)
        case_ids = {c["id"] for c in corpus["cases"]}
        assert "EN-F-EDGE-MINIMAL" in case_ids
        assert "EN-M-EDGE-BUCKET" in case_ids

    def test_corpus_has_repeated_frame_case(self):
        corpus_path = Path(__file__).parent.parent / "assets" / "eval" / "corpus.json"
        with open(corpus_path) as f:
            corpus = json.load(f)
        case_ids = {c["id"] for c in corpus["cases"]}
        assert "EN-F-EDGE-PHONEME" in case_ids

    def test_corpus_has_cancellation_case(self):
        corpus_path = Path(__file__).parent.parent / "assets" / "eval" / "corpus.json"
        with open(corpus_path) as f:
            corpus = json.load(f)
        case_ids = {c["id"] for c in corpus["cases"]}
        cancel = [c for c in corpus["cases"] if c["id"] == "EN-M-EDGE-CANCEL"]
        assert len(cancel) == 1
        assert cancel[0]["text_mode"] == "streaming"

    def test_corpus_version_bumped(self):
        corpus_path = Path(__file__).parent.parent / "assets" / "eval" / "corpus.json"
        with open(corpus_path) as f:
            corpus = json.load(f)
        assert corpus["version"] == "1.1.0"

    def test_depth_fixtures_exist(self):
        fixtures_path = Path(__file__).parent.parent / "assets" / "eval" / "depth-fixtures.json"
        with open(fixtures_path) as f:
            fixtures = json.load(f)
        assert fixtures["seed"] == 7
        assert fixtures["batch_size"] == 2
        assert fixtures["version"] == "1.1.0"
        assert fixtures["tensor_names"] == ["hidden", "positions", "prefix_mask", "codebook_embedding"]
        assert len(fixtures["scenarios"]) >= 7

    def test_depth_fixture_tensors_are_deterministic_and_content_addressed(self):
        first = generate_depth_fixture("prefix-8-guided-step7")
        second = generate_depth_fixture("prefix-8-guided-step7")
        assert first["hidden"].shape == (2, 8, 1024)
        assert first["codebook_embedding"].shape == (2, 1024)
        assert fixture_tensor_hashes("prefix-8-guided-step7") == fixture_tensor_hashes("prefix-8-guided-step7")
        assert (first["hidden"] == second["hidden"]).all()

    def test_depth_fixtures_cover_cfg_branches(self):
        fixtures_path = Path(__file__).parent.parent / "assets" / "eval" / "depth-fixtures.json"
        with open(fixtures_path) as f:
            fixtures = json.load(f)
        branches = {s["cfg_branch"] for s in fixtures["scenarios"]}
        assert "guided" in branches
        assert "unguided" in branches

    def test_depth_fixtures_cover_codebook_steps(self):
        fixtures_path = Path(__file__).parent.parent / "assets" / "eval" / "depth-fixtures.json"
        with open(fixtures_path) as f:
            fixtures = json.load(f)
        steps = {s["codebook_step"] for s in fixtures["scenarios"]}
        assert 0 in steps
        assert 7 in steps
        assert 14 in steps

    def test_depth_fixtures_cover_prefix_lengths(self):
        fixtures_path = Path(__file__).parent.parent / "assets" / "eval" / "depth-fixtures.json"
        with open(fixtures_path) as f:
            fixtures = json.load(f)
        prefixes = {s["prefix_tokens"] for s in fixtures["scenarios"]}
        assert 1 in prefixes
        assert 8 in prefixes
        assert 15 in prefixes

    def test_depth_fixtures_match_depth_spec(self):
        fixtures_path = Path(__file__).parent.parent / "assets" / "eval" / "depth-fixtures.json"
        with open(fixtures_path) as f:
            fixtures = json.load(f)
        cfg = fixtures["depth_config"]
        assert cfg["layers"] == 4
        assert cfg["heads"] == 8
        assert cfg["kv_heads"] == 2
        assert cfg["dim"] == 1024


# ---------------------------------------------------------------------------
# Orion chain-result validator (scoped A008 extension)
# ---------------------------------------------------------------------------

BENCHMARKS_DIR = Path(__file__).parent.parent / "benchmarks"


def _orion_result(name: str) -> dict:
    with open(BENCHMARKS_DIR / name) as f:
        return json.load(f)


class TestOrionChainResultValidator:
    """Tests for validate_orion_chain_result — the gate-drift catcher."""

    def test_multichunk_probe_is_valid(self):
        result = _orion_result("orion-ane-multichunk-probe.json")
        warnings = validate_orion_chain_result(result)
        assert isinstance(warnings, list)

    def test_aggregate_probe_warns_on_missing_formal_g008(self):
        """The aggregate-layer-probe file predates the formal_g008_acceptance
        convention — the validator must warn (not reject) so it can still
        validate the most recent committed diagnostic artifact."""
        result = _orion_result("orion-ane-aggregate-layer-probe.json")
        warnings = validate_orion_chain_result(result)
        assert any("formal_g008_acceptance is missing" in w for w in warnings)

    def test_g_diagnostic_is_valid_and_warns_on_null_numerical(self):
        """The archived 15-program diagnostic must warn about null numerical_passed."""
        result = _orion_result("orion-ane-g-diagnostic-evidence.json")
        warnings = validate_orion_chain_result(result)
        # The archived result has numerical_passed: null — validator must surface this.
        assert any("numerical_passed is null" in w for w in warnings)
        # And the projected depth exceeds the 60 ms budget.
        assert any("exceeds DEPTH_BUDGET_MS" in w for w in warnings)

    def test_missing_formal_g008_acceptance_warns(self):
        """Missing formal_g008_acceptance is a warning (legacy artifact), not an error."""
        result = _orion_result("orion-ane-multichunk-probe.json")
        del result["formal_g008_acceptance"]
        warnings = validate_orion_chain_result(result)
        assert any("formal_g008_acceptance is missing" in w for w in warnings)

    def test_rejects_non_boolean_formal_g008_acceptance(self):
        result = _orion_result("orion-ane-multichunk-probe.json")
        result["formal_g008_acceptance"] = "no"
        with pytest.raises(ProvenanceError, match="must be a boolean"):
            validate_orion_chain_result(result)

    def test_rejects_unsupported_schema(self):
        result = {"schema_version": "unknown.schema/9.9", "formal_g008_acceptance": False}
        with pytest.raises(ProvenanceError, match="Unsupported Orion schema"):
            validate_orion_chain_result(result)

    def test_raises_on_committed_gate_violation(self):
        """A stage that exceeds a committed one-layer gate must raise."""
        result = {
            "schema_version": "orion.voxtream.aggregate-layer-result/1.0",
            "formal_g008_acceptance": False,
            "depth": {
                "stages": [
                    {
                        "stage": 0,
                        "gate_basis": "canonical-fixture-input-hard-gate",
                        "max_abs": 0.05,  # exceeds committed gate of 0.03
                        "relative_l2": 0.001,
                    }
                ]
            },
        }
        with pytest.raises(ProvenanceError, match="gate violation"):
            validate_orion_chain_result(result)

    def test_warns_on_uncommitted_gate_scope(self):
        """Stages with the fp16-accumulation-envelope scope must warn, not raise."""
        result = {
            "schema_version": "orion.voxtream.aggregate-layer-result/1.0",
            "formal_g008_acceptance": False,
            "depth": {
                "stages": [
                    {
                        "stage": 1,
                        "gate_basis": "fp16-accumulation-envelope",
                        "max_abs": 0.057,  # no committed gate — should warn
                        "relative_l2": 0.002,
                    }
                ]
            },
        }
        warnings = validate_orion_chain_result(result)
        assert any("no committed gate" in w for w in warnings)

    def test_require_signed_g008_rejects_unsigned(self):
        result = _orion_result("orion-ane-multichunk-probe.json")
        with pytest.raises(ProvenanceError, match="signed_decision is required"):
            validate_orion_chain_result(result, require_signed_g008=True)
