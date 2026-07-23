"""Tests for the benchmark profiler, stats, and schema modules.

These tests require only numpy (no torch) so they run in any CI environment.
"""

import json
import time

import numpy as np

from voxtream.utils.benchmark.profiler import FrameProfiler
from voxtream.utils.benchmark.schema import (
    SCHEMA_VERSION,
    BackendConfig,
    BenchmarkResult,
    CaseMetrics,
    DistributionStats,
    EnvironmentInfo,
    PlacementConfig,
    StageBreakdown,
    result_to_dict,
    result_to_json,
)
from voxtream.utils.benchmark.stats import (
    aggregate_stats,
    distribution_stats_ms,
    distribution_stats_ns,
)


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------

class TestFrameProfiler:
    def test_request_marks(self):
        p = FrameProfiler()
        p.mark_request_start()
        time.sleep(0.001)
        p.mark_request_end()
        assert p.request_start_ns > 0
        assert p.end_ns > p.request_start_ns
        assert p.total_request_ns > 0

    def test_first_frame_mark_only_once(self):
        p = FrameProfiler()
        first = 0
        second = 0
        p.mark_first_frame()
        first = p.first_frame_ns
        p.mark_first_frame()
        second = p.first_frame_ns
        assert first == second
        assert first is not None

    def test_begin_end_frame(self):
        p = FrameProfiler()
        p.begin_frame(0)
        time.sleep(0.001)
        p.end_frame()
        assert len(p.frame_timings) == 1
        assert p.frame_timings[0].index == 0
        assert p.frame_timings[0].total_ns > 0

    def test_stage_within_frame(self):
        p = FrameProfiler()
        p.begin_frame(0)
        with p.stage("generate_frame"):
            time.sleep(0.001)
        p.end_frame()
        assert "generate_frame" in p.frame_timings[0].stages
        assert p.frame_timings[0].stages["generate_frame"] > 0

    def test_request_stage_prompt_prep(self):
        p = FrameProfiler()
        with p.request_stage("prompt_prep"):
            time.sleep(0.001)
        assert p.prompt_prep_ns > 0
        assert p.text_prep_ns == 0

    def test_multiple_frames_and_stages(self):
        p = FrameProfiler()
        for i in range(5):
            p.begin_frame(i)
            with p.stage("generate_frame"):
                time.sleep(0.0005)
            with p.stage("mimi_decode"):
                time.sleep(0.0005)
            p.end_frame()
        assert len(p.frame_timings) == 5
        assert p.all_stage_names() == ["generate_frame", "mimi_decode"]
        assert len(p.stage_samples_ns("generate_frame")) == 5
        totals = p.frame_totals_ns()
        assert len(totals) == 5
        assert all(t > 0 for t in totals)

    def test_reset(self):
        p = FrameProfiler()
        p.begin_frame(0)
        p.end_frame()
        p.mark_request_start()
        p.reset()
        assert len(p.frame_timings) == 0
        assert p.request_start_ns == 0
        assert p.first_frame_ns is None

    def test_request_to_first_packet(self):
        p = FrameProfiler()
        p.mark_request_start()
        time.sleep(0.002)
        p.mark_first_frame()
        assert p.request_to_first_packet_ns > 1_000_000  # > 1ms

    def test_num_frames_property(self):
        p = FrameProfiler()
        assert p.num_frames == 0
        p.begin_frame(0)
        p.end_frame()
        assert p.num_frames == 1


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

class TestDistributionStats:
    def test_empty(self):
        stats = distribution_stats_ns([])
        assert stats.count == 0
        assert stats.mean_ms == 0.0

    def test_single_sample(self):
        stats = distribution_stats_ns([1_000_000])  # 1ms
        assert stats.count == 1
        assert abs(stats.mean_ms - 1.0) < 0.001
        assert abs(stats.median_ms - 1.0) < 0.001
        assert abs(stats.max_ms - 1.0) < 0.001

    def test_distribution(self):
        # 100 samples from 0.1ms to 10ms
        samples_ns = [i * 100_000 for i in range(1, 101)]
        stats = distribution_stats_ns(samples_ns)
        assert stats.count == 100
        assert stats.min_ms < stats.median_ms < stats.p90_ms
        assert stats.p90_ms <= stats.p95_ms <= stats.p99_ms <= stats.max_ms
        assert stats.std_ms > 0

    def test_from_ms(self):
        stats = distribution_stats_ms([1.0, 2.0, 3.0])
        assert stats.count == 3
        assert abs(stats.mean_ms - 2.0) < 0.01

    def test_aggregate(self):
        s1 = distribution_stats_ms([1.0, 2.0, 3.0])
        s2 = distribution_stats_ms([2.0, 4.0, 6.0])
        agg = aggregate_stats([s1, s2])
        assert agg.count == 6
        assert agg.max_ms == 6.0
        assert agg.min_ms == 1.0


# ---------------------------------------------------------------------------
# Schema serialization
# ---------------------------------------------------------------------------

class TestSchemaSerialization:
    def _make_result(self) -> BenchmarkResult:
        env = EnvironmentInfo(
            python_version="3.12.0",
            torch_version="2.5.0",
            platform="Darwin",
            machine="arm64",
            processor="arm",
            macos_version="15.2.0",
            chip="Apple M5 Pro",
            cpu_count=14,
            memory_gb=48.0,
        )
        backend = BackendConfig(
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
        placement = PlacementConfig(
            generator_device="mps",
            generator_dtype="float16",
            mimi_device="mps",
            mimi_dtype="float16",
            speaker_encoder_device="mps",
            speaker_encoder_dtype="float16",
            sidon_device="cpu",
            vad_device="cpu",
        )
        dist = DistributionStats(
            count=100,
            mean_ms=20.0,
            median_ms=19.0,
            p90_ms=25.0,
            p95_ms=28.0,
            p99_ms=35.0,
            max_ms=40.0,
            min_ms=10.0,
            std_ms=5.0,
        )
        case = CaseMetrics(
            case_id="case-001",
            prompt_audio="assets/audio/english_male.wav",
            text="Hello world",
            text_mode="streaming",
            num_frames=100,
            duration_sec=8.0,
            request_to_first_packet_ms=150.0,
            prompt_prep_ms=120.0,
            text_prep_ms=5.0,
            first_frame_gen_time_ms=30.0,
            frame_interval_stats=dist,
            stage_breakdowns=[
                StageBreakdown(stage_name="generate_frame", stats=dist),
            ],
            rtf=0.25,
            peak_memory_mb=2048.0,
        )
        return BenchmarkResult(
            schema_version=SCHEMA_VERSION,
            timestamp="2025-01-01T00:00:00+0000",
            environment=env,
            backend=backend,
            placement=placement,
            compile=False,
            cases=[case],
            aggregate={"fpl_ms": {"mean": 150.0}},
        )

    def test_to_dict(self):
        result = self._make_result()
        d = result_to_dict(result)
        assert d["schema_version"] == SCHEMA_VERSION
        assert d["backend"]["device"] == "mps"
        assert d["backend"]["quantize_scope"] == "depth"
        assert len(d["cases"]) == 1
        assert d["cases"][0]["stage_breakdowns"][0]["stage_name"] == "generate_frame"

    def test_to_json_roundtrip(self):
        result = self._make_result()
        j = result_to_json(result)
        parsed = json.loads(j)
        assert parsed["schema_version"] == SCHEMA_VERSION
        assert parsed["cases"][0]["rtf"] == 0.25

    def test_json_has_no_dataclass_objects(self):
        result = self._make_result()
        j = result_to_json(result)
        # Ensure it's valid JSON (no repr of dataclass objects)
        parsed = json.loads(j)
        assert isinstance(parsed, dict)
