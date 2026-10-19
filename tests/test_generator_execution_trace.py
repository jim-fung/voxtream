"""Focused SpeechGenerator execution-trace lifecycle tests."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


pytestmark = pytest.mark.unit
import torch

from voxtream.execution_trace import ExecutionTraceCollector, validate_execution_trace
from voxtream.generator import SpeechGenerator


class _StreamingContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


class _FakeMimi:
    def streaming(self, batch_size=1):
        return _StreamingContext()

    def reset_streaming(self):
        pass


class _FakeModel:
    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call

    def reset_caches(self):
        pass

    def spk_emb_proj(self, value):
        return value

    def reorder_phone_emb(self, value, *_args):
        return value

    def generate_frame(self, **kwargs):
        call = self.calls
        self.calls += 1
        if self.fail_on_call == call:
            raise RuntimeError("model failure")
        tokens = [call] + list(range(1, 16))
        return (
            torch.tensor([tokens], dtype=torch.long),
            torch.tensor(0),
            kwargs["cur_spk_rate_cnt"],
        )


def _generator(*, fail_on_call: int | None = None) -> SpeechGenerator:
    with open(Path(__file__).parents[1] / "configs" / "generator.json") as handle:
        config = SimpleNamespace(**json.load(handle))
    config.max_audio_length_ms = 240
    config.audio_delay_frames = 1
    config.reset_streaming_state = False

    generator = SpeechGenerator.__new__(SpeechGenerator)
    generator.config = config
    generator.model = _FakeModel(fail_on_call=fail_on_call)
    generator.transformer_backend = "torch"
    generator.requested_depth_backend = "default"
    generator.depth_backend_selected = "torch"
    generator.depth_backend_capability = None
    generator.depth_backend_selection = None
    generator.ctx = SimpleNamespace(
        device="cpu",
        dtype=torch.float32,
        prompt_kwargs=lambda **_kwargs: {},
    )
    generator._prompt_cache_enabled = False
    generator._prompt_cache = {}
    generator._autocast_ctx = nullcontext()
    generator._mimi_streaming_started = False
    generator._mimi_stream_ctx = None
    generator.mimi = _FakeMimi()
    generator.spk_rate_config = None
    generator.logger = SimpleNamespace()
    return generator


def _patch_runtime():
    prompt = (
        torch.zeros(1, 16, 1, dtype=torch.long),
        torch.zeros(1),
        torch.zeros(1, 1, dtype=torch.long),
        torch.zeros(1, 1, 1, dtype=torch.long),
        [],
    )
    text = (
        torch.zeros(1, 10, dtype=torch.long),
        torch.zeros(1, 10, 2),
        10,
    )
    state = SimpleNamespace(
        cur_spk_rate_cnt=torch.tensor(0),
        spk_rate_window_frames=1,
        spk_rate_history=[],
        cfg_gamma=1.0,
        spk_rate_weight=0.0,
        target_spk_rate_cnt=torch.tensor(0),
    )
    return (
        patch("voxtream.generator.prepare_prompt", return_value=prompt),
        patch("voxtream.generator.prepare_non_streaming_text", return_value=text),
        patch("voxtream.generator.SpeakingRateRuntimeState", return_value=state),
        patch(
            "voxtream.generator.init_current_duration_state",
            return_value=(torch.tensor(0), 1, []),
        ),
        patch(
            "voxtream.generator.update_speaking_rate_params",
            side_effect=lambda **kwargs: kwargs["state"],
        ),
        patch(
            "voxtream.generator.update_speaking_rate_history",
            side_effect=lambda runtime, _pred: runtime,
        ),
        patch(
            "voxtream.generator.decode_audio_frame",
            return_value=(np.zeros(4, dtype=np.float32), torch.tensor(0)),
        ),
        patch(
            "voxtream.generator.update_indices_and_tokens",
            side_effect=lambda **kwargs: (kwargs["frame"], kwargs["frame_state"]),
        ),
        patch(
            "voxtream.generator.progress_metadata",
            return_value={"progress": True},
        ),
    )


class _Patches:
    def __enter__(self):
        self.patches = _patch_runtime()
        for item in self.patches:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self.patches):
            item.stop()


def test_tuple_shapes_unchanged_and_delayed_frames_recorded():
    generator = _generator()
    collector = ExecutionTraceCollector()
    with _Patches():
        output = list(
            generator.generate_stream(
                prompt_audio_path=Path("unused.wav"),
                text="hello",
                execution_trace=collector,
            )
        )
    assert output and all(len(item) == 2 for item in output)
    trace = collector.snapshot()
    assert trace.request_status == "completed"
    assert len(trace.frame_completions) == 3
    assert [frame.delayed_by_codec for frame in trace.frame_completions] == [
        True,
        False,
        False,
    ]
    assert [emission.model_frame_index for emission in trace.frame_emissions] == [1, 2]
    expected = hashlib.sha256(
        np.asarray(range(1, 16), dtype=np.dtype("<i4")).tobytes()
    ).hexdigest()
    assert {frame.depth_tokens_sha256 for frame in trace.frame_completions} == {
        expected
    }
    assert validate_execution_trace(trace).passed


def test_selection_time_orion_unavailable_records_per_frame_recovery():
    generator = _generator()
    generator.transformer_backend = "torch"
    generator.requested_depth_backend = "orion"
    generator.depth_backend_selected = "mlx"
    generator.depth_backend_selection = SimpleNamespace(adapter=None)
    generator.depth_backend_capability = SimpleNamespace(
        available=False,
        failed_gate="orion_binary",
        detail="Orion binary unavailable",
        checked_gates=(),
        orion_revision=None,
    )
    collector = ExecutionTraceCollector()
    with _Patches():
        list(
            generator.generate_stream(
                prompt_audio_path=Path("unused.wav"),
                text="hello",
                execution_trace=collector,
            )
        )
    trace = collector.snapshot()
    assert all(frame.requested_backend == "orion" for frame in trace.frame_completions)
    assert all(frame.attempt_count == 0 for frame in trace.frame_completions)
    assert all(frame.attempted_backend is None for frame in trace.frame_completions)
    assert all(frame.actual_backend == "mlx" for frame in trace.frame_completions)
    assert all(frame.attempt_outcome == "not-attempted" for frame in trace.frame_completions)
    assert all(frame.transaction_outcome == "not-started" for frame in trace.frame_completions)
    assert all(
        frame.fallback_reason == "capability-probe-failed:orion_binary"
        for frame in trace.frame_completions
    )


def test_progress_tuple_shape_remains_three():
    generator = _generator()
    collector = ExecutionTraceCollector()
    with _Patches():
        output = list(
            generator.generate_stream(
                prompt_audio_path=Path("unused.wav"),
                text="hello",
                return_progress=True,
                execution_trace=collector,
            )
        )
    assert output and all(len(item) == 3 for item in output)
    assert all(item[2] == {"progress": True} for item in output)


def test_early_close_finalizes_honestly_after_ready_to_yield_emission():
    generator = _generator()
    collector = ExecutionTraceCollector()
    with _Patches():
        stream = generator.generate_stream(
            prompt_audio_path=Path("unused.wav"),
            text="hello",
            execution_trace=collector,
        )
        first = next(stream)
        assert len(first) == 2
        stream.close()
    trace = collector.snapshot()
    assert trace.request_status == "early-close"
    assert len(trace.frame_completions) == 2
    assert len(trace.frame_emissions) == 1
    assert trace.frame_emissions[0].model_frame_index == 1


def test_exception_after_one_completion_preserves_completion_and_finalizes():
    generator = _generator(fail_on_call=1)
    collector = ExecutionTraceCollector()
    with _Patches(), pytest.raises(RuntimeError, match="model failure"):
        list(
            generator.generate_stream(
                prompt_audio_path=Path("unused.wav"),
                text="hello",
                execution_trace=collector,
            )
        )
    trace = collector.snapshot()
    assert trace.request_status == "exception"
    assert trace.terminal_error_type == "RuntimeError"
    assert len(trace.frame_completions) == 1
    assert trace.frame_emissions == ()
    assert validate_execution_trace(trace).passed
