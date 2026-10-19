"""Tests for the PlaybackBuffer ring buffer and telemetry."""

import threading
import time

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.playback import PlaybackBuffer, PlaybackTelemetry


class TestPlaybackBufferBasics:
    def test_push_before_prefill(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=240)
        frame = np.ones(1920, dtype=np.float32)  # 80ms at 24kHz
        buf.push(frame)
        assert not buf.started
        assert buf.buffered_samples == 1920

    def test_prefill_starts_playback(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=240)
        # 240ms = 5760 samples; push 3 frames of 1920 each
        for _ in range(3):
            buf.push(np.ones(1920, dtype=np.float32))
        assert buf.started
        assert buf.buffered_samples == 5760

    def test_push_empty_ignored(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        buf.push(np.array([], dtype=np.float32))
        assert buf.telemetry().total_frames_pushed == 0

    def test_buffered_ms(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        buf.push(np.ones(2400, dtype=np.float32))
        assert abs(buf.buffered_ms - 100.0) < 0.1


class TestPlaybackBufferPull:
    def test_pull_returns_silence_before_start(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=240)
        buf.push(np.ones(1920, dtype=np.float32))  # not enough for prefill
        out = buf.pull(100)
        assert out.dtype == np.float32
        assert np.all(out == 0.0)

    def test_pull_exact_amount(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        buf.push(np.ones(100, dtype=np.float32) * 0.5)
        out = buf.pull(100)
        assert np.allclose(out, 0.5)
        assert buf.buffered_samples == 0

    def test_pull_splits_across_chunks(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        buf.push(np.ones(60, dtype=np.float32) * 0.1)
        buf.push(np.ones(60, dtype=np.float32) * 0.2)
        out = buf.pull(100)
        assert out.size == 100
        assert np.allclose(out[:60], 0.1)
        assert np.allclose(out[60:], 0.2)

    def test_pull_more_than_buffered_underrun(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        buf.push(np.ones(50, dtype=np.float32) * 0.5)
        out = buf.pull(100)
        assert out.size == 100
        assert np.allclose(out[:50], 0.5)
        assert np.allclose(out[50:], 0.0)
        tel = buf.telemetry()
        assert tel.underruns == 1
        assert tel.underrun_samples == 50

    def test_pull_multiple_times(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        buf.push(np.arange(100, dtype=np.float32))
        a = buf.pull(30)
        b = buf.pull(30)
        c = buf.pull(40)
        assert np.allclose(a, np.arange(30))
        assert np.allclose(b, np.arange(30, 60))
        assert np.allclose(c, np.arange(60, 100))


class TestPlaybackBufferOverflow:
    def test_overflow_drops_oldest(self):
        buf = PlaybackBuffer(
            sample_rate=24000, prefill_ms=0, max_buffer_ms=100
        )
        # max = 2400 samples. Push 2 frames of 1920 = 3840 total
        buf.push(np.ones(1920, dtype=np.float32))
        buf.push(np.ones(1920, dtype=np.float32))
        tel = buf.telemetry()
        assert tel.overflows >= 1
        assert buf.buffered_samples <= 2400


class TestPlaybackBufferEOS:
    def test_eos_starts_short_buffer_below_prefill(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=240)
        buf.push(np.ones(1920, dtype=np.float32))
        assert not buf.started
        buf.signal_eos()
        assert buf.started
        assert np.allclose(buf.pull(1920), 1.0)
        assert buf.drained

    def test_drained_after_eos_and_pull(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        buf.push(np.ones(100, dtype=np.float32))
        assert not buf.drained
        buf.signal_eos()
        assert not buf.drained  # still has data
        buf.pull(100)
        assert buf.drained

    def test_eos_flag(self):
        buf = PlaybackBuffer(sample_rate=24000)
        assert not buf.eos
        buf.signal_eos()
        assert buf.eos


class TestPlaybackBufferTelemetry:
    def test_telemetry_is_a_snapshot(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        buf.push(np.ones(100, dtype=np.float32))
        first = buf.telemetry()
        buf.push(np.ones(100, dtype=np.float32))
        assert first.total_frames_pushed == 1
        assert buf.telemetry().total_frames_pushed == 2

    def test_telemetry_counts(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0)
        for i in range(5):
            buf.push(np.ones(1920, dtype=np.float32) * 0.5)
        for _ in range(10):
            buf.pull(960)
        tel = buf.telemetry()
        assert tel.total_frames_pushed == 5
        assert tel.total_samples_pushed == 9600
        assert tel.total_frames_pulled == 10
        assert tel.total_samples_pulled == 9600
        assert tel.started

    def test_peak_buffered(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0, max_buffer_ms=0)
        buf.push(np.ones(1000, dtype=np.float32))
        buf.push(np.ones(1000, dtype=np.float32))
        tel = buf.telemetry()
        assert tel.max_buffered_samples == 2000

    def test_min_buffered_after_start(self):
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0, max_buffer_ms=0)
        buf.push(np.ones(1000, dtype=np.float32))
        buf.pull(800)  # leaves 200
        buf.pull(200)  # leaves 0 — underrun territory
        tel = buf.telemetry()
        assert tel.min_buffered_after_start == 0

    def test_underrun_rate(self):
        tel = PlaybackTelemetry(
            total_frames_pulled=100,
            underruns=5,
            sample_rate=24000,
        )
        assert abs(tel.underrun_rate - 0.05) < 0.001


class TestPlaybackBufferThreadSafety:
    def test_concurrent_push_pull(self):
        """Stress test: one thread pushes, another pulls."""
        buf = PlaybackBuffer(sample_rate=24000, prefill_ms=0, max_buffer_ms=0)
        errors = []

        def pusher():
            try:
                for _ in range(500):
                    buf.push(np.ones(480, dtype=np.float32) * 0.5)
                    time.sleep(0.0001)
            except Exception as e:
                errors.append(e)

        def puller():
            try:
                for _ in range(300):
                    buf.pull(800)
                    time.sleep(0.0002)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=pusher)
        t2 = threading.Thread(target=puller)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert not errors, f"Errors during concurrent access: {errors}"


class TestPlaybackBufferBounds:
    def test_oversized_chunk_keeps_newest_tail(self):
        buf = PlaybackBuffer(sample_rate=1000, prefill_ms=0, max_buffer_ms=10)
        buf.push(np.arange(100, dtype=np.float32))
        assert buf.buffered_samples == 10
        assert np.array_equal(buf.pull(10), np.arange(90, 100, dtype=np.float32))

    def test_overflow_evicts_partially_consumed_chunk(self):
        buf = PlaybackBuffer(sample_rate=1000, prefill_ms=0, max_buffer_ms=10)
        buf.push(np.arange(10, dtype=np.float32))
        assert np.array_equal(buf.pull(4), np.arange(4, dtype=np.float32))
        buf.push(np.arange(10, 20, dtype=np.float32))
        assert buf.buffered_samples == 10
        assert np.array_equal(buf.pull(10), np.arange(10, 20, dtype=np.float32))
