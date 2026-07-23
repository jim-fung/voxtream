"""Bounded audio playback ring buffer with prefill gating and underrun telemetry.

Designed for the VoXtream WebSocket client: the asyncio receive loop
pushes float32 frames into the buffer, while a ``sounddevice``
OutputStream callback pulls fixed-size blocks from it.  The buffer
absorbs network/generation jitter so temporary frame-arrival gaps do
not cause audio glitches.

Three VXRT tasks are addressed here:

* **E001** — bounded ring buffer decoupling producer and consumer rates.
* **E002** — startup prefill policy (wait for N ms of audio before
  starting playback).
* **E003** — underrun, overflow, and queue-depth telemetry.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

_SILENCE = np.float32(0.0)


@dataclass
class PlaybackTelemetry:
    """Snapshot of playback buffer statistics."""

    total_frames_pushed: int = 0
    total_frames_pulled: int = 0
    total_samples_pushed: int = 0
    total_samples_pulled: int = 0
    underruns: int = 0
    underrun_samples: int = 0
    overflows: int = 0
    max_buffered_samples: int = 0
    min_buffered_after_start: int = 0
    started: bool = False
    started_at_ns: int = 0
    eos: bool = False
    eos_at_ns: int = 0
    final_buffered_samples: int = 0
    prefill_samples: int = 0
    sample_rate: int = 0

    @property
    def buffered_ms_at_peak(self) -> float:
        return self.max_buffered_samples / self.sample_rate * 1000 if self.sample_rate else 0.0

    @property
    def underrun_rate(self) -> float:
        if self.total_frames_pulled == 0:
            return 0.0
        return self.underruns / self.total_frames_pulled

    def summary(self) -> str:
        return (
            f"pushed={self.total_frames_pushed} pulled={self.total_frames_pulled} "
            f"underruns={self.underruns} ({self.underrun_samples} samples) "
            f"peak_buf={self.buffered_ms_at_peak:.0f}ms"
        )


class PlaybackBuffer:
    """Thread-safe audio ring buffer.

    Parameters
    ----------
    sample_rate
        Output sample rate in Hz (e.g. 24000).
    prefill_ms
        How many milliseconds of audio must accumulate before playback
        starts. This absorbs first-packet jitter and initial scheduling
        latency. Default 240 ms (3 frames at 80 ms each).
    max_buffer_ms
        Optional upper bound on buffer size. If exceeded, the oldest
        audio is dropped (overflow) rather than growing unbounded.
        Default 5000 ms. Set to 0 for unbounded.
    """

    def __init__(
        self,
        sample_rate: int,
        prefill_ms: int = 240,
        max_buffer_ms: int = 5000,
    ) -> None:
        self.sample_rate = sample_rate
        self.prefill_samples = int(sample_rate * prefill_ms / 1000)
        self.max_buffer_samples = int(sample_rate * max_buffer_ms / 1000) if max_buffer_ms > 0 else 0

        self._chunks: deque[np.ndarray] = deque()
        self._remaining: np.ndarray = np.array([], dtype=np.float32)
        self._lock = threading.Lock()
        self._total_buffered: int = 0
        self._started: bool = False
        self._eos: bool = False

        # Telemetry
        self._tel = PlaybackTelemetry(
            prefill_samples=self.prefill_samples,
            sample_rate=sample_rate,
        )
        self._min_after_start: int | None = None

    # ------------------------------------------------------------------
    # Producer side (asyncio receive loop)
    # ------------------------------------------------------------------

    def push(self, audio: np.ndarray) -> None:
        """Append a frame of float32 samples to the buffer."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size == 0:
            return
        with self._lock:
            self._chunks.append(audio)
            self._total_buffered += audio.size
            self._tel.total_frames_pushed += 1
            self._tel.total_samples_pushed += audio.size

            if self._total_buffered > self._tel.max_buffered_samples:
                self._tel.max_buffered_samples = self._total_buffered

            # Enforce max buffer size
            if self.max_buffer_samples > 0:
                excess = self._total_buffered - self.max_buffer_samples
                if excess > 0 and self._remaining.size:
                    drop = min(excess, self._remaining.size)
                    self._remaining = self._remaining[drop:]
                    self._total_buffered -= drop
                    excess -= drop
                    self._tel.overflows += 1
                while excess > 0 and self._chunks:
                    dropped = self._chunks.popleft()
                    if dropped.size > excess:
                        self._chunks.appendleft(dropped[excess:])
                        self._total_buffered -= excess
                        excess = 0
                    else:
                        self._total_buffered -= dropped.size
                        excess -= dropped.size
                    self._tel.overflows += 1

            # Start playback once prefill threshold is reached
            if not self._started and self._total_buffered >= self.prefill_samples:
                self._started = True
                self._tel.started = True
                self._tel.started_at_ns = time.perf_counter_ns()

    def signal_eos(self) -> None:
        """Signal that no more audio will arrive."""
        with self._lock:
            self._eos = True
            self._tel.eos = True
            self._tel.eos_at_ns = time.perf_counter_ns()
            # Do not strand a short final utterance behind the prefill gate.
            if self._total_buffered > 0 and not self._started:
                self._started = True
                self._tel.started = True
                self._tel.started_at_ns = self._tel.eos_at_ns

    # ------------------------------------------------------------------
    # Consumer side (sounddevice callback)
    # ------------------------------------------------------------------

    def pull(self, n: int) -> np.ndarray:
        """Pull *n* samples. Returns silence for underrun portions."""
        with self._lock:
            if not self._started:
                return np.zeros(n, dtype=np.float32)

            out = np.empty(n, dtype=np.float32)
            written = 0

            while written < n:
                need = n - written
                if self._remaining.size > 0:
                    take = min(self._remaining.size, need)
                    out[written : written + take] = self._remaining[:take]
                    self._remaining = self._remaining[take:]
                    self._total_buffered -= take
                    written += take
                elif self._chunks:
                    self._remaining = self._chunks.popleft()
                else:
                    # Underrun — fill remaining with silence
                    out[written:] = _SILENCE
                    self._tel.underruns += 1
                    self._tel.underrun_samples += n - written
                    written = n

            self._tel.total_frames_pulled += 1
            self._tel.total_samples_pulled += n

            if self._min_after_start is None or self._total_buffered < self._min_after_start:
                self._min_after_start = self._total_buffered
                self._tel.min_buffered_after_start = self._total_buffered

            return out

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------

    @property
    def started(self) -> bool:
        return self._started

    @property
    def eos(self) -> bool:
        return self._eos

    @property
    def buffered_samples(self) -> int:
        return self._total_buffered

    @property
    def buffered_ms(self) -> float:
        return self._total_buffered / self.sample_rate * 1000 if self.sample_rate else 0.0

    @property
    def drained(self) -> bool:
        """True when EOS was signalled and buffer is empty."""
        return self._eos and self._total_buffered == 0

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------

    def telemetry(self) -> PlaybackTelemetry:
        """Return a snapshot of accumulated statistics."""
        with self._lock:
            snapshot = PlaybackTelemetry(**asdict(self._tel))
            snapshot.final_buffered_samples = self._total_buffered
            return snapshot
