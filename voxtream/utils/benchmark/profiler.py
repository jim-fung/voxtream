"""Per-frame and per-request timing instrumentation for benchmarking.

Pass a :class:`FrameProfiler` to
:meth:`voxtream.generator.SpeechGenerator.generate_stream` via the
``profiler`` keyword argument. When omitted (``None``) the generator
incurs zero instrumentation overhead.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class FrameTiming:
    """Stage timings for a single generated frame (nanoseconds)."""

    index: int
    stages: dict[str, int] = field(default_factory=dict)
    total_ns: int = 0


class FrameProfiler:
    """Collects wall-clock timing at frame and request granularity.

    All timestamps use ``time.perf_counter_ns`` (monotonic, nanosecond).
    Durations are stored in nanoseconds and converted to milliseconds at
    reporting time by :mod:`voxtream.utils.benchmark.stats`.
    """

    def __init__(self) -> None:
        self.request_start_ns: int = 0
        self.first_frame_ns: int | None = None
        self.end_ns: int = 0
        self.prompt_prep_ns: int = 0
        self.text_prep_ns: int = 0
        self.frame_timings: list[FrameTiming] = []
        self._current: FrameTiming | None = None
        self._frame_start: int = 0

    # -- request-level marks ------------------------------------------------

    def mark_request_start(self) -> None:
        self.request_start_ns = time.perf_counter_ns()

    def mark_request_end(self) -> None:
        self.end_ns = time.perf_counter_ns()

    def mark_first_frame(self) -> None:
        if self.first_frame_ns is None:
            self.first_frame_ns = time.perf_counter_ns()

    # -- frame-level marks --------------------------------------------------

    def begin_frame(self, index: int) -> None:
        self._current = FrameTiming(index=index)
        self._frame_start = time.perf_counter_ns()

    def end_frame(self) -> None:
        if self._current is not None:
            self._current.total_ns = time.perf_counter_ns() - self._frame_start
            self.frame_timings.append(self._current)
            self._current = None

    # -- stage context managers ---------------------------------------------

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Measure a named stage **within** the current frame."""
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = time.perf_counter_ns() - start
            if self._current is not None:
                self._current.stages[name] = (
                    self._current.stages.get(name, 0) + elapsed
                )

    @contextmanager
    def request_stage(self, name: str) -> Iterator[None]:
        """Measure a request-level (pre-loop) stage such as prompt prep."""
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = time.perf_counter_ns() - start
            if name == "prompt_prep":
                self.prompt_prep_ns += elapsed
            elif name == "text_prep":
                self.text_prep_ns += elapsed

    # -- summary helpers ----------------------------------------------------

    @property
    def num_frames(self) -> int:
        return len(self.frame_timings)

    @property
    def request_to_first_packet_ns(self) -> int:
        if self.first_frame_ns is None:
            return 0
        return self.first_frame_ns - self.request_start_ns

    @property
    def total_request_ns(self) -> int:
        return self.end_ns - self.request_start_ns

    def frame_totals_ns(self) -> list[int]:
        return [ft.total_ns for ft in self.frame_timings]

    def stage_samples_ns(self, stage_name: str) -> list[int]:
        return [
            ft.stages[stage_name]
            for ft in self.frame_timings
            if stage_name in ft.stages
        ]

    def all_stage_names(self) -> list[str]:
        names: set[str] = set()
        for ft in self.frame_timings:
            names.update(ft.stages)
        return sorted(names)

    def reset(self) -> None:
        self.request_start_ns = 0
        self.first_frame_ns = None
        self.end_ns = 0
        self.prompt_prep_ns = 0
        self.text_prep_ns = 0
        self.frame_timings.clear()
        self._current = None
        self._frame_start = 0
