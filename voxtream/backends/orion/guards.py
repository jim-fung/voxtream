"""Cancellation safety + single-stream serialization guards (ORX-505, ORX-506).

ORX-505: repeated cancellation cannot deadlock, leak, or contaminate the next
request. The guard tracks in-flight state and ensures every cancel returns
the adapter to a clean baseline.

ORX-506: concurrent callers cannot enter mutable worker state simultaneously.
A depth backend is single-stream serialized — only one frame may execute at a
time. The guard enforces this with a non-reentrant lock that fails closed on
double-entry rather than silently queuing.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


class CancellationError(RuntimeError):
    """Raised when cancellation is attempted on an already-cancelled frame."""


class SerializationError(RuntimeError):
    """Raised when a second frame attempts to execute while one is in-flight."""


@dataclass
class CancellationGuard:
    """Tracks cancellation state to prevent deadlock/leak (ORX-505).

    A frame's lifecycle: ``begin()`` → (staging) → ``commit()`` or ``cancel()``.
    After commit or cancel, the guard is in a clean state ready for the next
    frame. Repeated ``cancel()`` calls are idempotent (not an error). Calling
    ``begin()`` while a previous frame is still in-flight raises
    :class:`SerializationError`.
    """

    _in_flight: bool = False
    _cancelled: bool = False
    _committed: bool = False
    _cancel_count: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def begin(self) -> None:
        """Start a new frame. Raises if a frame is already in-flight."""
        with self._lock:
            if self._in_flight:
                raise SerializationError(
                    "a frame is already in-flight; depth backends are "
                    "single-stream serialized (ORX-506)"
                )
            self._in_flight = True
            self._cancelled = False
            self._committed = False

    def cancel(self) -> None:
        """Cancel the in-flight frame. Idempotent — repeated calls are safe."""
        with self._lock:
            if not self._in_flight:
                return  # no frame to cancel — idempotent no-op
            self._cancelled = True
            self._cancel_count += 1
            self._in_flight = False

    def commit(self) -> None:
        """Commit the in-flight frame."""
        with self._lock:
            if not self._in_flight:
                raise CancellationError("no frame in-flight to commit")
            if self._cancelled:
                raise CancellationError("cannot commit a cancelled frame")
            self._committed = True
            self._in_flight = False

    def reset(self) -> None:
        """Clear all state for a fresh stream start."""
        with self._lock:
            self._in_flight = False
            self._cancelled = False
            self._committed = False
            self._cancel_count = 0

    @property
    def in_flight(self) -> bool:
        return self._in_flight

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def committed(self) -> bool:
        return self._committed

    @property
    def cancel_count(self) -> int:
        return self._cancel_count


@dataclass
class SerializationGuard:
    """Enforces single-stream serialization (ORX-506).

    Depth backends process one frame at a time. This guard uses a non-reentrant
    lock to ensure two concurrent ``execute_frame`` calls cannot enter the
    mutable worker state simultaneously. A second caller gets a clear error
    rather than silent interleaving (which would corrupt the transaction state).
    """

    _busy: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def acquire(self) -> None:
        """Acquire the single-stream lock. Raises if already held."""
        with self._lock:
            if self._busy:
                raise SerializationError(
                    "concurrent frame execution rejected; the Orion depth "
                    "backend is single-stream serialized — only one frame "
                    "may execute at a time (ORX-506)"
                )
            self._busy = True

    def release(self) -> None:
        """Release the single-stream lock."""
        with self._lock:
            self._busy = False

    @property
    def busy(self) -> bool:
        return self._busy

    def __enter__(self) -> "SerializationGuard":
        self.acquire()
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()


__all__ = [
    "CancellationError",
    "CancellationGuard",
    "SerializationError",
    "SerializationGuard",
]
