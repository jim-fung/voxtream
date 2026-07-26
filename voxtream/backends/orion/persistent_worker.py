"""Persistent Orion depth worker (compile-once, serve-many).

Spawns `orion depth-serve` as a long-lived subprocess. Compiles the 4 depth
layers + final norm ONCE at startup (~800ms), then serves each frame via a
stdin/stdout JSON line protocol. Eliminates the ~3s/frame subprocess + recompile
overhead of one-shot `orion depth-eval` invocations.

Wire protocol (one JSON object per line):

    REQUEST:  {"input_dir": "<path>", "c0": 42, "gamma": 3.0, "frame_id": N}
    RESPONSE: {"ok": true, "frame_id": N, "tokens": [t1,...,t15], "eval_ms": ..}
         or:  {"ok": false, "frame_id": N, "error": "..."}

The worker writes tokens.bin into input_dir (so both sides agree on the path).

Shutdown: send {"cmd":"shutdown"} and the worker exits cleanly.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from voxtream.backends.orion import ORION_ROOT
from voxtream.backends.orion.errors import OrionError
from voxtream.backends.orion.runner import (
    HIDDEN_DTYPE,
    HIDDEN_SHAPE,
    NUM_CODEBOOK_STEPS,
    _coerce_hidden,
)


class PersistentWorkerError(RuntimeError):
    """Raised when the persistent worker fails to start or responds invalidly."""


class PersistentOrionWorker:
    """Long-lived Orion depth worker process.

    Spawns `orion depth-serve` once. Reuse across frames by calling
    :meth:`eval_depth_frame` repeatedly; the worker stays alive until
    :meth:`close` (or context-manager exit).

    Thread-safety: one frame at a time. Concurrent callers serialize on the
    internal request lock (caller can layer higher-level parallelism on top).
    """

    def __init__(
        self,
        *,
        export_dir: Path | str,
        embeddings_path: Path | str,
        audio_head_path: Path | str | None = None,
        orion_binary: Path | str | None = None,
        max_compiles: int = 20,
        startup_timeout_s: float = 60.0,
        frame_timeout_s: float = 30.0,
    ) -> None:
        self._export_dir = Path(export_dir)
        self._embeddings_path = Path(embeddings_path)
        self._audio_head_path = (
            Path(audio_head_path) if audio_head_path is not None else None
        )
        self._binary = (
            Path(orion_binary) if orion_binary is not None else ORION_ROOT / "orion"
        )
        self._max_compiles = int(max_compiles)
        self._startup_timeout_s = float(startup_timeout_s)
        self._frame_timeout_s = float(frame_timeout_s)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._compile_count: int = 0
        self._frame_counter: int = 0
        self._closed: bool = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "PersistentOrionWorker":
        """Spawn the worker and wait for its ready handshake."""
        if self._proc is not None:
            return self
        cmd = [
            str(self._binary),
            "depth-serve",
            "--export-dir", str(self._export_dir),
            "--embeddings", str(self._embeddings_path),
            "--max-compile", str(self._max_compiles),
        ]
        if self._audio_head_path is not None:
            cmd += ["--audio-head", str(self._audio_head_path)]
        # The worker reads JSON requests from stdin, writes JSON responses to
        # stdout, and logs to stderr. Use pipes for both; we read line-by-line.
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,  # unbuffered; we flush explicitly per request
        )
        # Wait for the ready handshake on stdout (one JSON line).
        ready_line = self._read_stdout_line(timeout=self._startup_timeout_s)
        if ready_line is None:
            stderr = self._read_stderr_nonblocking() or "(no stderr)"
            raise PersistentWorkerError(
                f"orion depth-serve did not send a ready handshake within "
                f"{self._startup_timeout_s}s; stderr: {stderr}"
            )
        try:
            ready = json.loads(ready_line)
        except json.JSONDecodeError as exc:
            raise PersistentWorkerError(
                f"orion depth-serve ready line was not JSON: {ready_line!r}"
            ) from exc
        if not ready.get("ready"):
            raise PersistentWorkerError(
                f"orion depth-serve ready handshake failed: {ready}"
            )
        self._compile_count = int(ready.get("compile_count", 0))
        return self

    def close(self) -> None:
        """Shut the worker down cleanly. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                try:
                    self._proc.stdin.write(b'{"cmd":"shutdown"}\n')
                    self._proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        finally:
            self._proc = None

    def __enter__(self) -> "PersistentOrionWorker":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- public API --------------------------------------------------------

    @property
    def compile_count(self) -> int:
        """Number of compiles the worker did at startup (5 = 4 layers + norm)."""
        return self._compile_count

    def eval_depth_frame(
        self,
        *,
        hidden_cond: np.ndarray,
        hidden_uncond: np.ndarray,
        c0_token: int,
        cfg_gamma: float = 3.0,
    ) -> tuple[int, ...]:
        """Run one real 15-token recurrence frame on the persistent worker.

        Returns the 15 sampled acoustic tokens. Raises
        :class:`PersistentWorkerError` on worker/eval failure.
        """
        if self._proc is None or self._closed:
            raise PersistentWorkerError("worker is not started")
        cond = _coerce_hidden(hidden_cond, "hidden_cond")
        uncond = _coerce_hidden(hidden_uncond, "hidden_uncond")
        if not (0 <= int(c0_token) < 2050):
            raise ValueError(f"c0_token out of range [0,2050): {c0_token}")

        # Write the hidden-state inputs to a per-frame temp dir.
        tmpdir = Path(tempfile.mkdtemp(prefix="orion-pw-"))
        try:
            cond.tofile(tmpdir / "hidden_cond.fp16.bin")
            uncond.tofile(tmpdir / "hidden_uncond.fp16.bin")

            frame_id = self._frame_counter
            self._frame_counter += 1
            req = {
                "input_dir": str(tmpdir),
                "c0": int(c0_token),
                "gamma": float(cfg_gamma),
                "frame_id": frame_id,
            }
            req_line = (json.dumps(req) + "\n").encode("utf-8")

            with self._lock:
                assert self._proc is not None and self._proc.stdin is not None
                try:
                    self._proc.stdin.write(req_line)
                    self._proc.stdin.flush()
                except (BrokenPipeError, OSError) as exc:
                    raise PersistentWorkerError(
                        f"worker stdin write failed: {exc}"
                    ) from exc
                resp_line = self._read_stdout_line(timeout=self._frame_timeout_s)
                if resp_line is None:
                    stderr = self._read_stderr_nonblocking() or "(no stderr)"
                    raise PersistentWorkerError(
                        f"worker did not respond within {self._frame_timeout_s}s; "
                        f"stderr: {stderr}"
                    )

            try:
                resp = json.loads(resp_line)
            except json.JSONDecodeError as exc:
                raise PersistentWorkerError(
                    f"worker response was not JSON: {resp_line!r}"
                ) from exc
            if not resp.get("ok"):
                err = resp.get("error", "(unknown)")
                raise PersistentWorkerError(
                    f"worker eval failed (frame {frame_id}): {err}"
                )
            tokens = resp.get("tokens")
            if not isinstance(tokens, list) or len(tokens) != NUM_CODEBOOK_STEPS:
                raise PersistentWorkerError(
                    f"worker returned malformed tokens: {tokens!r}"
                )
            return tuple(int(t) for t in tokens)
        finally:
            # Best-effort cleanup; the worker has already consumed the inputs.
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    # -- internal IO helpers ----------------------------------------------

    def _read_stdout_line(self, *, timeout: float) -> str | None:
        """Read one line from the worker's stdout, with a timeout.

        Uses a thread to avoid blocking the caller indefinitely. Returns the
        decoded line (without trailing newline), or ``None`` on timeout/EOF.
        """
        assert self._proc is not None and self._proc.stdout is not None
        result: dict[str, Any] = {}

        def _read() -> None:
            try:
                line = self._proc.stdout.readline()  # type: ignore[union-attr]
                if line:
                    result["line"] = line.decode("utf-8", errors="replace").rstrip("\n")
                else:
                    result["eof"] = True
            except (OSError, ValueError) as exc:
                result["error"] = str(exc)

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive():
            # Timed out; the daemon thread will be reaped when the process exits.
            return None
        if "line" in result:
            return str(result["line"])
        return None

    def _read_stderr_nonblocking(self) -> str:
        """Best-effort non-blocking read of any pending stderr."""
        assert self._proc is not None and self._proc.stderr is not None
        import select
        out_chunks: list[str] = []
        while True:
            r, _, _ = select.select([self._proc.stderr], [], [], 0.1)
            if not r:
                break
            chunk = self._proc.stderr.readline()
            if not chunk:
                break
            out_chunks.append(chunk.decode("utf-8", errors="replace"))
        return "".join(out_chunks).strip()


__all__ = ["PersistentOrionWorker", "PersistentWorkerError"]
