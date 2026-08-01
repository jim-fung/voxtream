"""Persistent Orion depth worker (compile-once, serve-many).

Spawns `orion depth-serve` as a long-lived subprocess. Compiles the 4 depth
layers + final norm ONCE at startup (~800ms), then serves each frame via a
stdin/stdout JSON line protocol. Eliminates the ~3s/frame subprocess + recompile
overhead of one-shot `orion depth-eval` invocations.

Wire protocol v1 (one JSON object per line; ``protocol_version`` is required on
every request, every shutdown, and every response — including readiness and
errors). The authoritative contract is
``Orion/docs/depth_serve_protocol.md``; this module is the host-side client.

    READINESS (sent by worker on stdout once at startup):
        {"protocol_version": 1, "ready": true, "compile_count": 5}

    REQUEST (inline base64 hidden states, directory input not used by the host):
        {"protocol_version": 1, "hidden_cond_b64": "...", "hidden_uncond_b64": "...",
         "output_dir": "<existing-path>", "c0": 42, "gamma": 3.0, "frame_id": N}

    RESPONSE (success):  {"protocol_version": 1, "ok": true, "frame_id": N,
                          "tokens": [t1,...,t15], "eval_ms": .., "compile_count": 5}
              (error):   {"protocol_version": 1, "ok": false,
                          "frame_id"?: N, "error": "<stable-code>"}

    SHUTDOWN: {"protocol_version": 1, "cmd": "shutdown"}
          ->   {"protocol_version": 1, "ok": true, "shutdown": true}

The worker REQUIRES ``output_dir`` for every frame request: it must already
exist and be a directory, and the worker writes ``tokens.bin`` (15 tokens as
contiguous little-endian int32, 60 bytes) there atomically after a successful
eval. This client therefore owns a per-worker temporary output directory and
passes it on every request. The 15 tokens are also returned inline in the
response envelope, and this client reads them from the response (the on-disk
file is a side-effect of the protocol, kept for parity/debugging).

On an error response the worker's stable ``error`` string is mapped to a
:class:`PersistentWorkerError` subclass (see :data:`_ERROR_MAP`). Unknown error
strings still raise the base :class:`PersistentWorkerError` so a novel code from
a newer worker fails closed rather than silently succeeding.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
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

#: The depth-serve wire-protocol version this client speaks. ``protocol_version``
#: MUST be sent as an exact JSON integer ``1`` on every request and shutdown,
#: and every response (readiness, success, error) carries the same field. Bump
#: this only in lockstep with ``Orion/apps/cli/commands/depth_serve.m`` and
#: ``Orion/docs/depth_serve_protocol.md``.
DEPTH_SERVE_PROTOCOL_VERSION: int = 1


class PersistentWorkerError(RuntimeError):
    """Raised when the persistent worker fails to start or responds invalidly.

    The base class for all transport-level failures. Specific stable error
    codes from the worker are mapped to subclasses below so callers can branch
    on the failure category without parsing message text.
    """


# --- Stable error-code subclasses -------------------------------------------
#
# The worker emits a fixed ``error`` string on the error path (see
# depth_serve_protocol.md "Errors"). Each maps to a subclass of
# PersistentWorkerError so callers can ``except`` a category. The mapping is
# exhaustive over the documented codes; unknown strings still raise the base
# class (fail closed).

class PersistentWorkerProtocolError(PersistentWorkerError):
    """The request envelope was malformed (schema, framing, or version)."""


class PersistentWorkerEvalError(PersistentWorkerError):
    """The ANE evaluation itself failed (``eval-failed``)."""


class PersistentWorkerOutputError(PersistentWorkerError):
    """The worker evaluated but could not write ``tokens.bin``."""


class PersistentWorkerFatalError(PersistentWorkerError):
    """An internal worker fault (e.g. ``request-handler-failed``)."""


# Exhaustive map of the worker's stable ``error`` strings to exception
# categories. Every documented error code in depth_serve_protocol.md has an
# entry; the worker appends-only, so new codes fall through to the base class
# (fail closed) until a subclass is added here.
_ERROR_MAP: dict[str, type[PersistentWorkerError]] = {
    # Protocol / framing / envelope problems — the request shape was wrong.
    "request-too-large": PersistentWorkerProtocolError,
    "empty-request": PersistentWorkerProtocolError,
    "invalid-json-object": PersistentWorkerProtocolError,
    "unsupported-protocol-version": PersistentWorkerProtocolError,
    "invalid-command": PersistentWorkerProtocolError,
    "invalid-frame-id": PersistentWorkerProtocolError,
    "invalid-c0": PersistentWorkerProtocolError,
    "invalid-gamma": PersistentWorkerProtocolError,
    "invalid-output-dir": PersistentWorkerProtocolError,
    "invalid-hidden-input-method": PersistentWorkerProtocolError,
    "invalid-input-dir": PersistentWorkerProtocolError,
    "invalid-hidden-tensor-files": PersistentWorkerProtocolError,
    "invalid-hidden-tensor-base64": PersistentWorkerProtocolError,
    "invalid-request-schema": PersistentWorkerProtocolError,
    "unterminated-request": PersistentWorkerProtocolError,
    "response-encode-failed": PersistentWorkerProtocolError,
    # Evaluation failure on the ANE.
    "eval-failed": PersistentWorkerEvalError,
    # Evaluation succeeded but the checked tokens.bin write failed.
    "output-write-failed": PersistentWorkerOutputError,
    # Uncaught exception inside the worker's per-request handler.
    "request-handler-failed": PersistentWorkerFatalError,
}


def _error_for(code: str | None, frame_id: int | None) -> PersistentWorkerError:
    """Map a worker stable error string to a :class:`PersistentWorkerError`.

    Unknown / missing codes raise the base class so a novel code from a newer
    worker fails closed rather than being treated as success.
    """
    cls = _ERROR_MAP.get(code or "", PersistentWorkerError)
    label = code or "(no error code)"
    suffix = f" (frame {frame_id})" if frame_id is not None else ""
    return cls(f"worker eval failed{suffix}: {label}")


class PersistentOrionWorker:
    """Long-lived Orion depth worker process.

    Spawns `orion depth-serve` once. Reuse across frames by calling
    :meth:`eval_depth_frame` repeatedly; the worker stays alive until
    :meth:`close` (or context-manager exit).

    The worker requires an ``output_dir`` (an existing directory it writes
    ``tokens.bin`` into) on every frame request. This client owns a private
    temporary directory for that purpose, created at :meth:`start` and removed
    at :meth:`close`.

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
        seqpack: bool = False,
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
        self._seqpack = bool(seqpack)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._compile_count: int = 0
        self._frame_counter: int = 0
        self._closed: bool = False
        # output_dir is required by the v1 protocol: the worker writes
        # tokens.bin here after a successful eval. Owned by this client.
        self._output_dir: Path | None = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "PersistentOrionWorker":
        """Spawn the worker and wait for its readiness envelope."""
        if self._proc is not None:
            return self
        # The v1 protocol requires output_dir to already exist (the worker does
        # not create it). Allocate a private temp dir for the worker's lifetime.
        self._output_dir = Path(tempfile.mkdtemp(prefix="orion-depth-out-"))
        cmd = [
            str(self._binary),
            "depth-serve",
            "--export-dir", str(self._export_dir),
            "--embeddings", str(self._embeddings_path),
            "--max-compile", str(self._max_compiles),
        ]
        if self._audio_head_path is not None:
            cmd += ["--audio-head", str(self._audio_head_path)]
        if self._seqpack:
            cmd += ["--seqpack"]
        # The worker reads JSON requests from stdin, writes JSON responses to
        # stdout, and logs to stderr. Use pipes for both; we read line-by-line.
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,  # unbuffered; we flush explicitly per request
        )
        # Wait for the readiness envelope on stdout (one versioned JSON line).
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
        # Parse the versioned readiness envelope. protocol_version is mandatory;
        # a worker speaking a different version is incompatible (fail closed).
        self._check_protocol_version(ready, context="ready handshake")
        if not ready.get("ready"):
            err = ready.get("error", "(no error)")
            raise PersistentWorkerError(
                f"orion depth-serve ready handshake failed: {err}"
            )
        self._compile_count = int(ready.get("compile_count", 0))
        return self

    def close(self) -> None:
        """Shut the worker down cleanly. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._proc is not None:
            try:
                if self._proc.stdin is not None and not self._proc.stdin.closed:
                    # Shutdown is a versioned command request.
                    try:
                        self._proc.stdin.write(
                            (json.dumps({
                                "protocol_version": DEPTH_SERVE_PROTOCOL_VERSION,
                                "cmd": "shutdown",
                            }) + "\n").encode("utf-8")
                        )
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
        # Remove the per-worker output_dir we created in start().
        if self._output_dir is not None:
            shutil.rmtree(self._output_dir, ignore_errors=True)
            self._output_dir = None

    def __enter__(self) -> "PersistentOrionWorker":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- public API --------------------------------------------------------

    @property
    def compile_count(self) -> int:
        """Number of compiles the worker did at startup (5 = 4 layers + norm)."""
        return self._compile_count

    @property
    def output_dir(self) -> Path | None:
        """The temp directory passed as ``output_dir`` to every request.

        ``None`` before :meth:`start` / after :meth:`close`. The worker writes
        ``tokens.bin`` here as a side-effect of each successful frame.
        """
        return self._output_dir

    def eval_depth_frame(
        self,
        *,
        hidden_cond: np.ndarray,
        hidden_uncond: np.ndarray,
        c0_token: int,
        cfg_gamma: float = 3.0,
    ) -> tuple[int, ...]:
        """Run one real 15-token recurrence frame on the persistent worker.

        Returns the 15 sampled acoustic tokens (read from the success
        envelope's inline ``tokens`` field). Raises a
        :class:`PersistentWorkerError` subclass on worker/eval failure, with the
        category chosen from the worker's stable ``error`` string.
        """
        if self._proc is None or self._closed:
            raise PersistentWorkerError("worker is not started")
        if self._output_dir is None:
            # Defensive: output_dir is allocated in start() and cleared in
            # close(); if it is missing here the worker was never started or
            # has already been closed.
            raise PersistentWorkerError("worker output_dir is not initialized")
        cond = _coerce_hidden(hidden_cond, "hidden_cond")
        uncond = _coerce_hidden(hidden_uncond, "hidden_uncond")
        if not (0 <= int(c0_token) < 2050):
            raise ValueError(f"c0_token out of range [0,2050): {c0_token}")

        # Encode hidden states as canonical base64 directly in the request.
        # base64.b64encode emits canonical standard base64 (no whitespace,
        # correct padding), which the worker's strict decoder requires.
        cond_b64 = base64.b64encode(cond.tobytes()).decode("ascii")
        uncond_b64 = base64.b64encode(uncond.tobytes()).decode("ascii")

        frame_id = self._frame_counter
        self._frame_counter += 1
        req = self._build_request(
            cond_b64=cond_b64,
            uncond_b64=uncond_b64,
            output_dir=self._output_dir,
            c0_token=c0_token,
            cfg_gamma=cfg_gamma,
            frame_id=frame_id,
        )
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

        return self._parse_success_envelope(resp_line, frame_id=frame_id)

    # -- request / response envelope helpers ------------------------------

    @staticmethod
    def _build_request(
        *,
        cond_b64: str,
        uncond_b64: str,
        output_dir: Path,
        c0_token: int,
        cfg_gamma: float,
        frame_id: int,
    ) -> dict[str, Any]:
        """Build a versioned v1 frame request envelope (inline base64 input).

        The envelope carries ``protocol_version`` plus exactly the fields the
        strict v1 schema accepts for the inline-input method: the two base64
        tensors, ``output_dir``, ``c0``, ``gamma``, ``frame_id``.
        """
        return {
            "protocol_version": DEPTH_SERVE_PROTOCOL_VERSION,
            "hidden_cond_b64": cond_b64,
            "hidden_uncond_b64": uncond_b64,
            "output_dir": str(output_dir),
            "c0": int(c0_token),
            "gamma": float(cfg_gamma),
            "frame_id": int(frame_id),
        }

    def _parse_success_envelope(
        self, resp_line: str, *, frame_id: int
    ) -> tuple[int, ...]:
        """Parse a versioned response line into tokens, or raise on error.

        Enforces the v1 envelope: ``protocol_version`` must be present and
        equal to 1, and on success exactly 15 integer ``tokens`` are returned.
        On an error envelope the worker's stable ``error`` string is mapped to
        a :class:`PersistentWorkerError` subclass.
        """
        try:
            resp = json.loads(resp_line)
        except json.JSONDecodeError as exc:
            raise PersistentWorkerError(
                f"worker response was not JSON: {resp_line!r}"
            ) from exc
        self._check_protocol_version(resp, context="response")

        if not resp.get("ok"):
            raise _error_for(resp.get("error"), resp.get("frame_id", frame_id))

        tokens = resp.get("tokens")
        if not isinstance(tokens, list) or len(tokens) != NUM_CODEBOOK_STEPS:
            raise PersistentWorkerError(
                f"worker returned malformed tokens: {tokens!r}"
            )
        # All tokens must be integers (JSON numbers). ``True``/``False`` are
        # int subclasses in Python but are not JSON integers; reject them
        # explicitly so a boolean cannot masquerade as a token.
        out: list[int] = []
        for t in tokens:
            if isinstance(t, bool) or not isinstance(t, int):
                raise PersistentWorkerError(
                    f"worker returned non-integer token: {t!r}"
                )
            out.append(t)
        return tuple(out)

    @staticmethod
    def _check_protocol_version(envelope: dict[str, Any], *, context: str) -> None:
        """Validate the v1 ``protocol_version`` field on an inbound envelope.

        ``protocol_version`` MUST be a JSON number that is an exact integer
        equal to :data:`DEPTH_SERVE_PROTOCOL_VERSION`. A missing, Boolean,
        fractional, non-finite, or differing value means the worker speaks a
        different protocol and is incompatible — fail closed.
        """
        version = envelope.get("protocol_version")
        # bool is an int subclass in Python; the worker rejects JSON booleans
        # for this field, so mirror that strictness here.
        if isinstance(version, bool) or not isinstance(version, int):
            raise PersistentWorkerError(
                f"worker {context} missing/invalid protocol_version: "
                f"{version!r}"
            )
        if version != DEPTH_SERVE_PROTOCOL_VERSION:
            raise PersistentWorkerError(
                f"worker {context} protocol_version mismatch: got {version}, "
                f"expected {DEPTH_SERVE_PROTOCOL_VERSION}"
            )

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


__all__ = [
    "DEPTH_SERVE_PROTOCOL_VERSION",
    "PersistentOrionWorker",
    "PersistentWorkerError",
    "PersistentWorkerProtocolError",
    "PersistentWorkerEvalError",
    "PersistentWorkerOutputError",
    "PersistentWorkerFatalError",
]
