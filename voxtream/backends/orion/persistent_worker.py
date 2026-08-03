"""Strict host client for Orion ``depth-serve`` protocol v2.

The worker owns native programs and execution.  The Python host owns request
identity, exact input hashes, semantic-request hashes, receipt validation, and
the receipt chain.  Unknown or malformed protocol data never passes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import queue
import secrets
import shutil
import struct
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping

import numpy as np

from voxtream.backends.orion import ORION_ROOT
from voxtream.backends.orion.runner import (
    NUM_CODEBOOK_STEPS,
    TOKEN_DTYPE,
    _coerce_hidden,
)

DEPTH_SERVE_PROTOCOL_VERSION = 2
RECEIPT_SCHEMA = "voxtream.orion.depth-operational-receipt/2"
ZERO_RECEIPT_SHA256 = "0" * 64
_MAX_SAFE_JSON_INTEGER = 9_007_199_254_740_991
TOKEN_VOCAB_SIZE = 2050
_TOKEN_VOCAB_SIZE = TOKEN_VOCAB_SIZE
_PROGRAM_NAMES = ("layer0", "layer1", "layer2", "layer3", "final_norm")
_COUNTER_NAMES = ("expected", "actual", "successful", "failed")


class PersistentWorkerError(RuntimeError):
    """Base transport/native failure, optionally carrying a validated receipt."""

    def __init__(self, message: str, *, receipt: "OrionFrameReceipt | None" = None):
        super().__init__(message)
        self.receipt = receipt


class PersistentWorkerProtocolError(PersistentWorkerError):
    """Strict protocol validation failed."""


class PersistentWorkerEvalError(PersistentWorkerError):
    """The native frame evaluation failed."""


class PersistentWorkerOutputError(PersistentWorkerError):
    """The checked output artifact failed."""


class PersistentWorkerFatalError(PersistentWorkerError):
    """The worker reported an internal fatal error."""


_ERROR_MAP: dict[str, type[PersistentWorkerError]] = {
    "request-too-large": PersistentWorkerProtocolError,
    "unterminated-request": PersistentWorkerProtocolError,
    "empty-request": PersistentWorkerProtocolError,
    "invalid-json-object": PersistentWorkerProtocolError,
    "unsupported-protocol-version": PersistentWorkerProtocolError,
    "invalid-command": PersistentWorkerProtocolError,
    "invalid-request-schema": PersistentWorkerProtocolError,
    "invalid-hidden-input-method": PersistentWorkerProtocolError,
    "invalid-stream-session-id": PersistentWorkerProtocolError,
    "invalid-logical-frame-id": PersistentWorkerProtocolError,
    "invalid-request-id": PersistentWorkerProtocolError,
    "invalid-request-sequence": PersistentWorkerProtocolError,
    "invalid-challenge-nonce": PersistentWorkerProtocolError,
    "invalid-c0": PersistentWorkerProtocolError,
    "invalid-gamma": PersistentWorkerProtocolError,
    "program-set-digest-mismatch": PersistentWorkerProtocolError,
    "invalid-output-dir": PersistentWorkerProtocolError,
    "invalid-input-dir": PersistentWorkerProtocolError,
    "invalid-hidden-tensor-files": PersistentWorkerProtocolError,
    "invalid-hidden-tensor-base64": PersistentWorkerProtocolError,
    "hidden-cond-sha256-mismatch": PersistentWorkerProtocolError,
    "hidden-uncond-sha256-mismatch": PersistentWorkerProtocolError,
    "semantic-request-sha256-mismatch": PersistentWorkerProtocolError,
    "private-evaluation-failed": PersistentWorkerEvalError,
    "evaluation-preparation-failed": PersistentWorkerEvalError,
    "host-rmsnorm-failed": PersistentWorkerEvalError,
    "private-invocation-proof-incomplete": PersistentWorkerEvalError,
    "compile-count-changed": PersistentWorkerEvalError,
    "output-write-failed": PersistentWorkerOutputError,
    "response-encode-failed": PersistentWorkerProtocolError,
    "request-handler-failed": PersistentWorkerFatalError,
}


def _error_for(
    code: str | None,
    frame_id: int | None,
    *,
    receipt: "OrionFrameReceipt | None" = None,
) -> PersistentWorkerError:
    cls = _ERROR_MAP.get(code or "", PersistentWorkerError)
    suffix = f" (frame {frame_id})" if frame_id is not None else ""
    return cls(
        f"worker eval failed{suffix}: {code or '(no error code)'}",
        receipt=receipt,
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_sha(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise PersistentWorkerProtocolError(
            f"{name} must be lowercase SHA-256 hex"
        )
    return value


def _require_uint(value: Any, name: str, maximum: int = (1 << 64) - 1) -> int:
    if not _is_int(value) or not 0 <= value <= maximum:
        raise PersistentWorkerProtocolError(f"{name} must be an unsigned integer")
    return value


def _typed_name(name: str, type_byte: int) -> bytes:
    raw = name.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw + bytes((type_byte,))


def _typed_string(name: str, value: str) -> bytes:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{name} must be a NUL-free string")
    raw = value.encode("utf-8")
    return _typed_name(name, 0x01) + struct.pack("<Q", len(raw)) + raw


def _typed_unsigned(name: str, value: int) -> bytes:
    if not _is_int(value) or not 0 <= value <= (1 << 64) - 1:
        raise ValueError(f"{name} must be uint64")
    return _typed_name(name, 0x02) + struct.pack("<Q", value)


def _typed_float64(name: str, value: float) -> bytes:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite builtin float")
    if value == 0.0:
        value = 0.0  # canonicalize negative zero
    return _typed_name(name, 0x03) + struct.pack("<d", value)


def _typed_digest(name: str, value: str) -> bytes:
    return _typed_name(name, 0x04) + bytes.fromhex(_require_sha(value, name))


def _typed_bool(name: str, value: bool) -> bytes:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be Boolean")
    return _typed_name(name, 0x05) + bytes((1 if value else 0,))


def _typed_hash(domain: str, fields: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    digest.update(_typed_string("domain", domain))
    for field in fields:
        digest.update(field)
    return digest.hexdigest()


def semantic_request_sha256(
    *,
    worker_session_id: str,
    stream_session_id: str,
    logical_frame_id: int,
    request_id: str,
    request_sequence: int,
    launch_challenge: str,
    challenge_nonce: str,
    c0: int,
    gamma: float,
    hidden_cond_sha256: str,
    hidden_uncond_sha256: str,
    program_set_digest: str,
) -> str:
    """Compute the normative v2 typed semantic-request transcript digest."""
    return _typed_hash(
        "voxtream.orion.depth-semantic-request/2",
        (
            _typed_unsigned("protocol_version", DEPTH_SERVE_PROTOCOL_VERSION),
            _typed_string("worker_session_id", worker_session_id),
            _typed_string("stream_session_id", stream_session_id),
            _typed_unsigned("logical_frame_id", logical_frame_id),
            _typed_string("request_id", request_id),
            _typed_unsigned("request_sequence", request_sequence),
            _typed_digest("launch_challenge", launch_challenge),
            _typed_digest("challenge_nonce", challenge_nonce),
            _typed_unsigned("c0", c0),
            _typed_float64("gamma", gamma),
            _typed_digest("hidden_cond_sha256", hidden_cond_sha256),
            _typed_digest("hidden_uncond_sha256", hidden_uncond_sha256),
            _typed_digest("program_set_digest", program_set_digest),
        ),
    )


def receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Compute the normative v2 typed operational-receipt digest."""
    fields: list[bytes] = [_typed_bool("ok", receipt["ok"])]
    if not receipt["ok"]:
        fields.append(_typed_string("error", receipt["error"]))
    fields.extend(
        (
            _typed_string("receipt_schema", receipt["receipt_schema"]),
            _typed_string("worker_session_id", receipt["worker_session_id"]),
            _typed_string("stream_session_id", receipt["stream_session_id"]),
            _typed_unsigned("logical_frame_id", receipt["logical_frame_id"]),
            _typed_string("request_id", receipt["request_id"]),
            _typed_unsigned("request_sequence", receipt["request_sequence"]),
            _typed_digest("challenge_nonce", receipt["challenge_nonce"]),
            _typed_digest("hidden_cond_sha256", receipt["hidden_cond_sha256"]),
            _typed_digest("hidden_uncond_sha256", receipt["hidden_uncond_sha256"]),
            _typed_digest(
                "semantic_request_sha256", receipt["semantic_request_sha256"]
            ),
            _typed_digest("program_set_digest", receipt["program_set_digest"]),
            _typed_digest(
                "previous_receipt_sha256", receipt["previous_receipt_sha256"]
            ),
        )
    )
    fields.append(
        _typed_bool(
            "private_invocation_known", receipt["private_invocation_known"]
        )
    )
    for name in (
        "private_invocations_expected",
        "private_invocations_actual",
        "private_invocations_successful",
        "private_invocations_failed",
    ):
        fields.append(_typed_unsigned(name, receipt[name]))
    programs = receipt["private_invocations_by_program"]
    for program in _PROGRAM_NAMES:
        fields.append(_typed_string("program", program))
        for name in _COUNTER_NAMES:
            fields.append(_typed_unsigned(name, programs[program][name]))
    for name in (
        "compile_count_before",
        "compile_count_after",
        "compile_count_delta",
    ):
        fields.append(_typed_unsigned(name, receipt[name]))
    fields.append(
        _typed_bool("native_fallback_used", receipt["native_fallback_used"])
    )
    for name in (
        "frame_start_monotonic_ns",
        "frame_end_monotonic_ns",
        "frame_duration_ns",
    ):
        fields.append(_typed_unsigned(name, receipt[name]))
    if receipt["ok"]:
        tokens = receipt["tokens"]
        fields.append(_typed_unsigned("token_count", len(tokens)))
        for index, token in enumerate(tokens):
            fields.append(_typed_unsigned(f"token{index}", token))
        fields.append(_typed_digest("token_sha256", receipt["token_sha256"]))
        fields.append(
            _typed_digest("tokens_bin_sha256", receipt["tokens_bin_sha256"])
        )
    fields.append(_typed_string("output_placement", receipt["output_placement"]))
    return _typed_hash(RECEIPT_SCHEMA, fields)


@dataclass(frozen=True)
class OrionReadinessReceipt:
    protocol_version: int
    receipt_schema: str
    worker_session_id: str
    launch_challenge: str
    pid: int
    start_monotonic_ns: int
    mode: str
    startup_compile_count: int
    expected_private_evals_per_frame: int
    final_norm_placement: str
    audio_head_placement: str
    cfg_placement: str
    sampler_placement: str
    program_set_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }


@dataclass(frozen=True)
class OrionProgramEvalCounts:
    expected: int
    actual: int
    successful: int
    failed: int

    def to_dict(self) -> dict[str, int]:
        return {
            "expected": self.expected,
            "actual": self.actual,
            "successful": self.successful,
            "failed": self.failed,
        }


@dataclass(frozen=True)
class OrionFrameReceipt:
    """Validated success or chained failure receipt."""

    protocol_version: int
    receipt_schema: str
    ok: bool
    error: str | None
    worker_session_id: str
    stream_session_id: str
    logical_frame_id: int
    request_id: str
    request_sequence: int
    challenge_nonce: str
    hidden_cond_sha256: str
    hidden_uncond_sha256: str
    semantic_request_sha256: str
    program_set_digest: str
    previous_receipt_sha256: str
    private_invocation_known: bool
    private_invocations_expected: int
    private_invocations_actual: int
    private_invocations_successful: int
    private_invocations_failed: int
    private_invocations_by_program: Mapping[str, OrionProgramEvalCounts]
    compile_count_before: int
    compile_count_after: int
    compile_count_delta: int
    native_fallback_used: bool
    frame_start_monotonic_ns: int
    frame_end_monotonic_ns: int
    frame_duration_ns: int
    tokens: tuple[int, ...] | None
    token_sha256: str | None
    tokens_bin_sha256: str | None
    output_placement: str
    receipt_sha256: str

    def __post_init__(self) -> None:
        if self.tokens is not None:
            object.__setattr__(self, "tokens", tuple(self.tokens))
        object.__setattr__(
            self,
            "private_invocations_by_program",
            MappingProxyType(dict(self.private_invocations_by_program)),
        )

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "protocol_version": self.protocol_version,
            "receipt_schema": self.receipt_schema,
            "ok": self.ok,
            "worker_session_id": self.worker_session_id,
            "stream_session_id": self.stream_session_id,
            "logical_frame_id": self.logical_frame_id,
            "request_id": self.request_id,
            "request_sequence": self.request_sequence,
            "challenge_nonce": self.challenge_nonce,
            "hidden_cond_sha256": self.hidden_cond_sha256,
            "hidden_uncond_sha256": self.hidden_uncond_sha256,
            "semantic_request_sha256": self.semantic_request_sha256,
            "program_set_digest": self.program_set_digest,
            "previous_receipt_sha256": self.previous_receipt_sha256,
            "private_invocation_known": self.private_invocation_known,
            "private_invocations_expected": self.private_invocations_expected,
            "private_invocations_actual": self.private_invocations_actual,
            "private_invocations_successful": self.private_invocations_successful,
            "private_invocations_failed": self.private_invocations_failed,
            "private_invocations_by_program": {
                name: counts.to_dict()
                for name, counts in self.private_invocations_by_program.items()
            },
            "compile_count_before": self.compile_count_before,
            "compile_count_after": self.compile_count_after,
            "compile_count_delta": self.compile_count_delta,
            "native_fallback_used": self.native_fallback_used,
            "frame_start_monotonic_ns": self.frame_start_monotonic_ns,
            "frame_end_monotonic_ns": self.frame_end_monotonic_ns,
            "frame_duration_ns": self.frame_duration_ns,
            "output_placement": self.output_placement,
            "receipt_sha256": self.receipt_sha256,
        }
        if self.ok:
            value.update(
                {
                    "tokens": list(self.tokens or ()),
                    "token_sha256": self.token_sha256,
                    "tokens_bin_sha256": self.tokens_bin_sha256,
                }
            )
        else:
            value["error"] = self.error
        return value


@dataclass(frozen=True)
class _RequestIdentity:
    stream_session_id: str
    logical_frame_id: int
    request_id: str
    request_sequence: int
    challenge_nonce: str
    hidden_cond_sha256: str
    hidden_uncond_sha256: str
    semantic_request_sha256: str
    program_set_digest: str


class PersistentOrionWorker:
    """Long-lived serialized protocol-v2 worker client."""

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
        # Resolve to absolute paths: the native worker is a separate process
        # whose CWD is not guaranteed to match this Python process, so a
        # relative export/embeddings/head path would fail file lookups (e.g.
        # ``weights/layerN_seqpack.manifest.json``) inside the worker.
        self._export_dir = Path(export_dir).resolve()
        self._embeddings_path = Path(embeddings_path).resolve()
        self._audio_head_path = (
            Path(audio_head_path).resolve() if audio_head_path else None
        )
        self._binary = Path(orion_binary) if orion_binary else ORION_ROOT / "orion"
        self._max_compiles = int(max_compiles)
        self._startup_timeout_s = float(startup_timeout_s)
        self._frame_timeout_s = float(frame_timeout_s)
        self._seqpack = bool(seqpack)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._closed = False
        self._poisoned_reason: str | None = None
        self._output_dir: Path | None = None
        self._launch_challenge: str | None = None
        self._stream_session_id = secrets.token_hex(16)
        self._readiness_receipt: OrionReadinessReceipt | None = None
        self._frame_counter = 0
        self._request_sequence = 0
        self._last_receipt_sha256 = ZERO_RECEIPT_SHA256
        self._seen_receipts: set[str] = set()
        self._stdout_queue: queue.Queue[tuple[str, str | None]] = queue.Queue()
        self._stdout_thread: threading.Thread | None = None

    def start(self) -> "PersistentOrionWorker":
        with self._lock:
            if self._poisoned_reason is not None:
                raise PersistentWorkerError(
                    f"worker is poisoned: {self._poisoned_reason}"
                )
            if self._closed:
                raise PersistentWorkerError(
                    "worker is single-use after close; construct a new worker"
                )
            if self._proc is not None:
                return self
            self._output_dir = Path(tempfile.mkdtemp(prefix="orion-depth-out-"))
            self._launch_challenge = secrets.token_hex(32)
            command = [
                str(self._binary),
                "depth-serve",
                "--launch-challenge",
                self._launch_challenge,
                "--export-dir",
                str(self._export_dir),
                "--embeddings",
                str(self._embeddings_path),
                "--max-compile",
                str(self._max_compiles),
            ]
            if self._audio_head_path is not None:
                command += ["--audio-head", str(self._audio_head_path)]
            if self._seqpack:
                command += ["--seqpack"]
            try:
                self._proc = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
                self._start_stdout_reader()
                line = self._read_stdout_line(timeout=self._startup_timeout_s)
                if line is None:
                    raise PersistentWorkerError(
                        "worker did not send protocol-v2 readiness"
                    )
                self._readiness_receipt = self._parse_readiness(
                    self._decode_object(line)
                )
                return self
            except BaseException as exc:
                self._poison_locked(f"startup failed: {exc}")
                raise

    def close(self) -> None:
        with self._lock:
            if self._closed and self._proc is None:
                self._cleanup_output_dir()
                return
            self._closed = True
            proc = self._proc
            if proc is not None and self._poisoned_reason is None:
                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.write(
                            b'{"protocol_version":2,"cmd":"shutdown"}\n'
                        )
                        proc.stdin.flush()
                    line = self._read_stdout_line(timeout=5.0)
                    if line is None:
                        raise PersistentWorkerProtocolError(
                            "worker did not acknowledge shutdown"
                        )
                    self._validate_shutdown(self._decode_object(line))
                except BaseException as exc:
                    self._poison_locked(f"shutdown failed: {exc}")
                else:
                    self._terminate_process_locked(force=False)
            else:
                self._terminate_process_locked(force=True)
            self._cleanup_output_dir()

    def __enter__(self) -> "PersistentOrionWorker":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def compile_count(self) -> int:
        return (
            self._readiness_receipt.startup_compile_count
            if self._readiness_receipt
            else 0
        )

    @property
    def output_dir(self) -> Path | None:
        return self._output_dir

    @property
    def readiness_receipt(self) -> OrionReadinessReceipt | None:
        return self._readiness_receipt

    @property
    def accepted_receipt_chain_head_sha256(self) -> str:
        """Return the accepted receipt digest preceding the next request."""
        with self._lock:
            return self._last_receipt_sha256

    @property
    def stream_session_id(self) -> str:
        return self._stream_session_id

    @property
    def poisoned(self) -> bool:
        return self._poisoned_reason is not None

    def eval_depth_frame(
        self,
        *,
        hidden_cond: np.ndarray,
        hidden_uncond: np.ndarray,
        c0_token: int,
        cfg_gamma: float = 3.0,
        logical_frame_id: int | None = None,
    ) -> OrionFrameReceipt:
        cond = _coerce_hidden(hidden_cond, "hidden_cond")
        uncond = _coerce_hidden(hidden_uncond, "hidden_uncond")
        if not _is_int(c0_token) or not 0 <= c0_token <= 2049:
            raise ValueError("c0_token must be an integer in [0, 2049]")
        if type(cfg_gamma) is not float or not math.isfinite(cfg_gamma) or not 0.0 <= cfg_gamma <= 100.0:
            raise ValueError("cfg_gamma must be a finite builtin float in [0, 100]")
        gamma = 0.0 if cfg_gamma == 0.0 else cfg_gamma
        cond_bytes = cond.tobytes()
        uncond_bytes = uncond.tobytes()

        with self._lock:
            self._require_ready_locked()
            assert self._readiness_receipt is not None
            assert self._output_dir is not None
            assert self._proc is not None and self._proc.stdin is not None
            logical = self._frame_counter if logical_frame_id is None else logical_frame_id
            sequence = self._request_sequence
            if not _is_int(logical) or not 0 <= logical <= _MAX_SAFE_JSON_INTEGER:
                raise ValueError("logical_frame_id must be an unsigned protocol integer")
            if not _is_int(sequence) or not 0 <= sequence <= _MAX_SAFE_JSON_INTEGER:
                raise ValueError("request_sequence must be an unsigned protocol integer")
            self._frame_counter = max(self._frame_counter, logical + 1)
            self._request_sequence += 1
            request_id = secrets.token_hex(16)
            nonce = secrets.token_hex(32)
            cond_sha = _sha256(cond_bytes)
            uncond_sha = _sha256(uncond_bytes)
            semantic_sha = semantic_request_sha256(
                worker_session_id=self._readiness_receipt.worker_session_id,
                stream_session_id=self._stream_session_id,
                logical_frame_id=logical,
                request_id=request_id,
                request_sequence=sequence,
                launch_challenge=self._readiness_receipt.launch_challenge,
                challenge_nonce=nonce,
                c0=int(c0_token),
                gamma=gamma,
                hidden_cond_sha256=cond_sha,
                hidden_uncond_sha256=uncond_sha,
                program_set_digest=self._readiness_receipt.program_set_digest,
            )
            identity = _RequestIdentity(
                stream_session_id=self._stream_session_id,
                logical_frame_id=logical,
                request_id=request_id,
                request_sequence=sequence,
                challenge_nonce=nonce,
                hidden_cond_sha256=cond_sha,
                hidden_uncond_sha256=uncond_sha,
                semantic_request_sha256=semantic_sha,
                program_set_digest=self._readiness_receipt.program_set_digest,
            )
            request = self._build_request(
                cond_b64=base64.b64encode(cond_bytes).decode("ascii"),
                uncond_b64=base64.b64encode(uncond_bytes).decode("ascii"),
                output_dir=self._output_dir,
                c0_token=c0_token,
                cfg_gamma=gamma,
                identity=identity,
            )
            tokens_path = self._output_dir / "tokens.bin"
            try:
                tokens_path.unlink()
            except FileNotFoundError:
                pass
            try:
                self._proc.stdin.write(
                    (json.dumps(request, separators=(",", ":")) + "\n").encode()
                )
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self._poison_locked(f"stdin write failed: {exc}")
                raise PersistentWorkerError("worker stdin write failed") from exc
            receipt: OrionFrameReceipt | None = None
            receipt_accepted = False
            try:
                line = self._read_stdout_line(timeout=self._frame_timeout_s)
                if line is None:
                    raise PersistentWorkerError("worker frame response timeout")
                response = self._decode_object(line)
                receipt = self._parse_response(response, identity)
                self._accept_receipt_locked(receipt)
                receipt_accepted = True
                if not receipt.ok:
                    raise _error_for(receipt.error, logical, receipt=receipt)
                self._validate_tokens_artifact(receipt, tokens_path)
            except PersistentWorkerError as exc:
                # Only an accepted native failure receipt leaves the process in
                # a known chained state. Every malformed, unaccepted, or
                # post-acceptance success failure is unsafe to reuse.
                if not receipt_accepted or receipt is None or receipt.ok:
                    self._poison_locked(f"frame validation failed: {exc}")
                    if receipt_accepted and receipt is not None and exc.receipt is None:
                        exc.receipt = receipt
                raise
            return receipt

    @staticmethod
    def _build_request(
        *,
        cond_b64: str,
        uncond_b64: str,
        output_dir: Path,
        c0_token: int,
        cfg_gamma: float,
        identity: _RequestIdentity,
    ) -> dict[str, Any]:
        return {
            "protocol_version": 2,
            "hidden_cond_b64": cond_b64,
            "hidden_uncond_b64": uncond_b64,
            "output_dir": str(output_dir),
            "c0": int(c0_token),
            "gamma": float(cfg_gamma),
            "stream_session_id": identity.stream_session_id,
            "logical_frame_id": identity.logical_frame_id,
            "request_id": identity.request_id,
            "request_sequence": identity.request_sequence,
            "challenge_nonce": identity.challenge_nonce,
            "hidden_cond_sha256": identity.hidden_cond_sha256,
            "hidden_uncond_sha256": identity.hidden_uncond_sha256,
            "semantic_request_sha256": identity.semantic_request_sha256,
            "program_set_digest": identity.program_set_digest,
        }

    def _parse_readiness(
        self, value: Mapping[str, Any]
    ) -> OrionReadinessReceipt:
        expected = {
            "protocol_version",
            "ready",
            "receipt_schema",
            "worker_session_id",
            "launch_challenge",
            "pid",
            "start_monotonic_ns",
            "mode",
            "startup_compile_count",
            "expected_private_evals_per_frame",
            "final_norm_placement",
            "audio_head_placement",
            "cfg_placement",
            "sampler_placement",
            "program_set_digest",
        }
        self._exact_keys(value, expected, "readiness")
        mode = "seqpack" if self._seqpack else "separate"
        fixed = {
            "protocol_version": 2,
            "ready": True,
            "receipt_schema": RECEIPT_SCHEMA,
            "launch_challenge": self._launch_challenge,
            "mode": mode,
            "startup_compile_count": 4 if self._seqpack else 5,
            "expected_private_evals_per_frame": 60 if self._seqpack else 150,
            "final_norm_placement": (
                "cpu-checked-rmsnorm" if self._seqpack else "ane-private"
            ),
            "audio_head_placement": "cpu-accelerate",
            "cfg_placement": "cpu-vdsp",
            "sampler_placement": "cpu-argmax",
        }
        for name, expected_value in fixed.items():
            if value.get(name) != expected_value:
                raise PersistentWorkerProtocolError(
                    f"readiness {name} mismatch"
                )
        for name in (
            "protocol_version",
            "startup_compile_count",
            "expected_private_evals_per_frame",
            "pid",
            "start_monotonic_ns",
        ):
            _require_uint(value[name], f"readiness.{name}")
        worker_session_id = value["worker_session_id"]
        try:
            parsed_uuid = uuid.UUID(worker_session_id)
        except (AttributeError, TypeError, ValueError) as exc:
            raise PersistentWorkerProtocolError(
                "worker_session_id must be a lowercase UUID"
            ) from exc
        if str(parsed_uuid) != worker_session_id:
            raise PersistentWorkerProtocolError(
                "worker_session_id must be a lowercase canonical UUID"
            )
        _require_sha(value["program_set_digest"], "program_set_digest")
        return OrionReadinessReceipt(
            protocol_version=value["protocol_version"],
            receipt_schema=value["receipt_schema"],
            worker_session_id=worker_session_id,
            launch_challenge=value["launch_challenge"],
            pid=value["pid"],
            start_monotonic_ns=value["start_monotonic_ns"],
            mode=value["mode"],
            startup_compile_count=value["startup_compile_count"],
            expected_private_evals_per_frame=value[
                "expected_private_evals_per_frame"
            ],
            final_norm_placement=value["final_norm_placement"],
            audio_head_placement=value["audio_head_placement"],
            cfg_placement=value["cfg_placement"],
            sampler_placement=value["sampler_placement"],
            program_set_digest=value["program_set_digest"],
        )

    def _parse_response(
        self,
        value: Mapping[str, Any],
        identity: _RequestIdentity,
        tokens_path: Path | None = None,
    ) -> OrionFrameReceipt:
        self._check_version(value)
        if value.get("ok") is True:
            receipt = self._parse_chained_receipt(value, identity, success=True)
            assert receipt.tokens is not None
            token_bytes = np.asarray(receipt.tokens, dtype=np.dtype("<i4")).tobytes()
            if receipt.token_sha256 != _sha256(token_bytes):
                raise PersistentWorkerProtocolError("token_sha256 mismatch")
            if tokens_path is not None:
                self._validate_tokens_artifact(receipt, tokens_path)
            return receipt
        if value.get("ok") is False and "receipt_sha256" in value:
            return self._parse_chained_receipt(value, identity, success=False)
        self._validate_unreceipted_error(value, identity)
        raise _error_for(value.get("error"), identity.logical_frame_id)

    @staticmethod
    def _validate_tokens_artifact(
        receipt: OrionFrameReceipt, tokens_path: Path
    ) -> None:
        """Validate the host-owned output only after receipt-chain acceptance."""
        assert receipt.tokens is not None
        token_bytes = np.asarray(receipt.tokens, dtype=np.dtype("<i4")).tobytes()
        try:
            disk_bytes = tokens_path.read_bytes()
        except OSError as exc:
            raise PersistentWorkerOutputError(
                f"could not read tokens.bin: {exc}", receipt=receipt
            ) from exc
        if disk_bytes != token_bytes:
            raise PersistentWorkerOutputError(
                "tokens.bin does not match receipt tokens", receipt=receipt
            )
        if receipt.tokens_bin_sha256 != _sha256(disk_bytes):
            raise PersistentWorkerOutputError(
                "tokens_bin_sha256 mismatch", receipt=receipt
            )

    def _parse_chained_receipt(
        self,
        value: Mapping[str, Any],
        identity: _RequestIdentity,
        *,
        success: bool,
    ) -> OrionFrameReceipt:
        base = {
            "protocol_version",
            "receipt_schema",
            "ok",
            "worker_session_id",
            "stream_session_id",
            "logical_frame_id",
            "request_id",
            "request_sequence",
            "challenge_nonce",
            "hidden_cond_sha256",
            "hidden_uncond_sha256",
            "semantic_request_sha256",
            "program_set_digest",
            "previous_receipt_sha256",
            "private_invocation_known",
            "private_invocations_expected",
            "private_invocations_actual",
            "private_invocations_successful",
            "private_invocations_failed",
            "private_invocations_by_program",
            "compile_count_before",
            "compile_count_after",
            "compile_count_delta",
            "native_fallback_used",
            "frame_start_monotonic_ns",
            "frame_end_monotonic_ns",
            "frame_duration_ns",
            "output_placement",
            "receipt_sha256",
        }
        expected = base | (
            {"tokens", "token_sha256", "tokens_bin_sha256"}
            if success
            else {"error"}
        )
        self._exact_keys(value, expected, "receipt")
        if value["ok"] is not success:
            raise PersistentWorkerProtocolError("receipt ok value mismatch")
        assert self._readiness_receipt is not None
        fixed = {
            "receipt_schema": RECEIPT_SCHEMA,
            "worker_session_id": self._readiness_receipt.worker_session_id,
            "stream_session_id": identity.stream_session_id,
            "logical_frame_id": identity.logical_frame_id,
            "request_id": identity.request_id,
            "request_sequence": identity.request_sequence,
            "challenge_nonce": identity.challenge_nonce,
            "hidden_cond_sha256": identity.hidden_cond_sha256,
            "hidden_uncond_sha256": identity.hidden_uncond_sha256,
            "semantic_request_sha256": identity.semantic_request_sha256,
            "program_set_digest": identity.program_set_digest,
            "previous_receipt_sha256": self._last_receipt_sha256,
            "private_invocation_known": True,
            "private_invocations_expected": 60 if self._seqpack else 150,
            "native_fallback_used": False,
            "output_placement": "host-memory+atomic-tokens-bin",
        }
        for name, expected_value in fixed.items():
            if value.get(name) != expected_value:
                raise PersistentWorkerProtocolError(f"receipt {name} mismatch")
        if not success and not isinstance(value.get("error"), str):
            raise PersistentWorkerProtocolError("failure receipt error must be a string")

        programs = value["private_invocations_by_program"]
        if not isinstance(programs, dict) or set(programs) != set(_PROGRAM_NAMES):
            raise PersistentWorkerProtocolError(
                "invalid private_invocations_by_program"
            )
        expected_per_program = {
            f"layer{i}": 15 if self._seqpack else 30 for i in range(4)
        }
        expected_per_program["final_norm"] = 0 if self._seqpack else 30
        parsed_programs: dict[str, OrionProgramEvalCounts] = {}
        totals = {name: 0 for name in _COUNTER_NAMES}
        for program in _PROGRAM_NAMES:
            counters = programs[program]
            if not isinstance(counters, dict) or set(counters) != set(_COUNTER_NAMES):
                raise PersistentWorkerProtocolError("invalid program counters")
            parsed = {
                name: _require_uint(counters[name], f"{program}.{name}")
                for name in _COUNTER_NAMES
            }
            if parsed["expected"] != expected_per_program[program]:
                raise PersistentWorkerProtocolError(
                    "unexpected program evaluation count"
                )
            if parsed["actual"] != parsed["successful"] + parsed["failed"]:
                raise PersistentWorkerProtocolError("inconsistent program counters")
            for name in _COUNTER_NAMES:
                totals[name] += parsed[name]
            parsed_programs[program] = OrionProgramEvalCounts(**parsed)
        for name in _COUNTER_NAMES:
            total = _require_uint(value[f"private_invocations_{name}"], name)
            if total != totals[name]:
                raise PersistentWorkerProtocolError("counter total mismatch")
        if success and (
            totals["actual"] != totals["expected"]
            or totals["successful"] != totals["expected"]
            or totals["failed"] != 0
        ):
            raise PersistentWorkerProtocolError(
                "incomplete success evaluation counts"
            )

        for name in (
            "compile_count_before",
            "compile_count_after",
            "compile_count_delta",
            "frame_start_monotonic_ns",
            "frame_end_monotonic_ns",
            "frame_duration_ns",
        ):
            _require_uint(value[name], name)
        if (
            value["compile_count_after"] - value["compile_count_before"]
            != value["compile_count_delta"]
        ):
            raise PersistentWorkerProtocolError("compile delta arithmetic mismatch")
        if success and value["compile_count_delta"] != 0:
            raise PersistentWorkerProtocolError(
                "successful frame compiled natively"
            )
        if (
            value["frame_end_monotonic_ns"]
            - value["frame_start_monotonic_ns"]
            != value["frame_duration_ns"]
        ):
            raise PersistentWorkerProtocolError("duration arithmetic mismatch")
        duration_ms = value["frame_duration_ns"] / 1_000_000.0
        if not math.isfinite(duration_ms):
            raise PersistentWorkerProtocolError("frame timing is not finite")

        tokens: tuple[int, ...] | None = None
        token_sha: str | None = None
        tokens_bin_sha: str | None = None
        if success:
            raw_tokens = value["tokens"]
            if (
                not isinstance(raw_tokens, list)
                or len(raw_tokens) != NUM_CODEBOOK_STEPS
                or any(
                    not _is_int(token) or not 0 <= token < _TOKEN_VOCAB_SIZE
                    for token in raw_tokens
                )
            ):
                raise PersistentWorkerProtocolError("invalid tokens")
            tokens = tuple(raw_tokens)
            token_sha = _require_sha(value["token_sha256"], "token_sha256")
            tokens_bin_sha = _require_sha(
                value["tokens_bin_sha256"], "tokens_bin_sha256"
            )

        digest = _require_sha(value["receipt_sha256"], "receipt_sha256")
        try:
            computed = receipt_sha256(value)
        except (ValueError, TypeError, KeyError, struct.error, OverflowError) as exc:
            raise PersistentWorkerProtocolError(
                f"receipt digest could not be recomputed: {exc}"
            ) from exc
        if digest != computed:
            raise PersistentWorkerProtocolError("receipt digest mismatch")
        if digest in self._seen_receipts:
            raise PersistentWorkerProtocolError("replayed receipt")
        return OrionFrameReceipt(
            protocol_version=value["protocol_version"],
            receipt_schema=value["receipt_schema"],
            ok=success,
            error=None if success else value["error"],
            worker_session_id=value["worker_session_id"],
            stream_session_id=value["stream_session_id"],
            logical_frame_id=value["logical_frame_id"],
            request_id=value["request_id"],
            request_sequence=value["request_sequence"],
            challenge_nonce=value["challenge_nonce"],
            hidden_cond_sha256=value["hidden_cond_sha256"],
            hidden_uncond_sha256=value["hidden_uncond_sha256"],
            semantic_request_sha256=value["semantic_request_sha256"],
            program_set_digest=value["program_set_digest"],
            previous_receipt_sha256=value["previous_receipt_sha256"],
            private_invocation_known=value["private_invocation_known"],
            private_invocations_expected=value["private_invocations_expected"],
            private_invocations_actual=value["private_invocations_actual"],
            private_invocations_successful=value["private_invocations_successful"],
            private_invocations_failed=value["private_invocations_failed"],
            private_invocations_by_program=parsed_programs,
            compile_count_before=value["compile_count_before"],
            compile_count_after=value["compile_count_after"],
            compile_count_delta=value["compile_count_delta"],
            native_fallback_used=value["native_fallback_used"],
            frame_start_monotonic_ns=value["frame_start_monotonic_ns"],
            frame_end_monotonic_ns=value["frame_end_monotonic_ns"],
            frame_duration_ns=value["frame_duration_ns"],
            tokens=tokens,
            token_sha256=token_sha,
            tokens_bin_sha256=tokens_bin_sha,
            output_placement=value["output_placement"],
            receipt_sha256=digest,
        )

    def _validate_unreceipted_error(
        self, value: Mapping[str, Any], identity: _RequestIdentity
    ) -> None:
        required = {"protocol_version", "ok", "error"}
        optional = {
            "stream_session_id",
            "logical_frame_id",
            "request_id",
            "request_sequence",
        }
        if not required <= set(value) or not set(value) <= required | optional:
            raise PersistentWorkerProtocolError("malformed unreceipted error")
        if value.get("ok") is not False or not isinstance(value.get("error"), str):
            raise PersistentWorkerProtocolError("malformed unreceipted error")
        for name in optional & set(value):
            if value[name] != getattr(identity, name):
                raise PersistentWorkerProtocolError(
                    f"unreceipted error {name} mismatch"
                )

    def _accept_receipt_locked(self, receipt: OrionFrameReceipt) -> None:
        if receipt.previous_receipt_sha256 != self._last_receipt_sha256:
            raise PersistentWorkerProtocolError("receipt chain mismatch")
        if receipt.receipt_sha256 in self._seen_receipts:
            raise PersistentWorkerProtocolError("replayed receipt")
        self._last_receipt_sha256 = receipt.receipt_sha256
        self._seen_receipts.add(receipt.receipt_sha256)

    def _require_ready_locked(self) -> None:
        if self._poisoned_reason is not None:
            raise PersistentWorkerError(
                f"worker is poisoned: {self._poisoned_reason}"
            )
        if (
            self._closed
            or self._proc is None
            or self._output_dir is None
            or self._readiness_receipt is None
        ):
            raise PersistentWorkerError("worker readiness is not established")

    def _start_stdout_reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stdout = self._proc.stdout

        def read_forever() -> None:
            try:
                while True:
                    line = stdout.readline()
                    if not line:
                        self._stdout_queue.put(("eof", None))
                        return
                    self._stdout_queue.put(
                        (
                            "line",
                            line.decode("utf-8", errors="replace").rstrip("\r\n"),
                        )
                    )
            except (OSError, ValueError) as exc:
                self._stdout_queue.put(("error", str(exc)))

        self._stdout_thread = threading.Thread(target=read_forever, daemon=True)
        self._stdout_thread.start()

    def _read_stdout_line(self, *, timeout: float) -> str | None:
        try:
            kind, payload = self._stdout_queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if kind == "line":
            return payload
        if kind == "error":
            raise PersistentWorkerError(f"worker stdout reader failed: {payload}")
        raise PersistentWorkerError("worker stdout closed unexpectedly")

    def _poison_locked(self, reason: str) -> None:
        if self._poisoned_reason is None:
            self._poisoned_reason = reason
        self._closed = True
        self._terminate_process_locked(force=True)
        self._cleanup_output_dir()

    def _terminate_process_locked(self, *, force: bool) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if force:
                proc.terminate()
            proc.wait(timeout=2.0 if force else 5.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
            except OSError:
                pass
        for pipe_name in ("stdin", "stdout", "stderr"):
            pipe = getattr(proc, pipe_name, None)
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass

    def _cleanup_output_dir(self) -> None:
        if self._output_dir is not None:
            shutil.rmtree(self._output_dir, ignore_errors=True)
            self._output_dir = None

    def _validate_shutdown(self, value: Mapping[str, Any]) -> None:
        self._exact_keys(
            value,
            {"protocol_version", "ok", "shutdown", "worker_session_id"},
            "shutdown response",
        )
        assert self._readiness_receipt is not None
        if value != {
            "protocol_version": 2,
            "ok": True,
            "shutdown": True,
            "worker_session_id": self._readiness_receipt.worker_session_id,
        }:
            raise PersistentWorkerProtocolError("shutdown response mismatch")

    @staticmethod
    def _decode_object(line: str) -> dict[str, Any]:
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PersistentWorkerProtocolError(
                "worker response was not JSON"
            ) from exc
        if not isinstance(value, dict):
            raise PersistentWorkerProtocolError("worker response must be an object")
        return value

    @staticmethod
    def _exact_keys(
        value: Mapping[str, Any], expected: set[str], context: str
    ) -> None:
        if set(value) != expected:
            raise PersistentWorkerProtocolError(
                f"{context} exact schema mismatch: "
                f"missing={sorted(expected - set(value))}, "
                f"unknown={sorted(set(value) - expected)}"
            )

    @staticmethod
    def _check_version(value: Mapping[str, Any]) -> None:
        if (
            not _is_int(value.get("protocol_version"))
            or value.get("protocol_version") != 2
        ):
            raise PersistentWorkerProtocolError("protocol_version mismatch")


__all__ = [
    "DEPTH_SERVE_PROTOCOL_VERSION",
    "RECEIPT_SCHEMA",
    "ZERO_RECEIPT_SHA256",
    "OrionFrameReceipt",
    "OrionProgramEvalCounts",
    "OrionReadinessReceipt",
    "PersistentOrionWorker",
    "PersistentWorkerError",
    "PersistentWorkerEvalError",
    "PersistentWorkerFatalError",
    "PersistentWorkerOutputError",
    "PersistentWorkerProtocolError",
    "receipt_sha256",
    "semantic_request_sha256",
]
