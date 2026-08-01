"""Protocol-envelope tests for the persistent Orion depth worker.

These tests pin the depth-serve v1 wire protocol as seen by the host client
(:mod:`voxtream.backends.orion.persistent_worker`) with NO dependency on the
Orion binary or Apple Neural Engine hardware. They cover three layers:

  1. Request envelope construction: every frame request carries
     ``protocol_version: 1`` (as a JSON integer, not a bool), an ``output_dir``,
     the two canonical base64 hidden tensors, and the scalar fields — and
     nothing else (strict schema).
  2. Response envelope parsing: readiness, success, and error envelopes are
     parsed correctly; ``protocol_version`` is enforced on every inbound
     envelope; the success path returns exactly 15 integer tokens; malformed
     tokens / non-integer tokens fail closed.
  3. Stable error-code mapping: each documented worker ``error`` string maps to
     the right :class:`PersistentWorkerError` subclass; unknown codes raise the
     base class (fail closed); the shutdown request is versioned.

A fake stdio transport (:class:`_FakeTransport`) stands in for the
``subprocess.Popen`` so the full start/eval/close lifecycle can be exercised
without spawning ``orion depth-serve``.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voxtream.backends.orion.persistent_worker import (
    DEPTH_SERVE_PROTOCOL_VERSION,
    PersistentOrionWorker,
    PersistentWorkerError,
    PersistentWorkerEvalError,
    PersistentWorkerFatalError,
    PersistentWorkerOutputError,
    PersistentWorkerProtocolError,
    _ERROR_MAP,
    _error_for,
)
from voxtream.backends.orion.runner import HIDDEN_DTYPE, HIDDEN_SHAPE

# Every documented error string from Orion/docs/depth_serve_protocol.md, plus
# the additional internal codes the worker emits (invalid-request-schema,
# unterminated-request, request-handler-failed) that are observable on stdout.
DOCUMENTED_ERROR_CODES = [
    "request-too-large",
    "empty-request",
    "invalid-json-object",
    "unsupported-protocol-version",
    "invalid-command",
    "invalid-frame-id",
    "invalid-c0",
    "invalid-gamma",
    "invalid-output-dir",
    "invalid-hidden-input-method",
    "invalid-input-dir",
    "invalid-hidden-tensor-files",
    "invalid-hidden-tensor-base64",
    "eval-failed",
    "output-write-failed",
    "response-encode-failed",
    # Internal / transport codes also emitted by the worker on stdout.
    "invalid-request-schema",
    "unterminated-request",
    "request-handler-failed",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hidden(fill: float = 0.0) -> np.ndarray:
    """A valid ``[1, 1024, 1, 32]`` fp16 hidden-state tensor."""
    return np.full(HIDDEN_SHAPE, fill, dtype=HIDDEN_DTYPE)


def _canonical_b64(arr: np.ndarray) -> str:
    """Canonical standard base64 of a tensor's bytes (what the worker expects)."""
    return base64.b64encode(arr.astype(HIDDEN_DTYPE).tobytes()).decode("ascii")


class _FakeStdin:
    """Captures lines written to the worker's stdin."""

    def __init__(self, transport: "_FakeTransport") -> None:
        self._transport = transport
        self.closed = False

    def write(self, data: bytes) -> int:
        self._transport.requests.append(data)
        return len(data)

    def flush(self) -> None:  # noqa: D401 - synchronous transport
        pass


class _FakeStdout:
    """Yields queued response lines to ``readline``, reading the list live.

    Reads lazily from ``transport.responses`` (a shared ``list[str | None]``)
    so a test can queue a response AFTER constructing the transport. Each
    string is emitted verbatim (newline appended if missing) on the next
    ``readline`` call; a ``None`` entry signals EOF. An empty queue also
    returns EOF (empty bytes).
    """

    def __init__(self, transport: "_FakeTransport") -> None:
        self._transport = transport

    def readline(self) -> bytes:
        if not self._transport.responses:
            return b""  # EOF
        r = self._transport.responses.pop(0)
        if r is None:
            return b""  # EOF
        return ((r if r.endswith("\n") else r + "\n").encode())


class _FakeStderr:
    """Empty stderr stand-in for the non-blocking reader."""

    def readline(self) -> bytes:
        return b""


class _FakeTransport:
    """Minimal Popen-like object the worker talks to.

    The worker writes JSON request lines to ``stdin`` (captured in
    :attr:`requests`) and reads versioned JSON response lines from
    ``stdout`` (pre-queued in :attr:`responses``). Tests populate
    :attr:`responses` before driving the worker.
    """

    def __init__(self) -> None:
        self.requests: list[bytes] = []
        self.responses: list[str | None] = []
        self.stdin = _FakeStdin(self)
        self.stdout = _FakeStdout(self)
        self.stderr = _FakeStderr()

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass


def _make_worker(transport: _FakeTransport, tmp_path: Path) -> PersistentOrionWorker:
    """Build a worker wired to the fake transport (no real subprocess)."""
    w = PersistentOrionWorker(
        export_dir=tmp_path / "export",
        embeddings_path=tmp_path / "emb.bin",
        orion_binary=tmp_path / "orion",
        startup_timeout_s=1.0,
        frame_timeout_s=1.0,
    )
    w._proc = transport  # type: ignore[assignment]
    return w


def _drive_eval(
    transport: _FakeTransport,
    tmp_path: Path,
    *,
    response: str | None,
) -> tuple[dict[str, Any], Any]:
    """Run one eval against ``response``; return (parsed_request, result_or_exc).

    The worker is started with a ready envelope already consumed, then a single
    frame request is issued. The captured request JSON is returned so the test
    can assert on its shape; the eval result (tokens tuple or raised exception)
    is the second element.
    """
    transport.responses.clear()
    transport.responses.append(response)
    w = _make_worker(transport, tmp_path)
    # Pretend the worker already handed back a ready envelope and allocate the
    # output_dir the way start() does, without spawning a process.
    import tempfile

    w._output_dir = Path(tempfile.mkdtemp(prefix="orion-test-out-"))
    w._compile_count = 5
    result: Any
    try:
        result = w.eval_depth_frame(
            hidden_cond=_hidden(1.0),
            hidden_uncond=_hidden(2.0),
            c0_token=42,
            cfg_gamma=3.0,
        )
    except BaseException as exc:  # noqa: BLE001 - test wants any failure
        result = exc
    req = json.loads(transport.requests[-1].decode("utf-8"))
    return req, result


# ---------------------------------------------------------------------------
# 1. Request envelope construction
# ---------------------------------------------------------------------------


def test_protocol_version_constant():
    """The client speaks depth-serve protocol v1."""
    assert DEPTH_SERVE_PROTOCOL_VERSION == 1


def test_request_envelope_has_protocol_version_one():
    """Every frame request carries protocol_version as exact integer 1."""
    req = PersistentOrionWorker._build_request(
        cond_b64=_canonical_b64(_hidden()),
        uncond_b64=_canonical_b64(_hidden()),
        output_dir=Path("/tmp/out"),
        c0_token=0,
        cfg_gamma=3.0,
        frame_id=7,
    )
    assert req["protocol_version"] == 1
    assert isinstance(req["protocol_version"], int)
    assert not isinstance(req["protocol_version"], bool)  # JSON bool is rejected


def test_request_envelope_strict_schema():
    """The request has exactly the v1 inline-input fields and no extras."""
    req = PersistentOrionWorker._build_request(
        cond_b64="A",
        uncond_b64="B",
        output_dir=Path("/tmp/out"),
        c0_token=42,
        cfg_gamma=3.0,
        frame_id=7,
    )
    assert set(req.keys()) == {
        "protocol_version",
        "hidden_cond_b64",
        "hidden_uncond_b64",
        "output_dir",
        "c0",
        "gamma",
        "frame_id",
    }


def test_request_envelope_field_types_and_values():
    """output_dir is stringified; c0/gamma/frame_id are typed JSON scalars."""
    req = PersistentOrionWorker._build_request(
        cond_b64="A",
        uncond_b64="B",
        output_dir=Path("/tmp/out"),
        c0_token=42,
        cfg_gamma=3.5,
        frame_id=7,
    )
    assert req["output_dir"] == "/tmp/out"
    assert req["c0"] == 42 and isinstance(req["c0"], int)
    assert req["gamma"] == 3.5 and isinstance(req["gamma"], float)
    assert req["frame_id"] == 7 and isinstance(req["frame_id"], int)


def test_request_uses_canonical_base64():
    """The request base64 must equal the worker's canonical re-encoding."""
    arr = _hidden(1.0)
    req = PersistentOrionWorker._build_request(
        cond_b64=_canonical_b64(arr),
        uncond_b64=_canonical_b64(arr),
        output_dir=Path("/tmp/out"),
        c0_token=0,
        cfg_gamma=3.0,
        frame_id=0,
    )
    # Round-trips cleanly to exactly 65536 bytes (the strict length the worker
    # enforces: [1,1024,1,32] fp16).
    assert base64.b64decode(req["hidden_cond_b64"]) == arr.tobytes()
    assert len(base64.b64decode(req["hidden_cond_b64"])) == 65536


def test_eval_depth_frame_sends_versioned_request_with_output_dir(
    transport_and_tmp,
):
    """Driving eval_depth_frame writes a versioned request carrying output_dir."""
    transport, tmp_path = transport_and_tmp
    ok_resp = json.dumps({
        "protocol_version": 1,
        "ok": True,
        "frame_id": 0,
        "tokens": list(range(15)),
        "eval_ms": 12.3,
        "compile_count": 5,
    })
    req, result = _drive_eval(transport, tmp_path, response=ok_resp)
    # Request side.
    assert req["protocol_version"] == 1
    assert "output_dir" in req and req["output_dir"]
    assert req["c0"] == 42
    assert req["gamma"] == 3.0
    assert req["frame_id"] == 0
    # Response side succeeded with 15 tokens.
    assert isinstance(result, tuple)
    assert result == tuple(range(15))


# ---------------------------------------------------------------------------
# 2. Response envelope parsing (readiness + success + malformed)
# ---------------------------------------------------------------------------


def test_ready_envelope_versioned_and_parsed():
    """A versioned readiness envelope passes the version check (start path).

    start()'s readiness parse validates protocol_version then reads ready +
    compile_count; exercise the validation + fields directly to stay ANE-free.
    """
    ready = {"protocol_version": 1, "ready": True, "compile_count": 5}
    # Mirrors the start() readiness parse: version check first, then fields.
    PersistentOrionWorker._check_protocol_version(ready, context="ready handshake")
    assert ready["ready"] is True
    assert ready["compile_count"] == 5


def test_ready_envelope_missing_version_rejected():
    """A readiness envelope without protocol_version fails closed."""
    with pytest.raises(PersistentWorkerError, match="missing/invalid protocol_version"):
        PersistentOrionWorker._check_protocol_version(
            {"ready": True, "compile_count": 5}, context="ready handshake"
        )


def test_ready_envelope_wrong_version_rejected():
    """A readiness envelope speaking a future version is incompatible."""
    with pytest.raises(PersistentWorkerError, match="protocol_version mismatch"):
        PersistentOrionWorker._check_protocol_version(
            {"protocol_version": 2, "ready": True}, context="ready handshake"
        )


def test_success_envelope_must_be_versioned(transport_and_tmp):
    """A success response missing protocol_version is rejected."""
    transport, tmp_path = transport_and_tmp
    resp = json.dumps({"ok": True, "frame_id": 0, "tokens": [0] * 15})
    _, result = _drive_eval(transport, tmp_path, response=resp)
    assert isinstance(result, PersistentWorkerError)
    assert "protocol_version" in str(result)


def test_success_envelope_wrong_version_rejected(transport_and_tmp):
    """A success response speaking a different version fails closed."""
    transport, tmp_path = transport_and_tmp
    resp = json.dumps({
        "protocol_version": 2,
        "ok": True,
        "frame_id": 0,
        "tokens": [0] * 15,
    })
    _, result = _drive_eval(transport, tmp_path, response=resp)
    assert isinstance(result, PersistentWorkerError)
    assert "mismatch" in str(result)


def test_success_envelope_wrong_token_count_rejected(transport_and_tmp):
    """Fewer than 15 tokens is a malformed envelope (fail closed)."""
    transport, tmp_path = transport_and_tmp
    resp = json.dumps({
        "protocol_version": 1,
        "ok": True,
        "frame_id": 0,
        "tokens": [0, 1, 2],
    })
    _, result = _drive_eval(transport, tmp_path, response=resp)
    assert isinstance(result, PersistentWorkerError)
    assert "malformed tokens" in str(result)


def test_success_envelope_non_integer_token_rejected(transport_and_tmp):
    """A boolean/float token must not masquerade as an integer token."""
    transport, tmp_path = transport_and_tmp
    tokens = list(range(15))
    tokens[7] = True  # bool is an int subclass in Python but not a JSON int
    resp = json.dumps({
        "protocol_version": 1,
        "ok": True,
        "frame_id": 0,
        "tokens": tokens,
    })
    _, result = _drive_eval(transport, tmp_path, response=resp)
    # bool True serializes to JSON true; json.loads yields Python bool -> rejected.
    assert isinstance(result, PersistentWorkerError)
    assert "non-integer token" in str(result)


def test_non_json_response_rejected(transport_and_tmp):
    """A response line that is not JSON fails closed."""
    transport, tmp_path = transport_and_tmp
    _, result = _drive_eval(transport, tmp_path, response="not-json{")
    assert isinstance(result, PersistentWorkerError)
    assert "was not JSON" in str(result)


# ---------------------------------------------------------------------------
# 3. Stable error-code mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", DOCUMENTED_ERROR_CODES)
def test_every_documented_error_maps_to_a_subclass(code):
    """Each documented worker error code has a PersistentWorkerError subclass."""
    exc = _error_for(code, frame_id=3)
    assert isinstance(exc, PersistentWorkerError)
    assert type(exc) is not PersistentWorkerError  # a concrete subclass
    assert code in str(exc)


def test_eval_failed_maps_to_eval_error():
    assert type(_error_for("eval-failed", None)) is PersistentWorkerEvalError


def test_output_write_failed_maps_to_output_error():
    assert type(_error_for("output-write-failed", None)) is PersistentWorkerOutputError


def test_request_handler_failed_maps_to_fatal_error():
    assert type(_error_for("request-handler-failed", None)) is PersistentWorkerFatalError


@pytest.mark.parametrize(
    "code",
    [
        "unsupported-protocol-version",
        "invalid-gamma",
        "invalid-c0",
        "invalid-output-dir",
        "invalid-hidden-tensor-base64",
        "invalid-request-schema",
        "invalid-frame-id",
        "empty-request",
        "request-too-large",
        "invalid-json-object",
        "invalid-command",
        "invalid-hidden-input-method",
        "invalid-input-dir",
        "invalid-hidden-tensor-files",
        "response-encode-failed",
        "unterminated-request",
    ],
)
def test_protocol_errors_map_to_protocol_subclass(code):
    """Envelope/schema/framing errors map to the protocol subclass."""
    assert type(_error_for(code, None)) is PersistentWorkerProtocolError


def test_unknown_error_code_falls_back_to_base_class():
    """A novel code from a newer worker raises the base class (fail closed)."""
    exc = _error_for("some-new-future-code", frame_id=1)
    assert type(exc) is PersistentWorkerError
    assert "some-new-future-code" in str(exc)


def test_missing_error_code_falls_back_to_base_class():
    """A response with ok:false but no error string still fails closed."""
    exc = _error_for(None, None)
    assert type(exc) is PersistentWorkerError


def test_error_map_is_exhaustive_over_documented_codes():
    """Every code the protocol doc lists is present in the host error map."""
    missing = [c for c in DOCUMENTED_ERROR_CODES if c not in _ERROR_MAP]
    assert missing == [], f"unmapped documented codes: {missing}"


# ---------------------------------------------------------------------------
# Error envelopes through the full parse path
# ---------------------------------------------------------------------------


def test_error_envelope_raises_mapped_subclass(transport_and_tmp):
    """An error envelope surfaces the mapped subclass, not the base."""
    transport, tmp_path = transport_and_tmp
    resp = json.dumps({
        "protocol_version": 1,
        "ok": False,
        "frame_id": 0,
        "error": "eval-failed",
    })
    _, result = _drive_eval(transport, tmp_path, response=resp)
    assert isinstance(result, PersistentWorkerEvalError)
    assert "eval-failed" in str(result)


def test_error_envelope_includes_frame_id_when_present(transport_and_tmp):
    """The error message echoes the worker's frame_id when it provided one."""
    transport, tmp_path = transport_and_tmp
    resp = json.dumps({
        "protocol_version": 1,
        "ok": False,
        "frame_id": 99,
        "error": "invalid-gamma",
    })
    _, result = _drive_eval(transport, tmp_path, response=resp)
    assert isinstance(result, PersistentWorkerProtocolError)
    assert "frame 99" in str(result)


# ---------------------------------------------------------------------------
# 4. Shutdown is a versioned command request
# ---------------------------------------------------------------------------


def test_shutdown_sends_versioned_command(transport_and_tmp):
    """close() writes {protocol_version:1, cmd:shutdown} and is idempotent."""
    transport, tmp_path = transport_and_tmp
    w = _make_worker(transport, tmp_path)
    w.close()
    # The last captured request must be the versioned shutdown command.
    shutdown = json.loads(transport.requests[-1].decode("utf-8"))
    assert shutdown == {"protocol_version": 1, "cmd": "shutdown"}
    # Idempotent: a second close does not write again.
    n = len(transport.requests)
    w.close()
    assert len(transport.requests) == n


def test_output_dir_is_allocated_and_owned(tmp_path):
    """start-path allocates a real temp output_dir; close removes it.

    We exercise the output_dir lifecycle without spawning the worker by calling
    the same allocation the worker uses, then handing it to close()'s teardown.
    """
    import tempfile

    w = PersistentOrionWorker(
        export_dir=tmp_path / "export",
        embeddings_path=tmp_path / "emb.bin",
        orion_binary=tmp_path / "orion",
    )
    assert w.output_dir is None
    w._output_dir = Path(tempfile.mkdtemp(prefix="orion-test-out-"))
    out = w.output_dir
    assert out is not None and out.is_dir()
    w.close()
    assert not out.exists()
    assert w.output_dir is None


# ---------------------------------------------------------------------------
# pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def transport_and_tmp(tmp_path):
    """Provide a fresh fake transport plus a per-test tmp_path."""
    return _FakeTransport(), tmp_path
