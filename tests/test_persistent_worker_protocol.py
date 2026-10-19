"""Protocol-v2 validation tests for the persistent Orion depth worker.

All tests are pure Python and use fake stdio. No Orion process or ANE execution
is required.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.persistent_worker import (
    DEPTH_SERVE_PROTOCOL_VERSION,
    RECEIPT_SCHEMA,
    ZERO_RECEIPT_SHA256,
    OrionReadinessReceipt,
    PersistentOrionWorker,
    PersistentWorkerError,
    PersistentWorkerEvalError,
    PersistentWorkerFatalError,
    PersistentWorkerOutputError,
    PersistentWorkerProtocolError,
    _RequestIdentity,
    _ERROR_MAP,
    _error_for,
    receipt_sha256,
    semantic_request_sha256,
)
from voxtream.backends.orion.runner import HIDDEN_DTYPE, HIDDEN_SHAPE

WORKER_SESSION = "550e8400-e29b-41d4-a716-446655440000"
PROGRAM_DIGEST = "3" * 64


def _hidden(fill: float = 0.0) -> np.ndarray:
    return np.full(HIDDEN_SHAPE, fill, dtype=HIDDEN_DTYPE)


def _readiness(*, challenge: str, seqpack: bool = False) -> dict[str, Any]:
    return {
        "protocol_version": 2,
        "ready": True,
        "receipt_schema": RECEIPT_SCHEMA,
        "worker_session_id": WORKER_SESSION,
        "launch_challenge": challenge,
        "pid": 123,
        "start_monotonic_ns": 100,
        "mode": "seqpack" if seqpack else "separate",
        "startup_compile_count": 4 if seqpack else 5,
        "expected_private_evals_per_frame": 60 if seqpack else 150,
        "final_norm_placement": "cpu-checked-rmsnorm" if seqpack else "ane-private",
        "audio_head_placement": "cpu-accelerate",
        "cfg_placement": "cpu-vdsp",
        "sampler_placement": "cpu-argmax",
        "program_set_digest": PROGRAM_DIGEST,
    }


def _program_counts(*, seqpack: bool, failed: bool = False) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for name in ("layer0", "layer1", "layer2", "layer3"):
        expected = 15 if seqpack else 30
        counts[name] = {"expected": expected, "actual": expected, "successful": expected, "failed": 0}
    norm = 0 if seqpack else 30
    counts["final_norm"] = {"expected": norm, "actual": norm, "successful": norm, "failed": 0}
    if failed:
        counts["layer0"] = {"expected": counts["layer0"]["expected"], "actual": 1, "successful": 0, "failed": 1}
        for name in ("layer1", "layer2", "layer3", "final_norm"):
            counts[name] = {"expected": counts[name]["expected"], "actual": 0, "successful": 0, "failed": 0}
    return counts


def _orion_fixture_receipt(*, success: bool) -> dict[str, Any]:
    """Build the exact receipt transcript used by Orion's protocol-v2 fixture."""
    value: dict[str, Any] = {
        "receipt_schema": RECEIPT_SCHEMA,
        "ok": success,
        "worker_session_id": WORKER_SESSION,
        "stream_session_id": "stream-alpha",
        "logical_frame_id": 42,
        "request_id": "request-000042",
        "request_sequence": 7,
        "challenge_nonce": "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
        "hidden_cond_sha256": "1" * 64,
        "hidden_uncond_sha256": "2" * 64,
        "semantic_request_sha256": "53808229003275463352dc3f86f60f27e50b220b39e06ba42933b4acc787fc3a",
        "program_set_digest": "3" * 64,
        "previous_receipt_sha256": ZERO_RECEIPT_SHA256,
        "private_invocation_known": True,
        "private_invocations_expected": 60,
        "private_invocations_actual": 60 if success else 18,
        "private_invocations_successful": 60 if success else 17,
        "private_invocations_failed": 0 if success else 1,
        "private_invocations_by_program": {
            "layer0": {"expected": 15, "actual": 15, "successful": 15, "failed": 0},
            "layer1": {"expected": 15, "actual": 15 if success else 3, "successful": 15 if success else 2, "failed": 0 if success else 1},
            "layer2": {"expected": 15, "actual": 15 if success else 0, "successful": 15 if success else 0, "failed": 0},
            "layer3": {"expected": 15, "actual": 15 if success else 0, "successful": 15 if success else 0, "failed": 0},
            "final_norm": {"expected": 0, "actual": 0, "successful": 0, "failed": 0},
        },
        "compile_count_before": 4,
        "compile_count_after": 4,
        "compile_count_delta": 0,
        "native_fallback_used": False,
        "frame_start_monotonic_ns": 1_000_000,
        "frame_end_monotonic_ns": 2_000_000,
        "frame_duration_ns": 1_000_000,
        "output_placement": "host-memory+atomic-tokens-bin",
    }
    if success:
        tokens = tuple(range(100, 115))
        digest = hashlib.sha256(np.asarray(tokens, dtype=np.dtype("<i4")).tobytes()).hexdigest()
        value.update(tokens=list(tokens), token_sha256=digest, tokens_bin_sha256=digest)
    else:
        value["error"] = "private-evaluation-failed"
    value["receipt_sha256"] = receipt_sha256(value)
    return value


def _receipt(request: dict[str, Any], *, previous: str, tokens: tuple[int, ...] | None = tuple(range(15)), seqpack: bool = False, error: str | None = None) -> dict[str, Any]:
    success = error is None
    programs = _program_counts(seqpack=seqpack, failed=not success)
    totals = {name: sum(program[name] for program in programs.values()) for name in ("expected", "actual", "successful", "failed")}
    value: dict[str, Any] = {
        "protocol_version": 2, "receipt_schema": RECEIPT_SCHEMA, "ok": success,
        "worker_session_id": WORKER_SESSION, "stream_session_id": request["stream_session_id"],
        "logical_frame_id": request["logical_frame_id"], "request_id": request["request_id"],
        "request_sequence": request["request_sequence"], "challenge_nonce": request["challenge_nonce"],
        "hidden_cond_sha256": request["hidden_cond_sha256"], "hidden_uncond_sha256": request["hidden_uncond_sha256"],
        "semantic_request_sha256": request["semantic_request_sha256"], "program_set_digest": request["program_set_digest"],
        "previous_receipt_sha256": previous, "private_invocation_known": True,
        "private_invocations_expected": 60 if seqpack else 150,
        "private_invocations_actual": totals["actual"], "private_invocations_successful": totals["successful"],
        "private_invocations_failed": totals["failed"], "private_invocations_by_program": programs,
        "compile_count_before": 5, "compile_count_after": 5, "compile_count_delta": 0,
        "native_fallback_used": False, "frame_start_monotonic_ns": 1000,
        "frame_end_monotonic_ns": 2000, "frame_duration_ns": 1000,
        "output_placement": "host-memory+atomic-tokens-bin",
    }
    if success:
        assert tokens is not None
        digest = hashlib.sha256(np.asarray(tokens, dtype=np.dtype("<i4")).tobytes()).hexdigest()
        value.update(tokens=list(tokens), token_sha256=digest, tokens_bin_sha256=digest)
    else:
        value["error"] = error
    value["receipt_sha256"] = receipt_sha256(value)
    return value


class _FakeStdin:
    def __init__(self, transport: "_FakeTransport") -> None:
        self.transport = transport
        self.closed = False

    def write(self, data: bytes) -> int:
        self.transport.requests.append(data)
        if self.transport.on_write is not None:
            self.transport.on_write(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeStdout:
    def __init__(self, transport: "_FakeTransport") -> None:
        self.transport = transport
        self.closed = False

    def readline(self) -> bytes:
        item = self.transport.responses.get()
        return b"" if item is None else (item + "\n").encode()

    def close(self) -> None:
        self.closed = True
        self.transport.responses.put(None)


class _FakeStderr:
    def close(self) -> None:
        pass


class _FakeTransport:
    def __init__(self) -> None:
        import queue

        self.requests: list[bytes] = []
        self.responses: queue.Queue[str | None] = queue.Queue()
        self.on_write = None
        self.stdin = _FakeStdin(self)
        self.stdout = _FakeStdout(self)
        self.stderr = _FakeStderr()
        self.terminated = False
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None:
        self.terminated = True
        self.responses.put(None)

    def kill(self) -> None:
        self.killed = True
        self.responses.put(None)


def _ready_worker(tmp_path: Path, transport: _FakeTransport, *, frame_timeout_s: float = 1.0, seqpack: bool = False) -> PersistentOrionWorker:
    worker = PersistentOrionWorker(export_dir=tmp_path / "export", embeddings_path=tmp_path / "emb.bin", frame_timeout_s=frame_timeout_s, seqpack=seqpack)
    worker._proc = transport  # type: ignore[assignment]
    worker._output_dir = Path(tempfile.mkdtemp(prefix="orion-v2-test-"))
    worker._launch_challenge = "a" * 64
    worker._readiness_receipt = OrionReadinessReceipt(**{key: value for key, value in _readiness(challenge=worker._launch_challenge, seqpack=seqpack).items() if key != "ready"})
    worker._start_stdout_reader()
    return worker


def _request_from_transport(transport: _FakeTransport) -> dict[str, Any]:
    return json.loads(transport.requests[-1].decode())


def test_protocol_version_and_cross_language_semantic_fixture():
    assert DEPTH_SERVE_PROTOCOL_VERSION == 2
    assert semantic_request_sha256(worker_session_id=WORKER_SESSION, stream_session_id="stream-alpha", logical_frame_id=42, request_id="request-000042", request_sequence=7, launch_challenge="0123456789abcdef" * 4, challenge_nonce="abcdef0123456789abcdef0123456789" * 2, c0=2049, gamma=3.0, hidden_cond_sha256="1" * 64, hidden_uncond_sha256="2" * 64, program_set_digest="3" * 64) == "53808229003275463352dc3f86f60f27e50b220b39e06ba42933b4acc787fc3a"


def test_protocol_v2_orion_receipt_known_answers():
    assert receipt_sha256(_orion_fixture_receipt(success=True)) == "e60f295cc2515e969fbc60f47ac87616ad3ff3f8c4325055b61f969d33b74d76"
    assert receipt_sha256(_orion_fixture_receipt(success=False)) == "9c27e4c0fb313bf41366963750fff8cffe3d634c6c6b21cb80ecb817ee35405c"
    assert _orion_fixture_receipt(success=False)["error"] == "private-evaluation-failed"


def test_error_map_classifies_all_normative_errors():
    expected = {
        **{code: PersistentWorkerProtocolError for code in (
            "request-too-large", "unterminated-request", "empty-request", "invalid-json-object",
            "unsupported-protocol-version", "invalid-command", "invalid-request-schema",
            "invalid-hidden-input-method", "invalid-stream-session-id", "invalid-logical-frame-id",
            "invalid-request-id", "invalid-request-sequence", "invalid-challenge-nonce", "invalid-c0",
            "invalid-gamma", "program-set-digest-mismatch", "invalid-output-dir", "invalid-input-dir",
            "invalid-hidden-tensor-files", "invalid-hidden-tensor-base64", "hidden-cond-sha256-mismatch",
            "hidden-uncond-sha256-mismatch", "semantic-request-sha256-mismatch", "response-encode-failed",
        )},
        **{code: PersistentWorkerEvalError for code in (
            "private-evaluation-failed", "evaluation-preparation-failed", "host-rmsnorm-failed",
            "private-invocation-proof-incomplete", "compile-count-changed",
        )},
        "output-write-failed": PersistentWorkerOutputError,
        "request-handler-failed": PersistentWorkerFatalError,
    }
    assert set(_ERROR_MAP) == set(expected)
    assert all(isinstance(_error_for(code, 42), cls) for code, cls in expected.items())


def test_readiness_is_exact_and_requires_lowercase_uuid(tmp_path):
    worker = PersistentOrionWorker(export_dir=tmp_path / "export", embeddings_path=tmp_path / "emb")
    worker._launch_challenge = "a" * 64
    assert worker._parse_readiness(_readiness(challenge="a" * 64)).mode == "separate"
    bad = _readiness(challenge="a" * 64)
    bad["worker_session_id"] = WORKER_SESSION.upper()
    with pytest.raises(PersistentWorkerProtocolError, match="lowercase"):
        worker._parse_readiness(bad)
    extra = _readiness(challenge="a" * 64)
    extra["unknown"] = 1
    with pytest.raises(PersistentWorkerProtocolError, match="exact schema"):
        worker._parse_readiness(extra)


def test_v2_input_validation_rejects_coercions_and_canonicalizes_negative_zero(tmp_path):
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport)
    invalid = (
        {"c0_token": True}, {"c0_token": "1"}, {"c0_token": 1.0},
        {"logical_frame_id": True}, {"logical_frame_id": "1"}, {"logical_frame_id": 1.5},
        {"cfg_gamma": True}, {"cfg_gamma": "3.0"}, {"cfg_gamma": 3},
        {"cfg_gamma": np.float64(3.0)}, {"cfg_gamma": float("nan")},
    )
    for overrides in invalid:
        kwargs = {
            "hidden_cond": _hidden(),
            "hidden_uncond": _hidden(),
            "c0_token": 1,
        }
        kwargs.update(overrides)
        with pytest.raises(ValueError):
            worker.eval_depth_frame(**kwargs)
    assert transport.requests == []

    def respond(_: bytes) -> None:
        request = _request_from_transport(transport)
        tokens = tuple(range(15))
        (worker.output_dir / "tokens.bin").write_bytes(np.asarray(tokens, dtype=np.dtype("<i4")).tobytes())
        transport.responses.put(json.dumps(_receipt(request, previous=ZERO_RECEIPT_SHA256)))

    transport.on_write = respond
    worker.eval_depth_frame(hidden_cond=_hidden(), hidden_uncond=_hidden(), c0_token=1, cfg_gamma=-0.0)
    assert _request_from_transport(transport)["gamma"] == 0.0
    assert not np.signbit(_request_from_transport(transport)["gamma"])


def test_inline_request_exact_schema_and_ids_allocated_under_lock(tmp_path):
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport)

    def respond(_: bytes) -> None:
        request = _request_from_transport(transport)
        tokens = tuple(range(15))
        (worker.output_dir / "tokens.bin").write_bytes(np.asarray(tokens, dtype=np.dtype("<i4")).tobytes())
        transport.responses.put(json.dumps(_receipt(request, previous=ZERO_RECEIPT_SHA256)))

    transport.on_write = respond
    receipt = worker.eval_depth_frame(hidden_cond=_hidden(1), hidden_uncond=_hidden(2), c0_token=42)
    request = _request_from_transport(transport)
    assert set(request) == {"protocol_version", "hidden_cond_b64", "hidden_uncond_b64", "output_dir", "c0", "gamma", "stream_session_id", "logical_frame_id", "request_id", "request_sequence", "challenge_nonce", "hidden_cond_sha256", "hidden_uncond_sha256", "semantic_request_sha256", "program_set_digest"}
    assert request["logical_frame_id"] == 0
    assert request["request_sequence"] == 0
    assert receipt.tokens == tuple(range(15))


def test_success_validates_counts_compile_fallback_tokens_and_tokens_bin(tmp_path):
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport)

    def respond(_: bytes) -> None:
        request = _request_from_transport(transport)
        response = _receipt(request, previous=ZERO_RECEIPT_SHA256)
        response["compile_count_after"] = 6
        response["compile_count_delta"] = 1
        response["receipt_sha256"] = receipt_sha256(response)
        (worker.output_dir / "tokens.bin").write_bytes(np.asarray(range(15), dtype=np.dtype("<i4")).tobytes())
        transport.responses.put(json.dumps(response))

    transport.on_write = respond
    with pytest.raises(PersistentWorkerProtocolError, match="compiled"):
        worker.eval_depth_frame(hidden_cond=_hidden(), hidden_uncond=_hidden(), c0_token=0)


def test_validated_failure_receipt_advances_chain_then_success(tmp_path):
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport)
    seen_previous: list[str] = []

    def respond(_: bytes) -> None:
        request = _request_from_transport(transport)
        previous = worker._last_receipt_sha256
        seen_previous.append(previous)
        if len(seen_previous) == 1:
            response = _receipt(request, previous=previous, tokens=None, error="private-evaluation-failed")
        else:
            tokens = tuple(range(15))
            (worker.output_dir / "tokens.bin").write_bytes(np.asarray(tokens, dtype=np.dtype("<i4")).tobytes())
            response = _receipt(request, previous=previous, tokens=tokens)
        transport.responses.put(json.dumps(response))

    transport.on_write = respond
    with pytest.raises(PersistentWorkerEvalError) as caught:
        worker.eval_depth_frame(hidden_cond=_hidden(), hidden_uncond=_hidden(), c0_token=1)
    failure_receipt = caught.value.receipt
    assert failure_receipt is not None and failure_receipt.ok is False
    assert not worker.poisoned
    assert not transport.terminated
    success = worker.eval_depth_frame(hidden_cond=_hidden(), hidden_uncond=_hidden(), c0_token=2)
    assert seen_previous == [ZERO_RECEIPT_SHA256, failure_receipt.receipt_sha256]
    assert success.previous_receipt_sha256 == failure_receipt.receipt_sha256


def test_malformed_chained_receipt_poisons_worker(tmp_path):
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport)

    def respond(_: bytes) -> None:
        request = _request_from_transport(transport)
        response = _receipt(request, previous=ZERO_RECEIPT_SHA256)
        response["previous_receipt_sha256"] = "f" * 64
        transport.responses.put(json.dumps(response))

    transport.on_write = respond
    with pytest.raises(PersistentWorkerProtocolError, match="previous_receipt_sha256 mismatch"):
        worker.eval_depth_frame(hidden_cond=_hidden(), hidden_uncond=_hidden(), c0_token=1)
    assert worker.poisoned
    assert transport.terminated


def test_token_range_digest_and_disk_mismatch_accepts_receipt_then_poisons(tmp_path):
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport)

    def respond(_: bytes) -> None:
        request = _request_from_transport(transport)
        tokens = tuple(range(15))
        response = _receipt(request, previous=ZERO_RECEIPT_SHA256, tokens=tokens)
        (worker.output_dir / "tokens.bin").write_bytes(b"x" * 60)
        transport.responses.put(json.dumps(response))

    transport.on_write = respond
    with pytest.raises(PersistentWorkerOutputError, match="tokens.bin") as caught:
        worker.eval_depth_frame(hidden_cond=_hidden(), hidden_uncond=_hidden(), c0_token=1)
    assert caught.value.receipt is not None and caught.value.receipt.ok
    assert worker._last_receipt_sha256 == caught.value.receipt.receipt_sha256
    assert worker.poisoned
    assert transport.terminated


def test_timeout_poisons_worker_and_late_response_cannot_desync(tmp_path):
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport, frame_timeout_s=0.02)

    def respond_late(_: bytes) -> None:
        request = _request_from_transport(transport)

        def late() -> None:
            time.sleep(0.05)
            transport.responses.put(json.dumps(_receipt(request, previous=ZERO_RECEIPT_SHA256)))

        threading.Thread(target=late, daemon=True).start()

    transport.on_write = respond_late
    with pytest.raises(PersistentWorkerError, match="timeout"):
        worker.eval_depth_frame(hidden_cond=_hidden(), hidden_uncond=_hidden(), c0_token=1)
    assert worker.poisoned
    assert transport.terminated
    with pytest.raises(PersistentWorkerError, match="poisoned"):
        worker.eval_depth_frame(hidden_cond=_hidden(), hidden_uncond=_hidden(), c0_token=2)


def test_start_failure_cleans_up_and_poisons(tmp_path, monkeypatch):
    transport = _FakeTransport()
    transport.responses.put(json.dumps({"protocol_version": 2, "ready": True}))
    monkeypatch.setattr("voxtream.backends.orion.persistent_worker.subprocess.Popen", lambda *args, **kwargs: transport)
    worker = PersistentOrionWorker(export_dir=tmp_path / "export", embeddings_path=tmp_path / "emb", startup_timeout_s=0.2)
    with pytest.raises(PersistentWorkerProtocolError):
        worker.start()
    assert worker.poisoned
    assert worker.output_dir is None
    assert transport.terminated


def test_shutdown_exact_response_is_validated(tmp_path):
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport)

    def respond(data: bytes) -> None:
        request = json.loads(data.decode())
        if request.get("cmd") == "shutdown":
            transport.responses.put(json.dumps({"protocol_version": 2, "ok": True, "shutdown": True, "worker_session_id": WORKER_SESSION}))

    transport.on_write = respond
    worker.close()
    assert not worker.poisoned
    assert json.loads(transport.requests[-1].decode()) == {"protocol_version": 2, "cmd": "shutdown"}


def test_worker_is_single_use_after_close(tmp_path):
    """A closed worker must not be restartable (prevents stale chain state)."""
    transport = _FakeTransport()
    worker = _ready_worker(tmp_path, transport)

    def respond(data: bytes) -> None:
        request = json.loads(data.decode())
        if request.get("cmd") == "shutdown":
            transport.responses.put(json.dumps({"protocol_version": 2, "ok": True, "shutdown": True, "worker_session_id": WORKER_SESSION}))

    transport.on_write = respond
    worker.close()
    with pytest.raises(PersistentWorkerError, match="single-use"):
        worker.start()


def test_frame_receipt_to_dict_is_json_roundtrippable(tmp_path):
    identity = _RequestIdentity(stream_session_id="stream", logical_frame_id=0, request_id="request", request_sequence=0, challenge_nonce="a" * 64, hidden_cond_sha256="1" * 64, hidden_uncond_sha256="2" * 64, semantic_request_sha256="3" * 64, program_set_digest="4" * 64)
    worker = PersistentOrionWorker(export_dir=tmp_path, embeddings_path=tmp_path / "emb")
    worker._readiness_receipt = OrionReadinessReceipt(**{key: value for key, value in _readiness(challenge="b" * 64).items() if key != "ready"})
    value = _receipt({"stream_session_id": identity.stream_session_id, "logical_frame_id": 0, "request_id": identity.request_id, "request_sequence": 0, "challenge_nonce": identity.challenge_nonce, "hidden_cond_sha256": identity.hidden_cond_sha256, "hidden_uncond_sha256": identity.hidden_uncond_sha256, "semantic_request_sha256": identity.semantic_request_sha256, "program_set_digest": identity.program_set_digest}, previous=ZERO_RECEIPT_SHA256)
    tokens_path = tmp_path / "tokens.bin"
    tokens_path.write_bytes(np.asarray(range(15), dtype=np.dtype("<i4")).tobytes())
    receipt = worker._parse_response(value, identity, tokens_path)
    assert json.loads(json.dumps(receipt.to_dict()))["tokens"] == list(range(15))
