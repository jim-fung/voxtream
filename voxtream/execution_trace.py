"""Per-frame Orion execution trace schema, collector, and validator.

The trace is host-authoritative operational provenance. A validated native
receipt attests the Orion worker's protocol-v2 execution record, but neither the
receipt nor this trace independently certifies physical ANE hardware behavior.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import threading
import uuid
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from voxtream.backends.orion.persistent_worker import TOKEN_VOCAB_SIZE

EXECUTION_TRACE_SCHEMA_ID = "voxtream.orion.execution-trace/1.0"
EXECUTION_TRACE_SCHEMA_VERSION = "1.1"
_REQUEST_STATUSES = frozenset({"in-progress", "completed", "early-close", "exception"})
_TRANSACTION_OUTCOMES = frozenset(
    {"not-applicable", "not-started", "committed", "recovered", "rejected"}
)
_ATTEMPT_OUTCOMES = frozenset(
    {
        "succeeded",
        "recovered",
        "unreceipted-recovery",
        "not-attempted",
        "artifact-rejected",
    }
)

# Closed backend vocabulary: ``orion`` is only a requested/attempted backend;
# successful frame placement is explicitly the hybrid label.
_REQUESTED_BACKENDS = frozenset({"default", "orion", "mlx", "torch"})
_SELECTED_BACKENDS = _REQUESTED_BACKENDS
_TRANSFORMER_BACKENDS = frozenset({"mlx", "torch"})
_ACTUAL_BACKENDS = frozenset({"orion-depth-mlx-phone-temporal", "mlx", "torch"})
_ATTEMPTED_BACKENDS = frozenset({"orion", "mlx", "torch"})
_HYBRID_ORION_BACKEND = "orion-depth-mlx-phone-temporal"

# Fields stripped from receipts in the public projection. They are retained
# internally for normative receipt digest verification but are inappropriate for
# external evidence sharing: ``challenge_nonce`` is protocol replay material,
# ``tokens`` is raw depth audio-code content, and the session/request
# identifiers are correlatable per-process/per-request handles.
_PUBLIC_RECEIPT_REDACTED_FIELDS = frozenset(
    {
        "challenge_nonce",
        "tokens",
        "worker_session_id",
        "stream_session_id",
        "request_id",
    }
)

# Closed vocabulary of receipt ``error`` strings (protocol-v2 worker codes).
# Anything outside this set in the public projection is replaced with
# ``"unknown"`` so free-form internal diagnostics are never leaked. These mirror
# the worker-side ``_ERROR_MAP`` keys in
# ``voxtream.backends.orion.persistent_worker`` (success receipts carry
# ``error=None`` and are unaffected).
_PUBLIC_RECEIPT_ERROR_VOCABULARY = frozenset(
    {
        "request-too-large",
        "unterminated-request",
        "empty-request",
        "invalid-json-object",
        "unsupported-protocol-version",
        "invalid-command",
        "invalid-request-schema",
        "invalid-hidden-input-method",
        "invalid-stream-session-id",
        "invalid-logical-frame-id",
        "invalid-request-id",
        "invalid-request-sequence",
        "invalid-challenge-nonce",
        "invalid-c0",
        "invalid-gamma",
        "program-set-digest-mismatch",
        "invalid-output-dir",
        "invalid-input-dir",
        "invalid-hidden-tensor-files",
        "invalid-hidden-tensor-base64",
        "hidden-cond-sha256-mismatch",
        "hidden-uncond-sha256-mismatch",
        "semantic-request-sha256-mismatch",
        "private-evaluation-failed",
        "evaluation-preparation-failed",
        "host-rmsnorm-failed",
        "private-invocation-proof-incomplete",
        "compile-count-changed",
        "output-write-failed",
        "response-encode-failed",
        "request-handler-failed",
    }
)


def canonical_json(value: Mapping[str, Any]) -> str:
    """Return deterministic, whitespace-free JSON for a validated trace."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True)
class ExecutionCapabilityContext:
    """Backend selection and capability state captured before generation."""

    requested_backend: str
    selected_backend: str
    transformer_backend: str
    capability_available: bool | None = None
    capability_failed_gate: str | None = None
    capability_detail: str | None = None
    capability_checked_gates: tuple[str, ...] = ()
    capability_orion_revision: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "capability_checked_gates", tuple(self.capability_checked_gates)
        )


@dataclass(frozen=True)
class ExecutionReceiptFields:
    """Validated native receipt details copied into a frame completion."""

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
    private_invocations_by_program: Mapping[str, Mapping[str, int]]
    compile_count_before: int
    compile_count_after: int
    compile_count_delta: int
    native_fallback_used: bool
    frame_start_monotonic_ns: int
    frame_end_monotonic_ns: int
    frame_duration_ns: int
    token_sha256: str | None
    tokens_bin_sha256: str | None
    output_placement: str
    receipt_sha256: str
    tokens: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        programs = {
            name: MappingProxyType(dict(counts))
            for name, counts in self.private_invocations_by_program.items()
        }
        object.__setattr__(
            self, "private_invocations_by_program", MappingProxyType(programs)
        )
        if self.tokens is not None:
            object.__setattr__(self, "tokens", tuple(self.tokens))

    @classmethod
    def from_receipt(cls, receipt: Any) -> "ExecutionReceiptFields":
        return cls(
            protocol_version=receipt.protocol_version,
            receipt_schema=receipt.receipt_schema,
            ok=receipt.ok,
            error=receipt.error,
            worker_session_id=receipt.worker_session_id,
            stream_session_id=receipt.stream_session_id,
            logical_frame_id=receipt.logical_frame_id,
            request_id=receipt.request_id,
            request_sequence=receipt.request_sequence,
            challenge_nonce=receipt.challenge_nonce,
            hidden_cond_sha256=receipt.hidden_cond_sha256,
            hidden_uncond_sha256=receipt.hidden_uncond_sha256,
            semantic_request_sha256=receipt.semantic_request_sha256,
            program_set_digest=receipt.program_set_digest,
            previous_receipt_sha256=receipt.previous_receipt_sha256,
            private_invocation_known=receipt.private_invocation_known,
            private_invocations_expected=receipt.private_invocations_expected,
            private_invocations_actual=receipt.private_invocations_actual,
            private_invocations_successful=receipt.private_invocations_successful,
            private_invocations_failed=receipt.private_invocations_failed,
            private_invocations_by_program={
                name: {
                    "expected": counts.expected,
                    "actual": counts.actual,
                    "successful": counts.successful,
                    "failed": counts.failed,
                }
                for name, counts in receipt.private_invocations_by_program.items()
            },
            compile_count_before=receipt.compile_count_before,
            compile_count_after=receipt.compile_count_after,
            compile_count_delta=receipt.compile_count_delta,
            native_fallback_used=receipt.native_fallback_used,
            frame_start_monotonic_ns=receipt.frame_start_monotonic_ns,
            frame_end_monotonic_ns=receipt.frame_end_monotonic_ns,
            frame_duration_ns=receipt.frame_duration_ns,
            token_sha256=receipt.token_sha256,
            tokens_bin_sha256=receipt.tokens_bin_sha256,
            output_placement=receipt.output_placement,
            receipt_sha256=receipt.receipt_sha256,
            tokens=receipt.tokens,
        )


@dataclass(frozen=True)
class ExecutionFrameCompletion:
    """Authoritative model-frame completion recorded before codec decode."""

    model_frame_index: int
    adapter_frame_id: int | None
    requested_backend: str
    actual_backend: str
    attempt_count: int
    attempted_backend: str | None
    attempt_outcome: str
    error_code: str | None
    error_detail: str | None
    transaction_outcome: str
    depth_tokens_sha256: str
    delayed_by_codec: bool
    fallback_reason: str | None = None
    receipt: ExecutionReceiptFields | None = None


@dataclass(frozen=True)
class ExecutionFrameEmission:
    """Successful codec decode/emission for a completed model frame."""

    model_frame_index: int
    output_frame_index: int


@dataclass(frozen=True)
class ExecutionTrace:
    """Immutable request trace snapshot."""

    capability: ExecutionCapabilityContext
    audio_delay_frames: int
    frame_completions: tuple[ExecutionFrameCompletion, ...] = ()
    frame_emissions: tuple[ExecutionFrameEmission, ...] = ()
    request_status: str = "in-progress"
    terminal_error_type: str | None = None
    terminal_error_detail: str | None = None
    reproducibility: Mapping[str, str] | None = None
    schema_id: str = EXECUTION_TRACE_SCHEMA_ID
    schema_version: str = EXECUTION_TRACE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_completions", tuple(self.frame_completions))
        object.__setattr__(self, "frame_emissions", tuple(self.frame_emissions))
        if self.reproducibility is not None:
            object.__setattr__(
                self, "reproducibility", MappingProxyType(dict(self.reproducibility))
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "capability": _capability_to_dict(self.capability),
            "audio_delay_frames": self.audio_delay_frames,
            "frame_completions": [
                _completion_to_dict(frame) for frame in self.frame_completions
            ],
            "frame_emissions": [
                {
                    "model_frame_index": emission.model_frame_index,
                    "output_frame_index": emission.output_frame_index,
                }
                for emission in self.frame_emissions
            ],
            "request_status": self.request_status,
            "terminal_error_type": self.terminal_error_type,
            "terminal_error_detail": self.terminal_error_detail,
            **(
                {"reproducibility": dict(self.reproducibility)}
                if self.reproducibility is not None
                else {}
            ),
        }

    def to_canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    def to_public_dict(self) -> dict[str, Any]:
        """Return a sanitized deep copy for public/external evidence sharing.

        Receipts are stripped of protocol replay material (``challenge_nonce``),
        raw depth content (``tokens``), and correlatable identifiers
        (``worker_session_id``, ``stream_session_id``, ``request_id``). Chain
        verification digests, selector-proof counts, operational timing, and
        content hashes are preserved. Receipt ``error`` strings outside the
        closed worker vocabulary are replaced with ``"unknown"``.

        The internal trace is not mutated: ``to_dict`` produces fresh dicts and
        each receipt is copied before any field is removed.
        """
        data = self.to_dict()
        for completion in data.get("frame_completions", ()):
            receipt = completion.get("receipt")
            if not isinstance(receipt, dict):
                continue
            redacted = dict(receipt)
            for name in _PUBLIC_RECEIPT_REDACTED_FIELDS:
                redacted.pop(name, None)
            error = redacted.get("error")
            if error is not None and error not in _PUBLIC_RECEIPT_ERROR_VOCABULARY:
                redacted["error"] = "unknown"
            completion["receipt"] = redacted
        return data


@dataclass(frozen=True)
class ExecutionTraceValidation:
    problems: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.problems


class ExecutionTraceCollector:
    """Thread-safe request-local collector that emits immutable snapshots."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._capability: ExecutionCapabilityContext | None = None
        self._audio_delay_frames = 0
        self._completions: list[ExecutionFrameCompletion] = []
        self._emissions: list[ExecutionFrameEmission] = []
        self._status = "in-progress"
        self._error_type: str | None = None
        self._error_detail: str | None = None
        self._reproducibility: Mapping[str, str] | None = None

    def begin_request(
        self,
        capability: ExecutionCapabilityContext,
        *,
        audio_delay_frames: int,
        reproducibility: Mapping[str, str] | None = None,
    ) -> None:
        with self._lock:
            if self._capability is not None:
                raise RuntimeError("execution trace collector already has a request")
            if not _is_nonnegative_int(audio_delay_frames):
                raise ValueError("audio_delay_frames must be non-negative")
            self._capability = capability
            self._audio_delay_frames = audio_delay_frames
            if reproducibility is not None:
                self._reproducibility = MappingProxyType(dict(reproducibility))

    def record_completion(self, record: ExecutionFrameCompletion) -> None:
        with self._lock:
            self._require_in_progress()
            expected = len(self._completions)
            if record.model_frame_index != expected:
                raise ValueError(
                    f"model frame index {record.model_frame_index} is not next index {expected}"
                )
            self._completions.append(record)

    def record_emission(self, model_frame_index: int) -> None:
        with self._lock:
            self._require_in_progress()
            if not (0 <= model_frame_index < len(self._completions)):
                raise ValueError("emission references an incomplete model frame")
            if self._completions[model_frame_index].delayed_by_codec:
                raise ValueError("a codec-delayed model frame cannot be emitted")
            if any(
                emission.model_frame_index == model_frame_index
                for emission in self._emissions
            ):
                raise ValueError("model frame has already been emitted")
            expected_model_frame = self._audio_delay_frames + len(self._emissions)
            if model_frame_index != expected_model_frame:
                raise ValueError("emissions must follow codec delay without gaps")
            self._emissions.append(
                ExecutionFrameEmission(
                    model_frame_index=model_frame_index,
                    output_frame_index=len(self._emissions),
                )
            )

    def finalize(
        self,
        status: str,
        *,
        error_type: str | None = None,
        error_detail: str | None = None,
    ) -> ExecutionTrace:
        if status not in _REQUEST_STATUSES - {"in-progress"}:
            raise ValueError(f"invalid terminal request status: {status!r}")
        if status == "exception":
            if not _is_nonempty_string(error_type):
                raise ValueError("exception trace requires a non-empty error_type")
            if not _is_nonempty_string(error_detail):
                raise ValueError("exception trace requires a non-empty error_detail")
        elif error_type is not None or error_detail is not None:
            raise ValueError("only exception traces may record terminal errors")
        with self._lock:
            if self._status == "in-progress":
                self._status = status
                self._error_type = error_type
                self._error_detail = error_detail
            return self._snapshot_unlocked()

    def snapshot(self) -> ExecutionTrace:
        with self._lock:
            return self._snapshot_unlocked()

    def _require_in_progress(self) -> None:
        if self._status != "in-progress":
            raise RuntimeError("execution trace request is finalized")
        if self._capability is None:
            raise RuntimeError("execution trace request is not initialized")

    def _snapshot_unlocked(self) -> ExecutionTrace:
        if self._capability is None:
            raise RuntimeError("execution trace request is not initialized")
        return ExecutionTrace(
            capability=self._capability,
            audio_delay_frames=self._audio_delay_frames,
            frame_completions=tuple(self._completions),
            frame_emissions=tuple(self._emissions),
            request_status=self._status,
            terminal_error_type=self._error_type,
            terminal_error_detail=self._error_detail,
            reproducibility=self._reproducibility,
        )


def validate_execution_trace(
    value: ExecutionTrace | Mapping[str, Any], *, public: bool = False
) -> ExecutionTraceValidation:
    """Validate strictly; unknown fields and unknown enum values never pass.

    When ``public`` is true, the value is additionally validated as a sanitized
    public projection: receipts must not carry ``challenge_nonce``, ``tokens``,
    ``worker_session_id``, ``stream_session_id``, or ``request_id``, since those
    are stripped by :meth:`ExecutionTrace.to_public_dict` before evidence is
    shared externally.
    """
    data = value.to_dict() if isinstance(value, ExecutionTrace) else value
    problems: list[str] = []
    if not isinstance(data, Mapping):
        return ExecutionTraceValidation(("trace must be an object",))

    _validate_keys(
        data,
        {
            "schema_id",
            "schema_version",
            "capability",
            "audio_delay_frames",
            "frame_completions",
            "frame_emissions",
            "request_status",
            "terminal_error_type",
            "terminal_error_detail",
        } | ({"reproducibility"} if "reproducibility" in data else set()),
        "trace",
        problems,
    )
    if data.get("schema_id") != EXECUTION_TRACE_SCHEMA_ID:
        problems.append("schema_id is not voxtream.orion.execution-trace/1.0")
    schema_version = data.get("schema_version")
    if schema_version != EXECUTION_TRACE_SCHEMA_VERSION:
        problems.append("schema_version is not 1.1")
    status = data.get("request_status")
    if not isinstance(status, str) or status not in _REQUEST_STATUSES:
        problems.append("request_status is unknown")
    if not _is_nonnegative_int(data.get("audio_delay_frames")):
        problems.append("audio_delay_frames must be a non-negative integer")

    capability = data.get("capability")
    capability_keys = {
        "requested_backend",
        "selected_backend",
        "transformer_backend",
        "capability_available",
        "capability_failed_gate",
        "capability_detail",
        "capability_checked_gates",
        "capability_orion_revision",
    }
    if not isinstance(capability, Mapping):
        problems.append("capability must be an object")
    else:
        _validate_keys(capability, capability_keys, "capability", problems)
        for name, vocabulary in (
            ("requested_backend", _REQUESTED_BACKENDS),
            ("selected_backend", _SELECTED_BACKENDS),
            ("transformer_backend", _TRANSFORMER_BACKENDS),
        ):
            if not isinstance(capability.get(name), str) or capability.get(name) not in vocabulary:
                problems.append(f"capability.{name} is unknown")
        available = capability.get("capability_available")
        if available is not None and not isinstance(available, bool):
            problems.append("capability.capability_available must be null or boolean")
        for name in (
            "capability_failed_gate",
            "capability_detail",
            "capability_orion_revision",
        ):
            if capability.get(name) is not None and not _is_nonempty_string(
                capability.get(name)
            ):
                problems.append(f"capability.{name} must be null or non-empty string")
        checked = capability.get("capability_checked_gates")
        if not isinstance(checked, list) or any(
            not _is_nonempty_string(gate) for gate in checked
        ):
            problems.append("capability.capability_checked_gates must be a string array")
        if capability.get("requested_backend") == "orion":
            if available is None:
                problems.append("Orion request requires a capability verdict")
            elif available:
                if capability.get("capability_failed_gate") is not None:
                    problems.append("available Orion capability cannot name a failed gate")
            elif capability.get("capability_failed_gate") is None:
                problems.append("unavailable Orion capability requires a failed gate")
        elif any(
            capability.get(name) is not None
            for name in (
                "capability_available",
                "capability_failed_gate",
                "capability_detail",
                "capability_orion_revision",
            )
        ) or checked:
            problems.append("non-Orion capability context must be null and unchecked")

    reproducibility = data.get("reproducibility")
    if reproducibility is not None:
        _validate_reproducibility(reproducibility, "reproducibility", problems)

    completions = data.get("frame_completions")
    if not isinstance(completions, list):
        problems.append("frame_completions must be an array")
        completions = []
    delay = data.get("audio_delay_frames")
    delay_for_validation = delay if _is_nonnegative_int(delay) else 0
    capability = data.get("capability") if isinstance(data.get("capability"), Mapping) else None
    for index, record in enumerate(completions):
        _validate_completion(
            record, index, delay_for_validation, capability, problems, public=public
        )

    emissions = data.get("frame_emissions")
    if not isinstance(emissions, list):
        problems.append("frame_emissions must be an array")
        emissions = []
    emitted_frames: set[int] = set()
    for index, emission in enumerate(emissions):
        path = f"frame_emissions[{index}]"
        if not isinstance(emission, Mapping):
            problems.append(f"{path} must be an object")
            continue
        _validate_keys(
            emission, {"model_frame_index", "output_frame_index"}, path, problems
        )
        if emission.get("output_frame_index") != index:
            problems.append(f"{path}.output_frame_index is not contiguous")
        frame_index = emission.get("model_frame_index")
        if not _is_nonnegative_int(frame_index) or frame_index >= len(completions):
            problems.append(f"{path}.model_frame_index is invalid")
            continue
        if frame_index in emitted_frames:
            problems.append(f"{path}.model_frame_index is emitted more than once")
        emitted_frames.add(frame_index)
        delay = data.get("audio_delay_frames", 0)
        if frame_index < delay:
            problems.append(f"{path}.model_frame_index was codec-delayed")
        if frame_index != delay + index:
            problems.append(f"{path}.model_frame_index violates codec-delay emission order")
        completion = completions[frame_index]
        if isinstance(completion, Mapping) and completion.get("delayed_by_codec") is not False:
            problems.append(f"{path}.model_frame_index must reference a non-delayed completion")

    _validate_receipt_chain(
        completions, reproducibility, problems
    )

    error_type = data.get("terminal_error_type")
    error_detail = data.get("terminal_error_detail")
    if error_type is not None and not _is_nonempty_string(error_type):
        problems.append("terminal_error_type must be null or non-empty string")
    if error_detail is not None and not _is_nonempty_string(error_detail):
        problems.append("terminal_error_detail must be null or non-empty string")
    if status == "exception":
        if not _is_nonempty_string(error_type):
            problems.append("exception trace requires a non-empty terminal_error_type")
        if not _is_nonempty_string(error_detail):
            problems.append("exception trace requires a non-empty terminal_error_detail")
    else:
        if error_type is not None:
            problems.append("terminal_error_type is only valid for exception status")
        if error_detail is not None:
            problems.append("terminal_error_detail is only valid for exception status")
    return ExecutionTraceValidation(tuple(problems))


def validate_public_trace(
    value: ExecutionTrace | Mapping[str, Any],
) -> ExecutionTraceValidation:
    """Validate a sanitized public evidence projection.

    Equivalent to ``validate_execution_trace(value, public=True)``: every
    normative invariant is checked and, additionally, each receipt must not
    carry ``challenge_nonce``, ``tokens``, ``worker_session_id``,
    ``stream_session_id``, or ``request_id``. Use this to verify an artifact
    produced by :meth:`ExecutionTrace.to_public_dict` before sharing it.
    """
    return validate_execution_trace(value, public=True)


def _validate_completion(
    value: Any, index: int, audio_delay_frames: int,
    capability: Mapping[str, Any] | None, problems: list[str], *,
    public: bool = False,
) -> None:
    path = f"frame_completions[{index}]"
    keys = {
        "model_frame_index",
        "adapter_frame_id",
        "requested_backend",
        "actual_backend",
        "attempt_count",
        "attempted_backend",
        "attempt_outcome",
        "error_code",
        "error_detail",
        "transaction_outcome",
        "depth_tokens_sha256",
        "delayed_by_codec",
        "fallback_reason",
        "receipt",
    }
    if not isinstance(value, Mapping):
        problems.append(f"{path} must be an object")
        return
    _validate_keys(value, keys, path, problems)
    if value.get("model_frame_index") != index:
        problems.append(f"{path}.model_frame_index is not contiguous")
    if value.get("adapter_frame_id") is not None and not _is_nonnegative_int(
        value.get("adapter_frame_id")
    ):
        problems.append(f"{path}.adapter_frame_id must be null or non-negative integer")
    if not isinstance(value.get("requested_backend"), str) or value.get("requested_backend") not in _REQUESTED_BACKENDS:
        problems.append(f"{path}.requested_backend is unknown")
    if not isinstance(value.get("actual_backend"), str) or value.get("actual_backend") not in _ACTUAL_BACKENDS:
        problems.append(f"{path}.actual_backend is unknown")
    attempted = value.get("attempted_backend")
    if attempted is not None and (
        not isinstance(attempted, str) or attempted not in _ATTEMPTED_BACKENDS
    ):
        problems.append(f"{path}.attempted_backend is unknown")
    if not _is_nonnegative_int(value.get("attempt_count")):
        problems.append(f"{path}.attempt_count must be non-negative integer")
    if not isinstance(value.get("attempt_outcome"), str) or value.get("attempt_outcome") not in _ATTEMPT_OUTCOMES:
        problems.append(f"{path}.attempt_outcome is unknown")
    if not isinstance(value.get("transaction_outcome"), str) or value.get("transaction_outcome") not in _TRANSACTION_OUTCOMES:
        problems.append(f"{path}.transaction_outcome is unknown")
    for name in ("error_code", "error_detail", "fallback_reason"):
        if value.get(name) is not None and not _is_nonempty_string(value.get(name)):
            problems.append(f"{path}.{name} must be null or non-empty string")
    _validate_sha(value.get("depth_tokens_sha256"), f"{path}.depth_tokens_sha256", problems)
    delayed = value.get("delayed_by_codec")
    if not isinstance(delayed, bool):
        problems.append(f"{path}.delayed_by_codec must be boolean")
    elif delayed != (index < audio_delay_frames):
        problems.append(f"{path}.delayed_by_codec does not match audio delay")

    actual = value.get("actual_backend")
    requested = value.get("requested_backend")
    outcome = value.get("attempt_outcome")
    transaction = value.get("transaction_outcome")
    receipt = value.get("receipt")
    has_error_metadata = any(
        value.get(name) is not None
        for name in ("error_code", "error_detail", "fallback_reason")
    )
    if receipt is not None:
        _validate_receipt(receipt, f"{path}.receipt", problems, public=public)

    if actual == _HYBRID_ORION_BACKEND:
        if outcome == "artifact-rejected":
            problems.append(
                f"{path}.artifact rejection cannot claim Orion-served placement"
            )
            return
        if requested != "orion" or attempted != "orion":
            problems.append(f"{path}.Orion success requires requested and attempted Orion")
        if value.get("attempt_count") != 1:
            problems.append(f"{path}.Orion success requires exactly one attempt")
        if outcome != "succeeded" or transaction != "committed":
            problems.append(f"{path}.Orion success requires succeeded committed state")
        if receipt is None:
            problems.append(f"{path}.Orion actual backend requires a receipt")
        elif receipt.get("ok") is not True:
            problems.append(f"{path}.Orion success requires a successful receipt")
        else:
            if receipt.get("token_sha256") != value.get("depth_tokens_sha256"):
                problems.append(f"{path}.depth token hash does not match receipt")
            if receipt.get("tokens_bin_sha256") != value.get("depth_tokens_sha256"):
                problems.append(f"{path}.depth token hash does not match tokens.bin")
            if not _is_valid_uint64(receipt.get("logical_frame_id")):
                problems.append(
                    f"{path}.Orion success receipt must bind to an adapter frame"
                )
            elif value.get("adapter_frame_id") != receipt.get("logical_frame_id"):
                problems.append(
                    f"{path}.adapter_frame_id does not match receipt.logical_frame_id"
                )
        if has_error_metadata:
            problems.append(f"{path}.Orion success cannot record fallback/error")
        return

    fallback_reason = value.get("fallback_reason")
    is_capability_fallback = (
        actual == "mlx"
        and requested == "orion"
        and isinstance(fallback_reason, str)
        and fallback_reason.startswith("capability-probe-failed:")
    )
    if is_capability_fallback:
        # Selection-time refusal occurs before a worker request or transaction.
        if value.get("attempt_count") != 0 or attempted is not None:
            problems.append(f"{path}.capability fallback requires zero native attempts")
        if outcome != "not-attempted" or transaction != "not-started":
            problems.append(f"{path}.capability fallback requires not-attempted state")
        if receipt is not None:
            problems.append(f"{path}.capability fallback cannot carry a receipt")
        if capability is not None:
            if capability.get("capability_available") is not False:
                problems.append(
                    f"{path}.capability fallback requires capability_available false"
                )
            if capability.get("selected_backend") != "mlx":
                problems.append(f"{path}.capability fallback requires selected_backend mlx")
            failed_gate = capability.get("capability_failed_gate")
            if not _is_nonempty_string(failed_gate):
                problems.append(f"{path}.capability fallback requires capability_failed_gate")
            elif f"capability-probe-failed:{failed_gate}" != fallback_reason:
                problems.append(
                    f"{path}.capability fallback reason does not match failed gate"
                )
        if value.get("error_code") != fallback_reason:
            problems.append(f"{path}.capability fallback error_code must match reason")
        return

    artifact_rejected = (
        actual == "mlx"
        and requested == "orion"
        and outcome == "artifact-rejected"
    )
    if artifact_rejected:
        if attempted != "orion" or value.get("attempt_count") != 1:
            problems.append(f"{path}.artifact rejection requires one Orion attempt")
        if transaction != "rejected":
            problems.append(f"{path}.artifact rejection requires rejected transaction")
        if receipt is None or receipt.get("ok") is not True:
            problems.append(f"{path}.artifact rejection requires a success receipt")
        elif not _is_valid_uint64(receipt.get("logical_frame_id")):
            problems.append(
                f"{path}.artifact rejection receipt must bind to an adapter frame"
            )
        elif value.get("adapter_frame_id") != receipt.get("logical_frame_id"):
            problems.append(
                f"{path}.adapter_frame_id does not match receipt.logical_frame_id"
            )
        if not has_error_metadata:
            problems.append(f"{path}.artifact rejection requires error metadata")
        return

    recovered_mlx = actual == "mlx" and (requested == "orion" or attempted == "orion")
    if recovered_mlx:
        if requested != "orion" or attempted != "orion":
            problems.append(f"{path}.recovered mlx requires requested and attempted Orion")
        if value.get("attempt_count") != 1:
            problems.append(f"{path}.recovered mlx requires exactly one attempt")
        if outcome not in ("recovered", "unreceipted-recovery") or transaction != "recovered":
            problems.append(f"{path}.recovered mlx requires recovered state")
        if receipt is None:
            # Unreceipted runtime recovery: a timeout, transport failure, or
            # malformed response occurred before a valid chained receipt was
            # accepted. This is honest operational evidence of MLX recovery but
            # can never count as proven Orion execution or a proven native
            # failure receipt.
            if outcome != "unreceipted-recovery":
                problems.append(
                    f"{path}.unreceipted recovered mlx requires unreceipted-recovery outcome"
                )
            for name in ("error_code", "fallback_reason"):
                if not _is_nonempty_string(value.get(name)):
                    problems.append(f"{path}.unreceipted recovered mlx requires {name}")
        elif receipt.get("ok") is not False:
            problems.append(f"{path}.recovered mlx requires a failed receipt")
        else:
            for name in ("error_code", "error_detail", "fallback_reason"):
                if not _is_nonempty_string(value.get(name)):
                    problems.append(f"{path}.recovered mlx requires {name}")
        return

    # A normal built-in MLX/Torch frame did not attempt Orion. It has no receipt
    # and no recovery/error metadata, even when the requested depth setting was
    # the generic ``default``.
    if actual in {"mlx", "torch"}:
        if attempted != actual:
            problems.append(f"{path}.pure {actual} requires attempted_backend {actual}")
        if value.get("attempt_count") != 1:
            problems.append(f"{path}.pure {actual} requires exactly one attempt")
        if outcome != "succeeded" or transaction != "not-applicable":
            problems.append(f"{path}.pure {actual} requires succeeded non-transactional state")
        if receipt is not None:
            problems.append(f"{path}.pure {actual} cannot carry an Orion receipt")
        if has_error_metadata:
            problems.append(f"{path}.pure {actual} cannot record fallback/error")


def _validate_receipt(
    value: Any, path: str, problems: list[str], *, public: bool = False
) -> None:
    base_keys = {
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
    if public:
        # The sanitized projection removes these from each receipt; in public
        # mode they are neither required nor permitted, and _validate_keys will
        # flag any sensitive field that is still present as "unknown".
        base_keys -= _PUBLIC_RECEIPT_REDACTED_FIELDS
    if not isinstance(value, Mapping):
        problems.append(f"{path} must be an object")
        return
    ok = value.get("ok")
    keys = base_keys | (
        {"tokens", "token_sha256", "tokens_bin_sha256"}
        if ok is True
        else {"error"} if ok is False else set()
    )
    if public:
        # ``tokens`` is stripped in public mode and must not appear on success.
        keys.discard("tokens")
    _validate_keys(value, keys, path, problems)
    for name in (
        "receipt_schema",
        "output_placement",
    ):
        if not _is_nonempty_string(value.get(name)):
            problems.append(f"{path}.{name} must be a non-empty string")
    if not public:
        for name in (
            "worker_session_id",
            "stream_session_id",
            "request_id",
        ):
            if not _is_nonempty_string(value.get(name)):
                problems.append(f"{path}.{name} must be a non-empty string")
    for name in ("logical_frame_id", "request_sequence"):
        if not _is_valid_uint64(value.get(name)):
            problems.append(
                f"{path}.{name} must be an integer in [0, 2^64-1]"
            )
    if not public:
        worker_session_id = value.get("worker_session_id")
        if isinstance(worker_session_id, str):
            try:
                parsed = uuid.UUID(worker_session_id)
            except ValueError:
                parsed = None
            if parsed is None or str(parsed) != worker_session_id:
                problems.append(f"{path}.worker_session_id must be a lowercase canonical UUID")
    if value.get("error") is not None and not isinstance(value.get("error"), str):
        problems.append(f"{path}.error must be null or string")
    if not public:
        _validate_sha(value.get("challenge_nonce"), f"{path}.challenge_nonce", problems)
    for digest in (
        "hidden_cond_sha256",
        "hidden_uncond_sha256",
        "semantic_request_sha256",
        "program_set_digest",
        "previous_receipt_sha256",
        "receipt_sha256",
    ):
        _validate_sha(value.get(digest), f"{path}.{digest}", problems)
    if value.get("ok") is True:
        _validate_sha(value.get("token_sha256"), f"{path}.token_sha256", problems)
        _validate_sha(value.get("tokens_bin_sha256"), f"{path}.tokens_bin_sha256", problems)
        if not public:
            _validate_tokens(value.get("tokens"), path, problems)
            tokens = value.get("tokens")
            if isinstance(tokens, list) and len(tokens) == 15 and all(
                _is_nonnegative_int(token) and token < 2050 for token in tokens
            ):
                token_digest = hashlib.sha256(
                    b"".join(struct.pack("<i", token) for token in tokens)
                ).hexdigest()
                if value.get("token_sha256") != token_digest:
                    problems.append(f"{path}.token_sha256 does not match tokens")
                if value.get("tokens_bin_sha256") != token_digest:
                    problems.append(f"{path}.tokens_bin_sha256 does not match tokens")
        if value.get("error") is not None:
            problems.append(f"{path}.error must be null on success")
    elif value.get("ok") is False:
        if not isinstance(value.get("error"), str) or not value.get("error"):
            problems.append(f"{path}.error must be non-empty on failure")
        if value.get("token_sha256") is not None:
            problems.append(f"{path}.token_sha256 must be null on failure")
        if value.get("tokens_bin_sha256") is not None:
            problems.append(f"{path}.tokens_bin_sha256 must be null on failure")
        if not public and value.get("tokens") is not None:
            problems.append(f"{path}.tokens must be null on failure")
    else:
        problems.append(f"{path}.ok must be boolean")
    if value.get("protocol_version") != 2 or not _is_nonnegative_int(value.get("protocol_version")):
        problems.append(f"{path}.protocol_version must be integer 2")
    if value.get("receipt_schema") != "voxtream.orion.depth-operational-receipt/2":
        problems.append(f"{path}.receipt_schema is unknown")
    if value.get("private_invocation_known") is not True:
        problems.append(f"{path}.private_invocation_known must be true")
    if value.get("native_fallback_used") is not False:
        problems.append(f"{path}.native_fallback_used must be false")
    for name in (
        "private_invocations_expected",
        "private_invocations_actual",
        "private_invocations_successful",
        "private_invocations_failed",
        "compile_count_before",
        "compile_count_after",
        "compile_count_delta",
        "frame_start_monotonic_ns",
        "frame_end_monotonic_ns",
        "frame_duration_ns",
    ):
        if not _is_valid_uint64(value.get(name)):
            problems.append(
                f"{path}.{name} must be an integer in [0, 2^64-1]"
            )
    expected = value.get("private_invocations_expected")
    if expected not in (60, 150):
        problems.append(f"{path}.private_invocations_expected must be 60 or 150")
    if value.get("output_placement") != "host-memory+atomic-tokens-bin":
        problems.append(f"{path}.output_placement is invalid")
    if all(_is_nonnegative_int(value.get(name)) for name in ("compile_count_before", "compile_count_after", "compile_count_delta")):
        if value["compile_count_after"] - value["compile_count_before"] != value["compile_count_delta"]:
            problems.append(f"{path}.compile_count_delta does not match before/after counts")
    if all(_is_nonnegative_int(value.get(name)) for name in ("frame_start_monotonic_ns", "frame_end_monotonic_ns", "frame_duration_ns")):
        if value["frame_end_monotonic_ns"] < value["frame_start_monotonic_ns"]:
            problems.append(f"{path}.frame_end_monotonic_ns must not precede start")
        elif value["frame_end_monotonic_ns"] - value["frame_start_monotonic_ns"] != value["frame_duration_ns"]:
            problems.append(f"{path}.frame_duration_ns does not match timing")
    programs = value.get("private_invocations_by_program")
    program_names = {"layer0", "layer1", "layer2", "layer3", "final_norm"}
    if not isinstance(programs, Mapping) or set(programs) != program_names:
        problems.append(f"{path}.private_invocations_by_program has invalid keys")
    else:
        expected_by_program = {
            "layer0": 15 if expected == 60 else 30,
            "layer1": 15 if expected == 60 else 30,
            "layer2": 15 if expected == 60 else 30,
            "layer3": 15 if expected == 60 else 30,
            "final_norm": 0 if expected == 60 else 30,
        }
        totals = {name: 0 for name in ("expected", "actual", "successful", "failed")}
        valid_counts = True
        for program, counts in programs.items():
            subpath = f"{path}.private_invocations_by_program.{program}"
            if not isinstance(counts, Mapping):
                problems.append(f"{subpath} must be an object")
                valid_counts = False
                continue
            _validate_keys(counts, {"expected", "actual", "successful", "failed"}, subpath, problems)
            if any(not _is_valid_uint64(counts.get(name)) for name in totals):
                for name in totals:
                    if not _is_valid_uint64(counts.get(name)):
                        problems.append(
                            f"{subpath}.{name} must be an integer in [0, 2^64-1]"
                        )
                valid_counts = False
                continue
            if counts["expected"] != expected_by_program[program]:
                problems.append(f"{subpath}.expected does not match execution mode")
            if counts["actual"] != counts["successful"] + counts["failed"]:
                problems.append(f"{subpath}.actual does not equal successful plus failed")
            for name in totals:
                totals[name] += counts[name]
            if value.get("ok") is True and (
                counts["actual"] != expected_by_program[program]
                or counts["successful"] != expected_by_program[program]
                or counts["failed"] != 0
            ):
                problems.append(f"{subpath} does not prove exact successful private invocations")
        if valid_counts:
            for name in totals:
                if value.get(f"private_invocations_{name}") != totals[name]:
                    problems.append(f"{path}.private_invocations_{name} does not match program totals")
    if value.get("ok") is True:
        if value.get("private_invocations_actual") != expected:
            problems.append(f"{path}.successful receipt must attempt every private eval")
        if value.get("private_invocations_successful") != expected:
            problems.append(f"{path}.successful receipt must complete every private eval")
        if value.get("private_invocations_failed") != 0:
            problems.append(f"{path}.successful receipt must have zero failed private evals")
        if _is_valid_uint64(value.get("compile_count_delta")) and value.get("compile_count_delta") != 0:
            problems.append(f"{path}.successful receipt must have zero compile delta")
    if _receipt_digest_is_computable(value):
        try:
            computed = _normative_receipt_sha256(value)
        except (ValueError, KeyError, TypeError, OverflowError, struct.error) as exc:
            problems.append(f"{path}.receipt_sha256 could not be recomputed: {exc}")
        else:
            if value["receipt_sha256"] != computed:
                problems.append(f"{path}.receipt_sha256 does not match normative receipt")


def _validate_tokens(value: Any, path: str, problems: list[str]) -> None:
    if (
        not isinstance(value, list)
        or len(value) != 15
        or any(not _is_nonnegative_int(token) or token >= TOKEN_VOCAB_SIZE for token in value)
    ):
        problems.append(f"{path}.tokens must be an array of 15 values in [0, 2050)")


_UINT64_MAX = (1 << 64) - 1
_HEX_DIGEST_FIELDS = (
    "challenge_nonce", "hidden_cond_sha256", "hidden_uncond_sha256",
    "semantic_request_sha256", "program_set_digest", "previous_receipt_sha256",
)
_UINT_FIELDS = (
    "logical_frame_id", "request_sequence", "private_invocations_expected",
    "private_invocations_actual", "private_invocations_successful",
    "private_invocations_failed", "compile_count_before", "compile_count_after",
    "compile_count_delta", "frame_start_monotonic_ns", "frame_end_monotonic_ns",
    "frame_duration_ns",
)


def _is_valid_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _is_valid_uint64(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= _UINT64_MAX
    )


def _receipt_digest_is_computable(receipt: Mapping[str, Any]) -> bool:
    if receipt.get("ok") not in (True, False):
        return False
    if not isinstance(receipt.get("private_invocation_known"), bool):
        return False
    if not isinstance(receipt.get("native_fallback_used"), bool):
        return False
    if not all(isinstance(receipt.get(name), str) for name in (
        "receipt_schema", "worker_session_id", "stream_session_id",
        "request_id", "output_placement", "receipt_sha256",
    )):
        return False
    if not all(_is_valid_uint64(receipt.get(name)) for name in _UINT_FIELDS):
        return False
    if not all(_is_valid_sha256_hex(receipt.get(name)) for name in _HEX_DIGEST_FIELDS):
        return False
    programs = receipt.get("private_invocations_by_program")
    if not isinstance(programs, Mapping):
        return False
    for program in ("layer0", "layer1", "layer2", "layer3", "final_norm"):
        counts = programs.get(program)
        if not isinstance(counts, Mapping):
            return False
        for name in ("expected", "actual", "successful", "failed"):
            if not _is_valid_uint64(counts.get(name)):
                return False
    if receipt["ok"] is True:
        tokens = receipt.get("tokens")
        if not isinstance(tokens, list) or len(tokens) != 15:
            return False
        if not all(_is_valid_uint64(t) for t in tokens):
            return False
        for name in ("token_sha256", "tokens_bin_sha256"):
            if not _is_valid_sha256_hex(receipt.get(name)):
                return False
    elif not isinstance(receipt.get("error"), str):
        return False
    return True


def _typed_name(name: str, type_byte: int) -> bytes:
    raw = name.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw + bytes((type_byte,))


def _typed_string(name: str, value: str) -> bytes:
    raw = value.encode("utf-8")
    return _typed_name(name, 0x01) + struct.pack("<Q", len(raw)) + raw


def _typed_unsigned(name: str, value: int) -> bytes:
    return _typed_name(name, 0x02) + struct.pack("<Q", value)


def _typed_digest(name: str, value: str) -> bytes:
    return _typed_name(name, 0x04) + bytes.fromhex(value)


def _typed_bool(name: str, value: bool) -> bytes:
    return _typed_name(name, 0x05) + bytes((1 if value else 0,))


def _normative_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Recompute the worker's protocol-v2 typed receipt digest offline."""
    fields = [_typed_bool("ok", receipt["ok"])]
    if not receipt["ok"]:
        fields.append(_typed_string("error", receipt["error"]))
    for name in ("receipt_schema", "worker_session_id", "stream_session_id"):
        fields.append(_typed_string(name, receipt[name]))
    for name in ("logical_frame_id",):
        fields.append(_typed_unsigned(name, receipt[name]))
    fields.append(_typed_string("request_id", receipt["request_id"]))
    fields.append(_typed_unsigned("request_sequence", receipt["request_sequence"]))
    for name in ("challenge_nonce", "hidden_cond_sha256", "hidden_uncond_sha256",
                 "semantic_request_sha256", "program_set_digest", "previous_receipt_sha256"):
        fields.append(_typed_digest(name, receipt[name]))
    fields.append(_typed_bool("private_invocation_known", receipt["private_invocation_known"]))
    for name in ("private_invocations_expected", "private_invocations_actual",
                 "private_invocations_successful", "private_invocations_failed"):
        fields.append(_typed_unsigned(name, receipt[name]))
    for program in ("layer0", "layer1", "layer2", "layer3", "final_norm"):
        fields.append(_typed_string("program", program))
        for name in ("expected", "actual", "successful", "failed"):
            fields.append(_typed_unsigned(name, receipt["private_invocations_by_program"][program][name]))
    for name in ("compile_count_before", "compile_count_after", "compile_count_delta"):
        fields.append(_typed_unsigned(name, receipt[name]))
    fields.append(_typed_bool("native_fallback_used", receipt["native_fallback_used"]))
    for name in ("frame_start_monotonic_ns", "frame_end_monotonic_ns", "frame_duration_ns"):
        fields.append(_typed_unsigned(name, receipt[name]))
    if receipt["ok"]:
        fields.append(_typed_unsigned("token_count", len(receipt["tokens"])))
        for index, token in enumerate(receipt["tokens"]):
            fields.append(_typed_unsigned(f"token{index}", token))
        fields.extend((_typed_digest("token_sha256", receipt["token_sha256"]),
                       _typed_digest("tokens_bin_sha256", receipt["tokens_bin_sha256"])))
    fields.append(_typed_string("output_placement", receipt["output_placement"]))
    digest = hashlib.sha256()
    digest.update(_typed_string("domain", "voxtream.orion.depth-operational-receipt/2"))
    for field in fields:
        digest.update(field)
    return digest.hexdigest()


def _validate_receipt_chain(
    completions: list[Any], reproducibility: Any, problems: list[str]
) -> None:
    previous: Mapping[str, Any] | None = None
    for index, completion in enumerate(completions):
        if not isinstance(completion, Mapping) or not isinstance(completion.get("receipt"), Mapping):
            continue
        receipt = completion["receipt"]
        if previous is None:
            anchor = (
                reproducibility.get("receipt_chain_anchor_sha256")
                if isinstance(reproducibility, Mapping)
                else None
            )
            if not _is_valid_sha256_hex(anchor):
                problems.append(
                    "receipt-bearing trace requires receipt_chain_anchor_sha256"
                )
            elif receipt.get("previous_receipt_sha256") != anchor:
                problems.append(
                    f"frame_completions[{index}].receipt.previous_receipt_sha256 breaks receipt-chain anchor"
                )
        else:
            if receipt.get("previous_receipt_sha256") != previous.get("receipt_sha256"):
                problems.append(f"frame_completions[{index}].receipt.previous_receipt_sha256 breaks receipt chain")
            for name in ("worker_session_id", "stream_session_id", "program_set_digest"):
                if receipt.get(name) != previous.get(name):
                    problems.append(f"frame_completions[{index}].receipt.{name} breaks receipt identity")
            for name in ("logical_frame_id", "request_sequence"):
                if (
                    _is_valid_uint64(receipt.get(name))
                    and _is_valid_uint64(previous.get(name))
                    and receipt[name] != previous[name] + 1
                ):
                    problems.append(f"frame_completions[{index}].receipt.{name} is not contiguous")
        previous = receipt


def _validate_reproducibility(value: Any, path: str, problems: list[str]) -> None:
    # SHA-256 digest fields that must be 64-char lowercase hex.
    _sha_fields = {
        "prompt_audio_sha256", "request_text_sha256", "warmup_receipt_sha256",
        "receipt_chain_anchor_sha256", "orion_binary_sha256",
        "depth_export_manifest_sha256", "orion_embeddings_sha256",
        "orion_audio_head_sha256", "generator_config_sha256",
        "speaking_rate_config_sha256", "effective_runtime_sha256",
    }
    # Free-form string fields that only need to be non-empty strings.
    _str_fields = {
        "voxtream_revision", "orion_revision",
    }
    # Boolean-flag string fields.
    _flag_fields = {
        "voxtream_dirty", "orion_dirty",
    }
    allowed = _sha_fields | _str_fields | _flag_fields
    if not isinstance(value, Mapping):
        problems.append(f"{path} must be an object")
        return
    # Reproducibility is optional and partial; only reject unknown keys, do
    # not require every possible field.
    unknown = set(value) - allowed
    for name in sorted(unknown):
        problems.append(f"{path}.{name} is unknown")
    if not value:
        problems.append(f"{path} must not be empty")
    for name in value:
        val = value[name]
        if name in _sha_fields:
            _validate_sha(val, f"{path}.{name}", problems)
        elif name in _str_fields:
            if not _is_nonempty_string(val):
                problems.append(f"{path}.{name} must be a non-empty string")
        elif name in _flag_fields:
            if val != "true":
                problems.append(f"{path}.{name} must be the literal string 'true'")


def _capability_to_dict(value: ExecutionCapabilityContext) -> dict[str, Any]:
    return {
        "requested_backend": value.requested_backend,
        "selected_backend": value.selected_backend,
        "transformer_backend": value.transformer_backend,
        "capability_available": value.capability_available,
        "capability_failed_gate": value.capability_failed_gate,
        "capability_detail": value.capability_detail,
        "capability_checked_gates": list(value.capability_checked_gates),
        "capability_orion_revision": value.capability_orion_revision,
    }


def _completion_to_dict(value: ExecutionFrameCompletion) -> dict[str, Any]:
    return {
        "model_frame_index": value.model_frame_index,
        "adapter_frame_id": value.adapter_frame_id,
        "requested_backend": value.requested_backend,
        "actual_backend": value.actual_backend,
        "attempt_count": value.attempt_count,
        "attempted_backend": value.attempted_backend,
        "attempt_outcome": value.attempt_outcome,
        "error_code": value.error_code,
        "error_detail": value.error_detail,
        "transaction_outcome": value.transaction_outcome,
        "depth_tokens_sha256": value.depth_tokens_sha256,
        "delayed_by_codec": value.delayed_by_codec,
        "fallback_reason": value.fallback_reason,
        "receipt": _receipt_to_dict(value.receipt),
    }


def _receipt_to_dict(receipt: ExecutionReceiptFields | None) -> dict[str, Any] | None:
    if receipt is None:
        return None
    result: dict[str, Any] = {
        "protocol_version": receipt.protocol_version,
        "receipt_schema": receipt.receipt_schema,
        "ok": receipt.ok,
        "worker_session_id": receipt.worker_session_id,
        "stream_session_id": receipt.stream_session_id,
        "logical_frame_id": receipt.logical_frame_id,
        "request_id": receipt.request_id,
        "request_sequence": receipt.request_sequence,
        "challenge_nonce": receipt.challenge_nonce,
        "hidden_cond_sha256": receipt.hidden_cond_sha256,
        "hidden_uncond_sha256": receipt.hidden_uncond_sha256,
        "semantic_request_sha256": receipt.semantic_request_sha256,
        "program_set_digest": receipt.program_set_digest,
        "previous_receipt_sha256": receipt.previous_receipt_sha256,
        "private_invocation_known": receipt.private_invocation_known,
        "private_invocations_expected": receipt.private_invocations_expected,
        "private_invocations_actual": receipt.private_invocations_actual,
        "private_invocations_successful": receipt.private_invocations_successful,
        "private_invocations_failed": receipt.private_invocations_failed,
        "private_invocations_by_program": {
            name: dict(counts)
            for name, counts in receipt.private_invocations_by_program.items()
        },
        "compile_count_before": receipt.compile_count_before,
        "compile_count_after": receipt.compile_count_after,
        "compile_count_delta": receipt.compile_count_delta,
        "native_fallback_used": receipt.native_fallback_used,
        "frame_start_monotonic_ns": receipt.frame_start_monotonic_ns,
        "frame_end_monotonic_ns": receipt.frame_end_monotonic_ns,
        "frame_duration_ns": receipt.frame_duration_ns,
        "output_placement": receipt.output_placement,
        "receipt_sha256": receipt.receipt_sha256,
    }
    if receipt.ok:
        result.update(
            tokens=list(receipt.tokens or ()),
            token_sha256=receipt.token_sha256,
            tokens_bin_sha256=receipt.tokens_bin_sha256,
        )
    else:
        result["error"] = receipt.error
    return result


def _validate_keys(
    value: Mapping[str, Any], expected: set[str], path: str, problems: list[str]
) -> None:
    actual = set(value)
    for name in sorted(expected - actual):
        problems.append(f"{path}.{name} is required")
    for name in sorted(actual - expected):
        problems.append(f"{path}.{name} is unknown")


def _validate_sha(value: Any, path: str, problems: list[str]) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        problems.append(f"{path} must be lowercase SHA-256 hex")


def _is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_finite_nonnegative(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


__all__ = [
    "EXECUTION_TRACE_SCHEMA_ID",
    "EXECUTION_TRACE_SCHEMA_VERSION",
    "ExecutionCapabilityContext",
    "ExecutionFrameCompletion",
    "ExecutionFrameEmission",
    "ExecutionReceiptFields",
    "ExecutionTrace",
    "ExecutionTraceCollector",
    "ExecutionTraceValidation",
    "canonical_json",
    "validate_execution_trace",
    "validate_public_trace",
]
