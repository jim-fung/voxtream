"""Schema, collector, and strict validation tests for execution trace 1.1."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace

import pytest


pytestmark = pytest.mark.unit

from voxtream.execution_trace import (
    EXECUTION_TRACE_SCHEMA_ID,
    ExecutionCapabilityContext,
    ExecutionFrameCompletion,
    ExecutionReceiptFields,
    ExecutionTrace,
    ExecutionTraceCollector,
    validate_execution_trace,
    validate_public_trace,
)
from voxtream.execution_trace import _normative_receipt_sha256, _receipt_to_dict


TOKEN_DIGEST = hashlib.sha256(
    b"".join(token.to_bytes(4, "little", signed=True) for token in range(1, 16))
).hexdigest()


def _receipt(*, success: bool = True) -> ExecutionReceiptFields:
    expected = 150
    programs = {
        f"layer{i}": {
            "expected": 30,
            "actual": 30 if success else (1 if i == 0 else 0),
            "successful": 30 if success else 0,
            "failed": 0 if success else (1 if i == 0 else 0),
        }
        for i in range(4)
    }
    programs["final_norm"] = {
        "expected": 30,
        "actual": 30 if success else 0,
        "successful": 30 if success else 0,
        "failed": 0,
    }
    receipt = ExecutionReceiptFields(
        protocol_version=2,
        receipt_schema="voxtream.orion.depth-operational-receipt/2",
        ok=success,
        error=None if success else "private-evaluation-failed",
        worker_session_id="550e8400-e29b-41d4-a716-446655440000",
        stream_session_id="stream",
        logical_frame_id=0,
        request_id="request",
        request_sequence=0,
        challenge_nonce="1" * 64,
        hidden_cond_sha256="2" * 64,
        hidden_uncond_sha256="3" * 64,
        semantic_request_sha256="4" * 64,
        program_set_digest="5" * 64,
        previous_receipt_sha256="0" * 64,
        private_invocation_known=True,
        private_invocations_expected=expected,
        private_invocations_actual=expected if success else 1,
        private_invocations_successful=expected if success else 0,
        private_invocations_failed=0 if success else 1,
        private_invocations_by_program=programs,
        compile_count_before=5,
        compile_count_after=5,
        compile_count_delta=0,
        native_fallback_used=False,
        frame_start_monotonic_ns=100,
        frame_end_monotonic_ns=200,
        frame_duration_ns=100,
        token_sha256=TOKEN_DIGEST if success else None,
        tokens_bin_sha256=TOKEN_DIGEST if success else None,
        output_placement="host-memory+atomic-tokens-bin",
        receipt_sha256="0" * 64,
        tokens=tuple(range(1, 16)) if success else None,
    )
    return replace(receipt, receipt_sha256=_normative_receipt_sha256(_receipt_to_dict(receipt)))


def _capability() -> ExecutionCapabilityContext:
    return ExecutionCapabilityContext(
        requested_backend="orion",
        selected_backend="orion",
        transformer_backend="mlx",
        capability_available=True,
        capability_checked_gates=("platform", "orion_binary"),
    )



def _successful_trace_data() -> dict:
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="orion-depth-mlx-phone-temporal",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="succeeded",
            error_code=None,
            error_detail=None,
            transaction_outcome="committed",
            depth_tokens_sha256=TOKEN_DIGEST,
            delayed_by_codec=False,
            receipt=_receipt(),
        )
    )
    return collector.finalize("completed").to_dict()


def test_successful_trace_canonical_serialization_round_trip():
    """Canonical JSON round-trip preserves schema, gates, placement, and validity."""
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=1,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="orion-depth-mlx-phone-temporal",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="succeeded",
            error_code=None,
            error_detail=None,
            transaction_outcome="committed",
            depth_tokens_sha256=TOKEN_DIGEST,
            delayed_by_codec=True,
            receipt=_receipt(),
        )
    )
    trace = collector.finalize("completed")
    encoded = trace.to_canonical_json()
    decoded = json.loads(encoded)
    assert decoded["schema_id"] == EXECUTION_TRACE_SCHEMA_ID
    assert decoded["capability"]["capability_checked_gates"] == [
        "platform",
        "orion_binary",
    ]
    assert decoded["frame_completions"][0]["attempted_backend"] == "orion"
    assert decoded["frame_completions"][0]["actual_backend"] == "orion-depth-mlx-phone-temporal"
    assert validate_execution_trace(decoded).passed


def test_unknown_fields_and_unknown_enums_never_pass():
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    trace = collector.finalize("completed").to_dict()
    trace["unknown"] = True
    trace["request_status"] = "future-status"
    result = validate_execution_trace(trace)
    assert not result.passed
    assert any("unknown" in problem for problem in result.problems)
    assert any("request_status" in problem for problem in result.problems)


def test_success_receipt_requires_exact_actual_private_invocations():
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="orion-depth-mlx-phone-temporal",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="succeeded",
            error_code=None,
            error_detail=None,
            transaction_outcome="committed",
            depth_tokens_sha256=TOKEN_DIGEST,
            delayed_by_codec=False,
            receipt=_receipt(),
        )
    )
    data = collector.finalize("completed").to_dict()
    data["frame_completions"][0]["receipt"]["private_invocations_by_program"][
        "layer0"
    ]["actual"] = 29
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("exact successful private invocations" in p for p in result.problems)


def test_orion_success_requires_matching_token_digests_and_committed_transaction():
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="orion-depth-mlx-phone-temporal",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="succeeded",
            error_code=None,
            error_detail=None,
            transaction_outcome="committed",
            depth_tokens_sha256="8" * 64,
            delayed_by_codec=False,
            receipt=_receipt(),
        )
    )
    result = validate_execution_trace(collector.finalize("completed"))
    assert not result.passed
    assert any("depth token hash" in problem for problem in result.problems)


def test_failure_receipt_is_preserved_on_recovered_mlx_frame():
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="mlx",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="recovered",
            error_code="ERR_EVAL_FAILED",
            error_detail="private-evaluation-failed",
            transaction_outcome="recovered",
            depth_tokens_sha256="9" * 64,
            delayed_by_codec=False,
            fallback_reason="persistent-worker-failed:PersistentWorkerEvalError",
            receipt=_receipt(success=False),
        )
    )
    trace = collector.finalize("completed")
    assert validate_execution_trace(trace).passed
    receipt = trace.to_dict()["frame_completions"][0]["receipt"]
    assert receipt["ok"] is False
    assert receipt["error"] == "private-evaluation-failed"


def test_foundational_completion_fields_have_strict_types():
    data = _successful_trace_data()
    completion = data["frame_completions"][0]
    completion["requested_backend"] = 1
    completion["attempt_count"] = True
    completion["delayed_by_codec"] = "false"
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("requested_backend" in problem for problem in result.problems)
    assert any("attempt_count" in problem for problem in result.problems)
    assert any("delayed_by_codec" in problem for problem in result.problems)


def test_recovered_mlx_requires_failed_orion_receipt_and_recovery_state():
    data = _successful_trace_data()
    completion = data["frame_completions"][0]
    completion.update(
        actual_backend="mlx",
        attempted_backend="mlx",
        attempt_outcome="succeeded",
        transaction_outcome="committed",
    )
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("failed receipt" in problem for problem in result.problems)
    assert any("requested and attempted Orion" in problem for problem in result.problems)
    assert any("recovered state" in problem for problem in result.problems)


def test_receipt_identity_output_and_arithmetic_are_validated():
    data = _successful_trace_data()
    receipt = data["frame_completions"][0]["receipt"]
    receipt["worker_session_id"] = "not-a-uuid"
    receipt["stream_session_id"] = ""
    receipt["output_placement"] = "wrong"
    receipt["private_invocations_actual"] = 149
    receipt["compile_count_after"] = 6
    receipt["frame_end_monotonic_ns"] = 199
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("worker_session_id" in problem for problem in result.problems)
    assert any("stream_session_id" in problem for problem in result.problems)
    assert any("output_placement" in problem for problem in result.problems)
    assert any("program totals" in problem for problem in result.problems)
    assert any("compile_count_delta" in problem for problem in result.problems)
    assert any("frame_duration_ns" in problem for problem in result.problems)
    collector = ExecutionTraceCollector()
    try:
        collector.snapshot()
    except RuntimeError:
        pass
    else:
        raise AssertionError("unstarted collector must not produce a trace")
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    assert collector.finalize("early-close").request_status == "early-close"

    failed = ExecutionTraceCollector()
    failed.begin_request(_capability(), audio_delay_frames=0)
    trace = failed.finalize(
        "exception", error_type="RuntimeError", error_detail="boom"
    )
    assert validate_execution_trace(trace).passed


def _pure_trace_data(actual_backend: str = "mlx") -> dict:
    collector = ExecutionTraceCollector()
    collector.begin_request(
        ExecutionCapabilityContext(
            requested_backend="default",
            selected_backend=actual_backend,
            transformer_backend=actual_backend,
        ),
        audio_delay_frames=0,
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=None,
            requested_backend="default",
            actual_backend=actual_backend,
            attempt_count=1,
            attempted_backend=actual_backend,
            attempt_outcome="succeeded",
            error_code=None,
            error_detail=None,
            transaction_outcome="not-applicable",
            depth_tokens_sha256=TOKEN_DIGEST,
            delayed_by_codec=False,
        )
    )
    return collector.finalize("completed").to_dict()


def test_hybrid_orion_actual_backend_requires_receipt():
    data = _successful_trace_data()
    data["frame_completions"][0]["receipt"] = None
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("requires a receipt" in problem for problem in result.problems)


@pytest.mark.parametrize("backend", ["mlx", "torch"])
def test_pure_ml_backend_success_does_not_require_receipt(backend):
    assert validate_execution_trace(_pure_trace_data(backend)).passed


def test_backend_vocabulary_and_nullable_capability_are_strict():
    data = _pure_trace_data()
    data["capability"]["selected_backend"] = "gpu"
    data["capability"]["capability_available"] = "unknown"
    data["capability"]["capability_detail"] = ""
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("selected_backend is unknown" in problem for problem in result.problems)
    assert any("capability_available must be null or boolean" in problem for problem in result.problems)
    assert any("capability_detail must be null or non-empty string" in problem for problem in result.problems)


def test_collector_rejects_delayed_and_duplicate_emissions():
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=1,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0, adapter_frame_id=0, requested_backend="orion",
            actual_backend="orion-depth-mlx-phone-temporal", attempt_count=1,
            attempted_backend="orion", attempt_outcome="succeeded", error_code=None,
            error_detail=None, transaction_outcome="committed",
            depth_tokens_sha256=TOKEN_DIGEST, delayed_by_codec=True, receipt=_receipt(),
        )
    )
    with pytest.raises(ValueError, match="delayed"):
        collector.record_emission(0)
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=1, adapter_frame_id=1, requested_backend="orion",
            actual_backend="orion-depth-mlx-phone-temporal", attempt_count=1,
            attempted_backend="orion", attempt_outcome="succeeded", error_code=None,
            error_detail=None, transaction_outcome="committed",
            depth_tokens_sha256=TOKEN_DIGEST, delayed_by_codec=False, receipt=_receipt(),
        )
    )
    collector.record_emission(1)
    with pytest.raises(ValueError, match="already been emitted"):
        collector.record_emission(1)


def test_terminal_error_fields_are_strictly_nullable_and_typed():
    data = _pure_trace_data()
    data["terminal_error_type"] = 1
    data["terminal_error_detail"] = None
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("terminal_error_type must be null or non-empty string" in problem for problem in result.problems)
    data["request_status"] = "exception"
    data["terminal_error_type"] = "RuntimeError"
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("terminal_error_detail" in problem for problem in result.problems)


# ---------------------------------------------------------------------------
# Validator totality: malformed/hostile input must never raise.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mutation",
    [
        {"challenge_nonce": "not-hex"},
        {"logical_frame_id": 2 ** 65},
        {"private_invocations_by_program": None},
        {"ok": None},
        {"private_invocation_known": "true"},
        {"receipt_sha256": "ZZ"},
        {"tokens": None},
    ],
)
def test_validator_never_raises_on_hostile_receipt(mutation):
    data = _successful_trace_data()
    receipt = data["frame_completions"][0]["receipt"]
    if mutation:
        receipt.update(mutation)
    result = validate_execution_trace(data)
    # Must return a validation result, never raise.
    assert isinstance(result.problems, tuple)


def test_validator_handles_missing_program_entry():
    from copy import deepcopy
    data = deepcopy(_successful_trace_data())
    del data["frame_completions"][0]["receipt"]["private_invocations_by_program"]["layer3"]
    result = validate_execution_trace(data)
    assert not result.passed


def test_unreceipted_runtime_recovery_is_valid():
    """A timeout/transport failure without a receipt is honest MLX recovery."""
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="mlx",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="unreceipted-recovery",
            error_code="ERR_EVAL_FAILED",
            error_detail="worker timeout",
            transaction_outcome="recovered",
            depth_tokens_sha256="9" * 64,
            delayed_by_codec=False,
            fallback_reason="persistent-worker-failed:PersistentWorkerError",
            receipt=None,
        )
    )
    trace = collector.finalize("completed")
    result = validate_execution_trace(trace)
    assert result.passed, result.problems


def test_capability_fallback_with_zero_attempts_is_valid():
    """Selection-time refusal records no native attempt."""
    collector = ExecutionTraceCollector()
    collector.begin_request(
        ExecutionCapabilityContext(
            requested_backend="orion",
            selected_backend="mlx",
            transformer_backend="mlx",
            capability_available=False,
            capability_failed_gate="orion_binary",
            capability_detail="not found",
        ),
        audio_delay_frames=0,
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=None,
            requested_backend="orion",
            actual_backend="mlx",
            attempt_count=0,
            attempted_backend=None,
            attempt_outcome="not-attempted",
            error_code="capability-probe-failed:orion_binary",
            error_detail="not found",
            transaction_outcome="not-started",
            depth_tokens_sha256="9" * 64,
            delayed_by_codec=False,
            fallback_reason="capability-probe-failed:orion_binary",
        )
    )
    trace = collector.finalize("completed")
    assert validate_execution_trace(trace).passed


def test_artifact_rejection_preserves_success_receipt_without_claiming_served_output():
    data = _successful_trace_data()
    frame = data["frame_completions"][0]
    frame.update(
        actual_backend="mlx",
        attempt_outcome="artifact-rejected",
        transaction_outcome="rejected",
        error_code="output-write-failed",
        error_detail="tokens artifact rejected",
        fallback_reason="tokens artifact rejected",
    )
    assert validate_execution_trace(data).passed


def test_reproducibility_accepts_new_metadata_fields():
    data = _successful_trace_data()
    data["reproducibility"] = {
        "receipt_chain_anchor_sha256": "0" * 64,
        "orion_binary_sha256": "c" * 64,
        "voxtream_revision": "abc123",
        "voxtream_dirty": "true",
    }
    assert validate_execution_trace(data).passed


def test_successful_receipt_with_nonzero_compile_delta_is_rejected():
    """Protocol v2 requires zero compile delta for successful frames."""
    from copy import deepcopy
    from voxtream.execution_trace import _normative_receipt_sha256
    data = deepcopy(_successful_trace_data())
    receipt = data["frame_completions"][0]["receipt"]
    receipt["compile_count_before"] = 5
    receipt["compile_count_after"] = 6
    receipt["compile_count_delta"] = 1
    receipt["receipt_sha256"] = _normative_receipt_sha256(receipt)
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("zero compile delta" in p for p in result.problems)


def test_receipt_must_bind_to_completion_adapter_frame():
    """A valid receipt cannot be transplanted onto a different adapter frame."""
    from copy import deepcopy
    from voxtream.execution_trace import _normative_receipt_sha256
    data = deepcopy(_successful_trace_data())
    completion = data["frame_completions"][0]
    completion["adapter_frame_id"] = 99
    receipt = completion["receipt"]
    receipt["logical_frame_id"] = 42
    receipt["receipt_sha256"] = _normative_receipt_sha256(receipt)
    result = validate_execution_trace(data)
    assert not result.passed
    assert any("adapter_frame_id" in p for p in result.problems)


# ---------------------------------------------------------------------------
# Sanitized public-evidence projection (to_public_dict / validate_public_trace).
# ---------------------------------------------------------------------------

_SENSITIVE_RECEIPT_FIELDS = (
    "challenge_nonce",
    "tokens",
    "worker_session_id",
    "stream_session_id",
    "request_id",
)


def _successful_trace() -> ExecutionTrace:
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="orion-depth-mlx-phone-temporal",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="succeeded",
            error_code=None,
            error_detail=None,
            transaction_outcome="committed",
            depth_tokens_sha256=TOKEN_DIGEST,
            delayed_by_codec=False,
            receipt=_receipt(),
        )
    )
    return collector.finalize("completed")


def test_public_projection_removes_sensitive_fields():
    """to_public_dict() strips replay material, raw tokens, and identifiers."""
    trace = _successful_trace()
    public = trace.to_public_dict()
    receipt = public["frame_completions"][0]["receipt"]
    for name in _SENSITIVE_RECEIPT_FIELDS:
        assert name not in receipt, f"{name} must be removed from public receipt"


def test_public_projection_preserves_evidence_fields():
    """Chain digests, selector counts, compile delta, timing, and content hashes remain."""
    trace = _successful_trace()
    public = trace.to_public_dict()
    receipt = public["frame_completions"][0]["receipt"]
    # Chain verification digests.
    assert receipt["receipt_sha256"] == trace.to_dict()["frame_completions"][0][
        "receipt"
    ]["receipt_sha256"]
    assert receipt["previous_receipt_sha256"] == "0" * 64
    # Frame ordering.
    assert receipt["logical_frame_id"] == 0
    assert receipt["request_sequence"] == 0
    # Private invocation counts (selector proof).
    for name in (
        "private_invocations_expected",
        "private_invocations_actual",
        "private_invocations_successful",
        "private_invocations_failed",
    ):
        assert receipt[name] == 150 or receipt[name] == 0, name
    assert receipt["private_invocations_by_program"]["layer0"]["expected"] == 30
    # Compile delta and frame timing (operational evidence).
    assert receipt["compile_count_delta"] == 0
    assert receipt["frame_duration_ns"] == 100
    # Content hashes (not raw content).
    assert receipt["token_sha256"] == TOKEN_DIGEST
    assert receipt["tokens_bin_sha256"] == TOKEN_DIGEST
    # Program digest and hidden-tensor digests.
    assert receipt["program_set_digest"] == "5" * 64
    assert receipt["hidden_cond_sha256"] == "2" * 64
    # Operational provenance flags.
    assert receipt["ok"] is True
    assert receipt["private_invocation_known"] is True
    assert receipt["native_fallback_used"] is False
    assert receipt["output_placement"] == "host-memory+atomic-tokens-bin"
    assert receipt["protocol_version"] == 2
    assert receipt["receipt_schema"] == "voxtream.orion.depth-operational-receipt/2"


def test_public_projection_does_not_mutate_internal_trace():
    """The internal trace retains all sensitive fields after projection."""
    trace = _successful_trace()
    public = trace.to_public_dict()
    # The public projection must be a separate object.
    assert public is not trace.to_dict()
    internal = trace.to_dict()["frame_completions"][0]["receipt"]
    for name in _SENSITIVE_RECEIPT_FIELDS:
        assert name in internal, f"{name} must remain in the internal trace"
    assert internal["challenge_nonce"] == "1" * 64
    assert internal["worker_session_id"] == "550e8400-e29b-41d4-a716-446655440000"
    assert internal["tokens"] == list(range(1, 16))
    # And the public receipt must not share storage with the internal one.
    public_receipt = public["frame_completions"][0]["receipt"]
    assert public_receipt is not internal


def test_public_projection_redacts_unknown_receipt_error_strings():
    """Free-form receipt errors outside the closed vocabulary become 'unknown'."""
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    failed = replace(_receipt(success=False), error="some-internal-diagnostic-leak")
    failed = replace(failed, receipt_sha256=_normative_receipt_sha256(_receipt_to_dict(failed)))
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="mlx",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="recovered",
            error_code="ERR_EVAL_FAILED",
            error_detail="private-evaluation-failed",
            transaction_outcome="recovered",
            depth_tokens_sha256="9" * 64,
            delayed_by_codec=False,
            fallback_reason="persistent-worker-failed:PersistentWorkerEvalError",
            receipt=failed,
        )
    )
    trace = collector.finalize("completed")
    public_receipt = trace.to_public_dict()["frame_completions"][0]["receipt"]
    assert public_receipt["error"] == "unknown"
    # The internal trace keeps the original diagnostic.
    assert trace.to_dict()["frame_completions"][0]["receipt"]["error"] == (
        "some-internal-diagnostic-leak"
    )


def test_public_projection_preserves_closed_vocabulary_receipt_errors():
    """Receipt errors within the closed vocabulary are passed through verbatim."""
    collector = ExecutionTraceCollector()
    collector.begin_request(
        _capability(),
        audio_delay_frames=0,
        reproducibility={"receipt_chain_anchor_sha256": "0" * 64},
    )
    failed = replace(_receipt(success=False), error="private-evaluation-failed")
    failed = replace(failed, receipt_sha256=_normative_receipt_sha256(_receipt_to_dict(failed)))
    collector.record_completion(
        ExecutionFrameCompletion(
            model_frame_index=0,
            adapter_frame_id=0,
            requested_backend="orion",
            actual_backend="mlx",
            attempt_count=1,
            attempted_backend="orion",
            attempt_outcome="recovered",
            error_code="ERR_EVAL_FAILED",
            error_detail="private-evaluation-failed",
            transaction_outcome="recovered",
            depth_tokens_sha256="9" * 64,
            delayed_by_codec=False,
            fallback_reason="persistent-worker-failed:PersistentWorkerEvalError",
            receipt=failed,
        )
    )
    public_receipt = collector.finalize("completed").to_public_dict()[
        "frame_completions"
    ][0]["receipt"]
    assert public_receipt["error"] == "private-evaluation-failed"


def test_validate_public_trace_accepts_projection():
    """A to_public_dict() artifact passes the public validator."""
    trace = _successful_trace()
    result = validate_public_trace(trace.to_public_dict())
    assert result.passed, result.problems


def test_validate_public_trace_rejects_sensitive_receipt_fields():
    """The public validator flags any sensitive field that survived projection."""
    trace = _successful_trace()
    public = trace.to_public_dict()
    # Reintroduce a sensitive field that the projection would have stripped.
    public["frame_completions"][0]["receipt"]["challenge_nonce"] = "1" * 64
    result = validate_public_trace(public)
    assert not result.passed
    assert any("challenge_nonce" in p for p in result.problems)
    # validate_execution_trace(public=False) still accepts the full internal form.
    assert validate_execution_trace(trace.to_dict()).passed
