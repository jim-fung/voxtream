"""Orion depth adapter (ORX-502) and MLX fallback continuation (ORX-404).

This is the capstone that makes Orion a *selectable* depth backend for
VoXtream. A :class:`DepthAdapter` wraps an
:class:`~voxtream.backends.mlx.adapter.MLXModelAdapter` and an
:class:`~voxtream.backends.orion.runner.OrionRunner`: when Orion is enabled and
the capability probe passes, the phone/temporal stages still run on MLX (the
Orion runtime only owns depth), and the depth loop runs on Orion via the MLX
adapter's ``depth_override`` hook (ORX-502). When Orion is disabled, the probe
fails, or an Orion depth eval fails, the adapter falls back to the exact MLX
depth loop that would otherwise have run — the ORX-404 continuation, which must
match a clean MLX run from the same pre-depth state (PRD ORX-404).

PRD §3.1 requires honest backend placement: a hybrid frame (MLX phone/temporal
+ Orion depth) reports ``active_backend="orion-depth-mlx-phone-temporal"``,
never the bare ``"orion"``. The :class:`BackendTelemetry` record is the
authoritative per-frame placement trace.

Fallback contract (ORX-404): the ``depth_override`` closure signals fallback by
returning ``DepthOverrideResult(depth_tokens=None, telemetry=<fallback info>)``.
The MLX adapter then falls through to its OWN depth loop — reading from the
same ``current`` hidden state the override received — so the fallback is
byte-identical to a clean MLX run with zero loop duplication. This module never
reimplements the depth loop; it only decides who runs it.

This module is pure Python + NumPy. It imports nothing from the MLX adapter at
module load (the MLX adapter is passed in by the caller), so it is import-safe
in environments without mlx. The Orion runner is a constructor argument, never
imported eagerly.

Transaction boundary: one depth frame = 4 layers x 15 codebook steps x 2 CFG
branches. A :class:`~voxtream.backends.orion.state.DepthFrameTransaction`
guards every Orion eval: the pre-frame state is frozen, ANE work is staged, and
only :meth:`~voxtream.backends.orion.state.DepthFrameTransaction.commit`
promotes it. On any failure the transaction is rolled back and the MLX depth
loop runs from the SAME pre-depth hidden state the Orion attempt started from.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Mapping

import numpy as np

from voxtream.backends.orion.capability import probe_capability
from voxtream.backends.orion.errors import OrionError
from voxtream.backends.orion.persistent_worker import (
    PersistentWorkerError,
    PersistentWorkerOutputError,
    ZERO_RECEIPT_SHA256,
)
from voxtream.backends.orion.ledger import CompileLedger
from voxtream.backends.orion.runner import (
    HIDDEN_SHAPE,
    OrionDepthEvalRequest,
    OrionDepthEvalResult,
    OrionRunner,
)
from voxtream.backends.orion.state import (
    DEFAULT_CFG_ABI,
    NUM_CFG_BRANCHES,
    NUM_CODEBOOK_STEPS,
    NUM_DEPTH_LAYERS,
    DepthFrameState,
    DepthFrameTransaction,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import mlx.core as mx

    from voxtream.backends.mlx.adapter import MLXModelAdapter
    from voxtream.backends.orion.capability import CapabilityReport
    from voxtream.backends.orion.persistent_worker import OrionFrameReceipt


#: Backend label reported for a frame whose depth ran on Orion while phone and
#: temporal ran on MLX. The PRD forbids describing a hybrid frame as bare
#: ``"orion"`` (§3.1: backend placement is reported truthfully).
HYBRID_ORION_DEPTH_BACKEND = "orion-depth-mlx-phone-temporal"

#: Backend label for a frame that fell back to MLX after an Orion attempt.
MLX_FALLBACK_BACKEND = "mlx"


class OrionBackendUnavailable(Exception):
    """Raised when Orion is selected but a capability gate fails (ORX-503).

    The fail-closed selection policy: when ``fail_closed=True`` (the default),
    :func:`~voxtream.backends.orion.selection.select_depth_backend` raises this
    rather than silently falling back to MLX. The caller decides whether to
    retry, fall back, or surface the error. ``failed_gate`` names the specific
    capability gate that decided (e.g. ``"orion_binary"`, ``"platform"``) so
    the message is actionable, not generic. ``str(exc)`` is the probe's
    ``detail`` so callers can display it directly.

    Attributes:
        detail: the human-readable reason, from
            :class:`~voxtream.backends.orion.capability.CapabilityReport.detail`.
        failed_gate: the capability gate that failed. The probe always names a
            failing gate when ``available=False``, so this is only ``None`` if
            the exception was constructed by hand without one.
    """

    def __init__(self, detail: str, *, failed_gate: str | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.failed_gate = failed_gate


def _json_safe(value: Any) -> Any:
    """Copy values into JSON-compatible builtins without leaking mappings."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "to_dict"):
        return _json_safe(value.to_dict())
    return value


@dataclass(frozen=True)
class BackendTelemetry:
    """Frozen per-frame placement record (ORX-504).

    The first seven fields intentionally retain the legacy positional surface.
    New provenance fields are appended and defaulted so existing integrations
    can continue to construct the record positionally.
    """

    requested_backend: str
    active_backend: str
    failed_backend: str | None = None
    recovery_backend: str | None = None
    fallback_reason: str | None = None
    compile_count: int = 0
    latency_ms: Mapping[str, float] = field(default_factory=dict)
    adapter_frame_id: int | None = None
    attempt_count: int = 1
    attempted_backend: str | None = None
    attempt_outcome: str = "succeeded"
    error_code: str | None = None
    error_detail: str | None = None
    transaction_outcome: str = "not-applicable"
    receipt: "OrionFrameReceipt | None" = None

    def __post_init__(self) -> None:
        # Frozen dataclass; avoid retaining caller mappings or MappingProxyType.
        object.__setattr__(self, "latency_ms", MappingProxyType(dict(self.latency_ms)))
        if (
            self.active_backend == "orion"
            and self.failed_backend is None
            and self.recovery_backend is None
        ):
            object.__setattr__(self, "active_backend", HYBRID_ORION_DEPTH_BACKEND)
        if self.attempt_count < 0:
            raise ValueError("attempt_count must be non-negative")
        if (
            self.attempt_outcome == "recovery-requested"
            and self.active_backend != MLX_FALLBACK_BACKEND
        ):
            raise ValueError("recovery-requested telemetry must target MLX")

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-safe representation of this telemetry."""
        return {
            name: _json_safe(getattr(self, name))
            for name in self.__dataclass_fields__
        }


@dataclass(frozen=True)
class DepthOverrideResult:
    """Return value of the ``depth_override`` closure (ORX-502 hook contract).

    The MLX adapter's ``generate_frame`` calls the override with the pre-depth
    hidden state and the c0 sample; the override returns the 15 sampled depth
    tokens and a :class:`BackendTelemetry` describing how those tokens were
    produced (Orion success or MLX fallback).
    """

    depth_tokens: Any  # mlx array [2, 15] or None (fallback signal)
    telemetry: BackendTelemetry


def _hidden_branch_from_current(current: Any, branch: int) -> np.ndarray:
    """Extract one CFG branch's last_hidden from the pre-depth ``current``."""
    last_hidden = np.array(current[branch][0], copy=True)
    surface = np.zeros(HIDDEN_SHAPE, dtype=np.float16)
    for c in range(HIDDEN_SHAPE[1]):
        surface[0, c, 0, 0] = last_hidden[c]
    return np.ascontiguousarray(surface, dtype=np.float16)


class DepthAdapter:
    """Selectable Orion depth backend wrapping an MLX model adapter (ORX-502)."""

    def __init__(
        self,
        mlx_adapter: "MLXModelAdapter",
        orion_runner: OrionRunner | None = None,
        export_dir: Path | None = None,
        cfg_abi: str = "orion.cfg.separate-eval/1.0",
        enable_orion: bool = False,
        ledger: CompileLedger | None = None,
        max_compiles: int = 3,
        embeddings_path: Path | str | None = None,
        audio_head_path: Path | str | None = None,
        cfg_gamma: float = 3.0,
        seqpack_export_dir: Path | str | None = None,
    ) -> None:
        self._mlx = mlx_adapter
        self._runner = orion_runner
        self._export_dir = Path(export_dir) if export_dir is not None else None
        self._cfg_abi = cfg_abi
        self._enable_orion = bool(enable_orion)
        self._ledger = ledger
        self._max_compiles = int(max_compiles)
        self._embeddings_path = embeddings_path
        self._audio_head_path = audio_head_path
        self._cfg_gamma = float(cfg_gamma)
        self._seqpack_export_dir = seqpack_export_dir
        self._frame_counter = 0
        self._persistent_worker: Any = None
        self._capability: "CapabilityReport | None" = self._probe()

    def _probe(self) -> "CapabilityReport | None":
        if not self._enable_orion or self._runner is None:
            return None
        cached = getattr(self, "_capability_cache", None)
        if cached is not None:
            return cached
        return probe_capability(export_manifest=None)

    @property
    def capability(self) -> "CapabilityReport | None":
        return self._capability

    @property
    def orion_enabled(self) -> bool:
        return self._capability is not None and self._capability.available

    def refresh_capability(self) -> "DepthAdapter":
        self._capability = self._probe()
        return self

    def _get_persistent_worker(self):
        if self._persistent_worker is not None:
            return self._persistent_worker
        if self._embeddings_path is None or self._export_dir is None:
            raise RuntimeError("persistent worker requires embeddings_path + export_dir")
        from voxtream.backends.orion.persistent_worker import PersistentOrionWorker

        worker = PersistentOrionWorker(
            export_dir=self._seqpack_export_dir or self._export_dir,
            embeddings_path=self._embeddings_path,
            audio_head_path=self._audio_head_path,
            max_compiles=self._max_compiles,
            seqpack=self._seqpack_export_dir is not None,
        )
        worker.start()
        self._persistent_worker = worker
        return worker

    def close(self) -> None:
        if self._persistent_worker is not None:
            try:
                self._persistent_worker.close()
            except Exception:
                pass
            self._persistent_worker = None

    def warmup(self) -> bool:
        if not self.orion_enabled or self._embeddings_path is None:
            return False
        try:
            worker = self._get_persistent_worker()
            zeros = np.zeros(HIDDEN_SHAPE, dtype=np.float16)
            receipt = worker.eval_depth_frame(
                hidden_cond=zeros,
                hidden_uncond=zeros,
                c0_token=0,
                cfg_gamma=self._cfg_gamma,
            )
            # Retain the warmup receipt hash so the generator can anchor the
            # first user frame's chain predecessor for offline verification.
            self._warmup_receipt_sha256 = getattr(
                receipt, "receipt_sha256", None
            )
            self._warmup_previous_receipt_sha256 = getattr(
                receipt, "previous_receipt_sha256", None
            )
            return True
        except Exception:
            self._warmup_receipt_sha256 = None
            self._warmup_previous_receipt_sha256 = None
            return False

    @property
    def accepted_receipt_chain_head_sha256(self) -> str:
        worker = self._persistent_worker
        if worker is None:
            return ZERO_RECEIPT_SHA256
        return worker.accepted_receipt_chain_head_sha256

    @property
    def warmup_receipt_sha256(self) -> str | None:
        return getattr(self, "_warmup_receipt_sha256", None)

    def generate_frame(self, **kwargs: Any):
        if not self.orion_enabled:
            self._mlx._last_depth_override_telemetry = None
            reason = None
            if self._enable_orion:
                if self._runner is None:
                    reason = "capability-probe-failed:no_runner"
                elif self._capability is not None:
                    reason = f"capability-probe-failed:{self._capability.failed_gate}"
            frame_id = self._frame_counter
            self._frame_counter += 1
            pending = BackendTelemetry(
                requested_backend="orion" if self._enable_orion else "mlx",
                active_backend=MLX_FALLBACK_BACKEND,
                failed_backend="orion" if reason is not None else None,
                recovery_backend="mlx" if reason is not None else None,
                fallback_reason=reason,
                compile_count=0,
                adapter_frame_id=frame_id,
                attempt_count=0,
                attempted_backend=None if reason is not None else "mlx",
                attempt_outcome="not-attempted" if reason is not None else "succeeded",
                error_code=reason,
                transaction_outcome="not-started" if reason is not None else "not-applicable",
            )
            self._mlx._last_depth_override_telemetry = pending
            result = self._mlx.generate_frame(**kwargs)
            return result

        self._mlx._last_depth_override_telemetry = None
        result = self._mlx.generate_frame(
            **kwargs, depth_override=self._build_depth_override(kwargs.get("config"))
        )
        telemetry = self.last_telemetry()
        if telemetry is not None and telemetry.attempt_outcome == "recovery-requested":
            # A receipted failure proves native evaluation happened; without a
            # receipt it is unreceipted recovery (timeout/transport/protocol).
            final_outcome = "recovered" if telemetry.receipt is not None else "unreceipted-recovery"
            self._mlx._last_depth_override_telemetry = replace(
                telemetry, attempt_outcome=final_outcome, transaction_outcome="recovered"
            )
        return result

    def _build_depth_override(self, config: Any) -> Callable[..., DepthOverrideResult]:
        def override(
            mlx_adapter: "MLXModelAdapter",
            current: "mx.array",
            c0_sample_mx: "mx.array",
            _placeholder_positions: "mx.array",
        ) -> DepthOverrideResult:
            adapter_frame_id = self._frame_counter
            pre_frame = DepthFrameState(
                frame_index=adapter_frame_id, positions=0, cfg_abi=self._cfg_abi
            )
            self._frame_counter += 1
            if self._export_dir is None:
                return self._fallback_signal(
                    pre_frame, reason="no-export-dir", failure=OrionError.ERR_EVAL_FAILED
                )

            txn = DepthFrameTransaction(pre_frame)
            hidden_cond = _hidden_branch_from_current(current, branch=0)
            hidden_uncond = _hidden_branch_from_current(current, branch=1)
            recurrence = self._embeddings_path is not None
            c0_int: int | None = None
            if recurrence:
                try:
                    c0_int = int(c0_sample_mx.reshape(-1)[0].item())
                except Exception:
                    return self._fallback_signal(
                        pre_frame, reason="c0-extract-failed", failure=OrionError.ERR_EVAL_FAILED
                    )
            request = OrionDepthEvalRequest(
                export_dir=self._export_dir,
                hidden_cond=hidden_cond,
                hidden_uncond=hidden_uncond,
                max_compiles=self._max_compiles,
                recurrence=recurrence,
                c0_token=c0_int,
                cfg_gamma=self._cfg_gamma,
                embeddings_path=self._embeddings_path,
                audio_head_path=self._audio_head_path,
            )

            receipt = None
            t0 = time.perf_counter()
            if recurrence:
                try:
                    receipt = self._get_persistent_worker().eval_depth_frame(
                        hidden_cond=hidden_cond,
                        hidden_uncond=hidden_uncond,
                        c0_token=c0_int,
                        cfg_gamma=self._cfg_gamma,
                        logical_frame_id=adapter_frame_id,
                    )
                    tokens = receipt.tokens
                    orion_ms = (time.perf_counter() - t0) * 1000.0
                    result = OrionDepthEvalResult(
                        success=True,
                        error=OrionError.OK,
                        error_detail="",
                        output_cond=None,
                        output_uncond=None,
                        tokens_cond=tokens,
                        tokens_uncond=tokens,
                        compile_count=0,
                        timing_ms={"persistent_worker_ms": orion_ms},
                    )
                except Exception as exc:
                    orion_ms = (time.perf_counter() - t0) * 1000.0
                    rolled_back = txn.rollback()
                    assert rolled_back is pre_frame
                    if isinstance(exc, PersistentWorkerError):
                        error_code = self._persistent_error_code(exc)
                        error_detail = str(exc)
                        if (
                            exc.receipt is not None
                            and exc.receipt.ok
                            and isinstance(exc, PersistentWorkerOutputError)
                        ):
                            return self._artifact_rejection_signal(
                                pre_frame,
                                reason=error_detail,
                                error_code=error_code,
                                orion_ms=orion_ms,
                                receipt=exc.receipt,
                            )
                    else:
                        error_code = OrionError.ERR_EVAL_FAILED.name
                        error_detail = f"persistent-worker-failed:{type(exc).__name__}"
                    return self._fallback_signal(
                        pre_frame,
                        reason=error_detail,
                        failure=OrionError.ERR_EVAL_FAILED,
                        error_code=error_code,
                        orion_ms=orion_ms,
                        receipt=exc.receipt if isinstance(exc, PersistentWorkerError) else None,
                    )
            else:
                result = self._runner.eval_depth_frame(request)
                orion_ms = (time.perf_counter() - t0) * 1000.0

            if not result.success:
                rolled_back = txn.rollback()
                assert rolled_back is pre_frame
                return self._fallback_signal(
                    pre_frame,
                    reason=f"orion-eval-failed:{result.error.name}",
                    failure=result.error,
                    error_code=result.error.name,
                    orion_ms=orion_ms,
                    orion_compile_count=result.compile_count,
                )

            try:
                tokens = self._extract_tokens(result)
                self._stage_orion_steps(txn, result)
                committed = txn.commit(tokens)
                assert committed.committed is True
            except Exception:
                txn.rollback()
                if receipt is not None and receipt.ok:
                    return self._artifact_rejection_signal(
                        pre_frame,
                        reason="orion-commit-failed",
                        error_code=OrionError.ERR_EVAL_FAILED.name,
                        orion_ms=orion_ms,
                        receipt=receipt,
                    )
                return self._fallback_signal(
                    pre_frame,
                    reason="orion-commit-failed",
                    failure=OrionError.ERR_EVAL_FAILED,
                    error_code=OrionError.ERR_EVAL_FAILED.name,
                    orion_ms=orion_ms,
                    orion_compile_count=result.compile_count,
                )

            if self._ledger is not None:
                for _ in range(result.compile_count):
                    self._ledger.record_compile(success=True, cached=False)

            try:
                import mlx.core as mx

                tokens_mx = mx.array(np.array(tokens, dtype=np.int32)[None, :])
            except ModuleNotFoundError:  # pure-Python adapter tests
                tokens_mx = np.array(tokens, dtype=np.int32)[None, :]
            latency = {"orion_eval": orion_ms}
            latency.update(result.timing_ms)
            # The legacy one-shot runner has no protocol-v2 receipt and cannot
            # prove complete selector invocation. Only the persistent
            # depth-serve path may claim hybrid Orion placement; a successful
            # one-shot result is honest unreceipted diagnostic evidence that
            # still serves the frame's tokens.
            active_backend = (
                HYBRID_ORION_DEPTH_BACKEND
                if receipt is not None
                else MLX_FALLBACK_BACKEND
            )
            attempt_outcome = (
                "succeeded" if receipt is not None else "unreceipted-recovery"
            )
            transaction_outcome = (
                "committed" if receipt is not None else "recovered"
            )
            return DepthOverrideResult(
                tokens_mx,
                BackendTelemetry(
                    requested_backend="orion",
                    active_backend=active_backend,
                    failed_backend=None if receipt is not None else "orion",
                    recovery_backend=None if receipt is not None else "mlx",
                    fallback_reason=(
                        None if receipt is not None
                        else "legacy-runner-no-receipt"
                    ),
                    compile_count=result.compile_count,
                    latency_ms=latency,
                    adapter_frame_id=adapter_frame_id,
                    attempt_count=1,
                    attempted_backend="orion",
                    attempt_outcome=attempt_outcome,
                    transaction_outcome=transaction_outcome,
                    receipt=receipt,
                ),
            )

        return override

    @staticmethod
    def _persistent_error_code(exc: PersistentWorkerError) -> str:
        """Preserve a native receipt code instead of flattening all fallbacks."""
        if exc.receipt is not None and exc.receipt.error:
            return exc.receipt.error
        return type(exc).__name__

    def _artifact_rejection_signal(
        self,
        pre_frame: DepthFrameState,
        *,
        reason: str,
        error_code: str,
        orion_ms: float | None,
        receipt: "OrionFrameReceipt",
    ) -> DepthOverrideResult:
        latency = {"orion_eval": orion_ms} if orion_ms is not None else {}
        return DepthOverrideResult(
            depth_tokens=None,
            telemetry=BackendTelemetry(
                requested_backend="orion",
                active_backend=MLX_FALLBACK_BACKEND,
                failed_backend="orion",
                recovery_backend="mlx",
                fallback_reason=reason,
                compile_count=0,
                latency_ms=latency,
                adapter_frame_id=pre_frame.frame_index,
                attempt_count=1,
                attempted_backend="orion",
                attempt_outcome="artifact-rejected",
                error_code=error_code,
                error_detail=reason,
                transaction_outcome="rejected",
                receipt=receipt,
            ),
        )

    def _fallback_signal(
        self,
        pre_frame: DepthFrameState,
        *,
        reason: str,
        failure: OrionError,
        error_code: str | None = None,
        orion_ms: float | None = None,
        orion_compile_count: int = 0,
        receipt: "OrionFrameReceipt | None" = None,
    ) -> DepthOverrideResult:
        latency: dict[str, float] = {}
        if orion_ms is not None:
            latency["orion_eval"] = orion_ms
        # A validated native failure receipt proves the worker accepted and
        # evaluated the request. Without one (timeout, transport, protocol
        # rejection) the frame is unreceipted recovery, not a proven native
        # failure.
        return DepthOverrideResult(
            depth_tokens=None,
            telemetry=BackendTelemetry(
                requested_backend="orion",
                active_backend=MLX_FALLBACK_BACKEND,
                failed_backend="orion",
                recovery_backend="mlx",
                fallback_reason=reason,
                compile_count=orion_compile_count,
                latency_ms=latency,
                adapter_frame_id=pre_frame.frame_index,
                attempt_count=1,
                attempted_backend="orion",
                attempt_outcome="recovery-requested",
                error_code=error_code or failure.name,
                error_detail=reason,
                transaction_outcome="not-started",
                receipt=receipt,
            ),
        )

    @staticmethod
    def _extract_tokens(result: OrionDepthEvalResult) -> tuple[int, ...]:
        if result.tokens_cond is not None:
            if len(result.tokens_cond) != NUM_CODEBOOK_STEPS:
                raise ValueError(
                    f"Orion returned {len(result.tokens_cond)} tokens; expected {NUM_CODEBOOK_STEPS}"
                )
            return result.tokens_cond
        if result.output_cond is None or result.output_uncond is None:
            raise ValueError("Orion result has no tokens and no output hidden states")
        raise ValueError(
            "Orion result has no sampled tokens and per-step hidden states are not available"
        )

    @staticmethod
    def _stage_orion_steps(txn: DepthFrameTransaction, result: OrionDepthEvalResult) -> None:
        if result.output_cond is None or result.output_uncond is None:
            placeholder = np.zeros(HIDDEN_SHAPE[1], dtype=np.float16)
            for step in range(NUM_CODEBOOK_STEPS):
                for branch in range(NUM_CFG_BRANCHES):
                    for layer in range(NUM_DEPTH_LAYERS):
                        txn.stage_step(
                            step_idx=step,
                            branch=branch,
                            layer=layer,
                            hidden_out=placeholder,
                            logits=placeholder,
                            sampled_token=(result.tokens_cond[step] if result.tokens_cond is not None else 0),
                        )
            return
        cond_flat = np.asarray(result.output_cond).reshape(-1)
        uncond_flat = np.asarray(result.output_uncond).reshape(-1)
        for step in range(NUM_CODEBOOK_STEPS):
            for branch in range(NUM_CFG_BRANCHES):
                for layer in range(NUM_DEPTH_LAYERS):
                    surf = cond_flat if branch == 0 else uncond_flat
                    txn.stage_step(
                        step_idx=step,
                        branch=branch,
                        layer=layer,
                        hidden_out=surf,
                        logits=surf,
                        sampled_token=(result.tokens_cond[step] if result.tokens_cond is not None else 0),
                    )

    def last_telemetry(self) -> BackendTelemetry | None:
        return getattr(self._mlx, "_last_depth_override_telemetry", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mlx, name)


__all__ = [
    "HYBRID_ORION_DEPTH_BACKEND",
    "MLX_FALLBACK_BACKEND",
    "BackendTelemetry",
    "DepthAdapter",
    "DepthOverrideResult",
    "OrionBackendUnavailable",
]
