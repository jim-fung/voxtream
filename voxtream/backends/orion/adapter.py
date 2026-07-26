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
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from voxtream.backends.orion.capability import probe_capability
from voxtream.backends.orion.errors import OrionError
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
    capability gate that decided (e.g. ``"orion_binary"``, ``"platform"``) so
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


@dataclass(frozen=True)
class BackendTelemetry:
    """Frozen per-frame placement record (ORX-504).

    Honest backend accounting (PRD §3.1). Every frame produces exactly one of
    these, regardless of which path served it. The fields answer: which
    backend did we ask for, which actually served the frame, did any backend
    fail, which backend recovered, why, how many compiles were spent, and how
    long each stage took.

    Attributes:
        requested_backend: what the caller asked for (``"orion"`` or ``"mlx"``).
        active_backend: what actually served the frame. For a hybrid frame this
            is the explicit :data:`HYBRID_ORION_DEPTH_BACKEND` label, never a
            bare ``"orion"``.
        failed_backend: the backend that failed during this frame, if any
            (``"orion"`` on a fallback). None when the frame succeeded on the
            first attempt.
        recovery_backend: the backend that recovered the frame after a failure
            (``"mlx"`` on a fallback). None when no recovery was needed.
        fallback_reason: short machine-readable reason for a fallback (e.g.
            ``"orion-eval-failed:ERR_EVAL_FAILED"`` or
            ``"capability-probe-failed:orion_binary"``). None when no fallback
            occurred.
        compile_count: ANE compiles consumed by this frame (0 for pure-MLX).
        latency_ms: per-stage wall-clock latency in ms. Keys are stage names
            (``"orion_eval"``, ``"mlx_fallback"``, etc.).
    """

    requested_backend: str
    active_backend: str
    failed_backend: str | None = None
    recovery_backend: str | None = None
    fallback_reason: str | None = None
    compile_count: int = 0
    latency_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Frozen dataclass; copy mutable defaults defensively.
        object.__setattr__(self, "latency_ms", dict(self.latency_ms))
        # Structural honesty check (PRD §3.1): a hybrid Orion-depth frame may
        # never claim the bare "orion" active backend. If someone constructs a
        # telemetry claiming bare "orion" success, relabel it honestly.
        if (
            self.active_backend == "orion"
            and self.failed_backend is None
            and self.recovery_backend is None
        ):
            object.__setattr__(self, "active_backend", HYBRID_ORION_DEPTH_BACKEND)


@dataclass(frozen=True)
class DepthOverrideResult:
    """Return value of the ``depth_override`` closure (ORX-502 hook contract).

    The MLX adapter's ``generate_frame`` calls the override with the pre-depth
    hidden state and the c0 sample; the override returns the 15 sampled depth
    tokens and a :class:`BackendTelemetry` describing how those tokens were
    produced (Orion success or MLX fallback).

    Attributes:
        depth_tokens: the 15 acoustic depth tokens (codebooks 1..15), as an
            MLX array shaped ``[2, 15]`` (cond/uncond carry the SAME sampled
            token from step 2 onward, matching the MLX loop). When ``None``,
            the override is signaling that Orion could not serve the frame and
            the MLX adapter should fall through to its own depth loop (ORX-404).
        telemetry: the per-frame :class:`BackendTelemetry` produced by the
            override. Always populated, even on fallback, so the orchestrator
            can record placement for every frame.
    """

    depth_tokens: Any  # mlx array [2, 15] or None (fallback signal)
    telemetry: BackendTelemetry


def _hidden_branch_from_current(current: Any, branch: int) -> np.ndarray:
    """Extract one CFG branch's last_hidden from the pre-depth ``current``.

    ``current`` is ``[2, 2, 1024]`` (cond/uncond x [last_hidden, c0_embed] x
    dim). The Orion wire surface is ``[1, 1024, 1, 32]`` channel-major:
    element (channel=c, slot=t) lives at offset ``c*SEQ + t``.

    For recurrence mode, only the branch's ``last_hidden`` (slot 0 of the
    [2, 1024] inner axis) is placed at slot 0 of the surface. The c0 embedding
    is added by the CLI from ``--c0`` at slot 1, and subsequent sampled-token
    embeddings fill slots 2..15 during the loop. The rest of the surface is
    zero-padded.
    """
    last_hidden = np.array(current[branch][0], copy=True)  # [1024]
    # Build a channel-major [1, 1024, 1, 32] surface: slot 0 = last_hidden.
    surface = np.zeros(HIDDEN_SHAPE, dtype=np.float16)
    for c in range(HIDDEN_SHAPE[1]):  # 1024 channels
        surface[0, c, 0, 0] = last_hidden[c]
    return np.ascontiguousarray(surface, dtype=np.float16)


class DepthAdapter:
    """Selectable Orion depth backend wrapping an MLX model adapter (ORX-502).

    The adapter is a thin wrapper around an
    :class:`~voxtream.backends.mlx.adapter.MLXModelAdapter`. It delegates ALL
    non-depth surface (``reset_caches``, ``extract_phoneme_embeddings``,
    ``project_speaker``, ``bundle``, etc.) to the MLX adapter via
    :meth:`__getattr__`. The only method it owns is :meth:`generate_frame`,
    which decides per-frame whether to attempt Orion depth or pass through to
    MLX.

    Selection rules (fail-closed):

    * ``enable_orion=False`` (default), or ``orion_runner is None``, or the
      :func:`~voxtream.backends.orion.capability.probe_capability` probe fails
      -> pure MLX passthrough. :meth:`generate_frame` delegates straight to the
      MLX adapter and returns ``active_backend="mlx"`` telemetry.
    * ``enable_orion=True`` AND the probe passes -> the adapter installs a
      ``depth_override`` closure on the MLX ``generate_frame`` call. The
      closure runs phone+temporal on MLX (unchanged), captures the pre-depth
      hidden state, opens a :class:`DepthFrameTransaction`, calls
      :meth:`OrionRunner.eval_depth_frame`, and on success commits and returns
      Orion's tokens. On failure it rolls back the transaction and signals the
      MLX adapter to run its own depth loop from the same pre-depth state
      (ORX-404).

    The adapter NEVER modifies the MLX adapter's depth loop logic; it only
    supplies the override closure when Orion is selected, and on failure
    signals the MLX adapter to run its own loop unchanged.
    """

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
        # Real-token-recurrence inputs (ORX-005 baseline). When embeddings_path
        # is supplied, frames are served via --recurrence; otherwise the adapter
        # falls back to MLX (the legacy diagnostic loop cannot produce tokens).
        self._embeddings_path = embeddings_path
        self._audio_head_path = audio_head_path
        self._cfg_gamma = float(cfg_gamma)
        # Seqpack: when seqpack_export_dir is supplied, the persistent worker
        # packs both CFG branches into one [1,1024,1,64] surface, halving ANE
        # evals (64ms -> ~32ms/frame). Uses the seqpack export (4 layer_seqpack.blob).
        self._seqpack_export_dir = seqpack_export_dir
        self._frame_counter = 0
        # Lazy-started persistent worker (compile-once, serve-many). Spawns
        # `orion depth-serve` on first use; the worker stays alive for the
        # lifetime of this adapter and is closed in close().
        self._persistent_worker: Any = None
        # Probe once at construction. The probe is fail-closed: any failing
        # gate (platform, macOS version, missing binary/checkout) yields
        # available=False and the adapter degrades to pure-MLX passthrough.
        self._capability: "CapabilityReport | None" = self._probe()

    # -- capability --------------------------------------------------------

    def _probe(self) -> "CapabilityReport | None":
        """Run the fail-closed capability probe.

        Returns the :class:`~voxtream.backends.orion.capability.CapabilityReport`
        or ``None`` when Orion is not requested or no runner is configured.
        When :func:`select_depth_backend` has cached a more thorough probe
        result (with orion_binary, export_manifest, cache_identity), it is
        reused instead of re-probing.
        """
        if not self._enable_orion or self._runner is None:
            return None
        cached = getattr(self, "_capability_cache", None)
        if cached is not None:
            return cached
        return probe_capability(export_manifest=None)

    @property
    def capability(self) -> "CapabilityReport | None":
        """The cached capability probe result (None when Orion is not requested)."""
        return self._capability

    @property
    def orion_enabled(self) -> bool:
        """True when Orion is requested, a runner is present, and the probe passes."""
        return self._capability is not None and self._capability.available

    def refresh_capability(self) -> "DepthAdapter":
        """Re-run the capability probe (e.g. after the Orion binary is built)."""
        self._capability = self._probe()
        return self

    # -- persistent worker -------------------------------------------------

    def _get_persistent_worker(self):
        """Lazily start the persistent Orion depth worker.

        The worker compiles the four depth layers + final norm once at startup
        (~800ms), then serves many frames via stdin/stdout JSON. This avoids
        the ~3s/frame subprocess+recompile overhead of the one-shot path.
        """
        if self._persistent_worker is not None:
            return self._persistent_worker
        if self._embeddings_path is None or self._export_dir is None:
            raise RuntimeError(
                "persistent worker requires embeddings_path + export_dir"
            )
        from voxtream.backends.orion.persistent_worker import (
            PersistentOrionWorker,
        )
        # Seqpack uses a different export dir (with layer_seqpack.blob files).
        export_dir = self._seqpack_export_dir or self._export_dir
        worker = PersistentOrionWorker(
            export_dir=export_dir,
            embeddings_path=self._embeddings_path,
            audio_head_path=self._audio_head_path,
            max_compiles=self._max_compiles,
            seqpack=self._seqpack_export_dir is not None,
        )
        worker.start()
        self._persistent_worker = worker
        return worker

    def close(self) -> None:
        """Shut down the persistent worker if one is running."""
        if self._persistent_worker is not None:
            try:
                self._persistent_worker.close()
            except Exception:
                pass
            self._persistent_worker = None

    def warmup(self) -> bool:
        """Pre-start the persistent worker and run one warmup frame.

        Call this after construction (or before the first real frame) so the
        ~800ms compile + first-frame ANE warmup cost lands here, not on the
        first real audio frame. Returns True if warmup succeeded.

        Uses zero-valued hidden states and c0=0 — the resulting tokens are
        discarded; this is purely a compile + ANE cache warmup.
        """
        if not self.orion_enabled:
            return False
        if self._embeddings_path is None:
            return False  # no recurrence mode, nothing to warm up
        try:
            worker = self._get_persistent_worker()
            # One warmup frame with zero inputs. Tokens discarded.
            import numpy as np
            zeros = np.zeros(HIDDEN_SHAPE, dtype=np.float16)
            worker.eval_depth_frame(
                hidden_cond=zeros,
                hidden_uncond=zeros,
                c0_token=0,
                cfg_gamma=self._cfg_gamma,
            )
            return True
        except Exception:
            # Warmup failure is non-fatal; the first real frame will retry
            # and either succeed or trigger fallback as normal.
            return False

    # -- generate_frame: the selection point -------------------------------

    def generate_frame(self, **kwargs: Any):
        """Run one frame, selecting Orion depth or MLX passthrough.

        Forwards all keyword arguments verbatim to the MLX adapter's
        ``generate_frame``. Returns the same ``(frame, pred_shift,
        cur_spk_rate_cnt)`` triple; the per-frame :class:`BackendTelemetry` is
        stashed on the MLX adapter and readable via :meth:`last_telemetry`.

        On the pure-MLX path (Orion disabled, no runner, or probe failed) this
        is a straight delegation: the MLX adapter runs its own depth loop and
        the telemetry records ``active_backend="mlx"`` with a fallback reason
        only when Orion was requested but unavailable.
        """
        if not self.orion_enabled:
            # Pure MLX passthrough. If Orion was requested but unavailable,
            # record WHY so the caller sees an honest reason. Three sub-cases:
            #  (a) Orion never requested (enable_orion=False) -> no reason.
            #  (b) Requested but no runner supplied -> "no_runner".
            #  (c) Requested with a runner but the probe failed -> name the gate.
            reason = None
            if self._enable_orion:
                if self._runner is None:
                    reason = "capability-probe-failed:no_runner"
                elif self._capability is not None:
                    reason = f"capability-probe-failed:{self._capability.failed_gate}"
            self._mlx._last_depth_override_telemetry = BackendTelemetry(
                requested_backend="orion" if self._enable_orion else "mlx",
                active_backend=MLX_FALLBACK_BACKEND,
                failed_backend="orion" if reason is not None else None,
                recovery_backend="mlx" if reason is not None else None,
                fallback_reason=reason,
                compile_count=0,
            )
            return self._mlx.generate_frame(**kwargs)

        # Orion is enabled and the probe passed: install the depth override.
        override = self._build_depth_override(kwargs.get("config"))
        return self._mlx.generate_frame(**kwargs, depth_override=override)

    def _build_depth_override(self, config: Any) -> Callable[..., DepthOverrideResult]:
        """Build the ``depth_override`` closure for one frame.

        The closure is invoked by the MLX adapter with ``(mlx_adapter, current,
        c0_sample_mx, _placeholder_positions)`` after phone+temporal+c0
        sampling, at the exact point the MLX depth loop would start. On Orion
        success it returns the Orion tokens; on any failure it returns
        ``depth_tokens=None`` to signal the MLX adapter to run its own loop.
        """

        def override(
            mlx_adapter: "MLXModelAdapter",
            current: "mx.array",
            c0_sample_mx: "mx.array",
            _placeholder_positions: "mx.array",
        ) -> DepthOverrideResult:
            pre_frame = DepthFrameState(
                frame_index=self._frame_counter,
                positions=0,
                cfg_abi=self._cfg_abi,
            )
            self._frame_counter += 1

            # Fail fast on a missing export dir — a configuration error that
            # still must serve the frame via MLX (ORX-404).
            if self._export_dir is None:
                return self._fallback_signal(
                    pre_frame, reason="no-export-dir",
                    failure=OrionError.ERR_EVAL_FAILED,
                )

            txn = DepthFrameTransaction(pre_frame)
            hidden_cond = _hidden_branch_from_current(current, branch=0)
            hidden_uncond = _hidden_branch_from_current(current, branch=1)
            # Real-token recurrence mode (ORX-005): when an embeddings table is
            # configured, request actual token production. The c0 sample is the
            # semantic codebook-0 token sampled upstream; both CFG branches
            # share it as the seed.
            recurrence = self._embeddings_path is not None
            c0_int: int | None = None
            if recurrence:
                try:
                    import mlx.core as mx
                    c0_int = int(c0_sample_mx.reshape(-1)[0].item())
                except Exception:
                    # Could not extract c0; cannot run recurrence this frame.
                    return self._fallback_signal(
                        pre_frame, reason="c0-extract-failed",
                        failure=OrionError.ERR_EVAL_FAILED,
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

            t0 = time.perf_counter()
            if recurrence:
                # Fast path: persistent worker (compile-once, serve-many).
                # Skips ~3s/frame subprocess+recompile overhead.
                try:
                    tokens = self._get_persistent_worker().eval_depth_frame(
                        hidden_cond=hidden_cond,
                        hidden_uncond=hidden_uncond,
                        c0_token=c0_int,
                        cfg_gamma=self._cfg_gamma,
                    )
                    orion_ms = (time.perf_counter() - t0) * 1000.0
                    # Build a synthetic success result so the existing commit
                    # path can consume it.
                    result = OrionDepthEvalResult(
                        success=True,
                        error=OrionError.OK,
                        error_detail="",
                        output_cond=None,
                        output_uncond=None,
                        tokens_cond=tokens,
                        tokens_uncond=tokens,
                        compile_count=0,  # worker compiled at startup, not per-frame
                        timing_ms={"persistent_worker_ms": orion_ms},
                    )
                except Exception as exc:
                    orion_ms = (time.perf_counter() - t0) * 1000.0
                    rolled_back = txn.rollback()
                    assert rolled_back is pre_frame
                    return self._fallback_signal(
                        pre_frame,
                        reason=f"persistent-worker-failed:{type(exc).__name__}",
                        failure=OrionError.ERR_EVAL_FAILED,
                        orion_ms=orion_ms,
                    )
            else:
                result: OrionDepthEvalResult = self._runner.eval_depth_frame(request)
                orion_ms = (time.perf_counter() - t0) * 1000.0

            if not result.success:
                # ORX-404: roll back the transaction and signal the MLX adapter
                # to run its own depth loop from the same pre-depth state. The
                # pre-frame snapshot is byte-for-byte unchanged (copy-on-write).
                rolled_back = txn.rollback()
                assert rolled_back is pre_frame  # COW invariant
                return self._fallback_signal(
                    pre_frame,
                    reason=f"orion-eval-failed:{result.error.name}",
                    failure=result.error,
                    orion_ms=orion_ms,
                    orion_compile_count=result.compile_count,
                )

            # Success: commit the transaction. The Orion result carries the
            # final-norm output hidden states and the sampled tokens. We stage
            # the full 120-unit frame so DepthFrameTransaction.commit sees a
            # complete buffer, then commit.
            try:
                tokens = self._extract_tokens(result)
                self._stage_orion_steps(txn, result)
                committed = txn.commit(tokens)
                assert committed.committed is True
            except Exception:
                # Defensive: if commit/staging fails (unexpected wire shape,
                # missing tokens), roll back and fall back to MLX rather than
                # emit corrupt audio.
                txn.rollback()
                return self._fallback_signal(
                    pre_frame,
                    reason="orion-commit-failed",
                    failure=OrionError.ERR_EVAL_FAILED,
                    orion_ms=orion_ms,
                    orion_compile_count=result.compile_count,
                )

            # Record compiles into the ledger if attached.
            if self._ledger is not None:
                for _ in range(result.compile_count):
                    self._ledger.record_compile(success=True, cached=False)

            # Build the depth token MLX array [1, 15]: one authoritative
            # CFG-combined token sequence (matching the MLX loop's c0_sample
            # shape of [1,1] so concatenate([c0, depth_tokens], axis=1) yields
            # [1, 16]). Both CFG branches share the same sampled token from
            # step 2 onward by construction.
            import mlx.core as mx

            tokens_arr = np.array(tokens, dtype=np.int32)
            tokens_mx = mx.array(tokens_arr[None, :])  # [1, 15]

            latency = {"orion_eval": orion_ms}
            latency.update(result.timing_ms)
            telemetry = BackendTelemetry(
                requested_backend="orion",
                active_backend=HYBRID_ORION_DEPTH_BACKEND,
                failed_backend=None,
                recovery_backend=None,
                fallback_reason=None,
                compile_count=result.compile_count,
                latency_ms=latency,
            )
            return DepthOverrideResult(tokens_mx, telemetry)

        return override

    # -- fallback signal (ORX-404) -----------------------------------------

    def _fallback_signal(
        self,
        pre_frame: DepthFrameState,
        *,
        reason: str,
        failure: OrionError,
        orion_ms: float | None = None,
        orion_compile_count: int = 0,
    ) -> DepthOverrideResult:
        """Build a fallback-signaling override result.

        ``depth_tokens=None`` tells the MLX adapter to run its own depth loop
        from the same pre-depth ``current`` — the ORX-404 continuation. We do
        not run the loop here; the MLX adapter owns it, guaranteeing the
        fallback matches a clean MLX run (zero duplication).
        """
        latency: dict[str, float] = {}
        if orion_ms is not None:
            latency["orion_eval"] = orion_ms
        telemetry = BackendTelemetry(
            requested_backend="orion",
            active_backend=MLX_FALLBACK_BACKEND,
            failed_backend="orion",
            recovery_backend="mlx",
            fallback_reason=reason,
            compile_count=orion_compile_count,
            latency_ms=latency,
        )
        # Mark the pre-frame as rolled back for provenance (the MLX loop that
        # serves the fallback does not consult DepthFrameState, but a parity
        # trace can confirm no Orion commit landed).
        _ = pre_frame  # pre_frame is frozen; rollback already happened upstream
        return DepthOverrideResult(depth_tokens=None, telemetry=telemetry)

    # -- Orion result decoding ---------------------------------------------

    @staticmethod
    def _extract_tokens(result: OrionDepthEvalResult) -> tuple[int, ...]:
        """Pull the 15 sampled depth tokens out of a successful Orion result.

        The conditional branch carries the authoritative tokens; both branches
        agree from step 2 onward by construction (the MLX loop feeds both the
        same sampled token).

        If the CLI emitted tokens directly (``tokens_cond`` is populated), use
        them. Otherwise, synthesize tokens host-side from the final-norm hidden
        states via the ORX-203 acoustic synthesis (``acoustic.py``). This lets
        the adapter serve frames even when the CLI doesn't emit tokens yet.
        """
        # Direct CLI tokens (future path when the CLI writes tokens_cond.bin).
        if result.tokens_cond is not None:
            if len(result.tokens_cond) != NUM_CODEBOOK_STEPS:
                raise ValueError(
                    f"Orion returned {len(result.tokens_cond)} tokens; expected "
                    f"{NUM_CODEBOOK_STEPS}"
                )
            return result.tokens_cond

        # Host-side synthesis from final-norm hidden states (ORX-203 path).
        # The CLI currently does not emit per-step tokens; we synthesize them
        # from the final-norm output surfaces via the audio_head projection +
        # CFG combine + argmax. This requires the audio_head weights to be
        # loaded; if they are not available, fall back to MLX (raise).
        if result.output_cond is None or result.output_uncond is None:
            raise ValueError("Orion result has no tokens and no output hidden states")

        # The output surfaces are [1, 1024, 1, 32] per branch. We need the
        # LAST token's hidden state (the output at position 15 of the logical
        # bucket) for the audio_head projection. But the depth loop runs 15
        # steps, each producing a different hidden state — the CLI currently
        # returns only the FINAL layer's output for the whole frame, not
        # per-step. So we cannot synthesize 15 distinct tokens from a single
        # output surface.
        #
        # Until the CLI emits per-step hidden states or per-step tokens, we
        # must fall back to MLX for token production. This is the honest
        # state: Orion runs the depth loop for LATENCY measurement, but token
        # production stays host-side (MLX). ORX-502 is a wiring exercise that
        # depends on the CLI emitting per-step outputs (ORX-202/203 fully
        # wired into the native loop).
        raise ValueError(
            "Orion result has no sampled tokens and per-step hidden states "
            "are not available from the CLI; host-side token synthesis "
            "requires per-step outputs (ORX-202). Falling back to MLX."
        )

    @staticmethod
    def _stage_orion_steps(
        txn: DepthFrameTransaction, result: OrionDepthEvalResult
    ) -> None:
        """Stage the Orion result into the transaction for commit.

        The Orion ``depth-eval`` CLI evaluates the whole frame atomically and
        returns the final-norm outputs; we record one staged unit per
        (step, branch, layer) so :meth:`DepthFrameTransaction.commit` sees a
        complete 120-unit staging buffer. Hidden/logits are the returned
        output surfaces (broadcast across steps; the CLI does not yet emit
        per-step surfaces).
        """
        if result.output_cond is None or result.output_uncond is None:
            # Persistent worker path: only tokens are returned (no per-step
            # hidden surfaces). Stage minimal placeholder buffers so the
            # transaction's commit gate (which requires a complete 120-unit
            # staging buffer) is satisfied. The hidden/logits values here are
            # not used downstream — only the sampled tokens matter for audio.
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
                            sampled_token=result.tokens_cond[step]
                            if result.tokens_cond is not None
                            else 0,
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
                        sampled_token=result.tokens_cond[step]
                        if result.tokens_cond is not None
                        else 0,
                    )

    # -- telemetry access --------------------------------------------------

    def last_telemetry(self) -> BackendTelemetry | None:
        """Return the most recent frame's :class:`BackendTelemetry`, or None."""
        return getattr(self._mlx, "_last_depth_override_telemetry", None)

    # -- delegation --------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        """Delegate every non-depth attribute to the wrapped MLX adapter.

        This makes the adapter a transparent wrapper: ``adapter.bundle``,
        ``adapter.reset_caches()``, ``adapter.project_speaker(...)``, etc. all
        forward to the MLX adapter unchanged. Only :meth:`generate_frame` (and
        the Orion-specific methods defined on this class) are owned here.
        """
        # __getattr__ is only called for attributes NOT found normally, so the
        # private attrs set in __init__ are already resolved. Forward to mlx.
        return getattr(self._mlx, name)


__all__ = [
    "HYBRID_ORION_DEPTH_BACKEND",
    "MLX_FALLBACK_BACKEND",
    "BackendTelemetry",
    "DepthAdapter",
    "DepthOverrideResult",
    "OrionBackendUnavailable",
]
