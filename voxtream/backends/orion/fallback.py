"""MLX rebuild continuation for a failed Orion depth transaction (ORX-404).

When an Orion ANE transaction fails (eval error, non-finite output, parity
mismatch, worker death, budget exhaustion), the host must continue the stream
without emitting partial or corrupt audio. The PRD (§5.3, §10.2, ORX-404)
requires that the MLX continuation **matches a clean MLX run from the same
authoritative state** — i.e. the rebuilt frame's tokens are bit-identical to
what MLX would have produced had Orion never been attempted.

This module owns the rebuild *protocol*, not the MLX execution itself. The
actual depth-loop invocation is backend-specific (it lives in
:class:`voxtream.backends.mlx.adapter.MLXModelAdapter.generate_frame`), so the
rebuild is driven through a :class:`MlxDepthReplay` strategy that the MLX
adapter implements. A pure-NumPy reference replay is provided for tests and
for any host that can reconstruct the deterministic token sequence without
loading MLX (depth sampling is argmax, hence deterministic).

Key invariant: the rebuild consumes the **pre-frame** :class:`DepthFrameState`
(the one the failed transaction rolled back to) plus the frame's logical
inputs (last hidden, c0 sample, CFG gamma). It must NOT consult any ANE
surface, staged work, or post-failure state — those are exactly what failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from voxtream.backends.orion.errors import OrionError, OrionErrorAction, recommended_action
from voxtream.backends.orion.state import (
    DEFAULT_CFG_ABI,
    NUM_CODEBOOK_STEPS,
    DepthFrameState,
    DepthFrameTransaction,
)


@dataclass(frozen=True)
class DepthFrameInputs:
    """Logical inputs to one depth frame, captured at the transaction start.

    These are the *only* inputs a correct rebuild needs: they fully determine
    the 15 sampled acoustic tokens because depth sampling is argmax over
    CFG-blended logits (deterministic). Carried outside the ANE transaction so
    a failed transaction cannot lose them.
    """

    frame_index: int
    positions: int
    last_hidden: Any               # the post-speaker-projection hidden (B, dim)
    c0_sample: int                 # the semantic token feeding the depth loop
    cfg_ac_gamma: float            # the acoustic CFG scale in effect
    cfg_abi: str = DEFAULT_CFG_ABI
    # Optional provenance for parity traces (not load-bearing for correctness).
    spk_embeddings: Any = None
    capture: Any = None


@runtime_checkable
class MlxDepthReplay(Protocol):
    """Strategy that replays one depth frame through the MLX depth loop.

    Implementations reconstruct the deterministic 15-token tuple from
    :class:`DepthFrameInputs` using the MLX backend. The result must be
    bit-identical to a clean MLX run with the same inputs (depth sampling is
    argmax). Implementations MUST NOT touch any Orion surface or staged state.
    """

    def replay_frame(self, inputs: DepthFrameInputs) -> tuple[int, ...]:
        """Return the 15 acoustic tokens MLX produces for these inputs."""
        ...


@dataclass
class FallbackOutcome:
    """Result of a rebuild attempt (ORX-404 evidence)."""

    committed: bool
    tokens: tuple[int, ...]
    new_state: DepthFrameState
    reason: str
    mlx_replay_identity: str | None = None  # which replay strategy was used
    failed_transaction_steps: int = 0       # how much ANE work was discarded


@dataclass
class MlxRebuildContinuation:
    """ORX-404: rebuild a depth frame via MLX after a failed Orion transaction.

    Owns the rebuild policy: when an Orion transaction fails, drive the MLX
    depth loop from the same pre-frame state + frame inputs, commit the
    resulting tokens through a fresh transaction, and record the fallback
    event. The rebuild is the *only* path by which a failed Orion frame may
    emit audio; a transaction that fails AND cannot rebuild must fail the
    request (no partial audio).
    """

    replay: MlxDepthReplay
    # How many staged steps the failed transaction had discarded (for telemetry).
    # Set per-call by rebuild_from_failure; defaults to 0.
    replay_identity: str = "mlx-depth-loop"

    def rebuild_from_failure(
        self,
        *,
        failed_transaction: DepthFrameTransaction,
        frame_inputs: DepthFrameInputs,
        failure: OrionError,
        discarded_steps: int = 0,
        retries_exhausted: bool = False,
    ) -> FallbackOutcome:
        """Rebuild the frame via MLX and commit through a fresh transaction.

        Parameters
        ----------
        failed_transaction
            The Orion transaction that failed. It MUST have been rolled back
            already (its pre-frame state is the authoritative truth). This
            method does not call ``rollback`` itself — the caller owns the
            failure boundary — but it asserts the pre-frame is recoverable.
        frame_inputs
            The logical frame inputs captured at transaction start. Must match
            ``failed_transaction.pre_frame`` (same frame_index/positions).
        failure
            The native error that triggered the rebuild. Used for telemetry and
            to confirm the failure is MLX-recoverable.
        discarded_steps
            How many ``(step, branch, layer)`` units the failed transaction had
            staged before rollback. Rollback clears the transaction's staging
            buffer, so this count cannot be recovered from the transaction
            after the fact; the caller records it at the failure boundary and
            passes it here for telemetry. Defaults to 0 when unknown.
        retries_exhausted
            Set True when the orchestrator has already retried the recommended
            number of times for a RETRY-class failure (COMPILE/EVAL/SURFACE) and
            is now escalating to MLX. Without this flag, RETRY-class failures are
            refused (they should be retried, not rebuilt). TIMEOUT / WORKER_DIED
            / BUDGET_EXHAUSTED escalate immediately (their primary action is
            already worker replacement). REQUEST_FAIL and CANCEL are always
            refused — they must not silently succeed via MLX.
        """
        pre_frame = failed_transaction.pre_frame
        self._assert_inputs_match_state(frame_inputs, pre_frame)
        if not _is_mlx_recoverable(failure, retries_exhausted=retries_exhausted):
            action = recommended_action(failure)
            raise ValueError(
                f"MLX rebuild is not the policy for {failure.name} "
                f"(recommended action {action.name}); refusing to rebuild"
            )
        # Drive the deterministic MLX depth loop from the same logical inputs.
        tokens = self.replay.replay_frame(frame_inputs)
        if len(tokens) != NUM_CODEBOOK_STEPS:
            raise RuntimeError(
                f"MLX replay returned {len(tokens)} tokens; expected "
                f"{NUM_CODEBOOK_STEPS}"
            )
        # Commit directly from the pre-frame snapshot. The ANE commit path
        # (DepthFrameTransaction.commit) requires a complete 120-unit staging
        # buffer, but the MLX rebuild produces tokens WITHOUT staging ANE work
        # (that is the point of the rebuild). So we use the lower-level
        # with_committed_tokens helper that the ANE commit itself calls — same
        # committed-state construction, no staging gate. The failed Orion
        # transaction stays terminated and is never reopened.
        new_state = pre_frame.with_committed_tokens(tokens)
        return FallbackOutcome(
            committed=True,
            tokens=tokens,
            new_state=new_state,
            reason=f"mlx-rebuild-after-{failure.name}",
            mlx_replay_identity=self.replay_identity,
            failed_transaction_steps=discarded_steps,
        )

    @staticmethod
    def _assert_inputs_match_state(
        inputs: DepthFrameInputs, state: DepthFrameState
    ) -> None:
        if inputs.frame_index != state.frame_index:
            raise ValueError(
                f"frame_inputs.frame_index {inputs.frame_index} != pre_frame "
                f"frame_index {state.frame_index}; rebuild inputs must match "
                "the failed transaction's pre-frame state"
            )
        if inputs.positions != state.positions:
            raise ValueError(
                f"frame_inputs.positions {inputs.positions} != pre_frame "
                f"positions {state.positions}; rebuild inputs must match"
            )


@dataclass
class ReferenceDepthReplay:
    """Pure-NumPy reference :class:`MlxDepthReplay` for tests.

    Produces a deterministic 15-token tuple from the frame inputs without
    touching MLX, so the rebuild protocol can be unit-tested in any
    environment. The token sequence is a stable function of (frame_index,
    c0_sample, cfg_ac_gamma) so two rebuilds from identical inputs agree.

    Real deployments inject the MLX adapter's replay; this reference exists
    only to make the rebuild protocol testable without torch/mlx loaded.
    """

    def replay_frame(self, inputs: DepthFrameInputs) -> tuple[int, ...]:
        # Deterministic, MLX-independent token sequence. argmax over CFG-blended
        # logits is deterministic, so a real MLX replay must reproduce the same
        # sequence for the same inputs; this reference just fixes one such
        # sequence for protocol testing.
        base = (inputs.c0_sample * 31 + inputs.frame_index * 17) & 0x7FF
        gamma_q = int(inputs.cfg_ac_gamma * 1000)
        return tuple((base + step * 13 + gamma_q) & 0x7FF for step in range(NUM_CODEBOOK_STEPS))


def _is_mlx_recoverable(failure: OrionError, *, retries_exhausted: bool) -> bool:
    """Is MLX rebuild a valid continuation for this failure right now?

    - TIMEOUT / WORKER_DIED / BUDGET_EXHAUSTED: escalate immediately (their
      primary action is already WORKER_REPLACE; MLX is the next step).
    - COMPILE_FAILED / EVAL_FAILED / SURFACE_INVALID (RETRY-class): rebuild
      ONLY after the orchestrator has exhausted retries (``retries_exhausted``).
      Without that flag they should be retried, not rebuilt.
    - PLAN_INVALID (REQUEST_FAIL) and CANCELLED (CANCEL): never rebuild — the
      request must fail or abort, not silently succeed via MLX.
    """
    action = recommended_action(failure)
    if action in (OrionErrorAction.WORKER_REPLACE, OrionErrorAction.MLX_RECOVERY):
        return True
    if action == OrionErrorAction.RETRY:
        return retries_exhausted
    return False  # REQUEST_FAIL, CANCEL


def should_rebuild_via_mlx(failure: OrionError, *, retries_exhausted: bool = False) -> bool:
    """Policy gate: is MLX rebuild a valid continuation for this failure?

    Returns True for failures that escalate to worker replacement / MLX
    recovery (TIMEOUT, WORKER_DIED, BUDGET_EXHAUSTED) or RETRY-class failures
    once retries are exhausted. Returns False for REQUEST_FAIL and CANCEL,
    where the request must fail or abort rather than silently succeed via MLX.
    """
    return _is_mlx_recoverable(failure, retries_exhausted=retries_exhausted)


__all__ = [
    "DepthFrameInputs",
    "FallbackOutcome",
    "MlxDepthReplay",
    "MlxRebuildContinuation",
    "ReferenceDepthReplay",
    "should_rebuild_via_mlx",
]
