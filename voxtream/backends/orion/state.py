"""Host-authoritative transaction state for the Orion/ANE depth backend.

This module implements PRD §5.3 ("Keep state authoritative outside private
runtime") and PRD §7 (the first production transaction boundary is one complete
depth frame). It is the ORX-200/ORX-403 surface: the authoritative pre-frame
state snapshot (:class:`DepthFrameState`) and the staging transaction that
guards it (:class:`DepthFrameTransaction`).

The depth loop is 4 transformer layers × 15 dependent codebook steps × 2 CFG
branches = one audio frame (80 ms cadence). From codebook step 2 onward both
CFG branches receive the SAME sampled token; they diverge only via KV-cache
history (see ``voxtream/backends/mlx/adapter.py``). The KV cache lives in the
backend; only a diagnostic digest is mirrored here so a failed transaction
never needs to touch private-runtime state to recover.

The defining invariant is **copy-on-write**: ANE work is staged in a mutable
buffer inside the transaction object. The pre-frame :class:`DepthFrameState`
handed to the constructor is frozen and is never mutated by staging, rollback,
or a failure during commit. Only :meth:`DepthFrameTransaction.commit` produces
a NEW committed :class:`DepthFrameState`, and only after all 15 steps for both
CFG branches across all four layers have staged successfully. A failed
transaction therefore cannot mutate committed positions, sampled tokens, or
emitted frame state (ORX-403).

Pure Python + NumPy. No torch, no MLX, no ANE. Consumes zero compiler budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Frame geometry (mirrors DEPTH_SPEC in voxtream/backends/interface.py and the
# PRD §7 one-frame boundary). Kept as module constants so the staging validator
# and the spec doc reference one source of truth.
# ---------------------------------------------------------------------------

#: Number of transformer layers in the depth decoder (DEPTH_SPEC.num_layers).
NUM_DEPTH_LAYERS: int = 4

#: Dependent acoustic codebook steps per audio frame (PRD §7).
NUM_CODEBOOK_STEPS: int = 15

#: CFG branches: conditional (0) and unconditional (1).
NUM_CFG_BRANCHES: int = 2

#: Valid branch indices.
_VALID_BRANCHES: frozenset[int] = frozenset({0, 1})

#: Valid layer indices: 0..NUM_DEPTH_LAYERS-1.
_VALID_LAYERS: frozenset[int] = frozenset(range(NUM_DEPTH_LAYERS))

#: Default CFG ABI name surfaced in the snapshot. Matches
#: ``SeparateEvalCfgABI.name`` in ``voxtream/backends/orion/cfg.py``.
DEFAULT_CFG_ABI: str = "orion.cfg.separate-eval/1.0"


@dataclass(frozen=True)
class DepthFrameState:
    """Frozen authoritative snapshot of depth state at a transaction boundary.

    This is the VoXtream-owned truth that lives outside private runtime
    (PRD §5.3). It records what the stream has *committed*, never what the ANE
    is currently computing. ANE surfaces, per-step hidden states, and logits
    are *staged execution state* and live inside :class:`DepthFrameTransaction`
    until commit.

    A pre-frame snapshot (``committed`` may be False, ``sampled_tokens`` empty
    or partial only at the very first frame) is handed to a transaction. The
    transaction returns a NEW post-frame snapshot with the full 15-token tuple
    and ``committed=True``.

    Attributes:
        frame_index: Monotonic frame counter. The pre-frame snapshot carries
            the index of the frame about to be produced; the committed
            snapshot carries the same index (it identifies *this* frame).
        positions: Depth-step position counter for the KV cache. Carried
            verbatim into a transaction; the committed snapshot advances it by
            :data:`NUM_CODEBOOK_STEPS` because each frame emits 15 tokens.
        sampled_tokens: The codebook tokens sampled SO FAR for this frame, in
            step order. Empty at frame start, grows to a 15-tuple on commit.
            These are the *authoritative* sampled tokens; from step 2 onward
            both CFG branches consume the same value.
        kv_cache_digest: Optional diagnostic digest (hash/summary) of the
            backend KV cache associated with this boundary. The cache itself
            stays in the backend; this field is for parity traces and rebuild
            provenance only. May be ``None``.
        cfg_abi: CFG ABI name in effect (e.g.
            ``"orion.cfg.separate-eval/1.0"``). Recorded so a post-mortem can
            identify which evaluation strategy produced the frame.
        committed: ``False`` while a transaction against this snapshot is in
            progress, ``True`` once :meth:`DepthFrameTransaction.commit` has
            promoted staged work into a new snapshot. A committed snapshot is
            immutable history.
    """

    frame_index: int
    positions: int
    sampled_tokens: tuple[int, ...] = ()
    kv_cache_digest: str | None = None
    cfg_abi: str = DEFAULT_CFG_ABI
    committed: bool = False

    def __post_init__(self) -> None:
        # Frozen dataclass; use object.__setattr__ to coerce/validate.
        tokens = tuple(self.sampled_tokens)
        object.__setattr__(self, "sampled_tokens", tokens)
        if len(tokens) > NUM_CODEBOOK_STEPS:
            raise ValueError(
                f"sampled_tokens length {len(tokens)} exceeds frame size "
                f"{NUM_CODEBOOK_STEPS}"
            )
        if self.positions < 0:
            raise ValueError(f"positions must be non-negative; got {self.positions}")
        if self.frame_index < 0:
            raise ValueError(
                f"frame_index must be non-negative; got {self.frame_index}"
            )

    def with_committed_tokens(self, tokens: Sequence[int]) -> "DepthFrameState":
        """Return a NEW committed snapshot carrying the full frame's tokens.

        Helper used by :meth:`DepthFrameTransaction.commit`. Does not mutate
        ``self``. Advances ``positions`` by :data:`NUM_CODEBOOK_STEPS` and
        flips ``committed`` to ``True``.
        """
        tokens_t = tuple(tokens)
        if len(tokens_t) != NUM_CODEBOOK_STEPS:
            raise ValueError(
                f"commit requires exactly {NUM_CODEBOOK_STEPS} sampled tokens; "
                f"got {len(tokens_t)}"
            )
        return replace(
            self,
            positions=self.positions + NUM_CODEBOOK_STEPS,
            sampled_tokens=tokens_t,
            committed=True,
        )


# ---------------------------------------------------------------------------
# Staged step record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StagedStep:
    """Immutable record of one unit of staged ANE work (for parity traces).

    Captured by :meth:`DepthFrameTransaction.stage_step`. Stored in the staging
    buffer keyed by ``(step_idx, branch, layer)``. Kept frozen so a trace
    consumer can hold a reference without worrying about later mutation.
    """

    step_idx: int
    branch: int
    layer: int
    hidden_out: np.ndarray
    logits: np.ndarray
    sampled_token: int


# ---------------------------------------------------------------------------
# The transaction
# ---------------------------------------------------------------------------


class DepthFrameTransaction:
    """Staging area for one depth frame's ANE work (ORX-200/ORX-403).

    Constructed from a pre-frame :class:`DepthFrameState`. ANE work is recorded
    into an internal staging buffer via :meth:`stage_step`; nothing is written
    back to the authoritative snapshot until :meth:`commit` succeeds. On any
    failure (ANE eval error, non-finite output, parity mismatch) the caller
    invokes :meth:`rollback`, which discards all staged work and returns the
    original pre-frame snapshot byte-for-byte unchanged.

    Copy-on-write is structural: the pre-frame snapshot is a frozen dataclass
    and the transaction never calls any mutating API on it. The staging buffer
    is a plain :class:`dict` owned by the transaction; only :meth:`commit`
    constructs a NEW :class:`DepthFrameState` from the staged tokens.
    """

    def __init__(self, pre_frame: DepthFrameState) -> None:
        if not isinstance(pre_frame, DepthFrameState):
            raise TypeError(
                f"pre_frame must be DepthFrameState; got {type(pre_frame).__name__}"
            )
        # Hold the authoritative pre-frame snapshot. It is frozen, so even an
        # accidental in-place write would raise; we additionally never attempt
        # any write against it.
        self._pre_frame: DepthFrameState = pre_frame
        # Mutable staging buffer. Keyed by (step_idx, branch, layer) -> StagedStep.
        self._staged: dict[tuple[int, int, int], StagedStep] = {}
        # Next expected step index (steps must be staged in order).
        self._next_step: int = 0
        # Track whether this transaction has already terminated (commit or
        # rollback). A terminated transaction refuses further staging so a
        # stale reference cannot silently mutate post-commit state.
        self._terminated: bool = False

    # -- properties ---------------------------------------------------------

    @property
    def pre_frame(self) -> DepthFrameState:
        """The authoritative snapshot this transaction was opened against."""
        return self._pre_frame

    @property
    def staged_steps(self) -> Mapping[tuple[int, int, int], StagedStep]:
        """Read-only view of staged ANE work, keyed by ``(step, branch, layer)``.

        Returned as a shallow-frozen mapping copy so a parity trace consumer
        cannot mutate the transaction's internal buffer.
        """
        return dict(self._staged)

    @property
    def next_step(self) -> int:
        """The step index the next :meth:`stage_step` call must supply."""
        return self._next_step

    # -- staging ------------------------------------------------------------

    def stage_step(
        self,
        step_idx: int,
        branch: int,
        layer: int,
        hidden_out: np.ndarray,
        logits: np.ndarray,
        sampled_token: int,
    ) -> None:
        """Record one unit of ANE work into the staging buffer.

        Validates that ``step_idx`` is the next expected step, ``branch`` is in
        ``{0, 1}``, and ``layer`` is in ``{0..3}``. The hidden state and logits
        arrays are copied so later mutation of the caller's buffer cannot
        retroactively alter staged evidence.

        Raises:
            ValueError: if the transaction is terminated, the step is out of
                order, the branch/layer is out of range, or the same
                ``(step, branch, layer)`` key is staged twice.
            TypeError: if the hidden/logits inputs are not numpy arrays.
        """
        if self._terminated:
            raise ValueError(
                "cannot stage into a terminated transaction; open a new one"
            )
        if step_idx != self._next_step:
            raise ValueError(
                f"step_idx out of order: expected {self._next_step}, got {step_idx}"
            )
        if branch not in _VALID_BRANCHES:
            raise ValueError(
                f"branch must be in {sorted(_VALID_BRANCHES)}; got {branch}"
            )
        if layer not in _VALID_LAYERS:
            raise ValueError(
                f"layer must be in {sorted(_VALID_LAYERS)}; got {layer}"
            )
        if not isinstance(hidden_out, np.ndarray):
            raise TypeError(
                f"hidden_out must be a numpy.ndarray; got {type(hidden_out).__name__}"
            )
        if not isinstance(logits, np.ndarray):
            raise TypeError(
                f"logits must be a numpy.ndarray; got {type(logits).__name__}"
            )
        key = (step_idx, branch, layer)
        if key in self._staged:
            raise ValueError(
                f"step already staged for (step={step_idx}, branch={branch}, "
                f"layer={layer})"
            )

        record = StagedStep(
            step_idx=step_idx,
            branch=branch,
            layer=layer,
            # Copy so the caller cannot mutate staged evidence after the fact.
            hidden_out=hidden_out.copy(),
            logits=logits.copy(),
            sampled_token=int(sampled_token),
        )
        self._staged[key] = record

        # Advance the expected step only once all branches × layers for this
        # step have been staged. This keeps the "next expected step" semantics
        # meaningful regardless of the order branches/layers arrive within a
        # step, while still requiring steps themselves to be strictly ordered.
        if self._step_complete(step_idx):
            self._next_step = step_idx + 1

    def _step_complete(self, step_idx: int) -> bool:
        """True when all branches × layers for ``step_idx`` are staged."""
        expected = NUM_CFG_BRANCHES * NUM_DEPTH_LAYERS
        count = sum(1 for (s, _b, _l) in self._staged if s == step_idx)
        return count == expected

    def is_complete(self) -> bool:
        """True when all 15 steps (× 2 branches × 4 layers) are staged."""
        return len(self._staged) == NUM_CODEBOOK_STEPS * NUM_CFG_BRANCHES * NUM_DEPTH_LAYERS

    # -- termination --------------------------------------------------------

    def commit(self, sampled_tokens: Sequence[int]) -> DepthFrameState:
        """Promote staged work into a NEW committed :class:`DepthFrameState`.

        Called ONLY after :meth:`is_complete` is True AND the final 15 sampled
        tokens are known. Does not mutate the original pre-frame snapshot. The
        returned snapshot carries the full 15-token tuple, advanced positions,
        and ``committed=True``.

        Raises:
            ValueError: if the transaction is terminated, the staging buffer is
                not complete, or ``sampled_tokens`` is not exactly 15 tokens.
        """
        if self._terminated:
            raise ValueError(
                "cannot commit a terminated transaction; open a new one"
            )
        if not self.is_complete():
            staged_steps = len(self._staged)
            needed = NUM_CODEBOOK_STEPS * NUM_CFG_BRANCHES * NUM_DEPTH_LAYERS
            raise ValueError(
                f"commit requires a complete frame ({needed} staged units); "
                f"only {staged_steps} staged"
            )
        tokens_t = tuple(int(t) for t in sampled_tokens)
        if len(tokens_t) != NUM_CODEBOOK_STEPS:
            raise ValueError(
                f"commit requires exactly {NUM_CODEBOOK_STEPS} sampled tokens; "
                f"got {len(tokens_t)}"
            )
        committed = self._pre_frame.with_committed_tokens(tokens_t)
        self._terminated = True
        return committed

    def rollback(self) -> DepthFrameState:
        """Discard all staged work and return the pre-frame snapshot unchanged.

        Called on ANY failure: ANE eval error, parity mismatch, non-finite
        output, cancellation, or worker death. The returned object is the exact
        :class:`DepthFrameState` passed to the constructor (same identity,
        same value) — copy-on-write guarantees it was never mutated.

        After rollback the transaction is terminated and refuses further
        staging or commit; open a fresh transaction for the next attempt.
        """
        # The pre-frame snapshot was never touched; simply drop staging and
        # mark the transaction terminated.
        self._staged.clear()
        self._next_step = 0
        self._terminated = True
        return self._pre_frame


__all__ = [
    "DEFAULT_CFG_ABI",
    "NUM_CFG_BRANCHES",
    "NUM_CODEBOOK_STEPS",
    "NUM_DEPTH_LAYERS",
    "DepthFrameState",
    "DepthFrameTransaction",
    "StagedStep",
]
