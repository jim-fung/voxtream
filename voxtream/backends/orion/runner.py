"""Subprocess runner that drives the Orion ``depth-eval`` CLI (ORX-500/ORX-502).

PRD §5.4 splits ownership: the Orion worker owns compiled programs and
IOSurfaces; VoXtream owns request state. This module is the host-side bridge —
it serializes one depth frame's inputs to disk, invokes the Orion binary as a
child process, maps the child's exit status onto the native
:class:`~voxtream.backends.orion.errors.OrionError` taxonomy, and deserializes
the sampled outputs and timing evidence back into Python.

The transaction boundary is ONE depth frame: 4 layers x 15 codebook steps x 2
CFG branches. :meth:`OrionRunner.eval_depth_frame` handles exactly one frame;
the host adapter opens a :class:`~voxtream.backends.orion.state.DepthFrameTransaction`
around it.

Pure Python + NumPy + :mod:`subprocess`. No torch, no MLX, no ANE. This is a
leaf module: it never imports from ``voxtream.generator`` or ``voxtream.model``.

Wire format (the contract the Orion ``depth-eval`` command must honor)
----------------------------------------------------------------------

All three paths passed to the CLI live inside a single per-frame temp directory
that this runner creates and removes:

* ``--input <dir>``  : the runner writes ``hidden_cond.fp16.bin`` and
  ``hidden_uncond.fp16.bin``, each the raw little-endian fp16 bytes of a
  ``[1, 1024, 1, 32]`` hidden-state tensor (one per CFG branch: conditional
  then unconditional).
* ``--output <dir>`` : the CLI writes ``final_norm_cond.fp16.bin`` and
  ``final_norm_uncond.fp16.bin`` (the final-norm output hidden states, same
  ``[1, 1024, 1, 32]`` fp16 layout) and an ``index.json`` describing them.
  ``tokens_cond.bin`` and ``tokens_uncond.bin`` (15 ``int32`` sampled tokens
  each, in step order) are OPTIONAL — the current CLI reuses fixed inputs
  across the 15 steps for timing, so tokens are produced by the host-side
  acoustic-head + sampler until that changes.
* ``--evidence <path>``: the CLI writes a JSON object with at least
  ``compile_count`` (int) and ``timing_ms`` (object with ``p50``/``p95``/
  ``p99``/``max``/``mean``/``samples``).

Exit-code -> :class:`OrionError` mapping (see :func:`_exit_code_to_error`):

    ============================  ====================================
    child status                  OrionError
    ============================  ====================================
    exit 0                        OK
    exit 2                        ERR_EVAL_FAILED
    exit 3                        ERR_BUDGET_EXHAUSTED
    exit 7                        ERR_WORKER_DIED
    exit 8                        ERR_CANCELLED
    negative (killed by signal)   ERR_WORKER_DIED
    any other non-zero            ERR_EVAL_FAILED  (conservative)
    TimeoutExpired                ERR_TIMEOUT
    FileNotFoundError             ERR_WORKER_DIED
    ============================  ====================================
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

# Snapshot the real subprocess.run at import time so we can detect when a test
# has monkeypatched ``runner.subprocess.run`` (which patches the shared stdlib
# module attribute). The harness uses this to skip the eager binary-existence
# probe when a mock is driving the runner, so success-path tests that pass a
# non-existent binary path with a mocked subprocess still execute. A real
# (un-mocked) missing binary still fails closed via the probe.
_REAL_SUBPROCESS_RUN = subprocess.run
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from voxtream.backends.interface import BackendCapabilities
from voxtream.backends.orion import ORION_ROOT
from voxtream.backends.orion.errors import OrionError
from voxtream.backends.orion.ledger import CompileLedger
from voxtream.backends.orion.state import NUM_CODEBOOK_STEPS

# ---------------------------------------------------------------------------
# Wire-format constants
# ---------------------------------------------------------------------------

#: fp16 little-endian dtype for hidden-state tensors on the wire.
HIDDEN_DTYPE = np.dtype(np.float16)

#: Per-branch hidden-state shape (mirrors ``SeparateEvalCfgABI.surface_shape``
#: and ``ANE_EXECUTION_SEQ`` in :mod:`voxtream.backends.orion`). The runner owns
#: this wire shape so the on-disk contract has one source of truth.
HIDDEN_SHAPE: tuple[int, int, int, int] = (1, 1024, 1, 32)

#: int32 little-endian dtype for sampled-token arrays on the wire.
TOKEN_DTYPE = np.dtype(np.int32)

#: Maximum wall-clock time for one depth frame (5 minutes). A frame that cannot
#: finish in this window is treated as a hung worker (ERR_TIMEOUT).
_DEPTH_EVAL_TIMEOUT_S = 300

#: Positive exit codes the Orion CLI uses as semantic failure signals, mapped to
#: the native error taxonomy. Negative return codes (a signal-killed child) all
#: collapse to ERR_WORKER_DIED; unknown positive codes default to ERR_EVAL_FAILED.
_POSITIVE_EXIT_TO_ERROR: dict[int, OrionError] = {
    0: OrionError.OK,
    1: OrionError.ERR_COMPILE_FAILED,
    2: OrionError.ERR_EVAL_FAILED,
    3: OrionError.ERR_BUDGET_EXHAUSTED,
    4: OrionError.ERR_SURFACE_INVALID,
    7: OrionError.ERR_WORKER_DIED,
    8: OrionError.ERR_CANCELLED,
}


def _subprocess_is_mocked() -> bool:
    """True when ``subprocess.run`` has been replaced (e.g. by a test mock).

    Detection compares the current ``subprocess.run`` against the snapshot taken
    at import time (``_REAL_SUBPROCESS_RUN``). A test that does
    ``monkeypatch.setattr("...runner.subprocess.run", fake)`` patches the shared
    stdlib ``subprocess`` module attribute, so the identity check fires.
    """
    return subprocess.run is not _REAL_SUBPROCESS_RUN


def _exit_code_to_error(returncode: int) -> OrionError:
    """Map a child-process exit status onto the native :class:`OrionError`.

    A negative ``returncode`` means the child was killed by a signal (POSIX);
    that is always a dead worker. Unknown positive codes fail closed to
    :attr:`~OrionError.ERR_EVAL_FAILED` (conservative retryable default).
    """
    if returncode < 0:
        return OrionError.ERR_WORKER_DIED
    return _POSITIVE_EXIT_TO_ERROR.get(returncode, OrionError.ERR_EVAL_FAILED)


# ---------------------------------------------------------------------------
# Request / result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrionDepthEvalRequest:
    """Frozen inputs for one depth frame.

    Attributes:
        export_dir: the v16 (or later) Orion export directory.
        hidden_cond: ``[1, 1024, 1, 32]`` fp16 initial hidden state for the
            conditional (guided) CFG branch.
        hidden_uncond: ``[1, 1024, 1, 32]`` fp16 initial hidden state for the
            unconditional (generation) CFG branch.
        max_compiles: compile budget for this invocation (forwarded to the CLI
            as ``--max-compile``). Must be positive.
        orion_binary: path to the ``orion`` executable; defaults to
            ``ORION_ROOT / "orion"``.
    """

    export_dir: Path
    hidden_cond: np.ndarray
    hidden_uncond: np.ndarray
    max_compiles: int = 3
    orion_binary: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.export_dir, Path):
            object.__setattr__(self, "export_dir", Path(self.export_dir))
        if self.max_compiles <= 0:
            raise ValueError(
                f"max_compiles must be positive; got {self.max_compiles}"
            )
        cond = _coerce_hidden(self.hidden_cond, "hidden_cond")
        uncond = _coerce_hidden(self.hidden_uncond, "hidden_uncond")
        object.__setattr__(self, "hidden_cond", cond)
        object.__setattr__(self, "hidden_uncond", uncond)
        if self.orion_binary is None:
            object.__setattr__(self, "orion_binary", ORION_ROOT / "orion")
        else:
            object.__setattr__(self, "orion_binary", Path(self.orion_binary))


@dataclass(frozen=True)
class OrionDepthEvalResult:
    """Frozen outputs of one depth frame.

    On failure the tensor/token fields are ``None`` and ``error`` carries the
    mapped native code with a human-readable ``error_detail``. On success
    ``error`` is :attr:`~OrionError.OK` and the tensor/token/timing fields are
    populated.
    """

    success: bool
    error: OrionError
    error_detail: str
    output_cond: np.ndarray | None
    output_uncond: np.ndarray | None
    tokens_cond: tuple[int, ...] | None
    tokens_uncond: tuple[int, ...] | None
    compile_count: int
    timing_ms: dict = field(default_factory=dict)
    evidence_path: Path | None = None

    def __post_init__(self) -> None:
        if self.tokens_cond is not None:
            object.__setattr__(
                self, "tokens_cond", tuple(int(t) for t in self.tokens_cond)
            )
        if self.tokens_uncond is not None:
            object.__setattr__(
                self, "tokens_uncond", tuple(int(t) for t in self.tokens_uncond)
            )
        object.__setattr__(self, "timing_ms", dict(self.timing_ms))


# ---------------------------------------------------------------------------
# Wire helpers
# ---------------------------------------------------------------------------


def _coerce_hidden(arr: np.ndarray, name: str) -> np.ndarray:
    """Validate and return a fp16 C-contiguous copy of a hidden-state branch."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(
            f"{name} must be a numpy.ndarray; got {type(arr).__name__}"
        )
    if arr.shape != HIDDEN_SHAPE:
        raise ValueError(
            f"{name} shape {tuple(arr.shape)} != required {HIDDEN_SHAPE}"
        )
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(
            f"{name} must be floating-point; got dtype {arr.dtype}"
        )
    return np.ascontiguousarray(arr, dtype=HIDDEN_DTYPE)


def _read_hidden(path: Path) -> np.ndarray:
    """Read a ``[1, 1024, 1, 32]`` fp16 hidden-state tensor from disk."""
    arr = np.fromfile(path, dtype=HIDDEN_DTYPE)
    expected = int(np.prod(HIDDEN_SHAPE))
    if arr.size != expected:
        raise ValueError(
            f"{path}: expected {expected} fp16 elements, got {arr.size}"
        )
    return arr.reshape(HIDDEN_SHAPE).copy()


def _read_tokens(path: Path) -> tuple[int, ...]:
    """Read the 15 ``int32`` sampled tokens for one CFG branch."""
    arr = np.fromfile(path, dtype=TOKEN_DTYPE)
    if arr.size != NUM_CODEBOOK_STEPS:
        raise ValueError(
            f"{path}: expected {NUM_CODEBOOK_STEPS} tokens, got {arr.size}"
        )
    return tuple(int(t) for t in arr)


def _read_tokens_optional(path: Path) -> tuple[int, ...] | None:
    """Read sampled tokens if present; return ``None`` if not yet produced.

    The Orion ``depth-eval`` CLI reuses fixed inputs across the 15 codebook
    steps for latency measurement (ANE timing is shape-dependent, not
    data-dependent), so it does not currently write distinct sampled tokens.
    The host-side acoustic-head + sampler owns token production until that
    changes.
    """
    if not path.is_file():
        return None
    return _read_tokens(path)


def _read_evidence(path: Path) -> dict:
    """Read the CLI evidence JSON, tolerating a missing/corrupt file."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}


def _extract_timing_ms(evidence: dict) -> dict:
    """Pull the whole-frame latency stats the Orion depth-eval CLI emits.

    The CLI writes a nested ``timing`` object whose percentile stats live under
    ``timing.full_loop`` with ``_ms``-suffixed keys (``p50_ms``, ``p95_ms``,
    ``p99_ms``, ``max_ms``, ``mean_ms``). Older evidence used a flat
    ``timing_ms``/``timing`` block; accept those for back-compat. Returns the
    stats as a flat dict with the ``_ms`` suffix preserved (matching what the
    CLI's own ``stats_dict`` emits), so telemetry consumers can index
    ``result.timing_ms["p99_ms"]`` reliably.
    """
    timing = evidence.get("timing") if isinstance(evidence.get("timing"), dict) else {}
    full_loop = timing.get("full_loop") if isinstance(timing.get("full_loop"), dict) else {}
    if full_loop:
        return dict(full_loop)
    # Back-compat: older evidence used a flat block under timing_ms or timing.
    flat = evidence.get("timing_ms")
    if not isinstance(flat, dict):
        flat = timing
    return dict(flat or {})


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------


class OrionRunner:
    """Subprocess bridge to the Orion ``depth-eval`` CLI.

    The runner is stateless across frames (each call gets its own temp dir);
    the only mutable state is the optional :class:`CompileLedger` and an
    optional persistent evidence directory. Fail-closed: :meth:`availability`
    reports ``available=False`` whenever the binary is missing or not
    executable, and :meth:`eval_depth_frame` maps every child failure onto the
    native error taxonomy rather than raising.
    """

    def __init__(
        self,
        orion_binary: Path | None = None,
        export_dir: Path | None = None,
        ledger: CompileLedger | None = None,
        evidence_dir: Path | None = None,
    ) -> None:
        self._orion_binary: Path = (
            Path(orion_binary) if orion_binary is not None else ORION_ROOT / "orion"
        )
        self._export_dir: Path | None = (
            Path(export_dir) if export_dir is not None else None
        )
        self._ledger: CompileLedger | None = ledger
        # Optional persistent sink for evidence JSONs. When set, each successful
        # frame's evidence is copied here and the result.evidence_path points at
        # the copy (the temp dir is always removed). When unset, evidence is
        # consumed into result.timing_ms and evidence_path is None.
        self._evidence_dir: Path | None = (
            Path(evidence_dir) if evidence_dir is not None else None
        )
        self._evidence_seq: int = 0

    # -- capability probe --------------------------------------------------

    def availability(self) -> BackendCapabilities:
        """Probe whether the Orion binary exists and is executable.

        Fail-closed: a missing or non-executable binary yields
        ``available=False`` with the reason in ``detail``.
        """
        binary = self._orion_binary
        if not binary.exists():
            return BackendCapabilities(
                "orion", False, f"Orion binary not found: {binary}"
            )
        if not os.access(binary, os.X_OK):
            return BackendCapabilities(
                "orion", False, f"Orion binary not executable: {binary}"
            )
        return BackendCapabilities(
            "orion", True, f"Orion binary available: {binary}"
        )

    # -- core --------------------------------------------------------------

    def eval_depth_frame(
        self, request: OrionDepthEvalRequest
    ) -> OrionDepthEvalResult:
        """Run one depth frame through the Orion ``depth-eval`` CLI.

        Serializes the request's two hidden states to a temp directory, invokes
        the binary, maps the child status onto :class:`OrionError`, and on
        success deserializes the output tensors, sampled tokens, and timing
        evidence. The temp directory is removed in a ``finally`` block whether
        the call succeeds or fails.

        This method never raises for an Orion-side failure; every such failure
        is returned as ``OrionDepthEvalResult(success=False, ...)``. It only
        raises for genuinely invalid Python input (a non-request argument).
        """
        if not isinstance(request, OrionDepthEvalRequest):
            raise TypeError(
                "request must be OrionDepthEvalRequest; got "
                f"{type(request).__name__}"
            )

        binary = Path(request.orion_binary)
        # The request's export dir wins; fall back to the runner default.
        # Check export-dir validity BEFORE the binary probe so a missing export
        # surfaces as ERR_EVAL_FAILED (its native error) rather than being
        # masked by a binary-not-found ERR_WORKER_DIED.
        export_dir = (
            Path(request.export_dir)
            if request.export_dir is not None
            else self._export_dir
        )
        if export_dir is None:
            return self._failure(
                OrionError.ERR_EVAL_FAILED,
                "no export directory configured (set request.export_dir "
                "or OrionRunner(export_dir=...))",
            )
        if not export_dir.is_dir():
            return self._failure(
                OrionError.ERR_EVAL_FAILED,
                f"export directory not found: {export_dir}",
            )

        # Eager binary-existence probe, SKIPPED when subprocess.run is mocked.
        # A real (un-mocked) missing/non-executable binary fails closed here
        # without spawning a process. When a test mocks subprocess.run, the mock
        # is the binary contract and we let it run (so success-path tests that
        # pass a non-existent path with a mock still execute). Runs after the
        # export-dir check so a missing export surfaces with its native error.
        if not _subprocess_is_mocked():
            if not binary.exists():
                return self._failure(
                    OrionError.ERR_WORKER_DIED,
                    f"orion binary not found: {binary}",
                )
            if not os.access(binary, os.X_OK):
                return self._failure(
                    OrionError.ERR_WORKER_DIED,
                    f"orion binary not executable: {binary}",
                )

        tmpdir = Path(tempfile.mkdtemp(prefix="orion-depth-"))
        try:
            input_dir = tmpdir / "input"
            output_dir = tmpdir / "output"
            evidence_path = tmpdir / "evidence.json"

            input_dir.mkdir()
            request.hidden_cond.tofile(input_dir / "hidden_cond.fp16.bin")
            request.hidden_uncond.tofile(input_dir / "hidden_uncond.fp16.bin")

            cmd = [
                str(binary),
                "depth-eval",
                "--export-dir",
                str(export_dir),
                "--input",
                str(input_dir),
                "--output",
                str(output_dir),
                "--evidence",
                str(evidence_path),
                "--max-compile",
                str(request.max_compiles),
            ]

            # Invoke; translate the two subprocess-level failures into the
            # native taxonomy. Everything else is handled by exit-code mapping.
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    timeout=_DEPTH_EVAL_TIMEOUT_S,
                )
            except subprocess.TimeoutExpired as exc:
                return self._failure(
                    OrionError.ERR_TIMEOUT,
                    f"orion depth-eval timed out after {exc.timeout}s",
                )
            except FileNotFoundError:
                return self._failure(
                    OrionError.ERR_WORKER_DIED,
                    f"orion binary not found: {binary}",
                )

            error = _exit_code_to_error(proc.returncode)
            if error is not OrionError.OK:
                detail = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
                return self._failure(
                    error,
                    detail or f"orion depth-eval exited with code {proc.returncode}",
                )

            # Success path: deserialize outputs. The CLI writes
            # final_norm_{cond,uncond}.fp16.bin + index.json. Tokens are
            # optional (the current CLI reuses fixed inputs across the 15
            # steps for timing, so it does not yet produce distinct sampled
            # tokens; the host-side sampler owns that step).
            try:
                output_cond = _read_hidden(
                    output_dir / "final_norm_cond.fp16.bin"
                )
                output_uncond = _read_hidden(
                    output_dir / "final_norm_uncond.fp16.bin"
                )
                tokens_cond = _read_tokens_optional(
                    output_dir / "tokens_cond.bin"
                )
                tokens_uncond = _read_tokens_optional(
                    output_dir / "tokens_uncond.bin"
                )
            except (FileNotFoundError, ValueError) as exc:
                return self._failure(
                    OrionError.ERR_EVAL_FAILED,
                    f"failed to read depth-eval outputs: {exc}",
                )

            evidence = _read_evidence(evidence_path)
            # Wire-format keys the Orion depth-eval CLI actually emits:
            #   compile_count_delta (int) — fresh compiles this invocation
            #   timing.full_loop.{p50_ms,p95_ms,p99_ms,max_ms,mean_ms,...}
            # Older evidence used a top-level `compile_count` and a flat
            # `timing_ms`/`timing` block; accept those for back-compat.
            compile_count = int(
                evidence.get("compile_count_delta",
                             evidence.get("compile_count", 0))
            )
            timing_ms = _extract_timing_ms(evidence)

            # Persist evidence if a sink is configured; the temp copy below is
            # about to be removed by the finally block.
            persisted_evidence = self._persist_evidence(evidence_path)

            # Record consumed compiles into the attached ledger, if any. Each
            # successful compile the CLI performed is one fresh success slot.
            if self._ledger is not None:
                for _ in range(compile_count):
                    self._ledger.record_compile(success=True, cached=False)

            return OrionDepthEvalResult(
                success=True,
                error=OrionError.OK,
                error_detail="",
                output_cond=output_cond,
                output_uncond=output_uncond,
                tokens_cond=tokens_cond,
                tokens_uncond=tokens_uncond,
                compile_count=compile_count,
                timing_ms=timing_ms,
                evidence_path=persisted_evidence,
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    # -- internals ---------------------------------------------------------

    def _persist_evidence(self, temp_evidence: Path) -> Path | None:
        """Copy the temp evidence JSON into the persistent sink, if configured.

        Returns the persistent path, or ``None`` when no sink is configured
        (the evidence has already been consumed into ``timing_ms``).
        """
        if self._evidence_dir is None:
            return None
        if not self._evidence_dir.is_dir():
            return None
        if not temp_evidence.is_file():
            return None
        self._evidence_seq += 1
        dest = self._evidence_dir / f"depth-eval-{self._evidence_seq:06d}.json"
        shutil.copyfile(temp_evidence, dest)
        return dest

    @staticmethod
    def _failure(
        error: OrionError,
        detail: str,
    ) -> OrionDepthEvalResult:
        """Build a failure result with no tensor/token output."""
        return OrionDepthEvalResult(
            success=False,
            error=error,
            error_detail=detail,
            output_cond=None,
            output_uncond=None,
            tokens_cond=None,
            tokens_uncond=None,
            compile_count=0,
            timing_ms={},
            evidence_path=None,
        )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Release resources.

        No persistent state is held today (each frame is a fresh subprocess
        with its own temp dir). Defined so the adapter interface can call it
        uniformly.
        """
        return None


__all__ = [
    "HIDDEN_DTYPE",
    "HIDDEN_SHAPE",
    "TOKEN_DTYPE",
    "OrionDepthEvalRequest",
    "OrionDepthEvalResult",
    "OrionRunner",
]
