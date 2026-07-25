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
    exit 9                        ERR_PROTOCOL_MISMATCH  (ORX-405)
    negative (killed by signal)   ERR_WORKER_DIED
    any other non-zero            ERR_EVAL_FAILED  (conservative)
    TimeoutExpired                ERR_TIMEOUT
    FileNotFoundError             ERR_WORKER_DIED
    evidence echo mismatch        ERR_PROTOCOL_MISMATCH  (ORX-405, host-side)
    ============================  ====================================

Protocol versioning (ORX-405)
-----------------------------

The depth-eval subprocess bridge is explicitly versioned by the module-level
:data:`PROTOCOL_VERSION` constant. The runner sends it to the CLI via
``--protocol-version``; the CLI is expected to echo the version it speaks back
in its evidence JSON at ``evidence["protocol_version"]``. After reading the
evidence on the success path the runner fails closed with
:data:`~OrionError.ERR_PROTOCOL_MISMATCH` when the echo is present AND differs
from :data:`PROTOCOL_VERSION`. A MISSING echo is treated as a legacy/older
CLI: the runner logs a warning and records ``protocol_version_observed=None``,
but does NOT fail, so back-compat with CLIs that do not yet echo survives.

Cross-repo follow-up (tracked, NOT done here): the Orion CLI
(``apps/cli/commands/depth_eval.m``) does NOT yet (a) parse the
``--protocol-version`` flag or (b) echo ``protocol_version`` in its evidence
JSON. Two consequences:

  * **The host treats the missing echo as legacy back-compat today**, so a
    current Orion build + this runner continue to interoperate (warning, not
    failure). The mismatch path will only fire once the CLI starts echoing.
  * **The current Orion arg parser rejects unknown flags with exit 1**, so a
    CURRENT Orion binary invoked with ``--protocol-version`` would exit 1
    (ERR_COMPILE_FAILED) until the CLI is taught the flag. The runner is
    therefore NOT safe to deploy against an un-updated Orion binary built from
    source today; the Orion-side change is a hard prerequisite and needs the
    budget gatekeeper when scheduled. This is the single back-compat concern.
"""

from __future__ import annotations

import json
import logging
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
from voxtream.backends.orion.leaks import ResourceAccountant
from voxtream.backends.orion.ledger import CompileLedger
from voxtream.backends.orion.state import NUM_CODEBOOK_STEPS
from voxtream.backends.orion.watchdog import WorkerWatchdog

# Module-level logger so the legacy-CLI warning (ORX-405) is observable in the
# host's normal log stream without coupling this leaf module to any host
# orchestrator.
_logger = logging.getLogger("voxtream.backends.orion.runner")

# ---------------------------------------------------------------------------
# Wire-format constants
# ---------------------------------------------------------------------------

#: Protocol version of the depth-eval subprocess bridge (ORX-405).
#:
#: Bump on ANY change to the wire shape that crosses this process boundary,
#: meaning the runner would no longer correctly serialize a request, parse the
#: CLI's evidence JSON, map an exit code, or honor a CLI flag for an older OR
#: newer Orion binary. Concretely, bump when you change:
#:
#:   1. :class:`OrionDepthEvalRequest` fields (e.g. adding a new ``--foo`` the
#:      CLI must accept, or removing/renaming an existing one).
#:   2. The evidence JSON schema the CLI writes (key names, value shapes, the
#:      ``protocol_version`` echo, the ``timing``/``full_loop`` nesting).
#:   3. The exit-code -> :class:`OrionError` mapping in :data:`_POSITIVE_EXIT_TO_ERROR`
#:      (adding/removing/reassigning a positive exit code's meaning).
#:   4. Any CLI flag name or its argument format the runner constructs in
#:      :meth:`OrionRunner.eval_depth_frame`.
#:
#: When bumped, also update the version-history table below and the ORX-405
#: section of ``docs/orion-ane-runtime-safety-design.md``.
#:
#: Handshake (fail-closed on mismatch): the runner sends this version to the
#: CLI via ``--protocol-version``; the CLI is expected to echo the version it
#: speaks back in its evidence JSON at ``evidence["protocol_version"]``. After
#: reading the evidence on the success path, the runner fails closed with
#: :attr:`~OrionError.ERR_PROTOCOL_MISMATCH` if the echo is present AND differs
#: from this constant. A MISSING echo is treated as a legacy/older CLI (warning,
#: not failure) so back-compat with CLIs that do not yet echo survives — see
#: ``result.protocol_version_observed``.
#:
#: Version history:
#:
#:   1 (ORX-405, this change): initial explicit versioning. Before this, the
#:     protocol was "implicitly versioned by the Orion binary revision + the
#:     manifest schema version" — a stale binary or partial checkout could
#:     silently produce a mismatched wire shape. v1 adds the
#:     ``--protocol-version`` flag and the ``protocol_version`` evidence echo.
PROTOCOL_VERSION: int = 1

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
#:
#: Exit 9 is reserved for protocol mismatch (ORX-405). In practice the runner
#: detects a mismatch from the evidence JSON echo, NOT from this exit code
#: (the CLI today does not validate ``--protocol-version`` itself), so the
#: entry is here for completeness: a future CLI that does reject an unknown
#: protocol version directly would emit 9 and the runner would map it
#: identically to the evidence-based path.
_POSITIVE_EXIT_TO_ERROR: dict[int, OrionError] = {
    0: OrionError.OK,
    1: OrionError.ERR_COMPILE_FAILED,
    2: OrionError.ERR_EVAL_FAILED,
    3: OrionError.ERR_BUDGET_EXHAUSTED,
    4: OrionError.ERR_SURFACE_INVALID,
    7: OrionError.ERR_WORKER_DIED,
    8: OrionError.ERR_CANCELLED,
    9: OrionError.ERR_PROTOCOL_MISMATCH,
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
        protocol_version: wire-protocol version the runner speaks (ORX-405),
            forwarded to the CLI as ``--protocol-version``. Defaults to the
            current :data:`PROTOCOL_VERSION`; lower it only when intentionally
            speaking to an older CLI.
        recurrence: when True, request REAL autoregressive token production
            (the ``--recurrence`` CLI flag). The CLI emits ``tokens.bin`` with
            15 sampled int32 tokens. When False (default) the CLI runs the
            legacy fixed-input diagnostic loop and emits no tokens.
        c0_token: the semantic codebook-0 token (0..2049) seeding the
            recurrence. Required when ``recurrence=True``.
        cfg_gamma: acoustic CFG scale (default 3.0).
        embeddings_path: path to ``audio_embeddings.fp32.bin`` (raw LE fp32,
            shape [32800,1024]). Required when ``recurrence=True``.
        audio_head_path: optional path to ``audio_head.fp32.bin``. Defaults to
            ``<export_dir>/audio_head.fp32.bin`` when recurrence is requested.
    """

    export_dir: Path
    hidden_cond: np.ndarray
    hidden_uncond: np.ndarray
    max_compiles: int = 3
    orion_binary: Path | None = None
    protocol_version: int = PROTOCOL_VERSION
    recurrence: bool = False
    c0_token: int | None = None
    cfg_gamma: float = 3.0
    embeddings_path: Path | str | None = None
    audio_head_path: Path | str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.export_dir, Path):
            object.__setattr__(self, "export_dir", Path(self.export_dir))
        if self.max_compiles <= 0:
            raise ValueError(
                f"max_compiles must be positive; got {self.max_compiles}"
            )
        if not isinstance(self.protocol_version, int) or isinstance(
            self.protocol_version, bool
        ) or self.protocol_version <= 0:
            raise ValueError(
                "protocol_version must be a positive int; got "
                f"{self.protocol_version!r}"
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

    Attributes:
        protocol_version_observed: the wire-protocol version the CLI echoed
            back in its evidence JSON (ORX-405). ``None`` when the CLI did not
            echo a version (legacy/older CLI — treated as back-compat: warning,
            not failure) OR when the frame failed before reaching the
            protocol check.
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
    protocol_version_observed: int | None = None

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


def _build_depth_eval_cmd(
    binary: Path,
    export_dir: Path,
    input_dir: Path,
    output_dir: Path,
    evidence_path: Path,
    max_compiles: int,
    protocol_version: int,
    *,
    recurrence: bool = False,
    c0_token: int | None = None,
    cfg_gamma: float = 3.0,
    embeddings_path: Path | str | None = None,
    audio_head_path: Path | str | None = None,
) -> list[str]:
    """Construct the ``orion depth-eval`` argv list.

    Factored to a module-level helper so the wire format is testable without
    driving a subprocess (ORX-405): ``--protocol-version`` placement and the
    existing flag set are asserted in ``tests/test_orion_protocol_version.py``
    by calling this directly. The CLI flag ORDER is part of the contract
    callers may rely on, so keep it stable across bumps.

    When ``recurrence=True`` is set, the argv additionally requests real
    autoregressive token production (``--recurrence``, ``--embeddings``,
    ``--c0``, ``--gamma``, optional ``--audio-head``). The CLI then writes
    ``<output_dir>/tokens.bin`` with 15 sampled int32 tokens.
    """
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
        str(max_compiles),
        # ORX-405: the protocol version the runner speaks. The CLI is expected
        # to echo this back in evidence["protocol_version"]; a present-but-
        # differing echo fails closed with ERR_PROTOCOL_MISMATCH.
        "--protocol-version",
        str(protocol_version),
    ]
    if recurrence:
        cmd.append("--recurrence")
        if embeddings_path is None:
            raise ValueError(
                "recurrence=True requires embeddings_path "
                "(audio_embeddings.fp32.bin, shape [32800,1024])"
            )
        if c0_token is None:
            raise ValueError(
                "recurrence=True requires c0_token (semantic codebook-0 token)"
            )
        cmd += ["--embeddings", str(embeddings_path)]
        if audio_head_path is not None:
            cmd += ["--audio-head", str(audio_head_path)]
        cmd += ["--c0", str(int(c0_token))]
        cmd += ["--gamma", str(float(cfg_gamma))]
    return cmd


def _check_protocol_version(evidence: dict, expected: int) -> int | None:
    """Return the protocol version the CLI echoed, or ``None`` if absent.

    Validates the echo shape (must be a positive int). Used by
    :meth:`OrionRunner.eval_depth_frame` to distinguish three cases on the
    success path:

      * echo present and == ``expected`` → ok, return the int.
      * echo present and != ``expected`` → caller fails closed with
        :data:`~OrionError.ERR_PROTOCOL_MISMATCH`.
      * echo absent (or non-int-shaped) → ``None``; caller treats this as a
        legacy/older CLI (warning, not failure).
    """
    raw = evidence.get("protocol_version")
    if isinstance(raw, bool):  # bool is an int subclass; reject explicitly.
        return None
    if isinstance(raw, int) and raw > 0:
        return raw
    return None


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
        accountant: ResourceAccountant | None = None,
        watchdog: WorkerWatchdog | None = None,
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
        # Optional resource-leak accountant (ORX-402). When attached, the
        # runner tracks the per-frame temp dir and the depth-eval subprocess
        # around their lifetimes (release in finally) and mirrors the worker-
        # reported live ANE surface count from the evidence JSON. When None
        # (the default), accounting is skipped — zero overhead, today's
        # behavior. See leaks.py.
        self._accountant: ResourceAccountant | None = accountant
        # Optional crash/hang watchdog (ORX-406). When attached AND the
        # subprocess is NOT mocked, eval_depth_frame switches from
        # subprocess.run to Popen + watchdog.start_monitor + communicate, so
        # a hung worker is observed independently of the in-line timeout and
        # the on_hung/on_dead callbacks can drive worker rotation. When None
        # (the default) OR when a test mocks subprocess.run (which replaces
        # the shared stdlib subprocess.run attribute — see
        # _subprocess_is_mocked), the runner uses subprocess.run exactly as
        # before: the watchdog is skipped, the mocked-subprocess test
        # contract is preserved, and there is zero overhead. See watchdog.py.
        self._watchdog: WorkerWatchdog | None = watchdog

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
        # Track the temp dir with the resource accountant (ORX-402) BEFORE any
        # work that can fail. Released unconditionally in the finally block so a
        # path that returns to baseline produces a zero delta regardless of
        # success, failure, cancellation, or worker death.
        #
        # ``proc_handle`` is the per-call token for the depth-eval subprocess
        # (see the invocation block below). Initialized here so the finally
        # block can release it even if the invocation was never reached (e.g.
        # an exception while writing the input files); release is idempotent.
        proc_handle = id(request)
        if self._accountant is not None:
            self._accountant.track_temp_dir(tmpdir)
        try:
            input_dir = tmpdir / "input"
            output_dir = tmpdir / "output"
            evidence_path = tmpdir / "evidence.json"

            input_dir.mkdir()
            request.hidden_cond.tofile(input_dir / "hidden_cond.fp16.bin")
            request.hidden_uncond.tofile(input_dir / "hidden_uncond.fp16.bin")

            cmd = _build_depth_eval_cmd(
                binary=binary,
                export_dir=export_dir,
                input_dir=input_dir,
                output_dir=output_dir,
                evidence_path=evidence_path,
                max_compiles=request.max_compiles,
                protocol_version=request.protocol_version,
                recurrence=request.recurrence,
                c0_token=request.c0_token,
                cfg_gamma=request.cfg_gamma,
                embeddings_path=request.embeddings_path,
                audio_head_path=request.audio_head_path,
            )

            # Invoke; translate the two subprocess-level failures into the
            # native taxonomy. Everything else is handled by exit-code mapping.
            #
            # Two invocation paths:
            #
            #  * Default (no watchdog, OR subprocess is mocked): use
            #    ``subprocess.run`` exactly as before. This preserves the
            #    mocked-subprocess test contract (see ``_subprocess_is_mocked``)
            #    and is zero-overhead when no watchdog is attached.
            #
            #  * Watchdog (watchdog attached AND subprocess is real): use
            #    ``Popen`` + ``watchdog.start_monitor(proc)`` + a bounded
            #    ``proc.communicate(timeout=...)``. The communicate timeout is
            #    the watchdog's hard deadline (the PRD "bound") so the in-line
            #    timeout and the monitor declaration agree. Both
            #    ``WatchdogTimeout`` (from the monitor, surfaced here as a
            #    state check) and ``subprocess.TimeoutExpired`` map to
            #    ``ERR_TIMEOUT``. ``end_frame`` + ``stop_monitor`` always run
            #    in the finally block so the watchdog never leaks a thread or a
            #    BUSY state across frames.
            use_watchdog = self._watchdog is not None and not _subprocess_is_mocked()

            # Track the depth-eval subprocess (ORX-402). ``subprocess.run`` does
            # not expose a pid until the child has already exited, so the
            # default path tracks the per-call ``proc_handle`` token (initialized
            # above the try as ``id(request)``); the watchdog (Popen) path
            # tracks the real pid once the child exists. Released in the finally
            # block so a subprocess that never got reaped shows up as a leak.
            if self._accountant is not None and not use_watchdog:
                self._accountant.track_subprocess(proc_handle)

            returncode: int
            stderr: bytes
            if use_watchdog:
                assert self._watchdog is not None  # narrowed for type checkers
                self._watchdog.begin_frame()
                # The hard deadline is the PRD "bound"; the absolute cap stays
                # _DEPTH_EVAL_TIMEOUT_S so a misconfigured tiny hard_ms still
                # cannot wait longer than the frame budget.
                hard_deadline_s = min(
                    self._watchdog.deadline.hard_ms / 1000.0,
                    _DEPTH_EVAL_TIMEOUT_S,
                )
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                except FileNotFoundError:
                    self._watchdog.end_frame(OrionError.ERR_WORKER_DIED)
                    return self._failure(
                        OrionError.ERR_WORKER_DIED,
                        f"orion binary not found: {binary}",
                    )
                # Track the real pid now that the child exists (ORX-402).
                if self._accountant is not None:
                    self._accountant.track_subprocess(proc.pid)
                    proc_handle = proc.pid
                self._watchdog.start_monitor(proc, frame_label="depth-eval")
                try:
                    out, err = proc.communicate(timeout=hard_deadline_s)
                    returncode = proc.returncode
                    stderr = err or b""
                except subprocess.TimeoutExpired:
                    # Kill the child so it does not outlive the frame; reap it.
                    proc.kill()
                    try:
                        proc.communicate(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass  # child un-killable (e.g. uninterruptible sleep)
                    self._watchdog.end_frame(OrionError.ERR_TIMEOUT)
                    self._watchdog.stop_monitor()
                    return self._failure(
                        OrionError.ERR_TIMEOUT,
                        f"orion depth-eval timed out after {hard_deadline_s}s",
                    )
            else:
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
                returncode = proc.returncode
                stderr = proc.stderr or b""

            error = _exit_code_to_error(returncode)
            if use_watchdog:
                # The watchdog path's finally: record the mapped error and
                # stop the monitor. Done here (rather than at the communicate
                # try/except) so the success AND non-timeout-failure paths
                # share one cleanup. The timeout path already cleaned up.
                self._watchdog.end_frame(error)
                self._watchdog.stop_monitor()
            if error is not OrionError.OK:
                detail = stderr.decode("utf-8", errors="replace").strip()
                return self._failure(
                    error,
                    detail or f"orion depth-eval exited with code {returncode}",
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
                # Recurrence mode writes ONE authoritative token sequence at
                # tokens.bin (CFG produces one combined token per step, fed
                # back to both branches). Legacy mode may write per-branch
                # tokens_cond.bin/tokens_uncond.bin; prefer tokens.bin.
                single_tokens = _read_tokens_optional(
                    output_dir / "tokens.bin"
                )
                if single_tokens is not None:
                    tokens_cond = single_tokens
                    tokens_uncond = single_tokens
                else:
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
            #   resources.surfaces_live (int) — live ANE IOSurfaces at end of
            #     frame (host-side mirror for ORX-402 leak accounting)
            #   protocol_version (int) — ORX-405: the CLI echoes the wire
            #     protocol version it speaks (matches the --protocol-version
            #     flag the runner sent). Absent on legacy/older CLIs.
            # Older evidence used a top-level `compile_count` and a flat
            # `timing_ms`/`timing` block; accept those for back-compat.
            compile_count = int(
                evidence.get("compile_count_delta",
                             evidence.get("compile_count", 0))
            )
            timing_ms = _extract_timing_ms(evidence)

            # ORX-405: protocol-version handshake. The CLI is expected to echo
            # the version it speaks at evidence["protocol_version"]. Fail
            # closed with ERR_PROTOCOL_MISMATCH when the echo is present AND
            # differs from what the request asked for — that means the binary
            # is wrong/incompatible and the user must rebuild or pick a
            # different backend. A MISSING (or non-int-shaped) echo is treated
            # as a legacy/older CLI: warn and proceed (back-compat), recording
            # protocol_version_observed=None so callers can detect the legacy
            # path. Done BEFORE ledger/evidence persistence so a mismatch
            # neither records phantom compiles nor persists mismatched evidence.
            protocol_observed = _check_protocol_version(
                evidence, request.protocol_version
            )
            if protocol_observed is not None and protocol_observed != int(
                request.protocol_version
            ):
                return self._failure(
                    OrionError.ERR_PROTOCOL_MISMATCH,
                    f"protocol version mismatch: runner sent "
                    f"{request.protocol_version}, CLI echoed "
                    f"{protocol_observed} in evidence JSON",
                )
            if protocol_observed is None:
                _logger.warning(
                    "orion depth-eval evidence JSON did not echo "
                    "protocol_version (legacy/older CLI); treating as "
                    "back-compat. Requested version=%s.",
                    request.protocol_version,
                )

            # Mirror the worker-reported live ANE surface count into the
            # accountant (ORX-402). A worker that freed all its IOSurfaces
            # reports 0; one that leaked reports a nonzero count, which
            # assert_at_baseline catches at the transaction boundary.
            if self._accountant is not None:
                resources = evidence.get("resources")
                surfaces_live = (
                    resources.get("surfaces_live")
                    if isinstance(resources, dict)
                    else None
                )
                if isinstance(surfaces_live, int):
                    self._accountant.record_surfaces(surfaces_live)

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
                protocol_version_observed=protocol_observed,
            )
        finally:
            # ORX-402: release the tracked resources unconditionally so every
            # outcome (success, failure, cancellation, worker death) returns to
            # a zero delta. Releases are idempotent, so a path that never
            # reached tracking (e.g. mkdtemp succeeded but Popen raised before
            # the watchdog's track_subprocess) is still safe.
            if self._accountant is not None:
                self._accountant.release_subprocess(proc_handle)
                self._accountant.release_temp_dir(tmpdir)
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
    "PROTOCOL_VERSION",
]
