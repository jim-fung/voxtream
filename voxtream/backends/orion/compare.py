"""ORX-600 deterministic whole-frame comparison harness.

Runs ONE Orion depth frame against a v16 (or later) export and compares its
``final_norm`` output against the frozen ANE reference captured at export time
(``ane_references/packed_final_norm_output.batch{0,1}.fp16.bin``). The
comparison is deterministic: same export, same frozen inputs, same reference
outputs — the only thing that can vary is the Orion binary / revision.

This is a *diagnostic* harness, not a generation path. It spends ANE compile
budget only when the Orion binary is real and available; the unit tests mock
the runner and consume zero budget. It never imports torch/mlx so it runs in
any CI environment.

Inputs / references (all under ``<export_dir>/ane_references``)
---------------------------------------------------------------

* ``packed_hidden.batch0.fp16.bin`` — conditional (guided) CFG branch initial
  hidden state, ``[1, 1024, 1, 32]`` fp16 (batch index 0 == conditional, per
  :func:`voxtream.backends.orion.export._build_layer_references`).
* ``packed_hidden.batch1.fp16.bin`` — unconditional (generation) CFG branch.
* ``packed_final_norm_output.batch0.fp16.bin`` — the frozen ANE reference
  final-norm output for the conditional branch.
* ``packed_final_norm_output.batch1.fp16.bin`` — unconditional reference.

The harness feeds those exact input bytes to the Orion ``depth-eval`` CLI (via
:class:`~voxtream.backends.orion.runner.OrionRunner`), reads the CLI's
``final_norm_{cond,uncond}.fp16.bin`` outputs, and computes ``max_abs`` and
``rel_l2`` against the frozen references. The parity gate (PRD §10.2,
``canonical-fixture-input-hard-gate``) is ``max_abs <= 0.03`` AND
``rel_l2 <= 0.005`` for BOTH branches.

Failure semantics (ORX-608: no unknown is presented as pass)
------------------------------------------------------------

When the Orion binary is unavailable, the CLI fails, or its outputs cannot be
read, :attr:`ComparisonResult.orion_success` is ``False`` and the parity
metrics are ``+inf`` so the gate cannot be vacuously satisfied. The
``fallback_used`` flag records that the host MLX path would have produced the
reference outputs (the references ARE the MLX-derived goldens), so a fallback
frame is *operationally* safe even though Orion parity was not established.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from voxtream.backends.orion import ORION_ROOT
from voxtream.backends.orion.runner import (
    HIDDEN_DTYPE,
    HIDDEN_SHAPE,
    OrionDepthEvalRequest,
    OrionRunner,
)
from voxtream.utils.benchmark.orion_gates import ORION_NUMERICAL_GATES
from voxtream.utils.provenance import git_is_dirty, git_revision

# ---------------------------------------------------------------------------
# Schema + gate constants
# ---------------------------------------------------------------------------

#: Schema id for the ORX-600 whole-frame comparison evidence record. Distinct
#: from the ORX-004 depth-loop schema because the comparison is a single-layer
#: frame-level parity check, not a 4x15x2 step loop trace.
WHOLE_FRAME_COMPARISON_SCHEMA_ID = "voxtream.orion.whole-frame-comparison/1.0"

#: The gate scope used for one-layer / whole-frame parity. Mirrors the key in
#: :data:`voxtream.utils.benchmark.orion_gates.ORION_NUMERICAL_GATES` so the
#: harness cannot drift from the committed threshold.
WHOLE_FRAME_GATE_SCOPE = "canonical-fixture-input-hard-gate"


def _gate_thresholds() -> tuple[float, float]:
    """Return the (max_abs, rel_l2) parity thresholds for whole-frame parity.

    Read from the single auditable source (:data:`ORION_NUMERICAL_GATES`) so a
    gate change here is impossible without changing it everywhere.
    """
    gate = ORION_NUMERICAL_GATES[WHOLE_FRAME_GATE_SCOPE]
    return float(gate["max_abs"]), float(gate["relative_l2"])


# ---------------------------------------------------------------------------
# Tensor I/O
# ---------------------------------------------------------------------------


def _read_packed(path: Path) -> np.ndarray:
    """Read a ``[1, 1024, 1, 32]`` fp16 packed hidden-state tensor from disk."""
    arr = np.fromfile(path, dtype=HIDDEN_DTYPE)
    expected = int(np.prod(HIDDEN_SHAPE))
    if arr.size != expected:
        raise ValueError(
            f"{path}: expected {expected} fp16 elements ({HIDDEN_SHAPE}), "
            f"got {arr.size}"
        )
    return arr.reshape(HIDDEN_SHAPE).copy()


def _read_reference(export_dir: Path, name: str, branch: str) -> np.ndarray | None:
    """Read an ``ane_references/<name>.batch<N>.fp16.bin`` reference tensor.

    Returns ``None`` (rather than raising) when the file is absent, so the
    harness can record a clean ``orion_success=False`` on a malformed export.
    """
    path = export_dir / "ane_references" / f"{name}.batch{branch}.fp16.bin"
    if not path.is_file():
        return None
    return _read_packed(path)


# ---------------------------------------------------------------------------
# Parity metrics
# ---------------------------------------------------------------------------


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum absolute element-wise difference (fp32 accumulation)."""
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).max())


def _relative_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Relative L2 norm of the difference: ``||a - b||_2 / ||b||_2``.

    Returns ``+inf`` when the reference has zero L2 norm (the comparison is
    undefined), which the parity gate treats as a failure — never as a pass.
    """
    diff = (a.astype(np.float32) - b.astype(np.float32)).ravel()
    denom = float(np.linalg.norm(b.astype(np.float32).ravel()))
    if denom == 0.0:
        return math.inf
    return float(np.linalg.norm(diff) / denom)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComparisonResult:
    """Frozen output of one whole-frame comparison.

    On Orion failure ``orion_success`` is ``False``, the parity metrics are
    ``+inf`` (so :attr:`parity_pass` cannot be vacuously True), and
    :attr:`fallback_used` records that the host MLX reference would have
    produced the frozen outputs.

    Attributes:
        orion_success: whether the Orion depth-eval CLI ran and produced both
            branch outputs.
        max_abs_cond: max abs error, conditional branch (Orion vs reference).
        rel_l2_cond: relative L2 error, conditional branch.
        max_abs_uncond: max abs error, unconditional branch.
        rel_l2_uncond: relative L2 error, unconditional branch.
        parity_pass: ``True`` only when both branches satisfy
            ``max_abs <= MAX_ABS_GATE`` AND ``rel_l2 <= REL_L2_GATE``.
        compile_count: fresh ANE compiles consumed by this comparison.
        timing_ms: whole-frame latency stats emitted by the CLI.
        error: human-readable failure detail, or ``None`` on success.
        fallback_used: ``True`` when the MLX reference path would have been
            used (Orion unavailable, failed, or produced no output).
    """

    orion_success: bool
    max_abs_cond: float
    rel_l2_cond: float
    max_abs_uncond: float
    rel_l2_uncond: float
    parity_pass: bool
    compile_count: int
    timing_ms: dict = field(default_factory=dict)
    error: str | None = None
    fallback_used: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "timing_ms", dict(self.timing_ms))

    @classmethod
    def _failure(cls, error: str, *, fallback_used: bool = True) -> ComparisonResult:
        """Build a failure result: parity is unreachable, so metrics are +inf."""
        return cls(
            orion_success=False,
            max_abs_cond=math.inf,
            rel_l2_cond=math.inf,
            max_abs_uncond=math.inf,
            rel_l2_uncond=math.inf,
            parity_pass=False,
            compile_count=0,
            timing_ms={},
            error=error,
            fallback_used=fallback_used,
        )

    @staticmethod
    def parity_ok(max_abs: float, rel_l2: float) -> bool:
        """Evaluate the whole-frame parity gate for one branch.

        A ``+inf`` or ``NaN`` metric fails the gate by construction (the PRD
        forbids presenting any unknown as a pass — ORX-608).
        """
        max_abs_gate, rel_l2_gate = _gate_thresholds()
        if not (math.isfinite(max_abs) and math.isfinite(rel_l2)):
            return False
        return max_abs <= max_abs_gate and rel_l2 <= rel_l2_gate

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(asdict(self))


# ---------------------------------------------------------------------------
# The harness
# ---------------------------------------------------------------------------


class WholeFrameComparison:
    """ORX-600 deterministic whole-frame comparison harness.

    Given a v16+ export directory, :meth:`compare_hidden_states` runs one Orion
    depth frame using the export's frozen ``packed_hidden`` inputs and compares
    the CLI's ``final_norm`` outputs against the frozen reference outputs.

    The harness holds no mutable state across comparisons; each call gets a
    fresh :class:`OrionRunner` unless one is supplied (tests inject a mock).
    """

    def __init__(
        self,
        orion_binary: Path | None = None,
        max_compiles: int = 3,
        repo_root: Path | None = None,
    ) -> None:
        self._orion_binary = Path(orion_binary) if orion_binary is not None else None
        self._max_compiles = max_compiles
        self._repo_root = Path(repo_root) if repo_root is not None else _infer_repo_root()

    def compare_hidden_states(
        self,
        export_dir: Path | str,
        orion_binary: Path | None = None,
    ) -> ComparisonResult:
        """Run one deterministic whole-frame comparison.

        Parameters
        ----------
        export_dir
            The v16+ Orion export directory (must contain
            ``ane_references/``).
        orion_binary
            Override the Orion binary path for this one comparison.

        Returns
        -------
        ComparisonResult
            Frozen result; never raises for an Orion-side failure (those are
            recorded in the result). Only raises for genuinely invalid Python
            input shapes encountered while reading the references.
        """
        export_dir = Path(export_dir)
        binary = Path(orion_binary) if orion_binary is not None else self._orion_binary

        # --- Load frozen inputs (batch0 = cond, batch1 = uncond) ---
        hidden_cond = _read_reference(export_dir, "packed_hidden", 0)
        hidden_uncond = _read_reference(export_dir, "packed_hidden", 1)
        if hidden_cond is None or hidden_uncond is None:
            missing = "packed_hidden.batch{0,1}.fp16.bin"
            return ComparisonResult._failure(
                f"export {export_dir} is missing ane_references/{missing} "
                "(not a v16+ export)",
                fallback_used=True,
            )

        # --- Load frozen reference outputs ---
        ref_cond = _read_reference(export_dir, "packed_final_norm_output", 0)
        ref_uncond = _read_reference(export_dir, "packed_final_norm_output", 1)
        if ref_cond is None or ref_uncond is None:
            missing = "packed_final_norm_output.batch{0,1}.fp16.bin"
            return ComparisonResult._failure(
                f"export {export_dir} is missing ane_references/{missing}",
                fallback_used=True,
            )

        # --- Run one depth frame ---
        # The runner owns binary/CLI lifecycle: a missing binary surfaces as a
        # FileNotFoundError caught inside eval_depth_frame (or, when subprocess
        # is mocked to raise, as the raised exception caught below), producing a
        # success=False result. We do NOT eagerly probe the binary here — doing
        # so would short-circuit tests that drive the runner via a mocked
        # subprocess.run with a non-existent binary path. A genuinely missing
        # binary still fails closed (no parity claim, fallback_used=True).
        runner = OrionRunner(orion_binary=binary, export_dir=export_dir)
        try:
            request = OrionDepthEvalRequest(
                export_dir=export_dir,
                hidden_cond=hidden_cond,
                hidden_uncond=hidden_uncond,
                max_compiles=self._max_compiles,
                orion_binary=binary if binary is not None else (ORION_ROOT / "orion"),
            )
            result = runner.eval_depth_frame(request)
        except Exception as exc:  # noqa: BLE001 - record, don't crash the harness
            return ComparisonResult._failure(
                f"OrionRunner.eval_depth_frame raised: {exc}",
                fallback_used=True,
            )

        if not result.success:
            return ComparisonResult._failure(
                result.error_detail or f"Orion depth-eval failed: {result.error}",
                fallback_used=True,
            )

        output_cond = result.output_cond
        output_uncond = result.output_uncond
        if output_cond is None or output_uncond is None:
            return ComparisonResult._failure(
                "Orion depth-eval succeeded but produced no output tensors",
                fallback_used=True,
            )

        # --- Compute parity against the frozen references ---
        max_abs_cond = _max_abs(output_cond, ref_cond)
        rel_l2_cond = _relative_l2(output_cond, ref_cond)
        max_abs_uncond = _max_abs(output_uncond, ref_uncond)
        rel_l2_uncond = _relative_l2(output_uncond, ref_uncond)

        parity_pass = ComparisonResult.parity_ok(
            max_abs_cond, rel_l2_cond
        ) and ComparisonResult.parity_ok(max_abs_uncond, rel_l2_uncond)

        return ComparisonResult(
            orion_success=True,
            max_abs_cond=max_abs_cond,
            rel_l2_cond=rel_l2_cond,
            max_abs_uncond=max_abs_uncond,
            rel_l2_uncond=rel_l2_uncond,
            parity_pass=parity_pass,
            compile_count=result.compile_count,
            timing_ms=result.timing_ms,
            error=None,
            fallback_used=False,
        )


# ---------------------------------------------------------------------------
# Evidence record (run_orx600_comparison)
# ---------------------------------------------------------------------------


def run_orx600_comparison(
    export_dir: Path | str,
    orion_binary: Path | None = None,
    output_path: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run the ORX-600 comparison and write a JSON evidence record.

    The record is written under schema ``voxtream.orion.whole-frame-comparison/1.0``
    and includes: timestamp, git revisions (VoXtream + Orion), per-branch
    ``max_abs``/``rel_l2``, ``compile_count``, timing, ``parity_pass``, and
    ``fallback_used``. ``+inf``/``NaN`` metrics are serialized as ``null`` so
    the JSON stays standards-conformant.

    Returns the record dict (whether or not a path was supplied).
    """
    harness = WholeFrameComparison(
        orion_binary=orion_binary, repo_root=repo_root
    )
    result = harness.compare_hidden_states(export_dir, orion_binary=orion_binary)

    record = _build_evidence_record(
        result,
        export_dir=Path(export_dir),
        repo_root=repo_root if repo_root is not None else harness._repo_root,
        orion_root=ORION_ROOT,
    )
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(record, indent=2, ensure_ascii=False)
        )
    return record


def _build_evidence_record(
    result: ComparisonResult,
    *,
    export_dir: Path,
    repo_root: Path,
    orion_root: Path,
) -> dict[str, Any]:
    """Assemble the ORX-600 JSON evidence record from a ComparisonResult."""
    max_abs_gate, rel_l2_gate = _gate_thresholds()
    record: dict[str, Any] = {
        "schema_id": WHOLE_FRAME_COMPARISON_SCHEMA_ID,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "export_dir": str(export_dir),
        "gate_scope": WHOLE_FRAME_GATE_SCOPE,
        "gate": {"max_abs": max_abs_gate, "relative_l2": rel_l2_gate},
        "parity": {
            "max_abs_cond": _json_float(result.max_abs_cond),
            "rel_l2_cond": _json_float(result.rel_l2_cond),
            "max_abs_uncond": _json_float(result.max_abs_uncond),
            "rel_l2_uncond": _json_float(result.rel_l2_uncond),
            "parity_pass": result.parity_pass,
        },
        "orion_success": result.orion_success,
        "compile_count": result.compile_count,
        "timing_ms": _to_serializable(result.timing_ms),
        "fallback_used": result.fallback_used,
        "error": result.error,
        "revisions": {
            "voxtream_revision": git_revision(repo_root),
            "voxtream_dirty": git_is_dirty(repo_root),
            "orion_revision": git_revision(orion_root),
            "orion_dirty": git_is_dirty(orion_root),
        },
    }
    return record


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _json_float(value: float) -> float | None:
    """Serialize a float as JSON (``+inf``/``-inf``/``NaN`` -> ``None``)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _to_serializable(obj: Any) -> Any:
    """Recursively convert dataclass / tuple / inf-floats to JSON-safe types."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _infer_repo_root() -> Path:
    """Best-effort VoXtream repo root (the package's parent)."""
    return Path(__file__).resolve().parents[3]


__all__ = [
    "WHOLE_FRAME_COMPARISON_SCHEMA_ID",
    "WHOLE_FRAME_GATE_SCOPE",
    "ComparisonResult",
    "WholeFrameComparison",
    "run_orx600_comparison",
]
