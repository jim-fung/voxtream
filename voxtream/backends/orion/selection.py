"""Explicit Orion depth-backend selection (ORX-503, ORX-504).

The Orion backend owns the **depth** transformer only (PRD §3.1, §11); phone
and temporal stay on Torch/MLX. Orion selection is therefore a separate concern
from ``SpeechGenerator(transformer_backend=...)``: a generator may run
``transformer_backend="mlx"`` for phone/temporal while routing depth through
Orion.

This module is the fail-closed selector. It is deliberately NOT wired into the
default ``SpeechGenerator`` constructor — per ORX-503, "the default remains
unchanged; Orion requires deliberate selection during the experimental stage."
A caller that wants Orion depth must call :func:`select_depth_backend` and
thread the resulting :class:`~voxtream.backends.orion.adapter.DepthAdapter` into
the generation path themselves (the experimental integration point).

Selection policy (ORX-503):
* ``depth_backend="default"`` / ``"mlx"`` / ``"torch"`` → returns a selection
  with ``adapter=None``; the generator uses its built-in depth loop unchanged.
* ``depth_backend="orion"`` → runs a fail-closed
  :func:`~voxtream.backends.orion.capability.probe_capability`; on success it
  constructs a :class:`~voxtream.backends.orion.runner.OrionRunner` and a
  :class:`~voxtream.backends.orion.adapter.DepthAdapter` wrapping the caller's
  MLX model adapter. On a failing probe it either raises
  :class:`~voxtream.backends.orion.adapter.OrionBackendUnavailable`
  (``fail_closed=True``, the default) or returns a null selection so the caller
  can silently fall back to MLX (``fail_closed=False``).
* Unknown values → ``ValueError`` (fail closed, no silent default).

The adapter owns MLX fallback internally (ORX-404): when Orion is enabled but a
frame's eval fails, the adapter signals the wrapped MLX adapter to run its own
depth loop from the same pre-depth state. There is no separate replay module to
inject here — the caller only supplies the real MLX model adapter the
:class:`~voxtream.backends.orion.adapter.DepthAdapter` wraps.

The returned adapter reports placement per frame (ORX-504): the honest hybrid
label :data:`~voxtream.backends.orion.adapter.HYBRID_ORION_DEPTH_BACKEND` on
success, :data:`~voxtream.backends.orion.adapter.MLX_FALLBACK_BACKEND` on
fallback. A generator that uses Orion must surface this telemetry honestly — it
must not claim all-ANE execution when MLX recovered any frame (PRD §3.1, §16.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voxtream.backends.orion.adapter import DepthAdapter, OrionBackendUnavailable
from voxtream.backends.orion.capability import CapabilityReport, probe_capability
from voxtream.backends.orion.runner import OrionRunner

# Recognized depth-backend names. "default" means the generator's built-in
# (Torch/MLX) depth loop; selecting it returns a selection with adapter=None.
DEPTH_BACKEND_DEFAULT = "default"
DEPTH_BACKEND_ORION = "orion"
RECOGNIZED_DEPTH_BACKENDS = {
    DEPTH_BACKEND_DEFAULT,
    DEPTH_BACKEND_ORION,
    "mlx",
    "torch",
}


@dataclass(frozen=True)
class DepthBackendSelection:
    """Outcome of :func:`select_depth_backend` (ORX-503/504).

    ``adapter`` is ``None`` when the default backend was selected (the
    generator uses its built-in depth loop) or when Orion was requested but the
    probe failed in ``fail_closed=False`` mode. When Orion was selected and the
    probe passed, ``adapter`` is the constructed
    :class:`~voxtream.backends.orion.adapter.DepthAdapter` and ``capability``
    carries the fail-closed probe result for telemetry.
    """

    backend: str
    adapter: DepthAdapter | None
    capability: CapabilityReport | None = None

    @property
    def selected_orion(self) -> bool:
        """True when Orion was selected and an adapter is available to serve frames."""
        return self.adapter is not None


def select_depth_backend(
    *,
    depth_backend: str = DEPTH_BACKEND_DEFAULT,
    mlx_adapter: Any = None,
    export_dir: Path | str | None = None,
    orion_root: Path | str | None = None,
    orion_binary: Path | str | None = None,
    evidence_dir: Path | str | None = None,
    max_compiles_per_frame: int = 3,
    cache_identity: dict[str, Any] | None = None,
    fail_closed: bool = True,
    seqpack_export_dir: Path | str | None = None,
    **adapter_kwargs: Any,
) -> DepthBackendSelection:
    """Select a depth backend, constructing the Orion adapter if requested.

    Parameters
    ----------
    depth_backend
        ``"default"``/``"mlx"``/``"torch"`` → return a selection with
        ``adapter=None`` (the generator's built-in depth loop runs unchanged).
        ``"orion"`` → construct the adapter after a fail-closed probe.
    mlx_adapter
        Required when ``depth_backend="orion"``: the constructed MLX model
        adapter that :class:`~voxtream.backends.orion.adapter.DepthAdapter`
        wraps. Phone/temporal stages always run on this adapter; on Orion
        failure it also serves the depth frame via its own depth loop
        (ORX-404) — the adapter's built-in fallback, no separate replay needed.
    export_dir
        Required when ``depth_backend="orion"``: the v16 depth export directory.
    orion_root
        Optional override for the Orion checkout (defaults to the sibling repo).
    orion_binary
        Optional override for the compiled Orion CLI binary.
    evidence_dir
        Optional persistent sink for Orion depth-eval evidence JSONs; forwarded
        to :class:`~voxtream.backends.orion.runner.OrionRunner`.
    max_compiles_per_frame
        Per-frame ANE compile budget; forwarded to the adapter's ``max_compiles``
        and ultimately to the worker as ``--max-compile``.
    cache_identity
        Optional program-cache identity dict validated by the probe.
    fail_closed
        When True (default), a failing capability probe raises
        :class:`~voxtream.backends.orion.adapter.OrionBackendUnavailable`. When
        False, returns a selection with ``adapter=None`` and the failed
        ``capability`` so the caller can fall back to MLX silently. The PRD
        default is fail-closed (ORX-503: Orion requires deliberate selection; a
        probe failure is actionable, not silent).
    **adapter_kwargs
        Forwarded to :class:`~voxtream.backends.orion.adapter.DepthAdapter`
        (e.g. ``cfg_abi``, ``ledger``).
    """
    if depth_backend not in RECOGNIZED_DEPTH_BACKENDS:
        raise ValueError(
            f"depth_backend {depth_backend!r} is not recognized; "
            f"expected one of {sorted(RECOGNIZED_DEPTH_BACKENDS)}"
        )
    if depth_backend != DEPTH_BACKEND_ORION:
        # default / mlx / torch: no Orion adapter; the generator's built-in
        # depth loop is used unchanged.
        return DepthBackendSelection(backend=depth_backend, adapter=None)

    if mlx_adapter is None:
        raise ValueError(
            "depth_backend='orion' requires mlx_adapter (the constructed MLX "
            "model adapter that DepthAdapter wraps)"
        )
    if export_dir is None:
        raise ValueError(
            "depth_backend='orion' requires export_dir (the v16 depth export)"
        )

    export_path = Path(export_dir)

    # Fail-closed capability probe at selection time, before the first frame.
    probe_kwargs: dict[str, Any] = {
        "export_manifest": export_path / "depth_export.manifest.json",
    }
    if orion_root is not None:
        probe_kwargs["orion_root"] = orion_root
    if orion_binary is not None:
        probe_kwargs["orion_binary"] = orion_binary
    if cache_identity is not None:
        probe_kwargs["cache_identity"] = cache_identity
    capability = probe_capability(**probe_kwargs)

    if not capability.available:
        if fail_closed:
            raise OrionBackendUnavailable(
                capability.detail, failed_gate=capability.failed_gate
            )
        # Silent-fallback mode: return a null selection so the caller falls
        # back to MLX, carrying the failed probe for telemetry.
        return DepthBackendSelection(
            backend=DEPTH_BACKEND_DEFAULT, adapter=None, capability=capability
        )

    # Probe passed: build the runner and the wrapping adapter. The adapter owns
    # MLX fallback internally (ORX-404), so no separate replay strategy is
    # injected here — the caller's mlx_adapter IS the fallback path.
    runner = OrionRunner(
        orion_binary=orion_binary,
        export_dir=export_path,
        ledger=None,
        evidence_dir=evidence_dir,
    )
    adapter = DepthAdapter(
        mlx_adapter,
        orion_runner=runner,
        export_dir=export_path,
        enable_orion=True,
        max_compiles=max_compiles_per_frame,
        seqpack_export_dir=seqpack_export_dir,
        **adapter_kwargs,
    )
    # Cache the selection-time probe on the adapter so the first frame doesn't
    # re-probe through the selection path. (DepthAdapter also probes once in its
    # own __init__; this attribute carries the result select_depth_backend used.)
    adapter._capability_cache = capability
    return DepthBackendSelection(
        backend=DEPTH_BACKEND_ORION, adapter=adapter, capability=capability
    )


__all__ = [
    "DEPTH_BACKEND_DEFAULT",
    "DEPTH_BACKEND_ORION",
    "DepthBackendSelection",
    "RECOGNIZED_DEPTH_BACKENDS",
    "select_depth_backend",
]
