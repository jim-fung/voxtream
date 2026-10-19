"""Tests for ORX-503 explicit Orion depth-backend selection.

Pure-Python: monkeypatches the capability probe. Verifies the fail-closed
selection policy: default/mlx/torch return no adapter; orion constructs one
only when the probe passes; a failing probe raises (or silently falls back
when fail_closed=False); unknown values fail closed.

The Orion path supplies a stub MLX adapter — the real
:class:`~voxtream.backends.orion.adapter.DepthAdapter` wraps it and owns MLX
fallback internally (ORX-404), so no separate replay strategy is injected here.
"""

from __future__ import annotations

import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.orion.adapter import OrionBackendUnavailable
from voxtream.backends.orion.capability import CapabilityReport
from voxtream.backends.orion.selection import (
    DEPTH_BACKEND_DEFAULT,
    DEPTH_BACKEND_ORION,
    RECOGNIZED_DEPTH_BACKENDS,
    select_depth_backend,
)


class _StubMlxAdapter:
    """Minimal MLX adapter stand-in.

    DepthAdapter only touches the wrapped MLX adapter via __getattr__ delegation
    and the depth_override hook; selection never runs a frame, so a bare stub
    is sufficient. The adapter's built-in MLX fallback owns the real depth path.
    """


def _stub_probe(monkeypatch, *, available, detail="stub", failed_gate=None):
    from voxtream.backends.orion import selection as sel_mod
    monkeypatch.setattr(
        sel_mod, "probe_capability",
        lambda **kw: CapabilityReport(
            available=available, failed_gate=failed_gate, detail=detail,
            checked_gates=("platform", "orion_binary"),
        ),
    )


def test_default_backend_returns_no_adapter():
    sel = select_depth_backend(depth_backend="default")
    assert sel.adapter is None
    assert sel.selected_orion is False


def test_mlx_and_torch_backends_return_no_adapter():
    for name in ("mlx", "torch"):
        sel = select_depth_backend(depth_backend=name)
        assert sel.adapter is None


def test_orion_selection_constructs_adapter_when_probe_passes(tmp_path, monkeypatch):
    _stub_probe(monkeypatch, available=True)
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    sel = select_depth_backend(
        depth_backend="orion",
        mlx_adapter=_StubMlxAdapter(),
        export_dir=export_dir,
        orion_binary=tmp_path / "orion",
    )
    assert sel.selected_orion is True
    assert sel.adapter is not None
    assert sel.capability is not None
    assert sel.capability.available is True


def test_orion_selection_fails_closed_when_probe_fails(tmp_path, monkeypatch):
    """A failing capability probe raises (fail-closed is the default)."""
    _stub_probe(monkeypatch, available=False, detail="binary not built",
                failed_gate="orion_binary")
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    with pytest.raises(OrionBackendUnavailable, match="binary not built") as exc_info:
        select_depth_backend(
            depth_backend="orion",
            mlx_adapter=_StubMlxAdapter(),
            export_dir=export_dir,
            orion_binary=tmp_path / "orion",
        )
    assert exc_info.value.failed_gate == "orion_binary"


def test_orion_selection_silent_fallback_when_fail_closed_false(tmp_path, monkeypatch):
    """fail_closed=False returns a null selection so the caller can fall back."""
    _stub_probe(monkeypatch, available=False, detail="binary not built",
                failed_gate="orion_binary")
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    sel = select_depth_backend(
        depth_backend="orion",
        mlx_adapter=_StubMlxAdapter(),
        export_dir=export_dir,
        orion_binary=tmp_path / "orion",
        fail_closed=False,
    )
    assert sel.adapter is None
    assert sel.capability is not None
    assert sel.capability.available is False


def test_orion_selection_requires_export_dir():
    with pytest.raises(ValueError, match="export_dir"):
        select_depth_backend(
            depth_backend="orion", mlx_adapter=_StubMlxAdapter(),
        )


def test_orion_selection_requires_mlx_adapter(tmp_path):
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    with pytest.raises(ValueError, match="mlx_adapter"):
        select_depth_backend(depth_backend="orion", export_dir=export_dir)


def test_unknown_backend_fails_closed():
    with pytest.raises(ValueError, match="not recognized"):
        select_depth_backend(depth_backend="cuda")


def test_recognized_backends_includes_default_and_orion():
    assert DEPTH_BACKEND_DEFAULT in RECOGNIZED_DEPTH_BACKENDS
    assert DEPTH_BACKEND_ORION in RECOGNIZED_DEPTH_BACKENDS
    assert "mlx" in RECOGNIZED_DEPTH_BACKENDS and "torch" in RECOGNIZED_DEPTH_BACKENDS


def test_orion_selection_caches_probe_on_adapter(tmp_path, monkeypatch):
    """The probe runs once at selection; the adapter reuses the cached result."""
    _stub_probe(monkeypatch, available=True)
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    sel = select_depth_backend(
        depth_backend="orion",
        mlx_adapter=_StubMlxAdapter(),
        export_dir=export_dir,
        orion_binary=tmp_path / "orion",
    )
    assert sel.adapter is not None
    # The cached capability is the one returned at selection.
    assert sel.adapter._capability_cache is sel.capability
