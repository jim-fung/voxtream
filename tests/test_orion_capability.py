"""Tests for the ORX-501 fail-closed capability probe.

Pure-Python: monkeypatches platform/git to exercise every gate without
requiring a real Orion checkout or build. No ANE execution.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

from voxtream.backends.interface import DEPTH_SPEC
from voxtream.backends.orion import DECODE_BUCKET
from voxtream.backends.orion.capability import (
    GATE_CACHE_IDENTITY,
    GATE_EXPORT_MANIFEST,
    GATE_MACOS_VERSION,
    GATE_ORION_BINARY,
    GATE_ORION_CHECKOUT,
    GATE_PLATFORM,
    MIN_MACOS_VERSION,
    CapabilityReport,
    compute_config_signature,
    probe_capability,
)


def _patch_platform(monkeypatch, *, system="Darwin", machine="arm64", mac_ver="15.2"):
    monkeypatch.setattr("platform.system", lambda: system)
    monkeypatch.setattr("platform.machine", lambda: machine)
    monkeypatch.setattr("platform.mac_ver", lambda: (mac_ver, "", ""))


def _fake_orion(tmp_path, *, with_binary=True) -> Path:
    """Create a minimal fake Orion checkout with Makefile + binary."""
    root = tmp_path / "Orion"
    root.mkdir()
    (root / "Makefile").write_text("# fake\n")
    if with_binary:
        binary = root / "orion"
        binary.write_text("#!/bin/sh\nexit 0\n")
        binary.chmod(0o755)
    return root


def test_probe_passes_on_apple_silicon_with_valid_checkout(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    report = probe_capability(orion_root=root)
    assert report.available is True
    assert report.failed_gate is None
    assert GATE_PLATFORM in report.checked_gates
    assert GATE_MACOS_VERSION in report.checked_gates
    assert GATE_ORION_CHECKOUT in report.checked_gates
    assert GATE_ORION_BINARY in report.checked_gates
    assert "Orion backend available" in report.detail


def test_probe_fails_closed_on_non_apple_platform(tmp_path, monkeypatch):
    _patch_platform(monkeypatch, system="Linux", machine="x86_64")
    report = probe_capability(orion_root=_fake_orion(tmp_path))
    assert report.available is False
    assert report.failed_gate == GATE_PLATFORM
    assert "Apple Silicon macOS" in report.detail
    assert "Linux/x86_64" in report.detail
    # Short-circuit: later gates are NOT checked.
    assert GATE_ORION_CHECKOUT not in report.checked_gates


def test_probe_fails_closed_on_non_arm64_macos(tmp_path, monkeypatch):
    _patch_platform(monkeypatch, system="Darwin", machine="x86_64")
    report = probe_capability(orion_root=_fake_orion(tmp_path))
    assert report.available is False
    assert report.failed_gate == GATE_PLATFORM


def test_probe_fails_closed_on_old_macos(tmp_path, monkeypatch):
    _patch_platform(monkeypatch, mac_ver="14.5")
    report = probe_capability(orion_root=_fake_orion(tmp_path))
    assert report.available is False
    assert report.failed_gate == GATE_MACOS_VERSION
    assert "below the Orion minimum" in report.detail


def test_probe_respects_min_macos_version_override(tmp_path, monkeypatch):
    _patch_platform(monkeypatch, mac_ver="15.2")
    root = _fake_orion(tmp_path)
    # Raising the floor above 15.2 fails closed.
    report = probe_capability(orion_root=root, min_macos_version=(16, 0))
    assert report.available is False
    assert report.failed_gate == GATE_MACOS_VERSION


def test_probe_fails_closed_when_macos_version_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    monkeypatch.setattr("platform.mac_ver", lambda: ("", "", ""))
    report = probe_capability(orion_root=_fake_orion(tmp_path))
    assert report.available is False
    assert report.failed_gate == GATE_MACOS_VERSION
    assert "could not be determined" in report.detail


def test_probe_fails_closed_on_missing_checkout(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    report = probe_capability(orion_root=tmp_path / "nonexistent")
    assert report.available is False
    assert report.failed_gate == GATE_ORION_CHECKOUT
    assert "not found" in report.detail


def test_probe_fails_closed_on_invalid_checkout(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = tmp_path / "Orion"
    root.mkdir()
    # No Makefile -> invalid checkout.
    report = probe_capability(orion_root=root)
    assert report.available is False
    assert report.failed_gate == GATE_ORION_CHECKOUT
    assert "no Makefile" in report.detail


def test_probe_fails_closed_on_unbuilt_binary(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path, with_binary=False)
    report = probe_capability(orion_root=root)
    assert report.available is False
    assert report.failed_gate == GATE_ORION_BINARY
    assert "not built" in report.detail
    assert "make -C" in report.detail  # actionable remediation


def test_probe_fails_closed_on_non_executable_binary(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path, with_binary=False)
    binary = root / "orion"
    binary.write_text("not executable")
    binary.chmod(0o644)
    report = probe_capability(orion_root=root)
    assert report.available is False
    assert report.failed_gate == GATE_ORION_BINARY
    assert "not executable" in report.detail


def _valid_manifest() -> dict:
    return {
        "schema_version": "voxtream.orion.depth-export/1.5",
        "depth_contract": {
            "layers": DEPTH_SPEC.num_layers,
            "decode_bucket": DECODE_BUCKET,
        },
        "aggregate_blob_export": {
            "layers": [{"layer": i} for i in range(DEPTH_SPEC.num_layers)],
        },
    }


def test_probe_validates_export_manifest_when_supplied(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    manifest = tmp_path / "depth_export.manifest.json"
    manifest.write_text(json.dumps(_valid_manifest()))
    report = probe_capability(orion_root=root, export_manifest=manifest)
    assert report.available is True
    assert GATE_EXPORT_MANIFEST in report.checked_gates


def test_probe_rejects_wrong_export_schema(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    manifest = tmp_path / "depth_export.manifest.json"
    bad = _valid_manifest()
    bad["schema_version"] = "voxtream.orion.depth-export/1.4"
    manifest.write_text(json.dumps(bad))
    report = probe_capability(orion_root=root, export_manifest=manifest)
    assert report.available is False
    assert report.failed_gate == GATE_EXPORT_MANIFEST
    assert "1.5" in report.detail


def test_probe_rejects_export_with_wrong_layer_count(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    manifest = tmp_path / "depth_export.manifest.json"
    bad = _valid_manifest()
    bad["aggregate_blob_export"]["layers"] = [{"layer": 0}, {"layer": 1}]  # only 2
    manifest.write_text(json.dumps(bad))
    report = probe_capability(orion_root=root, export_manifest=manifest)
    assert report.available is False
    assert report.failed_gate == GATE_EXPORT_MANIFEST
    assert "layer aggregates" in report.detail


def test_probe_rejects_missing_export_manifest_file(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    report = probe_capability(
        orion_root=root, export_manifest=tmp_path / "missing.json"
    )
    assert report.available is False
    assert report.failed_gate == GATE_EXPORT_MANIFEST
    assert "not found" in report.detail


def _full_identity(**overrides) -> dict:
    """Build a valid 7-field cache identity, applying per-key overrides.

    The config dimension (ORX-407) is the 7th field; tests that omit it are
    exercising the fail-closed missing-field path.
    """
    identity = {k: "x" * 64 for k in (
        "orion_revision", "graph_hash", "plan_hash",
        "weight_manifest_sha256", "macos_build", "hardware",
        "config_signature",
    )}
    identity.update(overrides)
    return identity


def test_probe_validates_cache_identity_when_supplied(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    identity = _full_identity()
    report = probe_capability(orion_root=root, cache_identity=identity)
    assert report.available is True
    assert GATE_CACHE_IDENTITY in report.checked_gates


def test_probe_rejects_cache_identity_missing_fields(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    # Missing graph_hash and plan_hash.
    identity = {k: "x" * 64 for k in (
        "orion_revision", "weight_manifest_sha256",
        "macos_build", "hardware", "config_signature",
    )}
    report = probe_capability(orion_root=root, cache_identity=identity)
    assert report.available is False
    assert report.failed_gate == GATE_CACHE_IDENTITY
    assert "graph_hash" in report.detail and "plan_hash" in report.detail


def test_probe_rejects_cache_identity_with_null_fields(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    identity = _full_identity(plan_hash=None)
    report = probe_capability(orion_root=root, cache_identity=identity)
    assert report.available is False
    assert report.failed_gate == GATE_CACHE_IDENTITY
    assert "plan_hash" in report.detail


def test_cache_identity_rejects_missing_config_signature(tmp_path, monkeypatch):
    """ORX-407: config is a required identity dimension; fail closed without it."""
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    # All six pre-ORX-407 fields present, but no config_signature.
    identity = {k: "x" * 64 for k in (
        "orion_revision", "graph_hash", "plan_hash",
        "weight_manifest_sha256", "macos_build", "hardware",
    )}
    report = probe_capability(orion_root=root, cache_identity=identity)
    assert report.available is False
    assert report.failed_gate == GATE_CACHE_IDENTITY
    assert "config_signature" in report.detail


def test_cache_identity_accepts_all_seven_fields(tmp_path, monkeypatch):
    """ORX-407: a full 7-field identity (incl. config) passes the gate."""
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    identity = _full_identity(config_signature="a" * 64)
    report = probe_capability(orion_root=root, cache_identity=identity)
    assert report.available is True
    assert report.failed_gate is None
    assert GATE_CACHE_IDENTITY in report.checked_gates


def test_config_signature_changes_when_cfg_gamma_changes():
    """A CFG-gamma change that would not alter graph/plan still invalidates cache."""
    sig_3 = compute_config_signature(
        {"cfg_ac_gamma": 3.0, "decode_bucket": DECODE_BUCKET, "dtype": "fp16"}
    )
    sig_5 = compute_config_signature(
        {"cfg_ac_gamma": 5.0, "decode_bucket": DECODE_BUCKET, "dtype": "fp16"}
    )
    assert sig_3 != sig_5
    assert len(sig_3) == 64 and len(sig_5) == 64


def test_config_signature_changes_when_decode_bucket_changes():
    """A decode-bucket change that would not alter graph/plan still invalidates."""
    a = compute_config_signature(
        {"cfg_ac_gamma": 3.0, "decode_bucket": 16, "dtype": "fp16"}
    )
    b = compute_config_signature(
        {"cfg_ac_gamma": 3.0, "decode_bucket": 32, "dtype": "fp16"}
    )
    assert a != b


def test_config_signature_stable_for_same_config():
    """The same config (even with reordered keys) produces the same digest."""
    config = {"dtype": "fp16", "cfg_ac_gamma": 3.0, "decode_bucket": 16}
    again = {"cfg_ac_gamma": 3.0, "decode_bucket": 16, "dtype": "fp16"}
    assert compute_config_signature(config) == compute_config_signature(again)
    # Object/dict parity: an object exposing the same attributes matches a dict.
    class _Cfg:
        cfg_ac_gamma = 3.0
        decode_bucket = 16
        dtype = "fp16"
    assert compute_config_signature(_Cfg()) == compute_config_signature(config)


def test_probe_short_circuits_at_first_failure(tmp_path, monkeypatch):
    """A failing platform gate must not check the export/cache gates."""
    _patch_platform(monkeypatch, system="Linux", machine="x86_64")
    report = probe_capability(
        orion_root=_fake_orion(tmp_path),
        export_manifest=tmp_path / "anything.json",  # would fail, but unreachable
    )
    assert report.failed_gate == GATE_PLATFORM
    assert GATE_EXPORT_MANIFEST not in report.checked_gates
    assert GATE_CACHE_IDENTITY not in report.checked_gates


def test_capability_report_collapses_to_backend_capabilities(tmp_path, monkeypatch):
    _patch_platform(monkeypatch)
    root = _fake_orion(tmp_path)
    report = probe_capability(orion_root=root)
    caps = report.to_capabilities()
    assert caps.name == "orion"
    assert caps.available is True
    assert caps.detail == report.detail


def test_gate_order_constant_documents_evaluation_order():
    """The gate order is the documented fail-closed evaluation sequence."""
    from voxtream.backends.orion.capability import GATE_ORDER
    assert GATE_ORDER == (
        GATE_PLATFORM, GATE_MACOS_VERSION, GATE_ORION_CHECKOUT,
        GATE_ORION_BINARY, GATE_EXPORT_MANIFEST, GATE_CACHE_IDENTITY,
    )
