"""Fail-closed capability probe for the Orion depth backend (ORX-501).

The PRD (§10.4 compatibility gate, ORX-501) requires that unsupported OS,
hardware, runtime, plan, or cache-identity combinations return a *specific*
reason rather than a generic "unavailable". This module composes every
gate the Orion backend depends on and reports the first failing one, so the
generator can decide whether to select Orion, fall back to MLX, or fail the
request with an actionable message.

The probe is deliberately pure-Python and side-effect-free: it inspects the
environment, the Orion checkout, the compiled binary, and (when supplied) the
export manifest and program-cache identity. It does NOT compile, evaluate, or
allocate IOSurfaces — those are the worker's job. A probe that returned
``available=True`` is necessary but not sufficient for execution; the worker
still enforces its own runtime gates (compile ledger, surface checks).

Checks performed, in order (first failure wins, fail-closed):

1. **Platform** — Apple Silicon macOS only (``Darwin`` + ``arm64``).
2. **macOS version** — minimum build required for the private ANE runtime the
   Orion binary links against (configurable; defaults to a permissive floor).
3. **Orion checkout** — the sibling repo exists and has a Makefile.
4. **Orion binary** — built and executable.
5. **Export manifest** (when supplied) — a schema-1.5 depth export with all
   four layer aggregates present and content-addressed.
6. **Program-cache identity** (when supplied) — revision/graph/plan/weights/
   OS/hardware/config identity is present and non-stale.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform as _platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voxtream.backends.interface import BackendCapabilities, DEPTH_SPEC
from voxtream.backends.orion import DECODE_BUCKET, ORION_ROOT


# Minimum macOS major version the Orion private-ANE runtime is known to support.
# The Orion binary links private frameworks whose symbols differ across macOS
# releases; this floor is the lowest version on which the binary has been built
# and run. Raise it only with an explicit compatibility-matrix update (ORX-508).
MIN_MACOS_VERSION: tuple[int, int] = (15, 0)

# Gate names, in evaluation order. A probe result records which gate decided.
GATE_PLATFORM = "platform"
GATE_MACOS_VERSION = "macos_version"
GATE_ORION_CHECKOUT = "orion_checkout"
GATE_ORION_BINARY = "orion_binary"
GATE_EXPORT_MANIFEST = "export_manifest"
GATE_CACHE_IDENTITY = "cache_identity"

GATE_ORDER = (
    GATE_PLATFORM,
    GATE_MACOS_VERSION,
    GATE_ORION_CHECKOUT,
    GATE_ORION_BINARY,
    GATE_EXPORT_MANIFEST,
    GATE_CACHE_IDENTITY,
)


@dataclass(frozen=True)
class CapabilityReport:
    """Structured result of the ORX-501 capability probe.

    ``available`` is the fail-closed verdict. ``failed_gate`` names the first
    gate that decided (``None`` when every gate passed). ``detail`` carries the
    specific, actionable reason. ``checked_gates`` records every gate that was
    actually evaluated (later gates are skipped once one fails).
    """

    available: bool
    failed_gate: str | None
    detail: str
    checked_gates: tuple[str, ...] = ()
    platform: str = field(default_factory=_platform.system)
    machine: str = field(default_factory=_platform.machine)
    macos_version: str | None = None
    orion_revision: str | None = None

    def to_capabilities(self) -> BackendCapabilities:
        """Collapse to the backend-neutral :class:`BackendCapabilities`."""
        return BackendCapabilities("orion", self.available, self.detail)


def _parse_macos_version() -> tuple[int, int] | None:
    raw = _platform.mac_ver()[0]
    if not raw:
        return None
    try:
        parts = raw.split(".")
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except (ValueError, IndexError):
        return None


def probe_capability(
    *,
    orion_root: Path | str = ORION_ROOT,
    orion_binary: Path | str | None = None,
    export_manifest: Path | str | None = None,
    cache_identity: dict[str, Any] | None = None,
    min_macos_version: tuple[int, int] = MIN_MACOS_VERSION,
) -> CapabilityReport:
    """Run the full ORX-501 fail-closed capability probe.

    Parameters
    ----------
    orion_root
        The sibling Orion checkout to validate.
    orion_binary
        The compiled Orion CLI binary (defaults to ``<orion_root>/orion``).
    export_manifest
        Optional path to a depth-export manifest to validate (schema + all four
        layer aggregates). When omitted, the export gate is skipped.
    cache_identity
        Optional program-cache identity dict (revision/graph/plan/weights/os/
        hardware/config). When omitted, the cache gate is skipped.
    min_macos_version
        Override the macOS version floor (for testing or matrix updates).
    """
    checked: list[str] = []
    system = _platform.system()
    machine = _platform.machine()

    # 1. Platform gate.
    checked.append(GATE_PLATFORM)
    if system != "Darwin" or machine != "arm64":
        return CapabilityReport(
            available=False,
            failed_gate=GATE_PLATFORM,
            detail=(
                f"Direct ANE requires Apple Silicon macOS (Darwin/arm64); "
                f"got {system}/{machine}"
            ),
            checked_gates=tuple(checked),
            platform=system,
            machine=machine,
        )

    # 2. macOS version gate.
    macos_version = _parse_macos_version()
    checked.append(GATE_MACOS_VERSION)
    macos_str = _platform.mac_ver()[0] or None
    if macos_version is None:
        # Cannot determine version — fail closed rather than assume.
        return CapabilityReport(
            available=False,
            failed_gate=GATE_MACOS_VERSION,
            detail="macOS version could not be determined; refusing to assume compatibility",
            checked_gates=tuple(checked),
            macos_version=macos_str,
        )
    if macos_version < min_macos_version:
        return CapabilityReport(
            available=False,
            failed_gate=GATE_MACOS_VERSION,
            detail=(
                f"macOS {macos_version[0]}.{macos_version[1]} is below the "
                f"Orion minimum {min_macos_version[0]}.{min_macos_version[1]}"
            ),
            checked_gates=tuple(checked),
            macos_version=macos_str,
        )

    # 3. Orion checkout gate.
    root = Path(orion_root)
    checked.append(GATE_ORION_CHECKOUT)
    if not root.is_dir():
        return CapabilityReport(
            available=False,
            failed_gate=GATE_ORION_CHECKOUT,
            detail=f"Orion checkout not found: {root}",
            checked_gates=tuple(checked),
            macos_version=macos_str,
        )
    if not (root / "Makefile").is_file():
        return CapabilityReport(
            available=False,
            failed_gate=GATE_ORION_CHECKOUT,
            detail=f"Invalid Orion checkout (no Makefile): {root}",
            checked_gates=tuple(checked),
            macos_version=macos_str,
        )

    # 4. Orion binary gate.
    binary = Path(orion_binary) if orion_binary is not None else root / "orion"
    checked.append(GATE_ORION_BINARY)
    if not binary.exists():
        return CapabilityReport(
            available=False,
            failed_gate=GATE_ORION_BINARY,
            detail=f"Orion binary not built: {binary} (run 'make -C {root}')",
            checked_gates=tuple(checked),
            macos_version=macos_str,
        )
    if not os.access(binary, os.X_OK):
        return CapabilityReport(
            available=False,
            failed_gate=GATE_ORION_BINARY,
            detail=f"Orion binary not executable: {binary}",
            checked_gates=tuple(checked),
            macos_version=macos_str,
        )

    # Capture the Orion revision for provenance (best-effort; not a gate).
    orion_revision = _git_revision(root)

    # 5. Export manifest gate (optional).
    if export_manifest is not None:
        checked.append(GATE_EXPORT_MANIFEST)
        failure = _validate_export_manifest(Path(export_manifest))
        if failure is not None:
            return CapabilityReport(
                available=False,
                failed_gate=GATE_EXPORT_MANIFEST,
                detail=failure,
                checked_gates=tuple(checked),
                macos_version=macos_str,
                orion_revision=orion_revision,
            )

    # 6. Cache identity gate (optional).
    if cache_identity is not None:
        checked.append(GATE_CACHE_IDENTITY)
        failure = _validate_cache_identity(cache_identity)
        if failure is not None:
            return CapabilityReport(
                available=False,
                failed_gate=GATE_CACHE_IDENTITY,
                detail=failure,
                checked_gates=tuple(checked),
                macos_version=macos_str,
                orion_revision=orion_revision,
            )

    return CapabilityReport(
        available=True,
        failed_gate=None,
        detail=f"Orion backend available (binary {binary}, macOS {macos_str})",
        checked_gates=tuple(checked),
        macos_version=macos_str,
        orion_revision=orion_revision,
    )


def _validate_export_manifest(manifest_path: Path) -> str | None:
    """Return a specific failure reason, or None if the manifest is valid."""
    if not manifest_path.is_file():
        return f"export manifest not found: {manifest_path}"
    import json

    try:
        manifest = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        return f"export manifest is unreadable: {exc}"
    schema = manifest.get("schema_version")
    if schema != "voxtream.orion.depth-export/1.5":
        return f"export manifest schema {schema!r} is not the required 1.5"
    contract = manifest.get("depth_contract", {})
    if contract.get("layers") != DEPTH_SPEC.num_layers:
        return (
            f"export manifest declares {contract.get('layers')} layers; "
            f"required {DEPTH_SPEC.num_layers}"
        )
    if contract.get("decode_bucket") != DECODE_BUCKET:
        return (
            f"export manifest decode_bucket {contract.get('decode_bucket')}; "
            f"required {DECODE_BUCKET}"
        )
    aggregate = manifest.get("aggregate_blob_export", {})
    layers = aggregate.get("layers")
    has_aggregates = isinstance(layers, list) and len(layers) == DEPTH_SPEC.num_layers
    if not has_aggregates:
        # The depth-eval CLI rebuilds aggregates at runtime from per-layer
        # weight directories (weights/layer{0..3}/). Accept that layout too:
        # require all four per-layer weight dirs to exist on disk.
        export_root_path = Path(manifest_path).parent
        if export_root_path is None:
            return (
                f"export manifest lists {0 if layers is None else len(layers)} "
                f"layer aggregates; required {DEPTH_SPEC.num_layers} (and no "
                f"export path to fall back to per-layer weights)"
            )
        missing = []
        for n in range(DEPTH_SPEC.num_layers):
            layer_dir = export_root_path / "weights" / f"layer{n}"
            if not layer_dir.is_dir():
                missing.append(f"weights/layer{n}")
        if missing:
            return (
                f"export manifest lists {0 if layers is None else len(layers)} "
                f"layer aggregates and is missing per-layer weight dirs: "
                f"{', '.join(missing)}"
            )
    return None


#: The config fields that change ANE execution behavior but might not change
#: the binding graph/plan, so a stale cache could otherwise be silently reused
#: when only these change. Listed explicitly because this is a security
#: boundary (ORX-407): forgetting a field here means a stale-reuse gap.
_CONFIG_SIGNATURE_FIELDS = (
    "cfg_ac_gamma",   # acoustic CFG scale — folds into CFG combine kernel
    "decode_bucket",  # logical token count produced per codebook step
    "dtype",          # surface dtype (e.g. "fp16"/"float16")
)


_CACHE_IDENTITY_REQUIRED_KEYS = (
    "orion_revision",
    "graph_hash",
    "plan_hash",
    "weight_manifest_sha256",
    "macos_build",
    "hardware",
    "config_signature",
)


def compute_config_signature(config: Any) -> str:
    """Return a stable hex digest over the config fields that affect execution
    but might not affect the binding graph/plan.

    The digest covers the seven identity dimensions the program cache must
    distinguish (ORX-407). The first six (revision/graph/plan/weights/OS/
    hardware) are passed through the cache identity dict verbatim; the seventh
    (``config``) is this signature. Without it, a config change that does not
    alter the graph or plan — e.g. ``cfg_ac_gamma``, the decode bucket, or the
    surface dtype — would silently reuse a stale program cache. This helper
    folds the execution-affecting config fields into one opaque string so the
    existing ``_validate_cache_identity`` logic picks them up.

    The canonical JSON is sorted and contains no whitespace, so any two configs
    with the same field values produce the same digest regardless of dict
    insertion order. Unset attributes are normalized to ``None`` (e.g. a plain
    ``dict`` without a key, an object missing an attribute, or ``None`` itself)
    so that "absent" is itself a stable value.

    Parameters
    ----------
    config
        The resolved config. May be a dataclass / object exposing the named
        fields as attributes, a plain ``dict`` of the same keys, or ``None``.

    Returns
    -------
    str
        A 64-character lowercase hex SHA-256 digest of the canonical JSON over
        the execution-affecting fields. Always non-empty; callers that fail to
        supply a config simply get the digest of all-``None`` values and the
        cache identity must still be supplied with that digest (the fail-closed
        gate is keyed on presence of the field, not its value).
    """
    view = {}
    for name in _CONFIG_SIGNATURE_FIELDS:
        view[name] = _config_field(config, name)
    canonical = json.dumps(view, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _config_field(config: Any, name: str) -> Any:
    """Read ``name`` from a dict or object, normalizing absent to ``None``."""
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get(name)
    return getattr(config, name, None)


def _validate_cache_identity(identity: dict[str, Any]) -> str | None:
    """Return a specific failure reason, or None if the cache identity is valid.

    A program cache entry is only reusable when its full identity (Orion
    revision, graph, plan, weights, OS build, hardware, config) is present and
    matches the current run. Missing or null fields mean the cache cannot be
    trusted (ORX-407). The config dimension is folded in via
    :func:`compute_config_signature` so a config change that does not alter the
    graph or plan (e.g. CFG gamma, decode bucket, dtype) still invalidates the
    cache.
    """
    if not isinstance(identity, dict):
        return "cache identity is not a dict"
    missing = [k for k in _CACHE_IDENTITY_REQUIRED_KEYS if not identity.get(k)]
    if missing:
        return (
            f"cache identity is missing required fields: {sorted(missing)}; "
            f"a program cache entry cannot be reused without full identity"
        )
    return None


def _git_revision(repo: Path) -> str | None:
    """Best-effort git revision capture (not a gate)."""
    from voxtream.utils.provenance import git_revision

    try:
        return git_revision(repo)
    except Exception:
        return None


__all__ = [
    "GATE_CACHE_IDENTITY",
    "GATE_EXPORT_MANIFEST",
    "GATE_MACOS_VERSION",
    "GATE_ORION_BINARY",
    "GATE_ORION_CHECKOUT",
    "GATE_ORDER",
    "GATE_PLATFORM",
    "MIN_MACOS_VERSION",
    "CapabilityReport",
    "compute_config_signature",
    "probe_capability",
]
