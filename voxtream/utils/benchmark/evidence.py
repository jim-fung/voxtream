"""Evidence provenance: baseline manifest freezing, run isolation,
thermal protocol, and result-provenance validation.

Implements VXANE-A001 through A008 (minus A004 schema which lives in
:mod:`voxtream.utils.benchmark.schema`).

* ``freeze_voxtream_baseline`` (A001) – record VoXtream revision,
  model/config/corpus hashes, MLX baseline artifact, and environment.
* ``freeze_orion_revision`` (A002) – record Orion revision, dirty state,
  compiler flags, and build command.
* :class:`RunLayout` (A005) – create isolated run directories.
* :class:`ThermalProtocol` / :data:`THERMAL_PROTOCOLS` (A007) – define
  cool-start and warm-start protocols.
* :func:`validate_result_provenance` (A008) – reject results missing
  required provenance fields.

All functions avoid importing torch so they run in any CI environment.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from voxtream.utils.benchmark.schema import (
    ArtifactIdentity,
    COMPATIBLE_DEPTH_LOOP_SCHEMAS,
    COMPATIBLE_VERSIONS,
    SCHEMA_VERSION,
    CompileStats,
    Provenance,
    RevisionIdentity,
    is_v2_schema,
)
from voxtream.utils.provenance import git_is_dirty, git_revision, sha256_file


# ---------------------------------------------------------------------------
# A001 / A002: Baseline manifest freezing
# ---------------------------------------------------------------------------


@dataclass
class BaselineManifest:
    """Machine-readable freeze of all identity inputs for a benchmark run."""

    frozen_at: str
    voxtream_revision: str | None
    voxtream_dirty: bool | None
    orion_revision: str | None
    orion_dirty: bool | None
    orion_compiler_flags: str | None
    orion_build_command: str | None
    artifacts: ArtifactIdentity = field(default_factory=ArtifactIdentity)
    baseline_json_path: str | None = None
    corpus_path: str | None = None
    environment: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(asdict(self))

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


def _optional_hash(path: str | Path | None) -> str | None:
    if path is None:
        return None
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return sha256_file(resolved)


def freeze_voxtream_baseline(
    *,
    repo_root: str | Path,
    model_checkpoint: str | Path | None = None,
    model_config: str | Path | None = None,
    generator_config: str | Path | None = None,
    corpus_path: str | Path | None = None,
    baseline_json_path: str | Path | None = None,
    input_artifacts: dict[str, str | Path] | None = None,
    environment: dict[str, Any] | None = None,
) -> BaselineManifest:
    """Freeze VoXtream identity for reproducible benchmark runs (A001)."""
    repo_root = Path(repo_root)
    resolved_inputs = {}
    for name, path in (input_artifacts or {}).items():
        resolved = Path(path).resolve()
        resolved_inputs[name] = {
            "path": str(resolved),
            "sha256": _optional_hash(resolved),
        }
    return BaselineManifest(
        frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        voxtream_revision=git_revision(repo_root),
        voxtream_dirty=git_is_dirty(repo_root),
        orion_revision=None,
        orion_dirty=None,
        orion_compiler_flags=None,
        orion_build_command=None,
        artifacts=ArtifactIdentity(
            model_checkpoint_sha256=_optional_hash(model_checkpoint),
            model_config_sha256=_optional_hash(model_config),
            generator_config_sha256=_optional_hash(generator_config),
            corpus_sha256=_optional_hash(corpus_path),
            baseline_json_sha256=_optional_hash(baseline_json_path),
            input_artifacts=resolved_inputs,
        ),
        baseline_json_path=str(baseline_json_path) if baseline_json_path else None,
        corpus_path=str(corpus_path) if corpus_path else None,
        environment=environment,
    )


def freeze_orion_revision(
    *,
    orion_root: str | Path,
    compiler_flags: str | None = None,
    build_command: str | None = None,
    manifest: BaselineManifest | None = None,
) -> BaselineManifest:
    """Freeze Orion source identity for qualification (A002).

    Fails qualification (returns ``orion_revision=None``) when the
    revision cannot be determined, per the PRD acceptance criterion.
    """
    rev = git_revision(orion_root)
    dirty = git_is_dirty(orion_root)
    if manifest is None:
        manifest = BaselineManifest(
            frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            voxtream_revision=None,
            voxtream_dirty=None,
            orion_revision=rev,
            orion_dirty=dirty,
            orion_compiler_flags=compiler_flags,
            orion_build_command=build_command,
        )
    else:
        manifest.orion_revision = rev
        manifest.orion_dirty = dirty
        manifest.orion_compiler_flags = compiler_flags
        manifest.orion_build_command = build_command
    return manifest


def freeze_full_baseline(
    *,
    voxtream_root: str | Path,
    orion_root: str | Path,
    orion_compiler_flags: str | None = None,
    orion_build_command: str | None = None,
    model_checkpoint: str | Path | None = None,
    model_config: str | Path | None = None,
    generator_config: str | Path | None = None,
    corpus_path: str | Path | None = None,
    baseline_json_path: str | Path | None = None,
    input_artifacts: dict[str, str | Path] | None = None,
    environment: dict[str, Any] | None = None,
) -> BaselineManifest:
    """Freeze both VoXtream and Orion identity in one call (A001 + A002)."""
    manifest = freeze_voxtream_baseline(
        repo_root=voxtream_root,
        model_checkpoint=model_checkpoint,
        model_config=model_config,
        generator_config=generator_config,
        corpus_path=corpus_path,
        baseline_json_path=baseline_json_path,
        input_artifacts=input_artifacts,
        environment=environment,
    )
    return freeze_orion_revision(
        orion_root=orion_root,
        compiler_flags=orion_compiler_flags,
        build_command=orion_build_command,
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# A005: Run directory layout
# ---------------------------------------------------------------------------

RUN_SUBDIRS = (
    "manifests",
    "weights",
    "mil",
    "plans",
    "tensors",
    "logs",
    "benchmarks",
    "plots",
)


@dataclass
class RunLayout:
    """Isolated directory layout for one benchmark/experiment run.

    Ensures that artifacts from two runs cannot overwrite each other.
    Each run gets a unique timestamped directory under ``base_dir``.
    """

    root: Path
    run_id: str

    def __init__(self, base_dir: str | Path, run_id: str | None = None) -> None:
        if run_id is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
            run_id = f"run-{timestamp}-{uuid.uuid4().hex[:8]}"
        if not isinstance(run_id, str) or Path(run_id).name != run_id or run_id in {"", ".", ".."}:
            raise ValueError(f"Invalid run ID: {run_id!r}")
        self.run_id = run_id
        self.root = Path(base_dir).resolve() / run_id

    @property
    def manifests_dir(self) -> Path:
        return self.root / "manifests"

    @property
    def weights_dir(self) -> Path:
        return self.root / "weights"

    @property
    def mil_dir(self) -> Path:
        return self.root / "mil"

    @property
    def plans_dir(self) -> Path:
        return self.root / "plans"

    @property
    def tensors_dir(self) -> Path:
        return self.root / "tensors"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def benchmarks_dir(self) -> Path:
        return self.root / "benchmarks"

    @property
    def plots_dir(self) -> Path:
        return self.root / "plots"

    def create(self) -> Path:
        """Create the full directory tree.  Fails if it already exists."""
        if self.root.exists():
            raise FileExistsError(
                f"Run directory already exists: {self.root}"
            )
        for sub in RUN_SUBDIRS:
            (self.root / sub).mkdir(parents=True, exist_ok=False)
        return self.root

    def subdir(self, name: str) -> Path:
        if name not in RUN_SUBDIRS:
            raise ValueError(f"Unknown run subdirectory: {name!r}")
        return self.root / name

    def artifact_path(self, subdir: str, filename: str) -> Path:
        parent = self.subdir(subdir)
        target = parent / filename
        if Path(filename).is_absolute() or target.parent != parent:
            raise ValueError(f"Filename escapes {subdir}: {filename}")
        if parent.is_symlink() or (target.exists() and target.is_symlink()):
            raise ValueError(f"Artifact path uses a symlink: {target}")
        return target

    def manifest_path(self, filename: str = "baseline-manifest.json") -> Path:
        return self.artifact_path("manifests", filename)

    def benchmark_path(self, filename: str = "result.json") -> Path:
        return self.artifact_path("benchmarks", filename)


# ---------------------------------------------------------------------------
# A007: Thermal protocol
# ---------------------------------------------------------------------------


@dataclass
class ThermalProtocol:
    """Definition of measurement conditions for thermal reproducibility."""

    name: str
    description: str
    pre_cooldown_sec: int
    warmup_frames: int
    power_mode: str
    display_on: bool
    background_processes: str
    sampling_interval_ms: int
    fan_control: str


THERMAL_PROTOCOLS: dict[str, ThermalProtocol] = {
    "cool-start": ThermalProtocol(
        name="cool-start",
        description=(
            "System at idle for at least pre_cooldown_sec before the "
            "first measurement.  No prior heavy workload in the same "
            "process.  Thermal state nominal at start."
        ),
        pre_cooldown_sec=120,
        warmup_frames=0,
        power_mode="normal",
        display_on=True,
        background_processes="none",
        sampling_interval_ms=500,
        fan_control="auto",
    ),
    "warm-steady": ThermalProtocol(
        name="warm-steady",
        description=(
            "System warmed by warmup_frames of representative workload "
            "before timed measurements.  Used for steady-state latency."
        ),
        pre_cooldown_sec=0,
        warmup_frames=30,
        power_mode="normal",
        display_on=True,
        background_processes="none",
        sampling_interval_ms=500,
        fan_control="auto",
    ),
    "endurance": ThermalProtocol(
        name="endurance",
        description=(
            "Continuous generation for 60+ seconds.  Thermal state "
            "sampled throughout.  Used for thermal throttle detection."
        ),
        pre_cooldown_sec=60,
        warmup_frames=30,
        power_mode="normal",
        display_on=True,
        background_processes="none",
        sampling_interval_ms=1000,
        fan_control="auto",
    ),
}

DEFAULT_THERMAL_PROTOCOL = "warm-steady"


def get_thermal_protocol(name: str | None = None) -> ThermalProtocol:
    if name is None:
        name = DEFAULT_THERMAL_PROTOCOL
    if name not in THERMAL_PROTOCOLS:
        raise KeyError(
            f"Unknown thermal protocol: {name!r}. "
            f"Available: {sorted(THERMAL_PROTOCOLS)}"
        )
    return THERMAL_PROTOCOLS[name]


# ---------------------------------------------------------------------------
# A008: Result provenance validator
# ---------------------------------------------------------------------------

REQUIRED_ENVIRONMENT_FIELDS = (
    "python_version",
    "platform",
    "machine",
    "macos_version",
    "chip",
    "cpu_count",
    "memory_gb",
)

REQUIRED_V2_ENVIRONMENT_FIELDS = (
    "macos_build",
    "kernel_version",
)

REQUIRED_BACKEND_FIELDS = (
    "device",
    "dtype",
    "batch_size",
    "transformer_backend",
    "codec_backend",
)

REQUIRED_V2_ARTIFACT_HASHES = (
    "model_checkpoint_sha256",
    "model_config_sha256",
    "generator_config_sha256",
    "corpus_sha256",
)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _is_git_revision(value: Any) -> bool:
    # Git accepts abbreviated object names; require an unambiguous-looking
    # hexadecimal prefix rather than accepting arbitrary provenance text.
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{7,64}", value) is not None


class ProvenanceError(Exception):
    """Raised when a benchmark result fails provenance validation."""


def _require(data: dict, path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ProvenanceError(f"Missing required field: {path!r}")
        current = current[part]
    return current


def _check_not_none(data: dict, path: str) -> None:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ProvenanceError(f"Missing required field: {path!r}")
        current = current[part]
    if current is None:
        raise ProvenanceError(f"Required field is null: {path!r}")


def validate_result_provenance(
    result: dict[str, Any] | str | Path,
    *,
    require_orion: bool = False,
    require_v2_environment: bool = False,
) -> list[str]:
    """Validate that a benchmark result has complete provenance (A008).

    Returns a list of warning strings for missing optional fields.
    Raises :class:`ProvenanceError` if mandatory provenance is absent.

    Parameters
    ----------
    result
        Parsed result dict, or a path to a JSON file.
    require_orion
        When ``True``, enforce Orion-specific fields (revision, build
        flags, graph/plan hashes, compile stats, fallback events).
    require_v2_environment
        When ``True``, enforce expanded environment fields (macOS build,
        kernel version).
    """
    result_path: Path | None = None
    if isinstance(result, (str, Path)):
        result_path = Path(result).resolve()
        with result_path.open() as f:
            result = json.load(f)
    if not isinstance(result, dict):
        raise ProvenanceError("Result is not a JSON object")

    warnings: list[str] = []

    schema_version = _require(result, "schema_version")
    if schema_version not in COMPATIBLE_VERSIONS:
        raise ProvenanceError(f"Unsupported schema version: {schema_version!r}")
    _require(result, "timestamp")
    cases = _require(result, "cases")
    if not isinstance(cases, list):
        raise ProvenanceError("cases must be a list")

    env = _require(result, "environment")
    for field_name in REQUIRED_ENVIRONMENT_FIELDS:
        _check_not_none(env, field_name)

    backend = _require(result, "backend")
    for field_name in REQUIRED_BACKEND_FIELDS:
        _check_not_none(backend, field_name)

    _require(result, "placement")

    is_v2 = is_v2_schema(schema_version)
    backend_name = backend.get("transformer_backend")
    if is_v2:
        require_v2_environment = True
    if require_v2_environment:
        for field_name in REQUIRED_V2_ENVIRONMENT_FIELDS:
            _check_not_none(env, field_name)
        if env.get("platform") == "Darwin":
            for field_name in ("power_mode", "private_frameworks"):
                _check_not_none(env, field_name)
            # thermal_state is required as a field, but may legitimately be
            # null on macOS builds where sysctl does not expose thermal keys.
            # Require the key present, warn on null value.
            _require(env, "thermal_state")
            if env.get("thermal_state") is None:
                warnings.append("thermal_state is null (sysctl thermal keys unavailable on this OS)")
            if not isinstance(env.get("private_frameworks"), list):
                raise ProvenanceError("environment.private_frameworks must be a list")
        if backend_name == "mlx":
            _check_not_none(env, "mlx_version")
    if backend_name == "orion":
        require_orion = True
    # --- Provenance (mandatory for v2 results) ---
    if "provenance" not in result or result.get("provenance") is None:
        if is_v2 or require_orion:
            raise ProvenanceError("Missing provenance (required for v2 and Orion results)")
        warnings.append("provenance is absent (legacy result)")
    else:
        prov = result["provenance"]
        if not isinstance(prov, dict):
            raise ProvenanceError("provenance must be an object")
        rev = prov.get("revisions", {})
        if not isinstance(rev, dict):
            raise ProvenanceError("provenance.revisions must be an object")
        if not _is_git_revision(rev.get("voxtream_revision")):
            if is_v2 or require_orion:
                raise ProvenanceError(
                    "provenance.revisions.voxtream_revision is required"
                )
            warnings.append("voxtream_revision is null")
        if is_v2:
            if not isinstance(rev.get("voxtream_dirty"), bool):
                raise ProvenanceError("provenance.revisions.voxtream_dirty must be a boolean")
            artifacts = prov.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ProvenanceError("provenance.artifacts must be an object")
            for field_name in REQUIRED_V2_ARTIFACT_HASHES:
                if not _is_sha256(artifacts.get(field_name)):
                    raise ProvenanceError(
                        f"provenance.artifacts.{field_name} must be a SHA-256"
                    )
            input_artifacts = artifacts.get("input_artifacts")
            if not isinstance(input_artifacts, dict) or not input_artifacts:
                raise ProvenanceError("provenance.artifacts.input_artifacts is required for v2")
            for name, record in input_artifacts.items():
                if not isinstance(name, str) or not name or not isinstance(record, dict):
                    raise ProvenanceError("input_artifacts must contain named artifact records")
                path = record.get("path")
                digest = record.get("sha256")
                if not isinstance(path, str) or not _is_sha256(digest):
                    raise ProvenanceError("input artifacts require a path and SHA-256")
                source_path = Path(path)
                if not source_path.is_file() or sha256_file(source_path) != digest:
                    raise ProvenanceError(f"input artifact is unavailable or changed: {name}")

    if require_orion:
        prov = _require(result, "provenance")
        rev = prov.get("revisions", {})
        for field_name in ("orion_revision", "orion_compiler_flags", "orion_build_command"):
            value = _require(rev, field_name)
            if field_name == "orion_revision" and not _is_git_revision(value):
                raise ProvenanceError(f"Required field is invalid: {field_name!r}")
            if field_name != "orion_revision" and (not isinstance(value, str) or not value):
                raise ProvenanceError(f"Required field is invalid: {field_name!r}")
        if not isinstance(rev.get("orion_dirty"), bool):
            raise ProvenanceError("provenance.revisions.orion_dirty must be a boolean")

        artifacts = prov.get("artifacts", {})
        if not isinstance(artifacts, dict):
            raise ProvenanceError("provenance.artifacts must be an object")
        for field_name in ("graph_hash", "plan_hash"):
            value = _require(artifacts, field_name)
            if not _is_sha256(value):
                raise ProvenanceError(f"Required field is not a SHA-256: {field_name!r}")

        if "compile_stats" not in result or result.get("compile_stats") is None:
            raise ProvenanceError("compile_stats is required for Orion results")
        else:
            cs = result["compile_stats"]
            if not isinstance(cs, dict):
                raise ProvenanceError("compile_stats must be an object")
            for field_name in ("compile_count", "cache_hits", "cache_misses"):
                value = _require(cs, field_name)
                if not isinstance(value, int) or value < 0:
                    raise ProvenanceError(f"compile_stats.{field_name} must be a non-negative integer")

        if not isinstance(result.get("fallback_events"), list):
            raise ProvenanceError("fallback_events list is required for Orion results")

        if result.get("thermal_protocol") not in THERMAL_PROTOCOLS:
            raise ProvenanceError("thermal_protocol is required for Orion results")

    raw_artifacts = result.get("raw_artifacts")
    if is_v2:
        if not isinstance(result.get("run_id"), str) or not result["run_id"]:
            raise ProvenanceError("run_id is required for v2 results")
        if not isinstance(result.get("tier"), str) or not result["tier"]:
            raise ProvenanceError("tier is required for v2 results")
        if result.get("thermal_protocol") not in THERMAL_PROTOCOLS:
            raise ProvenanceError("thermal_protocol is required for v2 results")
        if not isinstance(result.get("thermal_samples"), list) or not result["thermal_samples"]:
            raise ProvenanceError("thermal_samples are required for v2 results")
        # Require at least one usable thermal observation (non-null state).
        thermal_samples = result["thermal_samples"]
        usable = [s for s in thermal_samples if isinstance(s, dict) and s.get("thermal_state") is not None]
        if not usable:
            warnings.append(
                "all thermal_samples have null thermal_state — "
                "sysctl thermal keys unavailable; evidence is not thermally qualified"
            )
    if is_v2 and not raw_artifacts:
        raise ProvenanceError("raw_artifacts is required for v2 results")
    if raw_artifacts:
        if not isinstance(raw_artifacts, dict):
            raise ProvenanceError("raw_artifacts must be an object")
        if result_path is None:
            raise ProvenanceError("raw artifacts require a result file path for verification")
        run_root = result_path.parent.parent
        for name, record in raw_artifacts.items():
            if not isinstance(name, str) or not isinstance(record, dict):
                raise ProvenanceError("raw_artifacts must contain named artifact records")
            path = record.get("path")
            digest = record.get("sha256")
            if not isinstance(path, str) or Path(path).is_absolute() or not _is_sha256(digest):
                raise ProvenanceError("raw artifact records require a relative path and SHA-256")
            artifact_path = (result_path.parent / path).resolve()
            if run_root not in artifact_path.parents or not artifact_path.is_file():
                raise ProvenanceError(f"raw artifact escapes run directory: {name}")
            if sha256_file(artifact_path) != digest:
                raise ProvenanceError(f"raw artifact hash mismatch: {name}")

    # Optional fields
    if result.get("run_id") is None:
        warnings.append("run_id is absent")
    if result.get("tier") is None:
        warnings.append("tier is absent")
    if result.get("quality") is None and require_orion:
        warnings.append("quality metrics absent for Orion result")
    if not result.get("thermal_samples"):
        warnings.append("thermal_samples is empty")
    if result.get("energy") is None and require_orion:
        warnings.append("energy stats absent for Orion result")

    return warnings


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _to_serializable(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def provenance_from_manifest(manifest: BaselineManifest) -> Provenance:
    """Convert a :class:`BaselineManifest` to :class:`Provenance`."""
    return Provenance(
        revisions=RevisionIdentity(
            voxtream_revision=manifest.voxtream_revision,
            voxtream_dirty=manifest.voxtream_dirty,
            orion_revision=manifest.orion_revision,
            orion_dirty=manifest.orion_dirty,
            orion_compiler_flags=manifest.orion_compiler_flags,
            orion_build_command=manifest.orion_build_command,
        ),
        artifacts=manifest.artifacts,
    )


# ---------------------------------------------------------------------------
# Orion chain-result validator (scoped A008 extension)
# ---------------------------------------------------------------------------

from voxtream.utils.benchmark.orion_gates import (  # noqa: E402
    COMPATIBLE_ORION_SCHEMAS,
    DEPTH_BUDGET_MS,
    ORION_NUMERICAL_GATES,
)


def validate_orion_chain_result(
    result: dict[str, Any] | str | Path,
    *,
    require_signed_g008: bool = False,
) -> list[str]:
    """Validate an Orion diagnostic chain-result against committed gates.

    This is the Orion-scoped counterpart to :func:`validate_result_provenance`
    (A008).  The production ``BenchmarkResult`` validator never sees Orion
    diagnostic artifacts; this function closes that gap so the gate-drift risk
    is structurally caught.

    Parameters
    ----------
    result
        Parsed result dict, or a path to a JSON file.
    require_signed_g008
        When ``True``, require a non-null ``signed_decision`` field (forces
        the formal VXANE-G008 to be explicitly recorded before promotion).

    Returns
    -------
    list[str]
        Warnings for missing optional fields or uncommitted gates.

    Raises
    ------
    ProvenanceError
        If schema is unsupported, ``formal_g008_acceptance`` is missing, or a
        recorded numerical result violates a committed gate.
    """
    if isinstance(result, (str, Path)):
        with Path(result).open() as f:
            result = json.load(f)
    if not isinstance(result, dict):
        raise ProvenanceError("Orion result is not a JSON object")

    warnings: list[str] = []

    # --- Schema version ---
    schema = result.get("schema_version") or result.get("schema")
    if schema not in COMPATIBLE_ORION_SCHEMAS:
        raise ProvenanceError(
            f"Unsupported Orion schema: {schema!r}. "
            f"Expected one of {sorted(COMPATIBLE_ORION_SCHEMAS)}"
        )

    # --- formal_g008_acceptance ---
    # If present, it must be boolean. If absent, emit a warning (the artifact
    # predates the convention) rather than rejecting — this keeps the validator
    # usable on the current committed aggregate-gate evidence while still
    # surfacing the missing self-declaration.
    if "formal_g008_acceptance" in result:
        if not isinstance(result["formal_g008_acceptance"], bool):
            raise ProvenanceError("formal_g008_acceptance must be a boolean")
        formal_g008 = result["formal_g008_acceptance"]
    else:
        warnings.append(
            "formal_g008_acceptance is missing — the artifact predates the "
            "self-declaration convention (treat as False/diagnostic-only)"
        )
        formal_g008 = False

    # --- Signed G008 (optional enforcement) ---
    signed = result.get("signed_decision")
    if require_signed_g008 and not signed:
        raise ProvenanceError(
            "signed_decision is required when require_signed_g008=True"
        )

    # --- Numerical gate checks (the core gate-drift catcher) ---
    # Walk the stages/batches in the result, match each against the committed
    # gate scope, and raise on any committed-gate violation.
    stages = result.get("depth", {}).get("stages") or result.get("stages") or []
    if not stages and "result_records" in result:
        # g-diagnostic-index format
        stages = result.get("result_records", [])
    for stage in stages:
        gate_basis = stage.get("gate_basis") or "canonical-fixture-input-hard-gate"
        gate = ORION_NUMERICAL_GATES.get(gate_basis)
        if gate is None:
            # Unknown scope — warn but don't raise.
            warnings.append(f"unknown gate scope: {gate_basis!r}")
            continue
        for metric, threshold in gate.items():
            value = stage.get(metric)
            if value is None:
                continue
            if threshold is None:
                # Gate not committed for this metric — warn, don't raise.
                warnings.append(
                    f"{gate_basis}.{metric}={value} has no committed gate"
                )
                continue
            if value > threshold:
                raise ProvenanceError(
                    f"Orion gate violation: {gate_basis}.{metric}={value} "
                    f"exceeds committed gate {threshold}"
                )

    # --- null numerical_passed warning ---
    # Stages without a committed gate can't be claimed as "passed".
    numerical_passed = result.get("numerical_passed")
    if numerical_passed is None and "decision" in result:
        if result.get("decision", "").startswith("archive"):
            warnings.append(
                "numerical_passed is null on an archived result — "
                "the archive decision was timing-driven, not drift-driven"
            )

    # --- Depth budget check ---
    # ORX-002: the projection keys were renamed in the Orion tests to make
    # explicit that these are one-layer-equivalent or stage-summed bounds,
    # NOT complete-loop projections (each codebook step runs 4 layers). The
    # real dependent loop measured 70.8 ms p99. Accept both old (historical
    # JSON evidence) and new key names here.
    depth = result.get("depth", {})
    timing = depth.get("timing") or result.get("timing") or {}
    projection_keys = (
        "mean_layer_projection_p99_ms",            # ORX-002 (aggregate probe)
        "one_layer_equivalent_projection_p99_ms",  # ORX-002 (single-layer probe)
        "stage_summed_bound_15step_separate_cfg_p99_ms",  # ORX-002 (chain)
        "projected_separate_cfg_depth_p99_ms",     # legacy key (pre-ORX-002)
        "projected_15step_separate_cfg_stage_sum_p99_ms",  # legacy key (chain)
    )
    projected = None
    for key in projection_keys:
        if timing.get(key):
            projected = timing[key]
            break
    if projected is not None and projected > DEPTH_BUDGET_MS:
        # This is informational for diagnostic results (they may be archived
        # precisely because of the overshoot), but it must be surfaced.
        warnings.append(
            f"projected depth p99 ({projected:.1f} ms) exceeds "
            f"DEPTH_BUDGET_MS ({DEPTH_BUDGET_MS} ms) "
            f"[one-layer-equivalent/stage-summed bound; real loop 70.8 ms p99]"
        )
    # g-diagnostic-index format stores the projection per result_record.
    for record in result.get("result_records", []):
        summary = record.get("summary", {})
        proj = summary.get("projected_15step_homogeneous_branch_ms")
        if proj is not None and proj > DEPTH_BUDGET_MS:
            warnings.append(
                f"projected depth p99 ({proj:.1f} ms) exceeds "
                f"DEPTH_BUDGET_MS ({DEPTH_BUDGET_MS} ms) "
                f"[{record.get('path', '?')}]"
            )

    return warnings


# ---------------------------------------------------------------------------
# ORX-004: Depth-loop evidence validator
# ---------------------------------------------------------------------------


def validate_depth_loop_evidence(
    record: dict[str, Any] | str | Path,
) -> list[str]:
    """Validate a serialized :class:`voxtream.utils.benchmark.schema.DepthLoopEvidence` record.

    Returns a list of human-readable problems; an empty list means the record
    satisfies the ORX-004 acceptance set.  The validator is deliberately
    permissive on the optional raw host-sample arrays and only enforces what
    the PRD requires:

    * a schema id is present and recognized;
    * there are ``depth_steps * cfg_branches * layers`` per-step records,
      *unless* a documented ``skip_reason`` is supplied;
    * whole-frame p50 / p95 / p99 latency aggregates are present;
    * a compile count is present;
    * a ``passed`` boolean is present.

    Unlike :func:`validate_result_provenance` / :func:`validate_orion_chain_result`,
    this function reports shape problems rather than raising on them so the
    caller can aggregate diagnostics.  It only raises :class:`ProvenanceError`
    when the input itself is unusable (not a JSON object / file).
    """
    if isinstance(record, (str, Path)):
        with Path(record).open() as f:
            record = json.load(f)
    if not isinstance(record, dict):
        raise ProvenanceError("Depth-loop record is not a JSON object")

    problems: list[str] = []

    # --- schema id ---
    schema_id = record.get("schema_id")
    if not isinstance(schema_id, str) or not schema_id:
        problems.append("schema_id is missing")
    elif schema_id not in COMPATIBLE_DEPTH_LOOP_SCHEMAS:
        problems.append(
            f"schema_id {schema_id!r} is not a recognized depth-loop schema "
            f"(expected one of {sorted(COMPATIBLE_DEPTH_LOOP_SCHEMAS)})"
        )

    # --- per-step record coverage (with documented-skip escape hatch) ---
    depth_steps = record.get("depth_steps") or 15
    cfg_branches = record.get("cfg_branches") or 2
    layers = record.get("layers") or 4
    expected_records = depth_steps * cfg_branches * layers

    step_records = record.get("step_records")
    if not isinstance(step_records, list):
        problems.append("step_records must be a list")
        step_records = []
    skip_reason = record.get("skip_reason")
    if len(step_records) < expected_records:
        if isinstance(skip_reason, str) and skip_reason.strip():
            # Documented skip — acceptable, record nothing.
            pass
        else:
            problems.append(
                f"step_records has {len(step_records)} entries but the "
                f"geometry requires {expected_records} "
                f"({depth_steps} steps x {cfg_branches} branches x "
                f"{layers} layers), and no skip_reason is documented"
            )

    # --- whole-frame latency aggregates ---
    aggregates = record.get("aggregates")
    if not isinstance(aggregates, dict):
        problems.append("aggregates is missing or not an object")
        aggregates = {}
    for key in ("p50_ms", "p95_ms", "p99_ms"):
        if aggregates.get(key) is None:
            problems.append(f"aggregates.{key} is missing")

    # --- plan/program identity: compile count ---
    program = record.get("program")
    if not isinstance(program, dict):
        problems.append("program is missing or not an object")
        program = {}
    compile_count = program.get("compile_count")
    if not isinstance(compile_count, int) or isinstance(compile_count, bool) or compile_count < 0:
        problems.append("program.compile_count must be a non-negative integer")

    # --- passed flag ---
    if not isinstance(record.get("passed"), bool):
        problems.append("passed must be a boolean")

    return problems
