"""Tests for REL-BL-001: packaging, Python-version, and license metadata."""

from __future__ import annotations

import pathlib

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

import pytest


pytestmark = pytest.mark.package

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _project() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)


def test_requires_python_matches_source_syntax():
    """Python >=3.9 is invalid because source uses 3.10+ syntax/APIs."""
    project = _project()["project"]
    requires = project["requires-python"]
    assert "3.10" in requires, f"requires-python must be >=3.10, got {requires!r}"


def test_license_files_reference_actual_files():
    """license-files must point to files that exist (not a singular LICENSE)."""
    tool = _project()["tool"]["setuptools"]
    license_files = tool["license-files"]
    assert "LICENSE-MIT" in license_files
    assert "LICENSE-APACHE" in license_files
    for name in license_files:
        assert (ROOT / name).exists(), f"license-files entry missing on disk: {name}"


def test_server_dependencies_declared():
    """fastapi and uvicorn must be declared (voxtream-server console script)."""
    deps = _project()["project"]["dependencies"]
    dep_names = [d.split(">")[0].split("<")[0].split("=")[0].strip().lower() for d in deps]
    assert "fastapi" in dep_names
    assert "uvicorn" in dep_names


def test_train_and_eval_extras_exist():
    """Training and evaluation deps must be split into extras."""
    extras = _project()["project"]["optional-dependencies"]
    assert "train" in extras
    assert "eval" in extras
    train_names = [d.split(">")[0].split("<")[0].split("=")[0].strip().lower() for d in extras["train"]]
    assert "lightning" in train_names
    assert "hydra-core" in train_names


def test_manifest_references_existing_files():
    """Every include in MANIFEST.in must point to an existing path."""
    manifest = (ROOT / "MANIFEST.in").read_text()
    # The VERSION reference was removed; it must not reappear.
    assert "voxtream/VERSION" not in manifest
    for line in manifest.splitlines():
        if line.startswith("include "):
            target = line.split(None, 1)[1].strip()
            assert (ROOT / target).exists(), f"MANIFEST include missing: {target}"


def test_manifest_includes_license_and_attribution():
    manifest = (ROOT / "MANIFEST.in").read_text()
    assert "LICENSE-MIT" in manifest
    assert "LICENSE-APACHE" in manifest
    assert "NOTICE" in manifest
    assert "ATTRIBUTION.md" in manifest


def test_package_data_declared_for_importlib_resources():
    """REL-BL-001: package-data must ship configs/assets inside the wheel."""
    tool = _project()["tool"]["setuptools"]
    assert "package-data" in tool, "package-data section missing"
    pkg_data = tool["package-data"]
    assert "voxtream" in pkg_data
    patterns = pkg_data["voxtream"]
    assert any("configs" in p for p in patterns)
    assert any("assets" in p for p in patterns)


def test_bundled_configs_exist_inside_package():
    """Config files must be physically present inside the voxtream package."""
    for name in ("generator.json", "speaking_rate.json", "app.json"):
        assert (ROOT / "voxtream" / "configs" / name).exists(), f"missing {name}"


def test_tracked_ci_workflow_exists_and_parses():
    """REL-BL-002: a tracked CI workflow must exist and be valid YAML."""
    import yaml

    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.exists(), "no tracked CI workflow at .github/workflows/ci.yml"
    data = yaml.safe_load(ci_path.read_text())
    assert isinstance(data, dict)
    assert "jobs" in data
    # Must define lint, offline portable tests, and packaging lanes.
    jobs = data["jobs"]
    assert "lint" in jobs
    assert "portable-tests" in jobs
    assert "packaging" in jobs
    # The portable lane must run on multiple Python versions.
    matrix = jobs["portable-tests"].get("strategy", {}).get("matrix", {})
    versions = matrix.get("python-version", [])
    assert "3.10" in versions
    assert "3.11" in versions


def test_benchmark_terminology_document_exists():
    """REL-BL-002: a canonical terminology doc must exist."""
    p = ROOT / "docs" / "benchmark-terminology.md"
    assert p.exists(), "benchmark terminology doc missing"
    text = p.read_text()
    # Must define all required terms.
    for term in [
        "Cold FPL",
        "Warm FPL",
        "Producer/model-service RTF",
        "Wall RTF",
        "Delivered RTF",
        "Corpus",
        "Warmup",
        "Weighting",
        "Outlier",
        "Repetitions",
        "Thermal protocol",
    ]:
        assert term in text, f"terminology doc missing definition: {term}"


def test_ci_uses_capability_markers_for_lane_separation():
    """REL-BL-002: the portable CI lane must exclude hardware/model markers."""
    import yaml

    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    data = yaml.safe_load(ci_path.read_text())
    portable = data["jobs"]["portable-tests"]
    steps = portable["steps"]
    # Find the pytest step and verify it filters by markers.
    pytest_cmd = ""
    for step in steps:
        run = step.get("run", "")
        if "pytest" in run and "-m" in run:
            pytest_cmd = run
            break
    assert pytest_cmd, "no marker-filtered pytest step found in portable lane"
    assert "not (model or cuda or mps or mlx or ane or network or slow)" in pytest_cmd


def test_conftest_registers_capability_markers():
    """REL-BL-002: conftest.py must register all capability markers."""
    p = ROOT / "tests" / "conftest.py"
    assert p.exists(), "conftest.py missing"
    text = p.read_text()
    for marker in [
        "unit",
        "server",
        "package",
        "model",
        "cuda",
        "mps",
        "mlx",
        "ane",
        "network",
        "slow",
    ]:
        assert f'"{marker}:' in text, f"marker {marker} not registered in conftest.py"


def test_readme_contains_performance_claim_governance_note():
    """REL-BL-002: README must require evidence-linked performance claims."""
    readme = (ROOT / "README.md").read_text()
    assert "Performance-claim governance" in readme
    # Must mention the required claim fields.
    for field in [
        "Backend/config",
        "Commit/export identity",
        "Environment",
        "Corpus",
        "Metric definition",
        "Raw artifact",
        "Thermal protocol",
    ]:
        assert field in readme, f"README governance note missing required field: {field}"


def test_performance_claim_template_exists_and_is_valid_json():
    """REL-BL-002: a JSON claim template must exist and be well-formed."""
    import json

    p = ROOT / "docs" / "performance-claim-template.json"
    assert p.exists(), "performance-claim-template.json missing"
    template = json.loads(p.read_text())
    assert template["type"] == "object"
    required = template["required"]
    # Must require all governance fields.
    for field in [
        "backend_config",
        "commit_identity",
        "environment",
        "corpus",
        "metric_definition",
        "evidence_artifact",
        "thermal_protocol",
    ]:
        assert field in required, f"claim template missing required field: {field}"


def test_claim_template_backend_config_fields():
    """The claim template must enumerate backend/config sub-fields."""
    import json

    template = json.loads(
        (ROOT / "docs" / "performance-claim-template.json").read_text()
    )
    backend = template["properties"]["backend_config"]["properties"]
    for field in ["transformer_backend", "device", "compile", "quantize"]:
        assert field in backend, f"backend_config missing field: {field}"


def test_claim_template_metric_definitions_use_canonical_names():
    """The claim template must reference canonical metric names."""
    import json

    template = json.loads(
        (ROOT / "docs" / "performance-claim-template.json").read_text()
    )
    metrics_enum = template["properties"]["metric_definition"]["properties"][
        "metrics"
    ]["items"]["enum"]
    # Must include the three RTF variants so claims can't conflate them.
    assert "producer_model_service_rtf" in metrics_enum
    assert "wall_rtf" in metrics_enum
    assert "delivered_rtf" in metrics_enum
    # Must include FPL variants.
    assert "cold_fpl" in metrics_enum
    assert "warm_fpl" in metrics_enum


def test_mypy_var_annotated_is_not_suppressed():
    """REL-BL-002: var-annotated must be re-enabled (strictness ramp)."""
    project = _project()["tool"]["mypy"]
    disabled = project["disable_error_code"]
    assert "var-annotated" not in disabled, (
        "var-annotated is still suppressed; this error code was re-enabled "
        "as part of the REL-BL-002 mypy strictness ramp."
    )


def test_mypy_baseline_check_script_exists():
    """REL-BL-002: the suppression-baseline check script must exist."""
    p = ROOT / "scripts" / "check_mypy_baseline.py"
    assert p.exists(), "check_mypy_baseline.py missing"


def test_mypy_baseline_file_matches_current():
    """REL-BL-002: the frozen baseline must match pyproject.toml."""
    baseline_path = ROOT / "scripts" / "mypy_disabled_baseline.txt"
    assert baseline_path.exists(), "mypy_disabled_baseline.txt missing"
    baseline_lines = sorted(
        line.strip()
        for line in baseline_path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    )
    current = sorted(_project()["tool"]["mypy"]["disable_error_code"])
    assert baseline_lines == current, (
        "mypy baseline is out of sync with pyproject.toml. Run: "
        "python scripts/check_mypy_baseline.py --update"
    )


def test_ci_workflow_includes_mypy_baseline_check():
    """REL-BL-002: the CI lint job must run the suppression-baseline check."""
    import yaml

    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    data = yaml.safe_load(ci_path.read_text())
    lint_job = data["jobs"]["lint"]
    steps_text = " ".join(step.get("run", "") for step in lint_job["steps"])
    assert "check_mypy_baseline" in steps_text, (
        "CI lint job does not run check_mypy_baseline.py"
    )
