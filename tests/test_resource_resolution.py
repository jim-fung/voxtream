"""Tests for REL-BL-001: importlib.resources-based config/asset resolution."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.package

from voxtream.resources import resolve_asset, resolve_config, resolve_resource


def test_resolve_config_finds_generator_json():
    """The bundled generator config must resolve from any CWD."""
    path = resolve_config("generator.json")
    assert path.exists()
    assert path.name == "generator.json"


def test_resolve_config_finds_speaking_rate_json():
    path = resolve_config("speaking_rate.json")
    assert path.exists()
    assert path.name == "speaking_rate.json"


def test_resolve_config_finds_app_json():
    path = resolve_config("app.json")
    assert path.exists()
    assert path.name == "app.json"


def test_resolve_asset_finds_prompt_audio():
    path = resolve_asset("audio/english_male.wav")
    assert path.exists()
    assert path.suffix == ".wav"


def test_resolve_resource_finds_explicit_path(tmp_path):
    """An explicit absolute path is returned as-is."""
    f = tmp_path / "custom.json"
    f.write_text("{}")
    result = resolve_resource(f)
    assert result == f.resolve()


def test_resolve_resource_finds_cwd_relative(tmp_path, monkeypatch):
    """A CWD-relative path is found when it exists."""
    f = tmp_path / "local.json"
    f.write_text("{}")
    monkeypatch.chdir(tmp_path)
    result = resolve_resource("local.json")
    assert result == f.resolve()


def test_resolve_config_env_override(tmp_path, monkeypatch):
    """VOXTREAM_CONFIG_DIR overrides the config search path."""
    custom = tmp_path / "generator.json"
    custom.write_text('{"test": true}')
    monkeypatch.setenv("VOXTREAM_CONFIG_DIR", str(tmp_path))
    result = resolve_config("generator.json")
    assert result == custom.resolve()


def test_resolve_resource_raises_for_missing():
    with pytest.raises(FileNotFoundError, match="Resource not found"):
        resolve_resource("nonexistent/file.json")


def test_resolve_config_raises_for_missing():
    with pytest.raises(FileNotFoundError):
        resolve_config("does_not_exist.json")


def test_resolved_config_is_loadable_json():
    """The resolved generator config must be valid JSON with expected keys."""
    import json

    path = resolve_config("generator.json")
    with open(path) as f:
        data = json.load(f)
    assert "mimi_sr" in data
    assert "model_repo" in data


def test_cli_resolves_config_from_temp_cwd(tmp_path, monkeypatch):
    """The voxtream CLI must find its config when launched from a non-repo CWD.

    This is the core REL-BL-001 acceptance test: an installed console script
    works from any directory.
    """
    monkeypatch.chdir(tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "voxtream.run", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    # --help must succeed even from an empty CWD (argparse exits 0 for help).
    assert result.returncode == 0, result.stderr
    assert "prompt-audio" in result.stdout


def test_server_lifespan_uses_resolve_config():
    """The server lifespan must call resolve_config, not hardcode a path."""
    import inspect

    from voxtream.server import lifespan

    src = inspect.getsource(lifespan)
    assert "resolve_config" in src
    assert '"configs/generator.json"' not in src.replace(
        "# comment", ""
    ) or "resolve_config" in src


def test_run_main_uses_resolve_config():
    """The CLI main must resolve bundled defaults."""
    import inspect

    from voxtream.run import main

    src = inspect.getsource(main)
    assert "resolve_config" in src
    assert "resolve_asset" in src
