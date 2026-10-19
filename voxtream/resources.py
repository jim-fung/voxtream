"""Resource resolution for bundled configs and assets.

REL-BL-001: installed console scripts must work from any current working
directory. Previously defaults like ``"configs/generator.json"`` were resolved
relative to CWD, which only works inside a repository checkout.

Resolution order
----------------
1. If an explicit path exists as given (CWD-relative or absolute), use it.
2. Otherwise look up the resource inside the installed ``voxtream`` package
   data (``voxtream/configs/...``, ``voxtream/assets/...``).
3. Finally fall back to the repository-layout path relative to the package
   root (develop/editable installs).

This keeps backward compatibility for existing checkout users while making
installed wheels work from any directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

try:
    from importlib import resources as importlib_resources
except ImportError:  # pragma: no cover - Python < 3.9
    import importlib_resources  # type: ignore[no-redef]


def _package_root() -> Path:
    """Return the directory containing the ``voxtream`` package."""
    return Path(__file__).resolve().parent


def resolve_resource(path: Union[str, Path]) -> Path:
    """Resolve a config/asset path to an existing filesystem Path.

    Tries the given path, then package-data, then repository-layout.
    Raises :class:`FileNotFoundError` if nothing is found.
    """
    p = Path(path)

    # 1. Explicit path (absolute or CWD-relative) — backward compatible.
    if p.exists():
        return p.resolve()

    # 2. Package data inside the installed wheel (voxtream/configs/...).
    package_candidate = _package_root() / p
    if package_candidate.exists():
        return package_candidate.resolve()

    # 3. Repository layout for editable/develop installs (configs/ at repo root).
    repo_candidate = _package_root().parent / p
    if repo_candidate.exists():
        return repo_candidate.resolve()

    # 4. importlib.resources traversal for Traversable-backed installs.
    parts = p.parts
    if parts:
        try:
            traversable = importlib_resources.files("voxtream")
            for part in parts:
                traversable = traversable / part
            if traversable.is_file():
                # Materialize to a real path for APIs that need filesystem access.
                with importlib_resources.as_file(traversable) as materialized:
                    return Path(materialized).resolve()
        except (ModuleNotFoundError, AttributeError, OSError):
            pass

    raise FileNotFoundError(
        f"Resource not found: {path!r}. Searched CWD, package data, and "
        f"repository layout. Set an explicit path or install with package data."
    )


def resolve_config(name: str) -> Path:
    """Resolve a config file by name (e.g. ``generator.json``).

    Checks ``configs/<name>`` in all search locations, plus env overrides
    ``VOXTREAM_CONFIG_DIR`` for the generator config.
    """
    # Allow explicit env override for the generator config.
    env_dir = os.environ.get("VOXTREAM_CONFIG_DIR")
    if env_dir:
        candidate = Path(env_dir) / name
        if candidate.exists():
            return candidate.resolve()
    return resolve_resource(Path("configs") / name)


def resolve_asset(name: str) -> Path:
    """Resolve an asset file by relative path (e.g. ``audio/english_male.wav``)."""
    return resolve_resource(Path("assets") / name)
