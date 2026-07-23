"""Content-addressed provenance helpers for reproducible backend experiments."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(root: Path | str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=Path(root)
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_is_dirty(root: Path | str) -> bool | None:
    """Return whether tracked or untracked repository content has changed.

    Ignored caches are intentionally excluded. Required ignored assets must be
    recorded explicitly with :func:`artifact_record`; treating every local
    virtualenv or test cache as source state makes every run permanently dirty.
    """
    try:
        return bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
                cwd=Path(root),
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return None


def artifact_record(path: Path | str | None) -> dict | None:
    if path is None:
        return None
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {"path": str(resolved), "sha256": sha256_file(resolved)}
