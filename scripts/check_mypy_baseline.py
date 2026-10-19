#!/usr/bin/env python3
"""Check that no new broad mypy suppressions have been added.

REL-BL-002: this script enforces that the set of disabled mypy error codes
in pyproject.toml does not grow without review. It compares against a frozen
baseline; if someone adds a new code, CI fails until the baseline is updated
with justification.

Usage:
    python scripts/check_mypy_baseline.py [--update]

    --update: write the current disabled-error-code list to the baseline file
              (use after intentional, reviewed changes).
"""

from __future__ import annotations

import pathlib
import sys

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = pathlib.Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
BASELINE_FILE = ROOT / "scripts" / "mypy_disabled_baseline.txt"
COMMENT = """\
# Frozen baseline of disabled mypy error codes (REL-BL-002).
# Do NOT add codes here without review. To update after an intentional
# change, run: python scripts/check_mypy_baseline.py --update
"""


def get_current_disabled() -> list[str]:
    """Read the current disabled-error-code list from pyproject.toml."""
    with PYPROJECT.open("rb") as f:
        data = tomllib.load(f)
    return list(data["tool"]["mypy"]["disable_error_code"])


def get_baseline() -> list[str]:
    """Read the frozen baseline list."""
    if not BASELINE_FILE.exists():
        return []
    lines = BASELINE_FILE.read_text().splitlines()
    return sorted(
        line.strip() for line in lines if line.strip() and not line.startswith("#")
    )


def update_baseline() -> None:
    """Write the current disabled list to the baseline file."""
    current = sorted(get_current_disabled())
    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_FILE.write_text(COMMENT + "\n".join(current) + "\n")
    print(f"Baseline updated with {len(current)} codes: {BASELINE_FILE}")


def main() -> int:
    if "--update" in sys.argv:
        update_baseline()
        return 0

    current = sorted(get_current_disabled())
    baseline = get_baseline()

    if not baseline:
        # First run: create the baseline.
        print("No baseline found. Creating one with the current codes.")
        update_baseline()
        return 0

    new_codes = sorted(set(current) - set(baseline))
    removed_codes = sorted(set(baseline) - set(current))

    if new_codes:
        print("ERROR: New mypy suppressions detected without baseline update:")
        for code in new_codes:
            print(f"  + {code}")
        print()
        print("These suppressions were added to pyproject.toml but are not in")
        print("the frozen baseline. If this is intentional and reviewed, update")
        print("the baseline by running:")
        print("  python scripts/check_mypy_baseline.py --update")
        print("Otherwise, remove the new suppressions and fix the type errors.")
        return 1

    if removed_codes:
        print("Good: mypy suppressions were removed (strictness improved):")
        for code in removed_codes:
            print(f"  - {code}")
        print("Run 'python scripts/check_mypy_baseline.py --update' to record this.")
        # Don't fail on removals — that's an improvement.

    print(f"OK: {len(current)} disabled codes match the baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
