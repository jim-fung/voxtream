"""Detect host hardware, OS, and framework versions for benchmark reports."""

from __future__ import annotations

import os
import platform
import subprocess
import sys

from voxtream.utils.benchmark.schema import EnvironmentInfo


def _macos_chip() -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        return (
            subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except Exception:
        return None


def _macos_memory_gb() -> float:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True
            ).strip()
            return int(out) / (1024**3)
        except Exception:
            pass
    elif platform.system() == "Linux":
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) / (1024 * 1024)
        except Exception:
            pass
    return 0.0


def _macos_build() -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        return (
            subprocess.check_output(
                ["sw_vers", "-buildVersion"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except Exception:
        return None


def _kernel_version() -> str | None:
    try:
        return subprocess.check_output(
            ["uname", "-r"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _mlx_version() -> str | None:
    try:
        import mlx

        return getattr(mlx, "__version__", "unknown")
    except Exception:
        return None


def _power_mode() -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(
            ["pmset", "-g"], text=True, stderr=subprocess.DEVNULL
        )
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("lowpowermode"):
                return "lowpower" if "1" in line else "normal"
        return "normal"
    except Exception:
        return None


_THERMAL_PREFIX = "thermal_pressure_"


def _thermal_state() -> str | None:
    """Read the current thermal pressure level on macOS.

    Uses ``sysctl`` on Sequoia+ or the ``_thermal_pressure_*`` keys.
    """
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(
            ["sysctl", "-a"], text=True, stderr=subprocess.DEVNULL
        )
        for line in out.splitlines():
            if ":" not in line:
                continue
            key, val = (part.strip() for part in line.split(":", 1))
            if key.startswith(_THERMAL_PREFIX):
                mapping = {
                    "0": "nominal",
                    "1": "light",
                    "2": "moderate",
                    "3": "heavy",
                    "4": "critical",
                }
                return mapping.get(val.strip(), val.strip() or None)
        return None
    except Exception:
        return None


_PRIVATE_FRAMEWORKS = [
    "ANECompiler",
    "AppleNeuralEngine",
    "CoreAnalytics",
    "IOSurface",
]


def _detect_private_frameworks() -> list[str] | None:
    """Probe for the presence of private frameworks relevant to Orion."""
    if platform.system() != "Darwin":
        return None
    found: list[str] = []
    for fw in _PRIVATE_FRAMEWORKS:
        for root in (
            "/System/Library/PrivateFrameworks",
            "/System/Library/Frameworks",
        ):
            if os.path.isdir(f"{root}/{fw}.framework"):
                found.append(fw)
                break
    return found


def detect_environment() -> EnvironmentInfo:
    """Build an :class:`EnvironmentInfo` snapshot of the current host.

    The ``torch_version`` field is populated from a lazy import so this
    module can be imported (for schema access) in environments without
    PyTorch installed.
    """
    try:
        import torch

        torch_version = torch.__version__
    except Exception:
        torch_version = "not-installed"

    macos_version: str | None = None
    if platform.system() == "Darwin":
        try:
            macos_version = platform.mac_ver()[0]
        except Exception:
            pass

    return EnvironmentInfo(
        python_version=platform.python_version(),
        torch_version=torch_version,
        platform=platform.system(),
        machine=platform.machine(),
        processor=platform.processor() or "unknown",
        macos_version=macos_version,
        chip=_macos_chip(),
        cpu_count=os.cpu_count() or 0,
        memory_gb=round(_macos_memory_gb(), 1),
        macos_build=_macos_build(),
        kernel_version=_kernel_version(),
        mlx_version=_mlx_version(),
        power_mode=_power_mode(),
        thermal_state=_thermal_state(),
        private_frameworks=_detect_private_frameworks(),
    )


def torch_version_tuple() -> tuple[int, ...]:
    """Return ``(major, minor, patch)`` of installed PyTorch."""
    try:
        import torch

        return tuple(int(x) for x in torch.__version__.split(".")[:3])
    except Exception:
        return (0, 0, 0)
