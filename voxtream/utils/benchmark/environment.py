"""Detect host hardware, OS, and framework versions for benchmark reports."""

from __future__ import annotations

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
        cpu_count=__import__("os").cpu_count() or 0,
        memory_gb=round(_macos_memory_gb(), 1),
    )


def torch_version_tuple() -> tuple[int, ...]:
    """Return ``(major, minor, patch)`` of installed PyTorch."""
    try:
        import torch

        return tuple(int(x) for x in torch.__version__.split(".")[:3])
    except Exception:
        return (0, 0, 0)
