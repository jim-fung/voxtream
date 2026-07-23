"""MLX transformer backend.

MLX is optional so importing VoXtream on CUDA/Linux does not require it.
"""

from __future__ import annotations

import importlib.util

from voxtream.backends.interface import BackendCapabilities


def availability() -> BackendCapabilities:
    if importlib.util.find_spec("mlx") is None:
        return BackendCapabilities("mlx", False, "Install voxtream[apple] on Apple Silicon.")
    try:
        import mlx.core as mx

        device = mx.default_device()
        return BackendCapabilities("mlx", True, str(device))
    except Exception as exc:
        return BackendCapabilities("mlx", False, str(exc))


__all__ = ["availability"]
