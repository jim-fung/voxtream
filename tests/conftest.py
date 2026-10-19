"""Pytest configuration: register custom capability markers (REL-BL-002).

Markers allow CI to select portable tests without model/hardware/network
dependencies. See docs/benchmark-terminology.md for the full tag table.
"""

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "unit: pure unit test with no model/network/hardware dependency",
    )
    config.addinivalue_line(
        "markers",
        "server: requires FastAPI/TestClient but no real model",
    )
    config.addinivalue_line(
        "markers",
        "package: packaging/metadata/build test",
    )
    config.addinivalue_line(
        "markers",
        "model: requires a downloaded model checkpoint",
    )
    config.addinivalue_line(
        "markers",
        "cuda: requires a CUDA GPU",
    )
    config.addinivalue_line(
        "markers",
        "mps: requires Apple Silicon MPS",
    )
    config.addinivalue_line(
        "markers",
        "mlx: requires MLX (Apple Silicon)",
    )
    config.addinivalue_line(
        "markers",
        "ane: requires live ANE budget (manual authorization only)",
    )
    config.addinivalue_line(
        "markers",
        "network: requires network access",
    )
    config.addinivalue_line(
        "markers",
        "slow: long-running test (nightly lane only)",
    )
