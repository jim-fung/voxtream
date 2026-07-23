import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import voxtream.run as run


def test_run_main_output_matches_reference(monkeypatch, tmp_path):
    # This fixture was recorded on CPU. Pin it instead of allowing auto-device
    # selection to choose MPS on Apple Silicon.
    device_name = "cpu"
    fixture_name = "reference_frames_cpu.npy"
    fixture_path = REPO_ROOT / "assets" / "test" / fixture_name
    config_path = REPO_ROOT / "configs" / "generator.json"

    # The checked-in waveform was produced with the upstream Torch 2.4 CPU
    # stack. Sampling kernels changed in later Torch releases, so a bitwise
    # audio oracle is only meaningful on that provenance. Backend-level MLX
    # parity is validated separately from this historical fixture.
    if torch.__version__.split("+", 1)[0] != "2.4.1":
        pytest.skip("reference_frames_cpu.npy requires Torch 2.4.1")

    if not fixture_path.exists():
        raise FileNotFoundError(
            f"Missing regression fixture: {fixture_path}. "
            f"Generate it on a {device_name.upper()} device using the run.py "
            "regression invocation."
        )

    expected_audio = np.load(fixture_path)
    with config_path.open() as f:
        config = json.load(f)

    captured_write = {}

    class FakeSoundFile:
        """Capture float frames written incrementally by run.main()."""

        def __init__(self, path, mode, samplerate, channels, subtype):
            captured_write["path"] = str(path)
            captured_write["samplerate"] = samplerate
            captured_write["frames"] = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            captured_write["data"] = np.concatenate(captured_write["frames"])
            return False

        def write(self, frame):
            captured_write["frames"].append(np.asarray(frame))

    monkeypatch.setattr(run.sf, "SoundFile", FakeSoundFile)
    monkeypatch.setenv("VOXTREAM_DEVICE", device_name)

    output_path = tmp_path / "voxtream_run_ref.wav"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "voxtream",
            "-c",
            str(config_path),
            "-pa",
            str(REPO_ROOT / "assets" / "test" / "english_male.wav"),
            "-t",
            "reference text",
            "-o",
            str(output_path),
            "--prompt-enhancement",
        ],
    )

    run.main()

    assert captured_write["path"] == str(output_path)
    assert captured_write["data"].shape == expected_audio.shape
    np.testing.assert_allclose(
        captured_write["data"], expected_audio, rtol=1e-5, atol=1e-6
    )
    assert captured_write["samplerate"] == config["mimi_sr"]
