import pytest

from voxtream.utils.generator.helpers import select_device


def test_select_device_auto_prefers_cpu_when_no_accelerator(monkeypatch):
    monkeypatch.delenv("VOXTREAM_DEVICE", raising=False)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)

    assert select_device() == "cpu"


def test_select_device_auto_prefers_mps_when_cuda_unavailable(monkeypatch):
    monkeypatch.delenv("VOXTREAM_DEVICE", raising=False)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)

    assert select_device() == "mps"


def test_select_device_auto_prefers_cuda_over_mps(monkeypatch):
    monkeypatch.delenv("VOXTREAM_DEVICE", raising=False)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)

    assert select_device() == "cuda"


def test_select_device_uses_environment_override(monkeypatch):
    monkeypatch.setenv("VOXTREAM_DEVICE", "cpu")

    assert select_device() == "cpu"


def test_select_device_rejects_invalid_device():
    with pytest.raises(ValueError, match="Unsupported device"):
        select_device("neural-engine")


def test_select_device_rejects_unavailable_mps(monkeypatch):
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)

    with pytest.raises(ValueError, match="MPS device requested"):
        select_device("mps")
