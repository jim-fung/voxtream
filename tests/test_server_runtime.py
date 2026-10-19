"""Server lifecycle and WebSocket regression tests without loading models."""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


pytestmark = pytest.mark.server
from fastapi.testclient import TestClient

import voxtream.server as server


class FakeSpeechGenerator:
    instances = []
    active = 0
    max_active = 0
    active_lock = threading.Lock()

    def __init__(self, config, spk_rate_config, **kwargs):
        self.calls = []
        self.closed = threading.Event()
        self.__class__.instances.append(self)

    def generate_stream(self, *, prompt_audio_path, text, speaking_rate=None):
        call = {
            "prompt": prompt_audio_path,
            "text": None,
            "speaking_rate": next(speaking_rate) if speaking_rate is not None else None,
        }
        self.calls.append(call)
        try:
            with self.active_lock:
                self.__class__.active += 1
                self.__class__.max_active = max(
                    self.__class__.max_active, self.__class__.active
                )
            call["text"] = text if isinstance(text, str) else next(text)
            time.sleep(0.05)
            yield np.ones(32, dtype=np.float32), 0.001
        finally:
            with self.active_lock:
                self.__class__.active -= 1
            self.closed.set()


@pytest.fixture
def server_client(monkeypatch):
    FakeSpeechGenerator.instances.clear()
    FakeSpeechGenerator.active = 0
    FakeSpeechGenerator.max_active = 0
    monkeypatch.setattr(server, "SpeechGenerator", FakeSpeechGenerator)
    monkeypatch.setenv("VOXTREAM_PROMPT_ROOT", str(Path.cwd()))
    with TestClient(server.app) as client:
        yield client


def test_health_endpoint_reports_alive(server_client):
    """OPS-BL-001: /health is a liveness probe that always succeeds."""
    response = server_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "alive"


def test_ready_endpoint_reports_initialized(server_client):
    """OPS-BL-001: /ready reports model initialization without sensitive paths."""
    response = server_client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is True
    assert "sample_rate" in data
    # No sensitive paths or model details exposed.
    assert ".bin" not in json.dumps(data)
    assert "weights" not in json.dumps(data).lower()


def test_streaming_websocket_yields_audio_before_eot_works(server_client):
    with server_client.websocket_connect("/voxtream") as ws:
        ws.send_json(
            {
                "event": "init",
                "prompt_audio_path": "assets/audio/english_male.wav",
                "full_stream": True,
                "speaking_rate": 3.5,
            }
        )
        assert ws.receive_json()["type"] == "config"
        ws.send_json({"event": "text", "chunk": "hello "})

        # The worker consumes one chunk and emits audio without waiting for EOT.
        assert isinstance(ws.receive_bytes(), bytes)
        assert FakeSpeechGenerator.instances[0].calls[0]["text"] == "hello "
        assert FakeSpeechGenerator.instances[0].calls[0]["speaking_rate"] == 3.5
        assert ws.receive_json()["type"] == "eos"


def test_prompt_path_is_confined_to_root(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    audio = root / "voice.wav"
    audio.write_bytes(b"wav")
    assert server._ensure_prompt_audio_file("voice.wav", None, root) == audio
    with pytest.raises(ValueError, match="must be within"):
        server._ensure_prompt_audio_file("../secret.wav", None, root)


def test_join_worker_does_not_block_event_loop():
    finished = threading.Event()

    def work():
        time.sleep(0.1)
        finished.set()

    worker = threading.Thread(target=work)
    worker.start()

    async def exercise():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while not finished.is_set():
                ticks += 1
                await asyncio.sleep(0.005)

        await asyncio.gather(server._join_worker(worker), ticker())
        return ticks

    assert asyncio.run(exercise()) > 1


def test_full_audio_queue_put_aborts_on_cancellation():
    async def exercise():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue(maxsize=1)
        await queue.put("occupied")
        cancelled = threading.Event()
        result = {}

        def producer():
            result["put"] = server._put_from_thread(
                queue, "blocked", loop, cancelled
            )

        worker = threading.Thread(target=producer)
        worker.start()
        await asyncio.sleep(0.15)
        cancelled.set()
        await server._join_worker(worker)
        return result["put"]

    assert asyncio.run(exercise()) is False


def test_invalid_speaking_rate_returns_error(server_client):
    with server_client.websocket_connect("/voxtream") as ws:
        ws.send_text(
            json.dumps(
                {
                    "event": "init",
                    "prompt_audio_path": "assets/audio/english_male.wav",
                    "text": "hello",
                    "full_stream": True,
                    "speaking_rate": float("nan"),
                }
            )
        )
        response = ws.receive_json()
        assert response["type"] == "error"
        # SEC-BL-002: stable public code + request_id; no raw exception text.
        assert response["code"] == "invalid_init"
        assert "request_id" in response


def test_speaking_rate_requires_full_stream(server_client):
    with server_client.websocket_connect("/voxtream") as ws:
        ws.send_json(
            {
                "event": "init",
                "prompt_audio_path": "assets/audio/english_male.wav",
                "text": "hello",
                "speaking_rate": 4.0,
            }
        )
        response = ws.receive_json()
        assert response["type"] == "error"
        # SEC-BL-002: stable public code; raw "full_stream=true" text is not sent.
        assert response["code"] == "invalid_init"
        assert "request_id" in response


def test_metrics_endpoint_returns_snapshot(server_client):
    """OPS-BL-001: /metrics returns structured metrics."""
    response = server_client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "requests" in data
    assert "lock_wait_ms" in data
    assert "fpl_ms" in data
    assert "frame_latency_ms" in data
    assert "queue" in data
    assert "cache" in data


def test_metrics_endpoint_tracks_request(server_client):
    """OPS-BL-001: after a WebSocket request, /metrics counters increment."""
    with server_client.websocket_connect("/voxtream") as ws:
        ws.send_json(
            {
                "event": "init",
                "prompt_audio_path": "assets/audio/english_male.wav",
                "text": "test metrics",
            }
        )
        assert ws.receive_json()["type"] == "config"
        assert isinstance(ws.receive_bytes(), bytes)
        assert ws.receive_json()["type"] == "eos"

    response = server_client.get("/metrics")
    data = response.json()
    assert data["requests"]["started"] >= 1
    assert data["requests"]["completed"] >= 1
    assert data["fpl_ms"]["count"] >= 1


def test_concurrent_websockets_are_serialized_works(server_client):
    def request(text):
        with server_client.websocket_connect("/voxtream") as ws:
            ws.send_json(
                {
                    "event": "init",
                    "prompt_audio_path": "assets/audio/english_male.wav",
                    "text": text,
                }
            )
            assert ws.receive_json()["type"] == "config"
            assert isinstance(ws.receive_bytes(), bytes)
            assert ws.receive_json()["type"] == "eos"

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(request, ["first", "second"]))
    assert FakeSpeechGenerator.max_active == 1
