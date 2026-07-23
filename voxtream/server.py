#!/usr/bin/env python3
"""
A tiny WebSocket TTS server for VoXtream.

Protocol (very simple):

Client connects to ws://HOST:PORT/voxtream and first sends a JSON text frame:

{
  "event": "init",
  // Either provide a path on the server or a base64-encoded wav/ogg data string:
  "prompt_audio_path": "/path/to/prompt.wav",        // optional if prompt_audio_b64 given
  "prompt_audio_b64": "data:audio/wav;base64,...",   // optional if prompt_audio_path given
  // Provide text *either* as a single string:
  "text": "Hello world, streaming back now!",
  // Or stream text afterwards using {"event":"text","chunk":"..."} messages.
  // Optional knobs:
  "sample_rate": null,      // if null, use config.mimi_sr
  "full_stream": true,      // when true, we'll treat following "text" events as streaming input
  "speaking_rate": 4.0      // optional fixed syllables/sec rate for full streaming
}

Then, if full_stream=true and no "text" field was provided in init:
- send any number of JSON text frames: {"event":"text","chunk":"next words..."}
- when done, send {"event":"eot"} (end of text)

Server responses:
- First a JSON text frame with synthesis config:
  {"type":"config","sample_rate":24000,"dtype":"float32","channels":1}

- Then many binary frames, each = one audio frame (float32 PCM, mono, little-endian).
  You can play them as they arrive.

- Final JSON text frame:
  {"type":"eos"}

The server binds to localhost by default. Set VOXTREAM_HOST explicitly when
placing it behind an authenticated/TLS reverse proxy. Filesystem prompt paths
are confined to VOXTREAM_PROMPT_ROOT (the current directory by default).
"""

import asyncio
import base64
import concurrent.futures
import json
import logging
import os
import re
import tempfile
import threading
from contextlib import asynccontextmanager, suppress
from itertools import repeat
from math import isfinite
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig  # type: ignore
from voxtream.utils.generator import set_seed  # type: ignore
from voxtream.utils.generator.text import TEXT_NOT_READY  # type: ignore

# ---------- Helpers ----------

DATA_URL_RE = re.compile(r"^data:.*?;base64,(.*)$", re.IGNORECASE)


def _b64_to_bytes(s: str) -> bytes:
    m = DATA_URL_RE.match(s)
    payload = m.group(1) if m else s
    return base64.b64decode(payload)


def _ensure_prompt_audio_file(
    prompt_audio_path: Optional[str],
    prompt_audio_b64: Optional[str],
    prompt_root: Optional[Path] = None,
) -> Path:
    """
    Returns a filesystem Path to the prompt audio.
    If base64 is provided, writes a temp file with the decoded bytes (wav/ogg input supported by voxtream).
    """
    if prompt_audio_path:
        root = (prompt_root or Path.cwd()).resolve()
        path = Path(prompt_audio_path)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Prompt path must be within {root}")
        if not path.is_file():
            raise ValueError(f"Prompt audio does not exist: {path}")
        return path
    if not prompt_audio_b64:
        raise ValueError(
            "Either 'prompt_audio_path' or 'prompt_audio_b64' must be provided."
        )
    raw = _b64_to_bytes(prompt_audio_b64)
    # Write as-is; VoXtream reads by extension, so try to infer (default to .wav)
    suffix = ".wav"
    if prompt_audio_b64.lower().startswith("data:audio/ogg"):
        suffix = ".ogg"
    fd, tmp = tempfile.mkstemp(prefix="voxtream_prompt_", suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    return Path(tmp)


def get_generator_from_state(
    app: FastAPI,
) -> tuple[SpeechGenerator, SpeechGeneratorConfig]:
    try:
        return app.state.speech_generator, app.state.config
    except AttributeError as err:
        raise HTTPException(
            status_code=503, detail="Model is initializing, try again"
        ) from err


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logging.getLogger("voxtream").warning("Invalid %s=%r; using %d", name, raw, default)
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


async def _cancel_task(task: Optional[asyncio.Task]) -> None:
    if task is None or task.done():
        return
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


async def _join_worker(worker: Optional[threading.Thread], timeout: float = 5.0) -> None:
    """Join a generation worker without blocking the asyncio event loop."""
    if worker is not None and worker.is_alive():
        await asyncio.to_thread(worker.join, timeout)
        if worker.is_alive():
            logging.getLogger("voxtream").warning(
                "Generation worker did not stop within %.1fs; retaining the "
                "request lock until it exits",
                timeout,
            )
            await asyncio.to_thread(worker.join)


def _put_from_thread(
    queue: asyncio.Queue,
    item,
    loop: asyncio.AbstractEventLoop,
    cancelled: threading.Event,
) -> bool:
    """Put onto an asyncio queue from a worker, aborting on cancellation."""
    future = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
    while True:
        try:
            future.result(timeout=0.1)
            return True
        except concurrent.futures.TimeoutError:
            if cancelled.is_set():
                future.cancel()
                return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    set_seed()
    config_path = "configs/generator.json"
    with open(config_path) as f:
        config = SpeechGeneratorConfig(**json.load(f))
    spk_rate_config_path = "configs/speaking_rate.json"
    with open(spk_rate_config_path) as f:
        spk_rate_config = json.load(f)

    app.state.config = config
    app.state.prompt_root = Path(
        os.environ.get("VOXTREAM_PROMPT_ROOT", Path.cwd())
    ).resolve()
    # One request at a time: transformer KV caches, sink state, and Mimi
    # streaming state are mutable and shared by the singleton generator.
    app.state.generation_lock = asyncio.Lock()
    app.state.speech_generator = SpeechGenerator(
        config,
        spk_rate_config,
        compile=_env_bool("VOXTREAM_COMPILE"),
        device=os.environ.get("VOXTREAM_DEVICE") or None,
        transformer_backend=os.environ.get("VOXTREAM_TRANSFORMER_BACKEND", "torch"),
        quantize=_env_int("VOXTREAM_QUANTIZE", 0),
        quantize_bits=_env_int("VOXTREAM_QUANTIZE_BITS", 8),
    )

    try:
        yield
    finally:
        # optional: add teardown if SpeechGenerator exposes one
        pass


class _QueueIterator(Iterator[str]):
    """
    Iterator backed by an asyncio.Queue, to be consumed from a non-async thread.
    We capture the main asyncio loop and use run_coroutine_threadsafe(q.get()).
    Putting None into the queue signals StopIteration.

    ``next_nowait()`` lets the generator drain only chunks that are already
    buffered, so audio can start while text is still arriving instead of
    blocking until end-of-text.
    """

    def __init__(
        self, q: "asyncio.Queue[Optional[str]]", loop: asyncio.AbstractEventLoop
    ):
        self._q = q
        self._loop = loop

    def __iter__(self):
        return self

    def __next__(self) -> str:
        item = asyncio.run_coroutine_threadsafe(self._q.get(), self._loop).result()
        if item is None:
            raise StopIteration
        return item

    def next_nowait(self) -> str:
        async def _try_get():
            try:
                return self._q.get_nowait()
            except asyncio.QueueEmpty:
                return TEXT_NOT_READY

        item = asyncio.run_coroutine_threadsafe(_try_get(), self._loop).result()
        if item is None:
            raise StopIteration
        return item


# ---------- App setup ----------

app = FastAPI(title="VoXtream WebSocket TTS", lifespan=lifespan)


@app.get("/")
def index():
    return HTMLResponse(
        """
        <html>
          <body>
            <h2>VoXtream WebSocket is running.</h2>
            <p>Connect a client to <code>/voxtream</code> and follow the protocol in server.py docstring.</p>
          </body>
        </html>
        """
    )


@app.websocket("/voxtream")
async def synthesis(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_running_loop()  # <— capture once here

    try:
        speech_generator, config = get_generator_from_state(ws.app)
    except AttributeError:
        # App is not fully started (rare) or shutting down
        await ws.close(code=1013, reason="Service unavailable, initializing")
        return

    prompt_path: Optional[Path] = None
    prompt_audio_path: Optional[str] = None
    prompt_audio_b64: Optional[str] = None
    feeder_task: Optional[asyncio.Task] = None
    worker: Optional[threading.Thread] = None
    cancelled = threading.Event()

    try:
        # --- 1) Receive INIT ---
        init_msg = await ws.receive_text()
        try:
            init = json.loads(init_msg)
        except Exception:
            await ws.send_text(
                json.dumps(
                    {"type": "error", "message": "First message must be JSON init."}
                )
            )
            await ws.close()
            return

        if init.get("event") != "init":
            await ws.send_text(
                json.dumps(
                    {
                        "type": "error",
                        "message": "First message must be {'event':'init',...}.",
                    }
                )
            )
            await ws.close()
            return

        prompt_audio_path: Optional[str] = init.get("prompt_audio_path")
        prompt_audio_b64: Optional[str] = init.get("prompt_audio_b64")
        text_initial: Optional[str] = init.get("text")
        full_stream: bool = bool(init.get("full_stream", False))
        speaking_rate_value = init.get("speaking_rate")
        if speaking_rate_value is not None:
            if not full_stream:
                raise ValueError("speaking_rate requires full_stream=true")
            try:
                speaking_rate_value = float(speaking_rate_value)
            except (TypeError, ValueError) as exc:
                raise ValueError("speaking_rate must be a finite positive number") from exc
            if not isfinite(speaking_rate_value) or speaking_rate_value <= 0:
                raise ValueError("speaking_rate must be a finite positive number")

        # Optional: override sample rate (if you down/up-sample on client); we always generate at config.mimi_sr.
        sample_rate = config.mimi_sr

        try:
            prompt_path = _ensure_prompt_audio_file(
                prompt_audio_path,
                prompt_audio_b64,
                ws.app.state.prompt_root,
            )
        except Exception as e:
            await ws.send_text(
                json.dumps({"type": "error", "message": f"Invalid prompt audio: {e}"})
            )
            await ws.close()
            return

        # Tell client what to expect (mono, float32, PCM)
        await ws.send_text(
            json.dumps(
                {
                    "type": "config",
                    "sample_rate": sample_rate,
                    "dtype": "float32",
                    "channels": 1,
                }
            )
        )

        # --- 2) Prepare text source (string OR generator) ---
        # If full_stream, we build an iterator fed by subsequent websocket messages.
        text_source: str | Iterator[str]
        # --- Prepare text source ---
        if full_stream:
            queue: "asyncio.Queue[Optional[str]]" = asyncio.Queue()

            async def recv_text_chunks():
                try:
                    if text_initial:
                        await queue.put(text_initial)
                    while True:
                        msg = await ws.receive()
                        if msg["type"] == "websocket.disconnect":
                            break
                        if "text" in msg:
                            try:
                                payload = json.loads(msg["text"])
                            except json.JSONDecodeError:
                                # treat raw text as a chunk
                                await queue.put(msg["text"])
                                continue

                            ev = payload.get("event")
                            if ev == "text":
                                chunk = payload.get("chunk", "")
                                if chunk:
                                    await queue.put(chunk)
                            elif ev == "eot":
                                break
                        # ignore binary
                finally:
                    await queue.put(None)  # signal end-of-text

            feeder_task = asyncio.create_task(recv_text_chunks())
            text_source = _QueueIterator(queue, loop)  # <— pass loop in
        else:
            text_source = text_initial or ""

        # --- Streaming out audio ---
        audio_q: "asyncio.Queue[tuple[Optional[np.ndarray], Optional[str]]]" = (
            asyncio.Queue(maxsize=8)
        )
        def _put(item) -> bool:
            """Enqueue from the worker thread; bail out if cancelled."""
            return _put_from_thread(audio_q, item, loop, cancelled)

        def _worker():
            err: Optional[str] = None
            try:
                stream = speech_generator.generate_stream(
                    prompt_audio_path=prompt_path,
                    text=text_source,
                    speaking_rate=(
                        repeat(speaking_rate_value)
                        if speaking_rate_value is not None
                        else None
                    ),
                )
                for audio_frame, _meta in stream:
                    if cancelled.is_set():
                        stream.close()
                        break
                    if not _put((audio_frame, None)):
                        stream.close()
                        break
            except Exception as e:
                err = str(e)
            finally:
                # Best-effort poison pill; never block forever on a full queue.
                _put((None, err))

        # Serialize requests: the singleton generator holds mutable KV,
        # sink-attention, and codec streaming state.
        async with ws.app.state.generation_lock:
            worker = threading.Thread(target=_worker, daemon=True)
            worker.start()

            # Pump frames out; if we receive an error, send it (if socket still open) then end.
            try:
                while True:
                    frame, err = await audio_q.get()
                    if frame is None:
                        if err:
                            # best-effort error message; ignore if already closed remotely
                            try:
                                await ws.send_text(
                                    json.dumps({"type": "error", "message": err})
                                )
                            except Exception:
                                pass
                        break
                    if frame.dtype != np.float32:
                        frame = frame.astype(np.float32, copy=False)
                    frame = np.ascontiguousarray(frame)
                    await ws.send_bytes(frame.tobytes())
            finally:
                cancelled.set()
                await _cancel_task(feeder_task)
                await _join_worker(worker)

        # graceful end
        try:
            await ws.send_text(json.dumps({"type": "eos"}))
        except Exception:
            pass
        try:
            await ws.close()
        except Exception:
            pass

    except WebSocketDisconnect:
        return
    except Exception as e:
        # Last-ditch: only if still open
        try:
            await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
            await ws.close()
        except Exception:
            pass
    finally:
        cancelled.set()
        await _cancel_task(feeder_task)
        await _join_worker(worker)
        # Remove temporary prompt uploads created for this request.
        if prompt_path is not None and prompt_audio_b64 and not prompt_audio_path:
            try:
                prompt_path.unlink(missing_ok=True)
            except Exception:
                logging.getLogger("voxtream").warning(
                    "Failed to remove temp prompt %s", prompt_path
                )


def main():
    uvicorn.run(
        app,
        host=os.environ.get("VOXTREAM_HOST", "127.0.0.1"),
        port=_env_int("VOXTREAM_PORT", 7860),
        reload=False,
    )


if __name__ == "__main__":
    main()
