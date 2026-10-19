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
import time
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
from voxtream.server_limits import (  # noqa: E402
    ERROR_AT_CAPACITY,
    ERROR_INTERNAL,
    IngressError,
    AdmissionController,
    RateLimiter,
    check_auth,
    check_chunk_text,
    check_init_size,
    check_origin,
    check_prompt_duration,
    check_prompt_size,
    check_total_text,
    load_auth_token,
    load_server_limits,
    new_request_id,
    public_error_payload,
)
from voxtream.server_metrics import ServerMetrics  # noqa: E402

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
    from voxtream.resources import resolve_config

    config_path = resolve_config("generator.json")
    with open(config_path) as f:
        config = SpeechGeneratorConfig(**json.load(f))
    spk_rate_config_path = resolve_config("speaking_rate.json")
    with open(spk_rate_config_path) as f:
        spk_rate_config = json.load(f)

    app.state.config = config
    app.state.prompt_root = Path(
        os.environ.get("VOXTREAM_PROMPT_ROOT", Path.cwd())
    ).resolve()
    app.state.server_limits = load_server_limits()
    logging.getLogger("voxtream").info(
        "Server limits: %s", app.state.server_limits.describe()
    )
    # SEC-BL-002: per-IP token-bucket rate limiter.
    app.state.rate_limiter = RateLimiter(
        rate_limit_per_minute=app.state.server_limits.rate_limit_per_minute
    )
    # OPS-BL-001: admission control (bounded concurrent connections).
    app.state.admission = AdmissionController(
        max_concurrent=app.state.server_limits.max_concurrent_requests
    )
    # OPS-BL-001: structured request metrics.
    app.state.metrics = ServerMetrics()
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
        # Release generator-owned resources (Mimi streaming state, prompt
        # cache, backend workers). OPS-BL-001.
        generator = getattr(app.state, "speech_generator", None)
        if generator is not None and hasattr(generator, "close"):
            try:
                generator.close()
            except Exception:
                logging.getLogger("voxtream").warning(
                    "SpeechGenerator close raised during lifespan teardown",
                    exc_info=True,
                )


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


@app.get("/health")
def health():
    """Liveness probe — the process is up and serving HTTP.

    Does not claim model readiness. Use ``/ready`` for that.
    OPS-BL-001.
    """
    return {"status": "alive"}


@app.get("/ready")
def ready():
    """Readiness probe — the model is initialized and can serve requests.

    Returns a redacted status without sensitive paths or model details.
    OPS-BL-001.
    """
    generator = getattr(app.state, "speech_generator", None)
    config = getattr(app.state, "config", None)
    initialized = generator is not None and config is not None
    # Report selected backend without exposing weights paths or internals.
    selected_backend = getattr(generator, "depth_backend_selected", None)
    requested_backend = getattr(generator, "requested_depth_backend", None)
    return {
        "ready": initialized,
        "transformer_backend": getattr(generator, "transformer_backend", None),
        "requested_depth_backend": requested_backend,
        "selected_depth_backend": selected_backend,
        "sample_rate": getattr(config, "mimi_sr", None) if config else None,
    }


@app.get("/metrics")
def metrics():
    """Structured request metrics for observability (OPS-BL-001).

    Returns lock-wait time, queue depth, cancellation count, FPL, frame
    latency, cache stats, and request outcomes. No sensitive data.
    """
    m = getattr(app.state, "metrics", None)
    if m is None:
        return {"error": "metrics not initialized"}
    snap = m.snapshot()
    # Enrich with admission-control and rate-limiter stats if available.
    admission = getattr(app.state, "admission", None)
    if admission is not None:
        snap["admission"] = admission.stats()
    rate_limiter = getattr(app.state, "rate_limiter", None)
    if rate_limiter is not None:
        snap["rate_limiter"] = rate_limiter.stats()
    return snap


@app.websocket("/voxtream")
async def synthesis(ws: WebSocket):
    # SEC-BL-002: if an auth token is configured, verify it before accepting.
    auth_token = load_auth_token()
    if auth_token is not None:
        try:
            check_auth(ws, auth_token)
        except IngressError as e:
            await ws.close(code=4401, reason="Unauthorized")
            logging.getLogger("voxtream").info(
                "WebSocket auth rejected (code=%s)", e.code
            )
            return

    # SEC-BL-002: origin policy check.
    limits = getattr(ws.app.state, "server_limits", None)
    if limits is not None:
        origin = ws.headers.get("origin")
        try:
            check_origin(origin, limits)
        except IngressError as e:
            await ws.close(code=4403, reason="Forbidden")
            logging.getLogger("voxtream").info(
                "WebSocket origin rejected (code=%s)", e.code
            )
            return

    # SEC-BL-002: per-IP rate limiting.
    rate_limiter = getattr(ws.app.state, "rate_limiter", None)
    if rate_limiter is not None and rate_limiter.enabled:
        client_ip = ws.client.host if ws.client else "unknown"
        try:
            rate_limiter.check(client_ip)
        except IngressError as e:
            await ws.close(code=4429, reason="Too Many Requests")
            logging.getLogger("voxtream").info(
                "WebSocket rate-limited (code=%s)", e.code
            )
            return

    # OPS-BL-001: admission control — reject if at capacity.
    admission = getattr(ws.app.state, "admission", None)
    if admission is not None and admission.enabled:
        try:
            admission.try_acquire()
        except IngressError as e:
            await ws.close(code=4503, reason="Server at capacity")
            logging.getLogger("voxtream").info(
                "WebSocket rejected at capacity (code=%s): %s", e.code, e.detail
            )
            return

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
    request_id = new_request_id()
    limits = getattr(ws.app.state, "server_limits", None)
    metrics = getattr(ws.app.state, "metrics", None)
    if metrics is not None:
        metrics.record_request_started()

    try:
        # --- 1) Receive INIT ---
        init_msg = await ws.receive_text()
        # Enforce init size limit before JSON parsing work.
        if limits is not None:
            check_init_size(len(init_msg.encode("utf-8")), limits)
        try:
            init = json.loads(init_msg)
        except Exception:
            await ws.send_text(
                json.dumps(public_error_payload("protocol_error", request_id))
            )
            await ws.close()
            return

        if init.get("event") != "init":
            await ws.send_text(
                json.dumps(public_error_payload("invalid_init", request_id))
            )
            await ws.close()
            return

        prompt_audio_path: Optional[str] = init.get("prompt_audio_path")
        prompt_audio_b64: Optional[str] = init.get("prompt_audio_b64")
        text_initial: Optional[str] = init.get("text")
        full_stream: bool = bool(init.get("full_stream", False))
        # Enforce total-text limit on the initial text payload.
        if limits is not None and text_initial is not None:
            check_total_text(len(text_initial), limits)
        speaking_rate_value = init.get("speaking_rate")
        if speaking_rate_value is not None:
            if not full_stream:
                await ws.send_text(
                    json.dumps(public_error_payload("invalid_init", request_id))
                )
                await ws.close()
                return
            try:
                speaking_rate_value = float(speaking_rate_value)
            except (TypeError, ValueError):
                await ws.send_text(
                    json.dumps(public_error_payload("invalid_init", request_id))
                )
                await ws.close()
                await ws.close()
                return
            if not isfinite(speaking_rate_value) or speaking_rate_value <= 0:
                await ws.send_text(
                    json.dumps(public_error_payload("invalid_init", request_id))
                )
                await ws.close()
                return

        # Optional: override sample rate (if you down/up-sample on client); we always generate at config.mimi_sr.
        sample_rate = config.mimi_sr

        # Enforce prompt-size limit before decoding base64 to disk.
        if limits is not None and prompt_audio_b64:
            check_prompt_size(len(prompt_audio_b64.encode("utf-8")), limits)

        try:
            prompt_path = _ensure_prompt_audio_file(
                prompt_audio_path,
                prompt_audio_b64,
                ws.app.state.prompt_root,
            )
        except IngressError:
            raise
        except Exception as e:
            # Log the real exception server-side; send a stable public code.
            logging.getLogger("voxtream").warning(
                "Invalid prompt audio (request_id=%s): %s", request_id, e
            )
            await ws.send_text(
                json.dumps(public_error_payload("invalid_prompt", request_id))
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
                                if limits is not None:
                                    check_chunk_text(len(msg["text"]), limits)
                                await queue.put(msg["text"])
                                continue

                            ev = payload.get("event")
                            if ev == "text":
                                chunk = payload.get("chunk", "")
                                if chunk:
                                    if limits is not None:
                                        check_chunk_text(len(chunk), limits)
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
            if metrics is not None and item[0] is not None:
                metrics.record_queue_enqueue()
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
        if admission is not None and admission.enabled:
            admission.promote_to_active()
        _lock_wait_start = time.perf_counter()
        try:
            async with ws.app.state.generation_lock:
                if metrics is not None:
                    metrics.record_lock_wait(
                        (time.perf_counter() - _lock_wait_start) * 1000.0
                    )
                    # Update cache stats from the generator's prompt cache.
                    prompt_cache = getattr(speech_generator, "_prompt_cache", None)
                    if prompt_cache is not None:
                        cs = (
                            prompt_cache.stats_snapshot()
                            if hasattr(prompt_cache, "stats_snapshot")
                            else {}
                        )
                        metrics.update_cache_stats(
                            hits=cs.get("hits", 0),
                            misses=cs.get("misses", 0),
                            evictions=cs.get("evictions", 0),
                        )
                worker = threading.Thread(target=_worker, daemon=True)
                worker.start()

                # Pump frames out; if we receive an error, send it (if socket still open) then end.
                _first_frame_sent = False
                _frame_start = time.perf_counter()
                try:
                    while True:
                        frame, err = await audio_q.get()
                        if metrics is not None:
                            metrics.record_queue_dequeue()
                        if frame is None:
                            if err:
                                # Log the real error server-side; send a stable
                                # public code, never the raw exception text.
                                logging.getLogger("voxtream").warning(
                                    "Generation worker error (request_id=%s): %s",
                                    request_id,
                                    err,
                                )
                                try:
                                    await ws.send_text(
                                        json.dumps(
                                            public_error_payload(
                                                ERROR_INTERNAL, request_id
                                            )
                                        )
                                    )
                                except Exception:
                                    pass
                            break
                        if frame.dtype != np.float32:
                            frame = frame.astype(np.float32, copy=False)
                        frame = np.ascontiguousarray(frame)
                        await ws.send_bytes(frame.tobytes())
                        if metrics is not None:
                            _now = time.perf_counter()
                            if not _first_frame_sent:
                                metrics.record_fpl((_now - _frame_start) * 1000.0)
                                _first_frame_sent = True
                                _frame_start = _now
                            else:
                                metrics.record_frame_latency(
                                    (_now - _frame_start) * 1000.0
                                )
                                _frame_start = _now
                finally:
                    cancelled.set()
                    await _cancel_task(feeder_task)
                    await _join_worker(worker)
        finally:
            # OPS-BL-001: release the admission slot.
            if admission is not None and admission.enabled:
                admission.release()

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
        if metrics is not None:
            metrics.record_request_cancelled()
        return
    except IngressError as e:
        # Configured-limit violation: log the detail, send the stable code.
        logging.getLogger("voxtream").info(
            "Ingress rejection (request_id=%s, code=%s): %s",
            request_id,
            e.code,
            e.detail,
        )
        if metrics is not None:
            metrics.record_request_errored()
        try:
            await ws.send_text(
                json.dumps(public_error_payload(e.code, request_id))
            )
            await ws.close()
        except Exception:
            pass
    except Exception as e:
        # Last-ditch: log the real exception server-side; send only a stable
        # public code + request id to the client (never raw exception text,
        # paths, or model details).
        logging.getLogger("voxtream").exception(
            "Unhandled server error (request_id=%s)", request_id
        )
        if metrics is not None:
            metrics.record_request_errored()
        try:
            await ws.send_text(
                json.dumps(public_error_payload(ERROR_INTERNAL, request_id))
            )
            await ws.close()
        except Exception:
            pass
    else:
        if metrics is not None:
            metrics.record_request_completed()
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
    from voxtream.server_limits import assert_loopback_ok, load_server_limits

    limits = load_server_limits()
    host = os.environ.get("VOXTREAM_HOST", "127.0.0.1")
    # Refuse non-loopback binding unless explicitly acknowledged (SEC-BL-002).
    try:
        assert_loopback_ok(host, limits)
    except Exception as exc:
        logging.getLogger("voxtream").error("%s", exc)
        raise SystemExit(2) from exc
    logging.getLogger("voxtream").info(
        "Server limits: %s", limits.describe()
    )
    uvicorn.run(
        app,
        host=host,
        port=_env_int("VOXTREAM_PORT", 7860),
        reload=False,
    )


if __name__ == "__main__":
    main()
