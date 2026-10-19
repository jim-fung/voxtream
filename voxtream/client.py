"""VoXtream WebSocket client with jitter-buffered playback.

The receive loop pushes audio frames into a :class:`PlaybackBuffer`
while a ``sounddevice`` OutputStream callback pulls fixed-size blocks
from it.  This decouples frame arrival from playback cadence and
absorbs network/generation jitter.

Telemetry (underruns, overflow, peak buffer depth) is printed after
playback completes.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

import websockets

from voxtream.playback import PlaybackBuffer, PlaybackTelemetry


def _playback_callback(buffer: PlaybackBuffer):
    """Build a sounddevice callback that pulls from the buffer."""

    def _callback(outdata: np.ndarray, frames: int, _time_info, _status):
        outdata[:, 0] = buffer.pull(frames)

    return _callback


async def _receive_loop(ws, buffer: PlaybackBuffer) -> None:
    """Receive audio frames and control messages, push to buffer."""
    while True:
        msg = await ws.recv()
        if isinstance(msg, bytes):
            buffer.push(np.frombuffer(msg, dtype=np.float32))
        else:
            data = json.loads(msg)
            msg_type = data.get("type")
            if msg_type == "eos":
                buffer.signal_eos()
                return
            elif msg_type == "error":
                print(f"Server error: {data.get('message', '?')}", file=sys.stderr)
                buffer.signal_eos()
                return


async def _wait_drained(buffer: PlaybackBuffer, timeout_s: float = 60.0) -> None:
    """Wait until the buffer is fully drained after EOS."""
    deadline = time.perf_counter() + timeout_s
    while not buffer.drained:
        await asyncio.sleep(0.01)
        if time.perf_counter() > deadline:
            break


async def synthesize_and_play(
    uri: str,
    prompt_audio_path: str | None = None,
    prompt_audio_b64: str | None = None,
    text: str | None = None,
    full_stream: bool = True,
    prefill_ms: int = 240,
    max_buffer_ms: int = 5000,
    blocksize: int = 0,
    latency: str = "high",
    no_playback: bool = False,
    output_path: str | None = None,
) -> PlaybackTelemetry:
    """Connect to a VoXtream server, receive streaming audio, and play it.

    Returns the :class:`PlaybackTelemetry` from the buffer.
    """
    init_msg: dict = {"event": "init", "full_stream": full_stream}
    if prompt_audio_path:
        init_msg["prompt_audio_path"] = prompt_audio_path
    elif prompt_audio_b64:
        init_msg["prompt_audio_b64"] = prompt_audio_b64
    if text and not full_stream:
        init_msg["text"] = text

    async with websockets.connect(uri, max_size=None) as ws:
        await ws.send(json.dumps(init_msg))

        if full_stream and text:
            for word in text.split():
                await ws.send(json.dumps({"event": "text", "chunk": word + " "}))
            await ws.send(json.dumps({"event": "eot"}))

        # Read config frame
        cfg = json.loads(await ws.recv())
        if cfg["type"] == "error":
            print(f"Server error: {cfg['message']}", file=sys.stderr)
            return PlaybackTelemetry()
        assert cfg["type"] == "config"
        sr = int(cfg["sample_rate"])

        # The current server sends config twice. Preserve a non-config message
        # so servers that send audio immediately cannot lose their first frame.
        prefetched_msg = None
        try:
            dup = await asyncio.wait_for(ws.recv(), timeout=0.1)
            if not (isinstance(dup, str) and json.loads(dup).get("type") == "config"):
                prefetched_msg = dup
        except asyncio.TimeoutError:
            pass

        buffer = PlaybackBuffer(
            sample_rate=sr,
            prefill_ms=prefill_ms,
            max_buffer_ms=max_buffer_ms,
        )

        # Start playback stream
        stream_ctx = None
        if not no_playback and sd is not None:
            sd.default.samplerate = sr
            sd.default.channels = 1
            stream_ctx = sd.OutputStream(
                dtype="float32",
                callback=_playback_callback(buffer),
                blocksize=blocksize,
                latency=latency,
            )
            stream_ctx.start()
        elif not no_playback and sd is None:
            print(
                "Warning: sounddevice not available; audio will be "
                "collected but not played.",
                file=sys.stderr,
            )

        # Optionally collect for file output
        all_frames: list[np.ndarray] = [] if output_path else None

        def _consume(msg) -> bool:
            if isinstance(msg, bytes):
                audio = np.frombuffer(msg, dtype=np.float32)
                buffer.push(audio)
                if all_frames is not None:
                    all_frames.append(audio)
                return False
            data = json.loads(msg)
            if data.get("type") in ("eos", "error"):
                if data.get("type") == "error":
                    print(f"Server error: {data.get('message', '?')}", file=sys.stderr)
                buffer.signal_eos()
                return True
            return False

        async def _receive_and_collect():
            if prefetched_msg is not None and _consume(prefetched_msg):
                return
            while True:
                msg = await ws.recv()
                if _consume(msg):
                    return

        try:
            await _receive_and_collect()
            if stream_ctx is not None:
                await _wait_drained(buffer)
        finally:
            if stream_ctx is not None:
                stream_ctx.stop()
                stream_ctx.close()

        if output_path and all_frames:
            import soundfile as sf

            sf.write(output_path, np.concatenate(all_frames), sr)
            print(f"Wrote audio to {output_path}")

        return buffer.telemetry()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voxtream-client",
        description="VoXtream WebSocket client with jitter-buffered playback.",
    )
    parser.add_argument("--uri", default="ws://localhost:7860/voxtream")
    parser.add_argument("-pa", "--prompt-audio", default=None)
    parser.add_argument("-t", "--text", default="Streaming synthesis starts right away.")
    parser.add_argument("--no-full-stream", dest="full_stream", action="store_false")
    parser.add_argument("--prefill-ms", type=int, default=240)
    parser.add_argument("--max-buffer-ms", type=int, default=5000)
    parser.add_argument("--blocksize", type=int, default=0)
    parser.add_argument("--latency", default="high", choices=["low", "high"])
    parser.add_argument("--no-playback", action="store_true")
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args(argv)

    # Resolve bundled default prompt audio from any CWD (REL-BL-001).
    if args.prompt_audio is None:
        from voxtream.resources import resolve_asset

        try:
            args.prompt_audio = str(resolve_asset("audio/english_male.wav"))
        except FileNotFoundError:
            args.prompt_audio = "assets/audio/english_male.wav"

    telemetry = asyncio.run(
        synthesize_and_play(
            uri=args.uri,
            prompt_audio_path=args.prompt_audio,
            text=args.text,
            full_stream=args.full_stream,
            prefill_ms=args.prefill_ms,
            max_buffer_ms=args.max_buffer_ms,
            blocksize=args.blocksize,
            latency=args.latency,
            no_playback=args.no_playback,
            output_path=args.output,
        )
    )

    print(f"\nPlayback telemetry: {telemetry.summary()}")
    print(
        f"  Underrun rate: {telemetry.underrun_rate:.2%}  "
        f"Overflows: {telemetry.overflows}  "
        f"Min buffered: {telemetry.min_buffered_after_start} samples"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
