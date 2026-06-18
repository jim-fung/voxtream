import argparse
import json
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from voxtream.config import load_generator_config
from voxtream.generator import SpeechGenerator
from voxtream.utils.generator import set_seed, text_generator


@dataclass
class BenchmarkEnvironment:
    platform: str
    machine: str
    processor: str
    python: str
    torch: str
    cuda_available: bool
    mps_available: bool
    torch_threads: int
    torch_interop_threads: int
    generator_device: str | None = None
    generator_dtype: str | None = None


@dataclass
class BenchmarkRow:
    index: int
    prompt_audio: str
    text_chars: int
    frames: int
    audio_seconds: float
    first_packet_latency_ms: float
    total_generation_ms: float
    rtf: float
    mean_frame_generation_ms: float


def detect_environment(generator: SpeechGenerator | None = None) -> BenchmarkEnvironment:
    ctx = getattr(generator, "ctx", None)
    return BenchmarkEnvironment(
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        mps_available=torch.backends.mps.is_available(),
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        generator_device=str(getattr(ctx, "device", None)) if ctx is not None else None,
        generator_dtype=str(getattr(ctx, "dtype", None)) if ctx is not None else None,
    )


def summarize_rows(rows: list[BenchmarkRow]) -> dict[str, float]:
    if not rows:
        return {
            "runs": 0,
            "first_packet_latency_ms_mean": 0.0,
            "first_packet_latency_ms_p50": 0.0,
            "first_packet_latency_ms_p95": 0.0,
            "rtf_mean": 0.0,
            "total_generation_ms_mean": 0.0,
            "audio_seconds_total": 0.0,
        }

    first_packet = np.array([row.first_packet_latency_ms for row in rows])
    rtf = np.array([row.rtf for row in rows])
    total_generation = np.array([row.total_generation_ms for row in rows])
    return {
        "runs": float(len(rows)),
        "first_packet_latency_ms_mean": float(np.mean(first_packet)),
        "first_packet_latency_ms_p50": float(np.percentile(first_packet, 50)),
        "first_packet_latency_ms_p95": float(np.percentile(first_packet, 95)),
        "rtf_mean": float(np.mean(rtf)),
        "total_generation_ms_mean": float(np.mean(total_generation)),
        "audio_seconds_total": float(sum(row.audio_seconds for row in rows)),
    }


def _synchronize_device(generator: SpeechGenerator | None) -> None:
    """Block until the accelerator finishes queued work so host timing is accurate.

    MPS (and CUDA) execute asynchronously, so perf_counter() reads taken without a
    sync under-report GPU-bound work. The per-frame .item()/.cpu() syncs inside the
    generator cover most of the path; this guards the loop start/end boundaries.
    """
    device = getattr(getattr(generator, "ctx", None), "device", None)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def run_case(
    speech_generator: SpeechGenerator,
    config,
    index: int,
    prompt_audio: str,
    text: str,
) -> BenchmarkRow:
    speech_stream = speech_generator.generate_stream(
        prompt_audio_path=Path(prompt_audio),
        text=text_generator(text),
    )

    frame_count = 0
    first_packet_latency = 0.0
    frame_generation_times = []
    _synchronize_device(speech_generator)
    started = time.perf_counter()
    for frame_count, result in enumerate(speech_stream, start=1):
        gen_time = cast(float, result[1])
        if frame_count == 1:
            first_packet_latency = gen_time
        else:
            frame_generation_times.append(gen_time)
    _synchronize_device(speech_generator)
    total_generation_sec = time.perf_counter() - started
    audio_seconds = frame_count * (config.mimi_frame_ms / 1000.0)
    rtf = total_generation_sec / audio_seconds if audio_seconds else 0.0

    return BenchmarkRow(
        index=index,
        prompt_audio=prompt_audio,
        text_chars=len(text),
        frames=frame_count,
        audio_seconds=audio_seconds,
        first_packet_latency_ms=first_packet_latency * 1000,
        total_generation_ms=total_generation_sec * 1000,
        rtf=rtf,
        mean_frame_generation_ms=float(np.mean(frame_generation_times) * 1000)
        if frame_generation_times
        else 0.0,
    )


def write_json_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--compile", action="store_true", help="Compile graph")
    parser.add_argument(
        "-cfg",
        "--config",
        type=Path,
        help="Path to the config file",
        default="configs/generator.json",
    )
    parser.add_argument(
        "-m",
        "--meta",
        type=Path,
        help="Path to the metadata file",
        default="assets/benchmark/meta.csv",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of metadata rows to benchmark, including warmup.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=2,
        help="Number of initial rows to exclude from summary metrics (Inductor "
        "compile happens on the first run(s); raise this when using --compile).",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path for detailed JSON benchmark results.",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help="Override torch CPU intra-op thread count for this benchmark process.",
    )
    parser.add_argument(
        "--torch-interop-threads",
        type=int,
        default=None,
        help="Override torch CPU inter-op thread count for this benchmark process.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default=None,
        help="Opt-in runtime device override for benchmark experiments.",
    )
    args = parser.parse_args()

    if args.device is not None:
        os.environ["VOXTREAM_DEVICE"] = args.device
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
        os.environ["VOXTREAM_TORCH_THREADS"] = str(args.torch_threads)
        os.environ["OMP_NUM_THREADS"] = str(args.torch_threads)
        os.environ["MKL_NUM_THREADS"] = str(args.torch_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(args.torch_threads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(args.torch_threads)
    if args.torch_interop_threads is not None:
        torch.set_num_interop_threads(args.torch_interop_threads)
        os.environ["VOXTREAM_TORCH_INTEROP_THREADS"] = str(
            args.torch_interop_threads
        )

    set_seed()
    config = load_generator_config(args.config)

    startup_start = time.perf_counter()
    speech_generator = SpeechGenerator(config, compile=args.compile)
    startup_sec = time.perf_counter() - startup_start

    meta = pd.read_csv(args.meta)
    if args.limit is not None:
        meta = meta.head(args.limit)

    environment = detect_environment(speech_generator)
    print("Benchmark environment:")
    for key, value in asdict(environment).items():
        print(f"  {key}: {value}")
    print(f"Startup time: {startup_sec * 1000:.0f} ms")

    rows: list[BenchmarkRow] = []
    warmup_runs = max(0, args.warmup_runs)
    for idx, row in tqdm(meta.iterrows(), total=len(meta)):
        result = run_case(
            speech_generator=speech_generator,
            config=config,
            index=int(cast(Any, idx)),
            prompt_audio=str(row.prompt_audio),
            text=str(row.text),
        )
        if len(rows) < warmup_runs:
            print(f"Warmup {idx}: {result.total_generation_ms:.0f} ms")
        rows.append(result)

    measured_rows = rows[warmup_runs:]
    summary = summarize_rows(measured_rows)
    print("Benchmark summary:")
    print(f"  runs: {int(summary['runs'])}")
    print(
        "  first_packet_latency: "
        f"mean={summary['first_packet_latency_ms_mean']:.0f} ms, "
        f"p50={summary['first_packet_latency_ms_p50']:.0f} ms, "
        f"p95={summary['first_packet_latency_ms_p95']:.0f} ms"
    )
    print(f"  rtf_mean: {summary['rtf_mean']:.3f}")
    print(f"  total_generation_ms_mean: {summary['total_generation_ms_mean']:.0f} ms")
    print(f"  audio_seconds_total: {summary['audio_seconds_total']:.2f}")

    if args.json_output:
        write_json_report(
            args.json_output,
            {
                "environment": asdict(environment),
                "startup_ms": startup_sec * 1000,
                "summary": summary,
                "rows": [asdict(row) for row in rows],
            },
        )


if __name__ == "__main__":
    main()
