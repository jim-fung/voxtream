"""VoXtream real-time benchmark CLI.

Replaces the legacy mean-only RTF/FPL print with a structured
:class:`voxtream.utils.benchmark.BenchmarkResult` (JSON-serializable)
that captures environment, device/dtype backend, per-stage breakdown,
frame-latency distribution (p50–p99), true request-to-first-packet
latency, and peak accelerator memory.

Examples::

    # Basic run (auto device, streaming text)
    voxtream-benchmark

    # Force MPS, write JSON report
    voxtream-benchmark -d mps -o bench-mps.json

    # Compare compiled vs eager
    voxtream-benchmark -d mps -c -o bench-mps-compiled.json
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from voxtream.config import SpeechGeneratorConfig
from voxtream.utils.benchmark import result_to_json, run_benchmark
from voxtream.utils.generator import existing_file, set_seed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="voxtream-benchmark",
        description="Real-time performance benchmark for VoXtream inference.",
    )
    parser.add_argument(
        "-c",
        "--compile",
        action="store_true",
        help="Compile the graph (torch.compile) before timing.",
    )
    parser.add_argument(
        "-cfg",
        "--config",
        type=existing_file,
        default="configs/generator.json",
        help="Path to the generator config JSON.",
    )
    parser.add_argument(
        "-m",
        "--meta",
        type=existing_file,
        default="assets/benchmark/meta.csv",
        help="Path to the benchmark metadata CSV (prompt_audio, text columns).",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default=None,
        help="Compute device override (auto, cpu, cuda, mps).",
    )
    parser.add_argument(
        "--transformer-backend",
        choices=["torch", "mlx"],
        default="torch",
        help="Transformer implementation; MLX requires device=mps.",
    )
    parser.add_argument(
        "--quantize",
        type=int,
        default=0,
        metavar="GROUP_SIZE",
        help="Quantize depth-transformer Linear layers (MLX only). 0=off, 64=recommended.",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        choices=[4, 8],
        default=8,
        help="Quantization bits (MLX only). Default 8.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Write the full JSON result to this path.",
    )
    parser.add_argument(
        "--spk-rate-config",
        type=existing_file,
        default="configs/speaking_rate.json",
        help="Path to the speaking-rate config JSON.",
    )
    parser.add_argument(
        "--text-mode",
        choices=["streaming", "non_streaming"],
        default="streaming",
        help="Text delivery mode (streaming uses text_generator).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Do not discard the first row as warm-up.",
    )
    return parser.parse_args(argv)


def _print_summary(result_json: str) -> None:
    """Print a compact human-readable summary to stdout."""
    data = json.loads(result_json)
    env = data["environment"]
    backend = data["backend"]
    agg = data.get("aggregate", {})

    print(f"\n{'=' * 60}")
    print(
        f"  VoXtream Benchmark — {backend['transformer_backend']} / "
        f"{backend['device']} / {backend['dtype']}"
    )
    print(f"{'=' * 60}")
    if env.get("chip"):
        print(f"  Chip:             {env['chip']}")
    if env.get("macos_version"):
        print(f"  macOS:            {env['macos_version']}")
    print(f"  PyTorch:          {env['torch_version']}")
    print(f"  Compile:          {data['compile']}")
    print(f"  Cases:            {len(data['cases'])}")
    print()

    if agg:
        fpl = agg.get("fpl_ms", {})
        rtf = agg.get("rtf", {})
        fi = agg.get("frame_interval", {})
        print(f"  First Packet Latency (request → first audio):")
        print(f"    mean: {fpl.get('mean', 0):.1f} ms")
        print(f"    min:  {fpl.get('min', 0):.1f} ms")
        print(f"    max:  {fpl.get('max', 0):.1f} ms")
        print()
        print(f"  RTF (lower = faster, <1.0 = real-time):")
        print(f"    mean: {rtf.get('mean', 0):.3f}")
        print(f"    min:  {rtf.get('min', 0):.3f}")
        print(f"    max:  {rtf.get('max', 0):.3f}")
        print()
        if fi:
            print(f"  Frame interval distribution (steady-state):")
            print(f"    median: {fi.get('median_ms', 0):.2f} ms")
            print(f"    p90:    {fi.get('p90_ms', 0):.2f} ms")
            print(f"    p95:    {fi.get('p95_ms', 0):.2f} ms")
            print(f"    p99:    {fi.get('p99_ms', 0):.2f} ms")
            print(f"    max:    {fi.get('max_ms', 0):.2f} ms")

    # Per-case stage breakdown for the first case as example
    if data["cases"]:
        case = data["cases"][0]
        print(f"\n  Case '{case['case_id']}' stage breakdown (mean ms):")
        for sb in case.get("stage_breakdowns", []):
            print(f"    {sb['stage_name']:20s} {sb['stats']['mean_ms']:.2f}")

        if case.get("peak_memory_mb") is not None:
            print(f"\n  Peak memory: {case['peak_memory_mb']:.0f} MiB")
    print(f"{'=' * 60}\n")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    set_seed()

    with open(args.config) as f:
        config = SpeechGeneratorConfig(**json.load(f))

    spk_rate_config = None
    if Path(args.spk_rate_config).exists():
        with open(args.spk_rate_config) as f:
            spk_rate_config = json.load(f)

    meta_df = pd.read_csv(args.meta)
    meta_rows = meta_df.to_dict("records")

    result = run_benchmark(
        config=config,
        spk_rate_config=spk_rate_config,
        meta_rows=meta_rows,
        device=args.device,
        compile=args.compile,
        text_mode=args.text_mode,
        warmup=not args.no_warmup,
        transformer_backend=args.transformer_backend,
        quantize=args.quantize,
        quantize_bits=args.quantize_bits,
    )

    result_json = result_to_json(result)

    if args.output:
        Path(args.output).write_text(result_json)
        print(f"Wrote benchmark JSON to {args.output}")

    _print_summary(result_json)
    return 0


def baseline(argv: list[str] | None = None) -> int:
    """Run the canonical corpus and write a standard-named baseline JSON.

    This is the VXRT-A009 canonical baseline command. It always uses the
    repo's bundled ``assets/benchmark/meta.csv``, auto-selects the device,
    writes to ``benchmarks/baseline-{device}.json``, and prints a summary.
    Pass ``--compile`` to produce a compiled baseline alongside.
    """
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        prog="voxtream-baseline",
        description="Canonical baseline benchmark for this Mac.",
    )
    parser.add_argument("-c", "--compile", action="store_true")
    parser.add_argument("-d", "--device", type=str, default=None)
    parser.add_argument(
        "--transformer-backend", choices=["torch", "mlx"], default="torch"
    )
    parser.add_argument(
        "--quantize",
        type=int,
        default=0,
        metavar="GROUP_SIZE",
        help="Quantize all transformer Linear layers (MLX only). 0=off, 64=recommended.",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        choices=[4, 8],
        default=8,
        help="Quantization bits (MLX only). Default 8.",
    )
    parser.add_argument(
        "-cfg",
        "--config",
        type=existing_file,
        default=repo_root / "configs" / "generator.json",
    )
    parser.add_argument(
        "--spk-rate-config",
        type=existing_file,
        default=repo_root / "configs" / "speaking_rate.json",
    )
    parser.add_argument("--text-mode", default="streaming")
    args = parser.parse_args(argv)

    set_seed()

    with open(args.config) as f:
        config = SpeechGeneratorConfig(**json.load(f))

    spk_rate_config = None
    if Path(args.spk_rate_config).exists():
        with open(args.spk_rate_config) as f:
            spk_rate_config = json.load(f)

    meta_df = pd.read_csv(repo_root / "assets" / "benchmark" / "meta.csv")
    meta_rows = meta_df.to_dict("records")
    for row in meta_rows:
        row["prompt_audio"] = str(repo_root / row["prompt_audio"])

    result = run_benchmark(
        config=config,
        spk_rate_config=spk_rate_config,
        meta_rows=meta_rows,
        device=args.device,
        compile=args.compile,
        text_mode=args.text_mode,
        warmup=True,
        transformer_backend=args.transformer_backend,
        quantize=args.quantize,
        quantize_bits=args.quantize_bits,
    )

    out_dir = repo_root / "benchmarks"
    out_dir.mkdir(exist_ok=True)
    suffix = "-compiled" if args.compile else ""
    if args.quantize:
        suffix += f"-q{args.quantize_bits}g{args.quantize}"
    out_path = out_dir / (
        f"baseline-{result.backend.transformer_backend}-{result.backend.device}{suffix}.json"
    )
    result_json = result_to_json(result)
    out_path.write_text(result_json)
    print(f"Wrote canonical baseline to {out_path}")
    _print_summary(result_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
