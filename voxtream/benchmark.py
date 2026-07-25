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
import shutil
import sys
from pathlib import Path

import pandas as pd

from voxtream.config import SpeechGeneratorConfig
from voxtream.utils.benchmark import (
    RunLayout,
    THERMAL_PROTOCOLS,
    freeze_voxtream_baseline,
    provenance_from_manifest,
    result_to_json,
    run_benchmark,
    validate_result_provenance,
)
from voxtream.utils.generator import existing_file, set_seed
from voxtream.utils.provenance import artifact_record


def _freeze_benchmark_inputs(
    *, repo_root: Path, config: SpeechGeneratorConfig, generator_config: Path,
    speaking_rate_config: Path | None, corpus_path: Path, meta_rows: list[dict],
    layout: RunLayout,
) -> tuple[object, dict[str, dict[str, str]], object]:
    """Freeze the exact files consumed by a qualified benchmark run."""
    from voxtream.utils.generator.setup import resolve_generator_asset_paths

    asset_paths = resolve_generator_asset_paths(config)
    checkpoint_path = asset_paths["model_checkpoint"]
    model_config_path = asset_paths["model_config"]
    inputs: dict[str, Path] = {
        "generator_config": generator_config,
        "corpus": corpus_path,
        **asset_paths,
    }
    if speaking_rate_config is not None:
        inputs["speaking_rate_config"] = speaking_rate_config
    for index, row in enumerate(meta_rows):
        inputs[f"prompt_audio_{index:03d}"] = Path(row["prompt_audio"])
    manifest = freeze_voxtream_baseline(
        repo_root=repo_root,
        model_checkpoint=checkpoint_path,
        model_config=model_config_path,
        generator_config=generator_config,
        corpus_path=corpus_path,
        input_artifacts=inputs,
    )
    manifest_path = layout.manifest_path("inputs-manifest.json")
    manifest_path.write_text(manifest.to_json() + "\n")
    return provenance_from_manifest(manifest), {
        "baseline_manifest": {
            "path": str(Path("..") / manifest_path.relative_to(layout.root)),
            "sha256": artifact_record(manifest_path)["sha256"],
        },
    }, manifest


def _write_result_manifest(manifest, result_path: Path, layout: RunLayout) -> Path:
    """Write the post-run manifest that content-addresses the final raw JSON."""
    manifest.baseline_json_path = str(result_path.resolve())
    manifest.artifacts.baseline_json_sha256 = artifact_record(result_path)["sha256"]
    manifest_path = layout.manifest_path("baseline-manifest.json")
    manifest_path.write_text(manifest.to_json() + "\n")
    return manifest_path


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
        "--runs-dir", type=Path, default=Path("experiments/benchmark-runs"),
        help="Parent directory for immutable qualified benchmark runs.",
    )
    parser.add_argument("--thermal-protocol", choices=sorted(THERMAL_PROTOCOLS), default="warm-steady")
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
        print(f"    warm mean: {fpl.get('warm_mean', 0):.1f} ms")
        print(f"    warm min:  {fpl.get('warm_min', 0):.1f} ms")
        print(f"    warm max:  {fpl.get('warm_max', 0):.1f} ms")
        if "cold_ms" in fpl:
            print(f"    cold:      {fpl.get('cold_ms', 0):.1f} ms (n={fpl.get('cold_n', 1)})")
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

    repo_root = Path(__file__).resolve().parents[1]
    layout = RunLayout(args.runs_dir)
    layout.create()
    completed = False
    try:
        provenance, raw_artifacts, manifest = _freeze_benchmark_inputs(
            repo_root=repo_root, config=config, generator_config=Path(args.config),
            speaking_rate_config=Path(args.spk_rate_config) if spk_rate_config is not None else None,
            corpus_path=Path(args.meta), meta_rows=meta_rows, layout=layout,
        )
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
            provenance=provenance,
            run_id=layout.run_id,
            tier="whole-stream",
            thermal_protocol=args.thermal_protocol,
            raw_artifacts=raw_artifacts,
        )

        result_json = result_to_json(result)

        result_path = layout.benchmark_path()
        result_path.write_text(result_json)
        validate_result_provenance(result_path)
        _write_result_manifest(manifest, result_path, layout)
        if args.output:
            requested_output = Path(args.output)
            if requested_output.exists():
                raise FileExistsError(f"refusing to overwrite benchmark output: {requested_output}")
            requested_output.parent.mkdir(parents=True, exist_ok=True)
            requested_output.symlink_to(result_path.resolve())
            print(f"Linked benchmark JSON at {args.output}")
        else:
            print(f"Wrote benchmark JSON to {result_path}")

        _print_summary(result_json)
        completed = True
        return 0
    finally:
        if not completed:
            shutil.rmtree(layout.root, ignore_errors=True)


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
    parser.add_argument(
        "--runs-dir", type=Path, default=repo_root / "experiments" / "benchmark-runs",
        help="Parent directory for immutable qualified benchmark runs.",
    )
    parser.add_argument("--thermal-protocol", choices=sorted(THERMAL_PROTOCOLS), default="warm-steady")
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

    layout = RunLayout(args.runs_dir)
    layout.create()
    completed = False
    try:
        provenance, raw_artifacts, manifest = _freeze_benchmark_inputs(
            repo_root=repo_root, config=config, generator_config=Path(args.config),
            speaking_rate_config=Path(args.spk_rate_config) if spk_rate_config is not None else None,
            corpus_path=repo_root / "assets" / "benchmark" / "meta.csv",
            meta_rows=meta_rows, layout=layout,
        )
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
            provenance=provenance,
            run_id=layout.run_id,
            tier="whole-stream",
            thermal_protocol=args.thermal_protocol,
            raw_artifacts=raw_artifacts,
        )

        out_path = layout.benchmark_path("baseline.json")
        result_json = result_to_json(result)
        out_path.write_text(result_json)
        validate_result_provenance(out_path)
        _write_result_manifest(manifest, out_path, layout)
        print(f"Wrote canonical baseline to {out_path}")
        _print_summary(result_json)
        completed = True
        return 0
    finally:
        if not completed:
            shutil.rmtree(layout.root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Orion evidence validator CLI
# ---------------------------------------------------------------------------


def validate_orion_evidence(argv: list[str] | None = None) -> int:
    """CLI entry point: validate Orion diagnostic artifacts against committed gates.

    Usage::

        python -m voxtream.benchmark validate-orion-evidence <path.json> [...]

    Exits non-zero if any artifact fails provenance or gate validation.
    """
    parser = argparse.ArgumentParser(
        prog="voxtream-validate-orion-evidence",
        description="Validate Orion diagnostic artifacts against committed gates (A008 extension).",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="One or more Orion chain-result JSON files to validate.",
    )
    parser.add_argument(
        "--require-signed-g008",
        action="store_true",
        help="Require a non-null signed_decision on each artifact.",
    )
    args = parser.parse_args(argv)

    from voxtream.utils.benchmark.evidence import (
        ProvenanceError,
        validate_orion_chain_result,
    )

    exit_code = 0
    for path in args.paths:
        try:
            warnings = validate_orion_chain_result(
                path, require_signed_g008=args.require_signed_g008
            )
            status = "PASS"
            if warnings:
                status = "PASS (with warnings)"
            print(f"  {status}: {path}")
            for w in warnings:
                print(f"    warn: {w}")
        except ProvenanceError as e:
            print(f"  FAIL: {path}")
            print(f"    error: {e}")
            exit_code = 1
    return exit_code


# ---------------------------------------------------------------------------
# Endurance / thermal measurement CLI
# ---------------------------------------------------------------------------


def endurance(argv: list[str] | None = None) -> int:
    """CLI entry point: run a long-duration endurance/thermal measurement.

    Usage::

        python -m voxtream.benchmark endurance \\
            --duration 60 --prompt path/to/prompt.wav --text "Hello world"

        # 10-minute thermal run:
        python -m voxtream.benchmark endurance --duration 600 \\
            --prompt path/to/prompt.wav --text "Long text..."

    Outputs a JSON result with frame distributions, thermal drift, and
    optional underrun telemetry.  Must be run on the target M5 Pro.
    """
    import json as _json

    repo_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        prog="voxtream-endurance",
        description="Long-duration endurance and thermal measurement (DoD §21).",
    )
    parser.add_argument("--duration", type=float, required=True, help="Duration in seconds.")
    parser.add_argument("--prompt", type=str, required=True, help="Path to prompt audio.")
    parser.add_argument("--text", type=str, required=True, help="Text to synthesize.")
    parser.add_argument(
        "--config", type=existing_file,
        default=repo_root / "configs" / "generator.json",
    )
    parser.add_argument(
        "--spk-rate-config", type=existing_file,
        default=repo_root / "configs" / "speaking_rate.json",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--transformer-backend", choices=["torch", "mlx"], default="mlx",
    )
    parser.add_argument("--quantize", type=int, default=32, help="Group size (MLX only).")
    parser.add_argument("--quantize-bits", type=int, choices=[4, 8], default=4)
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output JSON path (default: stdout summary only).",
    )
    parser.add_argument(
        "--thermal-sampling-ms", type=int, default=1000,
        help="Thermal state polling interval (ms).",
    )
    args = parser.parse_args(argv)

    from voxtream.config import SpeechGeneratorConfig
    from voxtream.generator import SpeechGenerator
    from voxtream.utils.benchmark.endurance import run_endurance

    with open(args.config) as f:
        config = SpeechGeneratorConfig(**_json.load(f))
    spk_rate_config = None
    if Path(args.spk_rate_config).exists():
        with open(args.spk_rate_config) as f:
            spk_rate_config = _json.load(f)

    set_seed()
    generator = SpeechGenerator(
        config,
        spk_rate_config,
        device=args.device,
        transformer_backend=args.transformer_backend,
        quantize=args.quantize,
        quantize_bits=args.quantize_bits,
    )

    print(f"Starting {args.duration}s endurance run "
          f"({args.transformer_backend}, quantize={args.quantize})...")
    result = run_endurance(
        generator,
        prompt_audio_path=Path(args.prompt),
        text=args.text,
        duration_sec=args.duration,
        thermal_sampling_ms=args.thermal_sampling_ms,
    )

    fs = result.frame_stats_ms
    print(f"\nEndurance result ({result.total_frames} frames, {result.duration_sec:.1f}s):")
    print(f"  Frame p50:    {fs['p50']:.2f} ms")
    print(f"  Frame p95:    {fs['p95']:.2f} ms")
    print(f"  Frame p99:    {fs['p99']:.2f} ms")
    print(f"  Frame max:    {fs['max']:.2f} ms")
    print(f"  Deadline misses (>80 ms):  {result.frame_deadline_misses}")
    print(f"  Rebuild candidates (>{REBUILD_FLAG_MULTIPLIER}x p99): {len(result.rebuild_candidates)}")
    print(f"  RTF first 30s: {result.rtf_first_30s:.3f}")
    print(f"  RTF last 30s:  {result.rtf_last_30s:.3f}")
    print(f"  Thermal drift: {result.thermal_drift_pct:+.1f}%")
    if result.peak_memory_mb is not None:
        print(f"  Peak memory:   {result.peak_memory_mb:.0f} MB")
    if result.underruns is not None:
        print(f"  Underruns:     {result.underruns} ({result.underrun_samples} samples)")

    if args.output:
        args.output.write_text(_json.dumps(result.to_dict(), indent=2) + "\n")
        print(f"\nWrote detailed result to {args.output}")

    # Exit non-zero if any deadline was missed or any underrun occurred
    # (DoD: 0 underruns after start, 0 frames > 80 ms).
    failed = False
    if result.frame_deadline_misses > 0:
        print(f"\nFAIL: {result.frame_deadline_misses} frames exceeded the 80 ms deadline.")
        failed = True
    if result.underruns is not None and result.underruns > 0:
        print(f"\nFAIL: {result.underruns} playback underruns detected.")
        failed = True
    return 1 if failed else 0


REBUILD_FLAG_MULTIPLIER = 2.0  # re-exported for the CLI summary line


if __name__ == "__main__":
    # Dispatch subcommands: bare invocation runs the standard benchmark;
    # "endurance" and "validate-orion-evidence" route to their CLIs.
    _sub = sys.argv[1] if len(sys.argv) > 1 else None
    if _sub == "endurance":
        sys.exit(endurance(sys.argv[2:]))
    elif _sub == "validate-orion-evidence":
        sys.exit(validate_orion_evidence(sys.argv[2:]))
    else:
        sys.exit(main())
