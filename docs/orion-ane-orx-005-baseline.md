# ORX-005: MLX Comparison Baseline Reference

Date: 2026-07-25
Status: **reference contract established** — thermal/raw-sample capture deferred
Parent task: ORX-004 (loop evidence schema)

## Purpose

Pin the matched-field contract for future Orion-vs-MLX depth comparison runs.
Per the execution PRD (§8 Workstream 0, ORX-005), the baseline must record
"same machine, corpus, power, thermal, quantization, and provenance fields."

## Canonical baseline file

`benchmarks/baseline-mlx-mps-q4g32.json` (schema `1.0.0`) is the production
incumbent MLX result and the bar Orion must beat. Recorded fields:

| Field group | Present | Values |
|---|---|---|
| Hardware / environment | ✅ | chip, machine, macos_version, processor, memory_gb, cpu_count, platform, python_version, torch_version |
| Backend config | ✅ | device=mps, dtype=float16, transformer_backend=mlx, codec_backend=mlx, cfg_gamma=1.5, batch_size=2 |
| Quantization | ✅ | quantize=32, quantize_bits=4, quantize_scope=depth (INT4 group-32, depth-only) |
| Placement | ✅ | reported per-case |
| Latency | ✅ | RTF 0.411, frame p99 41.20 ms |
| Compile | ✅ | compile_mode=None |

## Gaps (deferred measurement, not blocking)

| Required field | Status | Plan |
|---|---|---|
| Thermal samples | ❌ missing in canonical baseline | `endurance-60s.json` / `endurance-600s-thermal.json` carry thermal drift (−4.8% / −11.1%) but lack provenance. A matched re-run with `python -m voxtream.benchmark endurance --duration 60` recording thermal + git revision closes this. |
| Raw per-frame latency samples | ❌ not in baseline file | aggregate stats only; raw arrays available via the depth-loop schema (ORX-004) on the next matched run |
| Power mode | ❌ not recorded | capture in the next matched run's environment block |

## Matched-comparison contract (for every future Orion run)

A qualifying Orion comparison run MUST record, matching this baseline:

1. **Same machine:** chip + machine + macos_version identical to the
   canonical baseline environment block.
2. **Same corpus:** identical eval corpus path and fixture scenario
   (`prefix-8-guided-step0`).
3. **Same power mode:** record explicitly; do not compare across power modes.
4. **Thermal:** record thermal samples (warm + cool if applicable).
5. **Quantization:** MLX side uses INT4 group-32 depth-only; Orion side is
   fp16-native (no quantization) — record this asymmetry explicitly in the
   placement block so the comparison is not described as like-for-like
   precision.
6. **Provenance:** VoXtream git revision + dirty state, Orion git revision +
   dirty state, export/graph/plan hashes.
7. **Compile accounting:** planned / cached / successful / failed / remaining
   per the compile-budget protocol (PRD §12).

A schema-1.0.0 baseline without thermal/raw samples remains a valid latency
reference but cannot qualify an energy or thermal gate on its own. The
deferred thermal capture is the open item; it does not block CFG ABI or loop
work (Phase 1–3) which are latency- and correctness-gated.

## Decision

ORX-005 reference contract established. Thermal/raw-sample capture is a
deferred measurement campaign, recorded here as an open item. Proceed to
ORX-100 (CFG ABI).
