# Orion Depth Backend Compatibility Matrix (ORX-508)

Status: **experimental** — Orion is not the default depth backend and requires
explicit selection (`select_depth_backend(depth_backend="orion")`).

Last updated: 2026-07-25

This document enumerates the supported chip / macOS / runtime combinations
for the Orion depth backend and records that unknown combinations fail closed
by default (PRD §10.4, ORX-508). It is the single auditable source for "where
may Orion run"; the capability probe (`voxtream/backends/orion/capability.py`)
enforces it at selection time.

## Selection and defaults

| Setting | Value |
|---|---|
| Default depth backend | built-in (Torch/MLX) — Orion is **never** selected unless explicitly requested |
| Selection API | `voxtream.backends.orion.selection.select_depth_backend(depth_backend="orion", ...)` |
| Scope | **depth transformer only** (dep_former). Phone and temporal transformers stay on Torch/MLX regardless of this selection. |
| Fail-closed behavior | A failing capability probe raises `OrionBackendUnavailable` with the specific failing gate; `fail_closed=False` returns a null selection so the caller can silently fall back to MLX. |

## Supported hardware

| Chip family | Status | Evidence |
|---|---|---|
| Apple M5 Pro (48 GB) | **supported** | All G008/G009 qualification, Epic I depth-loop measurement, and ORX-005 baseline capture ran here. |
| Other Apple Silicon (M1–M4) | **unverified** | The private ANE runtime symbols differ across chip generations; not tested. Fails closed pending evidence. |
| Intel macOS | **unsupported** | The Orion binary links arm64 private frameworks; `platform.machine != "arm64"` fails the platform gate. |
| Non-macOS | **unsupported** | The private AppleNeuralEngine framework is macOS-only. |

## Supported macOS

| macOS version | Status | Notes |
|---|---|---|
| ≥ 15.0 | **floor** (`MIN_MACOS_VERSION = (15, 0)`) | Lowest version on which the Orion binary has been built and run. |
| < 15.0 | **unsupported** | The binary may link symbols absent on older builds; fails the `macos_version` gate. |
| unknown / undetectable | **unsupported** | `platform.mac_ver()` returning empty fails closed rather than assuming compatibility. |

The floor is overridable (`select_depth_backend(..., min_macos_version=(X, Y))`)
but should only be lowered with an explicit matrix update recorded here.

## Runtime requirements

| Requirement | Gate | Failure mode |
|---|---|---|
| Orion checkout present with Makefile | `orion_checkout` | "Invalid Orion checkout (no Makefile)" |
| Orion binary built and executable | `orion_binary` | "Orion binary not built … (run 'make -C <root>')" |
| Depth export manifest (schema 1.5, 4 layer aggregates) | `export_manifest` | specific schema/layer-count reason |
| Program-cache identity (revision/graph/plan/weights/os/hw) | `cache_identity` (when supplied) | lists the missing fields |

## Compile budget

| Bound | Value | Source |
|---|---|---|
| Empirical compile limit per process | **no practical limit on M5 Pro** (1000+ tested) | `tests/test_m5_compile_limit.m`; the ~119 limit was M4 Max, ~239 was M4 Pro |
| Operational safety threshold | **90** | `COMPILE_THRESHOLD_DEFAULT`; `CompileLedger` fails closed (raises `CompileBudgetExhausted`) past this — kept as a defensive guard even on M5 |
| Per-frame compile budget | 3 (default) | `OrionDepthAdapter(max_compiles_per_frame=3)`; forwarded to the worker as `--max-compile` |

A worker approaching the threshold must be rotated (PRD §12 item 9), not
probed to failure. The ledger's fail-closed guard makes the 91st fresh
compile a structural error, not a silent overrun.

## Known limitations (experimental stage)

- **Depth only.** Phone, temporal, and Mimi decode are NOT placed on Orion;
  any report claiming "all-ANE" execution is incorrect (PRD §3.1, §16.2).
- **CFG ABI.** The frozen ABI is `orion.cfg.sequence-pack/1.0` (ORX-105),
  selected after separate-eval (`orion.cfg.separate-eval/1.0`, ORX-100) and
  sequence-pack (ORX-103) candidates were benchmarked. Channel-packed
  (ORX-102) is RETIRED — failed at the full depth-layer graph. Sequence-pack
  passed all 5 gates on M5 Pro (parity max_abs=0.015625, p99=32.0 ms).
- **Latency.** The sequence-packed depth loop measured p99=32.0 ms on M5 Pro,
  comfortably under the 60 ms depth allocation (all 5 gates PASS; evidence
  `benchmarks/orion-ane-seqpack-loop-evidence.json`). The earlier
  separate-eval loop measured p99=70.8 ms (over budget) — seq-pack halved it.
- **Subprocess worker.** The current worker (`OrionRunner`) is a per-frame
  subprocess; persistent-surface and in-process worker variants are future
  work (ORX-300 boundary reduction).

## Updating this matrix

A new supported combination requires:
1. A qualified benchmark on that exact chip + macOS build, with provenance
   (revisions, hashes, thermal protocol) recorded in a `DepthLoopEvidence`.
2. A capability-probe pass on that combination.
3. An entry added to the relevant table above with the evidence link.

Do not lower `MIN_MACOS_VERSION` or claim a chip as supported without all three.
