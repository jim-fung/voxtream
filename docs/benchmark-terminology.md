# VoXtream Benchmark Terminology Specification

> **Version:** 1.0 (REL-BL-002)
>
> This document defines the canonical terminology for all VoXtream performance
> measurements. Every published performance claim must identify which metrics it
> uses, and every metric must be defined here.

## Latency metrics

### First Packet Latency (FPL)

The time from request start to the first audio frame being available for
delivery to the client.

| Metric | Definition |
|---|---|
| **Cold FPL** | FPL on the first request after process start, including model weight loading, graph compilation/warmup, and prompt encoding. Reported as `cold_ms` with `cold_n=1`. |
| **Warm FPL** | FPL on subsequent requests where model weights are cached, graphs are compiled, and prompt encoding may be cached. Reported as `warm_mean`, `warm_min`, `warm_max`, `warm_n`. |

**Measurement boundary:** FPL is measured from the moment
`generate_stream` is called to the moment the first audio frame is yielded.
It does **not** include WebSocket send time or client jitter-buffer prefill.

**Implementation:** `runner.py:154-160`, reported in `aggregate.fpl_ms`.

### Frame interval

The wall-clock time between consecutive yielded audio frames during steady-state
generation. This is the per-frame inference cost **excluding consumer
suspension** (the profiler ends frame timing before the yield point).

**Implementation:** `runner.py:160-176`, reported in
`aggregate.frame_interval` with `mean`, `min`, `max`, `p50`, `p95`, `p99`,
`count`.

## Real-Time Factor (RTF) metrics

RTF = generation_time / audio_duration. RTF < 1.0 means faster than real-time.

| Metric | Definition | Scope |
|---|---|---|
| **Producer/model-service RTF** | `steady_frame_mean_ms / mimi_frame_ms`. Inference-only RTF excluding consumer suspension and delivery. This is what the benchmark currently reports as `rtf`. | Model service |
| **Wall RTF** | `wall_request_time / generated_audio_duration`. Total wall-clock request time divided by output audio length. Includes all overhead. | End-to-end process |
| **Delivered RTF** | `client_observed_receipt_time / audio_duration`. Measured at the client, including network latency, jitter buffer, and playback prefill. | Client-observed |

**Critical distinction:** The current benchmark reports producer/model-service
RTF only. This must never be called "end-to-end RTF" or "delivered RTF" without
explicit qualification.

**Implementation:** `runner.py:178`, reported in `aggregate.rtf`.

## Corpus and warmup

| Term | Definition |
|---|---|
| **Corpus** | The set of benchmark cases (prompt audio + text). Each qualified run freezes the corpus via a content-hashed manifest (`benchmark.py:42-70`). |
| **Corpus version** | A canonical, versioned corpus definition. Claims must state which version was used. |
| **Warmup** | The first corpus row is discarded as warmup (`runner.py:271`). Its FPL is recorded as `cold_ms`; subsequent rows are timed. |
| **Warmup policy** | One row is the default. Alternative policies (N-row warmup, no-warmup) must be stated explicitly. |

## Aggregation and statistics

| Term | Definition |
|---|---|
| **Weighting** | The current aggregate RTF is an **equal-weight mean of per-case RTF values** (`runner.py:316-321`). This differs from frame-weighted or audio-duration-weighted aggregation when case lengths differ. Claims must state which weighting is used. |
| **Percentile** | p50/p95/p99 are computed from the post-warmup frame-interval distribution (`stats.py`). |
| **Outlier policy** | No outlier removal is applied by default. If outliers are trimmed, the threshold and method must be stated. |
| **Repetitions** | Each case is run once by default. If repetitions are used, the number, aggregation method (mean/median/min), and confidence intervals must be reported. |

## Thermal and environment policy

| Term | Definition |
|---|---|
| **Thermal protocol** | The power/thermal state during benchmarking. Standard runs capture beginning/ending thermal state (`runner.py:339-345`). Endurance runs sample more frequently. Claims must state which protocol was used. |
| **Thermal state** | macOS `thermal_pressure` level (Nominal/Light/Moderate/Heavy/Critical). Transient throttling may not be visible with sparse sampling. |
| **Environment** | Device, chip, macOS version, PyTorch/MLX version, compile flag, quantization, and backend selection. All must be recorded in the evidence artifact. |

## Evidence and provenance

Every published performance claim must include:

1. **Backend/config:** `transformer_backend`, `depth_backend`, `compile`,
   `quantize`, `quantize_bits`, `device`.
2. **Commit/export identity:** git revision, dirty-worktree flag, export
   manifest hash (for Orion).
3. **Environment:** device, chip, macOS version, framework versions.
4. **Corpus:** corpus version or content hash, number of cases.
5. **Metric definitions:** which metrics from this document are cited.
6. **Raw artifact:** path to the immutable, schema-validated JSON result.
7. **Thermal protocol:** which protocol was used.

## Test capability tags

Tests are tagged with `pytest.mark` markers so CI can run portable gates
without model/hardware/network dependencies:

| Marker | Meaning | CI lane |
|---|---|---|
| `@pytest.mark.unit` | Pure unit test, no model/network/hardware | Required portable lane |
| `@pytest.mark.server` | Requires FastAPI/TestClient but no model | Required portable lane |
| `@pytest.mark.package` | Packaging/metadata/build test | Required portable lane |
| `@pytest.mark.model` | Requires a downloaded model checkpoint | Optional/nightly |
| `@pytest.mark.cuda` | Requires CUDA GPU | Optional/nightly |
| `@pytest.mark.mps` | Requires Apple Silicon MPS | Optional/nightly |
| `@pytest.mark.mlx` | Requires MLX (Apple Silicon) | Optional/nightly |
| `@pytest.mark.ane` | Requires live ANE budget | Manual only |
| `@pytest.mark.network` | Requires network access | Optional |
| `@pytest.mark.slow` | Long-running test | Optional/nightly |

**Skip semantics:** Tests with hardware/network markers that cannot run in a
given environment are **expected to skip**, not silently pass. The CI workflow
runs `-m "not (model or cuda or mps or mlx or ane or network or slow)"` for the
required portable lane so skipped tests are visible in output.
