# VoXtream Apple-Native Optimization Report

**Report status:** Implementation summary

**Repository:** `/Users/dekal/tooling/voxtream`

**Target machine:** Apple M5 Pro MacBook Pro, 48 GB unified memory, macOS 27

**Primary objective:** Single-stream, full-stream VoXtream2 text-to-speech with uninterrupted real-time playback

**Report date:** 2026-07-23

## 1. Executive Summary

This report records the engineering work completed to move VoXtream from a CUDA-oriented inference implementation to an Apple-native runtime optimized for one real-time streaming session.

The work progressed through three layers:

1. **Measurement and service foundations:** Added reproducible benchmark reports, stage timing, percentile latency statistics, deterministic evaluation assets, golden tensor capture, bounded playback, telemetry, server cancellation, request serialization, and prompt-path confinement.
2. **Apple execution foundations:** Added explicit device selection, MPS FP16 support, lazy CUDA-only imports, safe CPU fallbacks, accelerator-correct indexing, model-instance isolation, and synchronization reductions.
3. **Apple-native acceleration:** Implemented a validated MLX transformer backend, moved the streaming Mimi decoder to MLX, optimized the autoregressive depth loop, fused MLX attention, and applied quality-gated INT4 quantization to the depth transformer only.

The latest quality-safe canonical benchmark is:

| Metric | Latest result | Target from PRD | Result |
|---|---:|---:|---|
| Mean RTF | **0.411** | <= 0.65 | Pass |
| Minimum / maximum RTF | 0.383 / 0.465 | Informational | Faster than real time in every measured case |
| Frame median | **35.17 ms** | <= 52 ms | Pass |
| Frame p90 | **38.48 ms** | Informational | Strong margin |
| Frame p95 | **39.16 ms** | <= 65 ms | Pass |
| Frame p99 | **41.20 ms** | <= 75 ms | Pass |
| Maximum measured frame interval | **59.64 ms** | < 80 ms | Pass |
| Mean request-to-first-packet | **860 ms** | <= 250 ms warm | Not yet met |
| Test suite | **94 passed, 1 skipped** | No regressions | Pass, with historical fixture skip |

The result is approximately **7.6x faster in mean RTF** than the measured Torch/MPS baseline of 3.120, and approximately **6.5x faster in median frame interval** than the baseline median of 230.07 ms. The optimization has achieved the core steady-state objective, but request-to-first-packet latency remains dominated by prompt preparation and initial text/transformer work. Long-duration thermal behavior, 60-second endurance, and CoreAudio underrun validation still need dedicated measurement.

## 2. Starting Point

### 2.1 Original Apple behavior

The original `SpeechGenerator` selected CUDA when available and otherwise selected CPU. On the target Mac this caused the full stack to run on CPU FP32:

- Phone, temporal, and depth transformers ran on CPU.
- Both Mimi instances ran on CPU.
- Speaker encoding ran on CPU.
- CUDA graph support was imported unconditionally.
- There was no MPS device selection or MPS precision policy.
- The server and client had limited streaming isolation and playback instrumentation.

The original frame workload was particularly unfavorable to a general-purpose backend:

```mermaid
flowchart TD
    A[Text and prompt preparation] --> B[Phone transformer]
    B --> C[Temporal transformer: 1 step]
    C --> D[Semantic sampling]
    D --> E[Depth transformer: codebook 1]
    E --> F[Sample acoustic token]
    F --> G[Depth transformer: codebook 2]
    G --> H[Sample acoustic token]
    H --> I[Depth transformer: codebooks 3..15]
    I --> J[Mimi streaming decode]
    J --> K[CPU float32 NumPy conversion]
    K --> L[Transport and playback]

    classDef hot fill:#f8d7da,stroke:#a71d2a,color:#111
    class C,D,E,F,G,H,I,J hot
```

Each audio frame represents 80 ms of speech at 24 kHz. The 16-codebook representation requires 15 serial depth predictions after the semantic codebook. Those predictions are dependent, so naïvely parallelizing them would change the model. The practical optimization target was therefore to reduce work and boundary overhead around the dependency chain.

### 2.2 Original measured baseline

The baseline artifact is `benchmarks/baseline-mps.json`.

| Metric | Torch/MPS baseline |
|---|---:|
| Device / dtype | MPS / float16 |
| Mean RTF | 3.120 |
| Frame median | 230.07 ms |
| Frame p90 | 366.81 ms |
| Frame p95 | 415.05 ms |
| Frame p99 | 517.06 ms |
| Frame maximum | 1,443.06 ms |
| Mean request-to-first-packet | 3,151 ms |
| Mean `generate_frame` stage | 193.55 ms |
| Mean Mimi decode stage | 23.77 ms |
| Mean streaming-text stage | 152.96 ms per invocation |

This was not real-time. It also demonstrated why mean RTF alone was insufficient: the p99 frame interval was more than six times the 80 ms audio cadence.

## 3. Work Completed by Area

## 3.1 Measurement and benchmark infrastructure

### Implemented

The new `voxtream/utils/benchmark/` package provides:

- `FrameProfiler` based on `time.perf_counter_ns()`.
- Request-level and frame-level timing.
- Stage timing for prompt preparation, text preparation, text streaming, phone reordering, frame generation, Mimi decode, and index updates.
- First-packet timing from request start.
- Distribution statistics: count, mean, median, p90, p95, p99, maximum, minimum, and standard deviation.
- JSON-serializable environment, backend, placement, and case schemas.
- Best-effort environment detection for Python, Torch, platform, chip, macOS version, CPU count, and memory.
- Canonical baseline execution through `voxtream-baseline`.
- Backend and quantization provenance in the result file.

The benchmark now distinguishes at least these concepts:

```mermaid
flowchart LR
    R[Request accepted] --> P[Prompt preparation]
    P --> T[Text preparation]
    T --> F[First decoded frame]
    F --> S[Steady-state frame sequence]
    S --> E[End of stream]

    R -. request-to-first-packet .-> F
    F -. frame compute / interval distributions .-> S
    R -. total RTF .-> E
```

### Why this mattered

The benchmark exposed two different classes of work:

- **Steady-state frame work**, where the production deadline is 80 ms.
- **Startup work**, especially prompt encoding, speaker embedding, phonemization, and phone-transformer prefill.

This prevented startup and steady-state optimizations from being conflated and made the remaining first-packet bottleneck visible.

### Validation

The benchmark profiler, statistics, schema serialization, empty-case behavior, memory-reporting behavior, and aggregation behavior are covered by `tests/test_benchmark_infra.py` and the server/runtime tests.

## 3.2 Evaluation corpus and golden validation

### Implemented

`assets/eval/corpus.json` defines a fixed evaluation corpus containing:

- 12 speaker prompts across English, Chinese, Hindi, Spanish, Arabic, French, German, Japanese, Russian, Portuguese, and Swedish.
- Short, medium, long, punctuation-heavy, digit-heavy, repeated-word, trailing-space, and no-punctuation text cases.
- Streaming and non-streaming cases.
- Speaking-rate cases covering levels 1, 3, 4, 5, and 7, with the full configured rate range documented.
- A six-case golden subset.

`voxtream/utils/eval/golden.py` provides capture and comparison support for intermediate tensors. Comparison now checks:

- Probe names.
- Frame indexes.
- Shapes.
- Dtypes.
- Floating-point values using tolerance rather than exact byte equality.
- Exact equality for non-floating values.

The purpose is not to require sample-identical output across CPU, MPS, and MLX. It is to establish meaningful backend-boundary tolerances and catch structural or numerical regressions.

### Validation

The corpus and golden capture contract are covered by `tests/test_eval_corpus.py`. The current real MLX validation additionally covers the phone, temporal, and depth transformer paths using the actual cached VoXtream checkpoint.

## 3.3 Explicit device and precision control

### Implemented

`select_device()` now supports:

```text
auto -> cuda -> mps -> cpu
cpu
cuda
mps
```

The explicit constructor and environment control use `VOXTREAM_DEVICE`. The device policy is no longer hardcoded inside `SpeechGenerator`.

The dtype policy is now device-specific:

| Device | Default dtype |
|---|---|
| CPU | float32 |
| CUDA | bfloat16 |
| MPS | float16 |

MPS autocast is supported. CUDA graph support is lazily imported only on the CUDA path, avoiding an unnecessary CUDA dependency on Apple execution.

### Compatibility safeguards

- Sidon prompt enhancement falls back to CPU on MPS because its TorchScript path uses float64 behavior unsuitable for MPS.
- Unsupported backend combinations are rejected early.
- MLX requires `device="mps"`.
- MLX and `compile=True` are rejected because the MLX path has its own execution model.
- Quantization is restricted to MLX.
- Quantization bits are restricted to 4 or 8.
- The MLX optional dependency is isolated in the `apple` extra and marked for Python versions supported by the installed MLX package.

## 3.4 Torch-path correctness and hot-loop reductions

Several localized changes reduce overhead without changing model behavior.

### Model state isolation

`MODEL_POOL` now stores factories instead of globally shared transformer instances. Each `Model` receives independent transformer modules and KV-cache state. A compatibility path supports legacy preconstructed entries by deep-copying them.

### Accelerator-correct indexing

`Model.reorder_phone_emb()` now uses a cached, device-correct batch `arange`. The original CPU-default index tensor was both an accelerator correctness risk and a repeated allocation.

### Synchronization reduction

- `pred_shift.item()` is performed once per frame and the resulting host integer is reused.
- Temporal global position is maintained on the host rather than recalculated with `input_pos.max().item()` on every frame.
- Sink attention accepts the host-maintained position.

### Server and client streaming path

The client now separates network receive from playback using `PlaybackBuffer`. The server has:

- Bounded audio queueing.
- One active generation at a time through an async lock.
- Cancellation-aware worker-to-event-loop queue writes.
- Async-safe worker joining via `asyncio.to_thread`.
- Centralized feeder and worker teardown.
- Fixed speaking-rate forwarding.
- Single config response.
- Prompt-root confinement and traversal rejection.
- Temporary base64 prompt cleanup.
- Localhost binding by default.

The playback flow is now:

```mermaid
flowchart LR
    W[WebSocket receive task] --> Q[Bounded PlaybackBuffer]
    Q --> P[Prefill gate]
    P --> C[SoundDevice/CoreAudio callback]
    C --> O[Audio device]
    Q --> M[Queue depth telemetry]
    C --> U[Underrun telemetry]
    W --> X[EOS / cancellation]
```

`PlaybackBuffer` supports configurable prefill, bounded capacity, overflow accounting, EOS handling for short utterances, partial-chunk consumption, and immutable telemetry snapshots.

## 3.5 MLX transformer backend

### Architecture

The MLX work follows a backend-neutral transformer boundary while retaining the existing Python orchestration and Torch-based prompt frontend.

```mermaid
flowchart TD
    G[SpeechGenerator]
    G --> F[Python text and prompt frontend]
    F --> S[Speaker projection]
    G --> A[MLXModelAdapter]
    A --> B[MLXTransformerBundle]
    B --> P[Phone decoder\n6 layers, 8Q / 2KV]
    B --> T[Temporal decoder\n12 layers, 16Q / 4KV]
    B --> D[Depth decoder\n4 layers, 8Q / 2KV]
    B --> H[Semantic and acoustic heads]
    A --> C[MLX Mimi decoder]
    C --> Y[24 kHz float32 frames]

    F -. prompt encode remains Torch .-> TP[Torch Mimi prompt encoder]
    F -. speaker/VAD support .-> CPU[CPU-compatible helpers]
```

### Implemented primitives

The MLX decoder implements the checkpoint-compatible equivalents of:

- RMSNorm with checkpoint `scale` parameters.
- Llama 3.2 scaled RoPE.
- Grouped-query attention.
- Explicit and fused scaled dot-product attention paths.
- SwiGLU MLP.
- Residual transformer layers.
- Append-style KV caches with cache reset.
- Explicit attention masks for prefix and causal execution.

The checkpoint architecture was verified as:

| Transformer | Layers | Query heads | KV heads | Model dim | MLP dim |
|---|---:|---:|---:|---:|---:|
| Phone | 6 | 8 | 2 | 1,024 | 4,096 |
| Temporal | 12 | 16 | 4 | 1,024 | 4,096 |
| Depth | 4 | 8 | 2 | 1,024 | 8,192 |

The loader strictly validates selected checkpoint keys and shapes instead of silently accepting an incomplete load.

### Numerical validation

Real-checkpoint validation passed the following gates:

| Gate | Result |
|---|---:|
| Depth causal prefill maximum absolute error | ~0.0073 |
| Depth cached decode maximum absolute error | ~0.0053 |
| Phone prefix maximum absolute error | ~0.0072 |
| Temporal prefix maximum absolute error | ~0.0221 |
| Temporal semantic-head relative RMSE | ~0.0022 |
| Strict load of phone, temporal, and depth stacks | Pass |

The tolerances reflect cross-framework FP16/FP32 behavior and causal-mask equivalence. They are not claims of bitwise identity.

### Depth-loop optimization

The first MLX implementation crossed between MLX and Torch during every depth-codebook sample. That created approximately 45 framework boundary crossings per frame. The depth loop was then moved entirely into MLX:

```mermaid
sequenceDiagram
    participant A as MLX adapter
    participant D as MLX depth decoder
    participant S as MLX argmax/CFG
    participant T as Torch runtime

    Note over A,T: Original MLX integration
    A->>D: decode depth step
    D-->>T: tensor conversion
    T->>T: acoustic sampling
    T-->>A: tensor conversion
    Note over A,T: repeated for 15 codebooks

    Note over A,T: Optimized integration
    A->>D: depth step 1..15 in MLX
    D->>S: logits
    S->>D: next codebook embedding
    D-->>A: final frame only
    A-->>T: one frame conversion
```

This also corrected the codebook-step position bug where steps after the first used position zero rather than their actual depth position.

### Attention and compilation experiments

- Replaced explicit QK/softmax/V attention with `mx.fast.scaled_dot_product_attention`, which supports GQA natively. The improvement was small because the depth MLP dominates.
- Attempted `mx.compile` for the depth decoder. It was reverted because KV-cache shape changes across the 14 decode variants caused recompilation and made performance worse.
- Fused MLX attention remains in place; MLX compilation is not a production dependency.

## 3.6 Depth-only INT4 quantization

### Discovery

Quantizing all transformer stacks was tested, but activation drift was not acceptable for the temporal stack relative to the limited performance benefit:

| Stack | INT4 group 32 relative RMSE |
|---|---:|
| Phone | 8.9% |
| Temporal | 24.9% |
| Depth | 6.2% |

The production configuration therefore quantizes only the depth transformer, which is the repeated 15-step hot path.

### Quality gate

The final depth quantization validator compares quantized depth output to FP16 using:

- Eight representative samples.
- Relative RMSE threshold of 0.12.
- Acoustic-token argmax agreement threshold of 0.80 across the 15 acoustic heads.

The real INT4 group-32 result passed:

- Relative RMSE: **0.06347**.
- Acoustic token agreement: **0.8667**.

This is why the final benchmark is described as **quality-safe depth-only INT4**, not all-transformer INT4.

## 3.7 MLX Mimi streaming decoder

### Scope

The latency-critical Mimi decode path was ported to MLX while prompt encoding remains on Torch. This was a deliberate boundary: decode runs once per 80 ms frame, while prompt encoding runs once per request.

The MLX decoder includes:

- Quantizer codebook materialization from `embedding_sum / cluster_usage`.
- Configurable active codebook count.
- Depthwise 25 Hz to 12.5 Hz upsample.
- Decoder transformer with LayerNorm, RoPE, causal attention, LayerScale, and KV cache.
- Streaming causal Conv1d state.
- Streaming ConvTranspose overlap-add state.
- SEANet decoder stages and residual blocks.
- Torch-compatible adapter lifecycle for `decode`, `streaming`, and reset.

The most important correctness issue found during implementation was the SEANet residual block operation order. The correct order is:

```text
ELU -> Conv1d -> ELU -> Conv1d -> residual add
```

Correcting the initial implementation raised single-frame parity from approximately -2.5 dB SNR to approximately **52.7 dB SNR**, with maximum absolute difference around `0.000063` in the FP32 parity test.

### Long-stream validation

Torch-versus-MLX FP32 parity was extended to 130 Mimi frames, crossing the 250-token decoder-transformer context boundary. Separate endurance tests cover 150 frames, reset determinism, codebook reconfiguration, batch mismatch handling, and invalid partial reset behavior.

## 4. Optimization Timeline and Measured Results

The major measured progression is:

```mermaid
xychart-beta
    title "Mean RTF improvement on Apple M5 Pro"
    x-axis [Torch/MPS, MLX FP16, MLX INT4+Mimi exploratory, MLX depth-INT4 quality-gated]
    y-axis "Mean RTF" 0 --> 3.5
    bar [3.120, 0.750, 0.389, 0.411]
```

The exploratory INT4+Mimi run reached 0.389, but the later quality-gated canonical run is the authoritative result because it records depth-only quantization and the final validation policy.

| Stage | Backend / change | Mean RTF | Frame median | Frame p99 | Key outcome |
|---|---|---:|---:|---:|---|
| Baseline | Torch/MPS FP16 | 3.120 | 230.07 ms | 517.06 ms | Not real-time |
| MLX transformer | MLX FP16, Torch Mimi | 0.750 exploratory | 59.6 ms | 74.4 ms | Steady-state deadline reached |
| MLX + fused attention | MLX FP16 with fused SDPA | 0.748 | ~59.6 ms | ~74 ms | Small improvement |
| MLX quantized | All-transformer INT4 experiment | ~0.479 | ~37.9 ms | Informational | Temporal quality drift rejected |
| MLX + Mimi | INT4 exploratory, MLX Mimi | 0.389 | 30.95 ms | 37.44 ms | Codec boundary cut ~7 ms/frame |
| Final quality-gated | Depth-only INT4, MLX Mimi | **0.411** | **35.17 ms** | **41.20 ms** | Reproducible safe configuration |

### Latest canonical run

Artifact: `benchmarks/baseline-mlx-mps-q4g32.json`

Environment:

- Apple M5 Pro.
- 48 GB memory.
- macOS 27.0.
- Python 3.12.13.
- Torch 2.8.0.
- MLX 0.32.x environment.
- MPS device selection for the host-side Torch components.
- MLX transformer and MLX Mimi backends.
- FP16 base arrays.
- Depth transformer INT4, group size 32.
- CFG batch size 2.

Latest aggregate stage timings:

| Stage | Interpretation | Representative result |
|---|---|---:|
| `generate_frame` | Temporal step, semantic sampling, 15-step depth loop, acoustic sampling | ~24 ms |
| `mimi_decode` | MLX streaming codec decode | ~6.1 ms |
| `phone_reorder` | Device-correct phone embedding selection | ~0.09 ms |
| `index_update` | State and token-index update | ~0.4 ms |
| `streaming_text` | Batched text/phone prefill, not per-frame steady state | ~259-516 ms per startup invocation |

The large `streaming_text` values are startup work and occur once in the latest batched implementation for each benchmark case. They should not be interpreted as a recurring 80 ms frame cost.

## 5. Streaming Text Optimization

### Original problem

The original full-stream text path consumed one chunk and recomputed phone embeddings over all accumulated phone tokens. With N incoming chunks, this produced approximately O(N²) phone-transformer work.

### Implemented change

`prepare_streaming_text()` now:

- Collects the first available chunk.
- Drains chunks already buffered through a non-blocking iterator method.
- Preserves the blocking behavior only when it must wait for the first chunk.
- Phonemizes each chunk with its punctuation bookkeeping.
- Runs the phone transformer once over the accumulated available sequence.
- Preserves end-of-text handling, max-length trimming, and CFG duplication.

This recovered the intended behavior for live WebSocket streams while avoiding the earlier regression where a blocking queue iterator would wait for all future text before audio could start.

Measured impact during optimization:

| Version | Mean RTF | Frame p90 | Frame p99 | Main observation |
|---|---:|---:|---:|---|
| Before batched text | 0.920 | 125.62 ms | 185.86 ms | Text recomputation caused frame spikes |
| After batched text | 0.750 | 62.60 ms | 74.36 ms | Tail latency returned under the frame budget |

## 6. Orion / Direct ANE Work

Orion is an experimental direct-ANE path using private Apple APIs. It is not integrated into the production generator and has not been used to produce the reported RTF results.

### Completed scaffold

The VoXtream repository now includes:

- `voxtream/backends/orion/__init__.py` availability and preflight metadata.
- `voxtream/backends/orion/plan.py` binding-plan generation and validation.
- Fixed depth-layer plan support with the minimum decode bucket of 16.
- FP16 `[1, 1024, 1, 16]` input/output ABI representation.
- Alphabetical binding checks.
- Equal allocation-shape checks.
- Packed-prefix checks.
- Explicit rejection of concat, GELU, conv bias, and masked SDPA assumptions.
- Manual QK-softmax-V attention declaration.

```mermaid
flowchart TD
    P[Generate fixed-shape Orion plan] --> V[Validate ABI invariants]
    V --> M[Build MIL graph]
    M --> O[Optimize graph]
    O --> C[Compile private ANE program]
    C --> E[Evaluate IOSurface inputs/outputs]
    E --> G{Whole-frame p99 and quality win?}
    G -- No --> F[MPS/MLX fallback]
    G -- Yes --> X[Experimental Orion backend]
```

### Current status

The current Orion work is a **preflight and binding-plan scaffold**, not a compiled VoXtream layer. The next valid step is a compiler-only fixed-shape layer frontend and validation inside the Orion repository, followed by a hardware compile/evaluation spike. Full VoXtream ANE integration should not begin until one layer proves correct and the program-count budget is understood.

## 7. Validation and Test Coverage

The current lightweight suite contains 94 passing tests and one intentional skip under the installed Torch version.

Covered areas include:

- Apple backend contracts and option validation.
- Benchmark profiler, schema, serialization, and statistics.
- Evaluation corpus loading and golden capture.
- Playback buffer prefill, EOS, overflow, partial chunks, telemetry, and thread safety.
- Text draining and queue-backed full-stream behavior.
- Server speaking-rate validation and forwarding.
- Prompt-root confinement.
- Async worker teardown and event-loop responsiveness.
- Full-stream request serialization.
- MLX Mimi shape, finite-output, reset, codebook, batch, and long-stream behavior when local MLX/Mimi assets are available.
- Historical output regression, skipped unless the exact Torch 2.4.1 environment is present.

The real Apple-native validation command also covers:

- Strict loading of all three transformer stacks.
- Torch-versus-MLX phone prefix parity.
- Torch-versus-MLX temporal prefix and semantic-head parity.
- Torch-versus-MLX depth prefill parity.
- Cached depth decode parity.
- Quantized depth numerical and token-agreement gates.
- MLX Mimi long-stream parity across the transformer cache boundary.

## 8. Current Architecture and Data Boundaries

The current optimized runtime is intentionally hybrid rather than an all-MLX application:

```mermaid
flowchart LR
    TXT[Incremental text] --> PH[Phonemizer and text frontend\nPython / CPU]
    PROMPT[Prompt audio] --> ENC[Torch Mimi prompt encode]
    PROMPT --> SPK[Speaker encoder]
    PH --> PHONE[MLX phone transformer]
    PHONE --> TEMP[MLX temporal transformer]
    TEMP --> SEM[Semantic sampling\nTorch boundary]
    SEM --> DEP[MLX depth transformer\nINT4 group32]
    DEP --> AC[MLX acoustic argmax]
    AC --> MD[MLX Mimi streaming decode]
    MD --> AUDIO[float32 audio frame]
    AUDIO --> BUF[Bounded client playback buffer]
    BUF --> CA[CoreAudio / sounddevice]

    SPK --> TEMP
    ENC --> TEMP
```

The remaining Torch boundaries are deliberate and visible:

- Prompt Mimi encoding.
- Speaker encoder and related prompt preparation.
- Semantic sampling implementation.
- Some Torch tensor orchestration around MLX calls.

The depth loop and Mimi decode, the two repeated frame-level costs, are now native MLX paths.

## 9. What Has Not Been Completed

The project has achieved the steady-state real-time target on the measured M5 Pro workload, but the following work remains before describing the system as production-complete:

### 9.1 Request-to-first-packet latency

The latest mean request-to-first-packet value is approximately 860 ms, above the PRD warm target of 250 ms. Remaining contributors include:

- Prompt Mimi encoding.
- Speaker encoding.
- First phone-transformer prefill.
- First temporal/depth frame startup.
- Backend and model initialization on cold requests.

Potential next steps are prompt-feature caching, warm-session lifecycle design, asynchronous prompt preparation, and separating cold-start readiness from warm request timing.

### 9.2 Long-duration and thermal validation

The current canonical benchmark cases are short. The runtime still needs:

- 60-second synthetic generation.
- 10-minute sustained playback.
- Thermal-state comparison.
- Unified-memory plateau measurement over 100 requests.
- Explicit CoreAudio underrun measurements.
- Cache-rebuild validation beyond the temporal 625-frame window.

### 9.3 Prompt encoder migration

MLX mode still loads a Torch Mimi instance for prompt encoding while using MLX Mimi for decode. This is acceptable for current steady-state performance but duplicates codec resources and leaves a Torch dependency in the Apple-native path. A complete MLX prompt encoder would reduce residency and could improve first-packet latency, but it is not yet implemented.

### 9.4 Semantic sampling boundary

The MLX adapter still converts semantic logits to Torch for the existing sampling logic. The depth acoustic sampling path is already native MLX. Moving semantic sampling to MLX would remove another per-frame boundary, but it must preserve speaking-rate counters, CFG, top-k/top-p behavior, and deterministic validation.

### 9.5 Orion execution

Orion has only reached the planning/preflight stage. It is not a backend choice in the benchmark matrix and should remain behind an explicit experimental flag until compiler-only and hardware tests demonstrate a whole-frame p99 or energy benefit.

### 9.6 Packaging and deployment hardening

The Apple extra and entry points are present, but release packaging still needs clean-environment validation on the supported Python/macOS matrix. The server is intentionally localhost-only by default and should remain behind authentication and TLS if exposed beyond the local machine.

## 10. Recommended Next Work

The highest-value sequence is:

1. **Run a 60-second MLX depth-INT4 plus MLX Mimi endurance benchmark** with frame distributions, memory plateau, and thermal sampling.
2. **Measure real playback**, including startup prefill, CoreAudio callback timing, underrun count, and queue depth.
3. **Reduce warm request-to-first-packet latency**, prioritizing safe prompt-feature caching and warm model/session reuse.
4. **Move semantic sampling to MLX** only after capturing a deterministic Torch reference for CFG and speaking-rate state.
5. **Port or optimize MLX prompt encoding** if startup latency remains the dominant user-visible delay.
6. **Build the Orion compiler-only layer spike** using the validated binding plan, then compare one-layer and full depth-loop projections against MLX.
7. **Keep MPS as the supported fallback** and retain the Torch/MPS benchmark as a regression control.

## 11. Reproducibility Reference

Important artifacts and entry points:

| Artifact | Purpose |
|---|---|
| `docs/apple-silicon-realtime-prd.md` | Original product requirements and backlog |
| `docs/apple-native-optimization-report.md` | This implementation report |
| `benchmarks/baseline-mps.json` | Torch/MPS baseline |
| `benchmarks/baseline-mlx-mps.json` | MLX FP16 exploratory result |
| `benchmarks/baseline-mlx-mps-q4g32.json` | Latest quality-gated depth-only INT4 result |
| `assets/eval/corpus.json` | Fixed quality and regression corpus |
| `voxtream/backends/mlx/` | MLX transformer, Mimi, loader, adapter, and validation code |
| `voxtream/backends/orion/` | Orion availability and ANE binding-plan scaffold |
| `voxtream/utils/benchmark/` | Profiler, schema, environment, statistics, and runner |
| `voxtream/playback.py` | Bounded playback buffer and telemetry |
| `tests/` | Backend, benchmark, corpus, Mimi, playback, server, and text-stream tests |

Representative commands:

```bash
# Run the portable/lightweight test suite.
.venv/bin/python -m pytest tests --ignore=tests/test_run_output_regression.py -q

# Run the historical regression when the exact Torch fixture environment exists.
.venv/bin/python -m pytest tests/test_run_output_regression.py -q

# Validate the real MLX checkpoint paths.
voxtream-mlx-validate --weights /path/to/model.safetensors --config /path/to/config.json

# Run the canonical quality-gated Apple-native benchmark.
voxtream-baseline \
  --device mps \
  --transformer-backend mlx \
  --quantize 32 \
  --quantize-bits 4
```

## 12. Final Assessment

The work has moved VoXtream from a CPU-only Apple fallback to a measured, Apple-native MLX runtime with native streaming Mimi decode, quality-gated depth quantization, bounded playback, and substantially improved service correctness.

The most important achievement is not a single micro-optimization. It is the combination of:

- A measurement system that exposes p99 behavior.
- A backend boundary that allows MLX to replace the repeated transformer work.
- A native Mimi decode path that removes the recurring Torch codec cost.
- A depth-only quantization policy selected by measured quality rather than speed alone.
- Streaming and cancellation changes that prevent the optimized model from being hidden behind fragile transport behavior.

On the measured M5 Pro workload, the steady-state runtime is comfortably faster than real time, with every observed frame interval below the 80 ms audio cadence. The remaining engineering focus should shift from basic throughput to user-visible startup latency, long-session reliability, thermal behavior, playback underruns, and the evidence-gated Orion/ANE experiment.
