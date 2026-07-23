# VoXtream Apple Silicon Real-Time Streaming PRD

**Status:** Draft for implementation

**Target host:** MacBook Pro, Apple M5 Pro, 48 GB unified memory, macOS 27

**Primary workload:** One local, full-stream VoXtream2 synthesis session

**Optimization posture:** Apple-only maximum performance, with a supported MPS baseline and experimental MLX and Orion/ANE backends

**Repository:** `/Users/dekal/tooling/voxtream`

**Reference implementation:** `/Users/dekal/reference/Tooling/voxtream`
**Orion runtime:** `/Users/dekal/tooling/Orion`

## 1. Executive Summary

VoXtream currently chooses CUDA when available and otherwise runs entirely on CPU in float32. It does not select Apple's Metal Performance Shaders backend, so the M5 Pro GPU is unused. The generation path produces one 80 ms Mimi audio frame at a time. Every frame requires one temporal-transformer step, 15 serial depth-transformer steps for 16 Mimi codebooks, semantic and acoustic sampling, one streaming Mimi decode, and a device-to-host audio transfer. This serial, launch-heavy loop is the principal optimization target.

The product goal is uninterrupted, low-latency, single-stream speech synthesis on the target Mac. Whole-utterance throughput is secondary. Success requires comfortably faster-than-real-time sustained generation, bounded frame jitter, no playback underruns after startup, low request-to-audio latency, and no material quality regression.

Delivery is staged:

1. Establish trustworthy end-to-end measurement and output-quality fixtures.
2. Restore and harden the prior MPS work, including Apple-safe dtype and component placement.
3. Remove avoidable synchronization, allocation, and streaming-service overhead.
4. Profile and tune component placement across CPU and MPS.
5. Evaluate selective PyTorch compilation without making it a correctness dependency.
6. Implement an MLX transformer spike if tuned MPS lacks sufficient real-time margin.
7. Implement an Orion direct-ANE spike for fixed-shape transformer kernels and compare it against MPS and MLX.
8. Adopt MLX or Orion only when it wins on steady-state p99 frame latency, power, and quality on the exact target machine.

MPS remains the production fallback throughout. Direct ANE uses private Apple frameworks and is therefore experimental, machine/OS-sensitive, and unsuitable as the only execution path.

## 2. Problem Statement

### 2.1 Current behavior

`SpeechGenerator.__init__` in `voxtream/generator.py` selects:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

On Apple Silicon this means:

- VoXtream transformers run on CPU in float32.
- Both Mimi instances run on CPU in float32.
- ReDimNet speaker encoding runs on CPU in float32.
- CUDA graphs and CUDA-specific compilation are unavailable.
- MPS, MLX, and ANE are not used.
- The WebSocket client performs blocking playback writes in its receive loop.
- Existing benchmarks do not measure frame jitter, underruns, stage latency, or memory pressure.

### 2.2 Frame-level workload

The default configuration has:

| Property | Value |
|---|---:|
| Output sample rate | 24,000 Hz |
| Mimi frame duration | 80 ms |
| Frames per second | 12.5 |
| Codebooks | 16 |
| Depth steps per frame | 15 |
| Maximum generated duration | 60 s |
| Maximum frames per request | 750 |
| CFG batch size | 2 |

Each generated frame traverses:

1. Streaming text availability and phoneme preprocessing.
2. Phone-embedding selection and reordering.
3. Speaking-rate state update.
4. Sink-attention context and temporal KV-cache management.
5. One temporal-transformer decode step.
6. Semantic token and duration-state sampling.
7. Fifteen dependent depth-transformer decode steps.
8. Mimi streaming decode.
9. Conversion to float32 CPU NumPy audio.
10. Transport and playback buffering.

The 15 depth steps are autoregressively dependent and cannot be naively parallelized. Optimization must reduce per-step work, launch overhead, memory traffic, and host synchronization.

### 2.3 User problem

The target user needs local, responsive speech that can begin while text is still arriving and continue without audible stalls. Average RTF alone is insufficient: a stream with RTF 0.7 can still underrun if periodic frames exceed the playback budget. The system must optimize tail latency and buffer health, not only arithmetic throughput.

## 3. Product Goals

### 3.1 Primary goals

- Run one full-stream VoXtream2 session continuously on an M5 Pro.
- Start audible playback quickly after text and prompt are available.
- Maintain sufficient compute headroom to absorb scheduler and cache-rebuild spikes.
- Support dynamic speaking-rate updates during an utterance.
- Preserve prompt voice identity, intelligibility, pacing behavior, and stability.
- Expose reproducible backend and component-placement controls.
- Produce measurements that explain where each 80 ms frame is spent.
- Explore direct ANE execution through Orion when it improves the actual stream.

### 3.2 Secondary goals

- Keep the WebSocket protocol usable for a local client.
- Support repeat synthesis with the same prompt through safe prompt caching.
- Minimize energy use and thermal degradation during sustained sessions.
- Preserve CPU and CUDA behavior unless a change is explicitly Apple-only.
- Make backend experiments independently reversible.

### 3.3 Non-goals

- Multiple simultaneous synthesis sessions in the initial release.
- Dynamic multi-request batching.
- Training or finetuning on the Mac.
- Changing model weights or retraining solely to hit performance goals.
- Replacing eSpeak phonemization.
- Prompt enhancement optimization in the frame hot path.
- Public support guarantees for direct private ANE APIs.
- Exact sample equality across CPU, MPS, MLX, and ANE stochastic generation.

## 4. Personas and Use Cases

### 4.1 Primary persona

A local application developer runs VoXtream on the target Mac to speak text generated incrementally by another local process. There is one active voice. The user values low latency, no dropouts, privacy, and predictable resource use.

### 4.2 Core use cases

**UC-1: Warm local conversation**
A prompt voice has already been prepared. Text arrives in phrase-sized chunks. Playback starts quickly and remains uninterrupted.

**UC-2: Cold application start**
Models load, backend programs compile or warm, prompt features are prepared, and the first request reports visible readiness progress.

**UC-3: Dynamic speaking rate**
The caller modifies syllables-per-second during synthesis without resetting the stream or producing a discontinuity.

**UC-4: Repeated voice**
Many sequential utterances use the same prompt. Cached prompt codes and speaker embedding remove repeated preprocessing without stale or unsafe cache reuse.

**UC-5: Backend diagnosis**
The developer runs one command to compare CPU, MPS eager, MPS compiled, hybrid placement, MLX, and Orion/ANE where available.

## 5. Definitions and Metrics

### 5.1 Timing definitions

| Metric | Definition |
|---|---|
| Request-to-first-packet | Time from accepted synthesis request to the first audio frame available to transport |
| Ready-to-first-frame | Time from completed prompt/text preprocessing to first decoded audio frame |
| Frame compute latency | Time to generate and decode one 80 ms audio frame |
| Packet inter-arrival time | Wall time between consecutive frames becoming available |
| Real-time factor | Total generation wall time divided by generated audio duration |
| Playback start latency | Time from request acceptance to first sample submitted to CoreAudio |
| Underrun | Playback callback requests samples when the jitter buffer cannot satisfy it |
| Jitter-buffer depth | Queued playable audio duration at each callback |
| Cache-rebuild spike | Frame latency caused by sink-attention temporal-cache reconstruction |

### 5.2 Performance targets

Targets apply after model initialization and backend warmup unless marked cold.

| Requirement | Target | Stretch |
|---|---:|---:|
| Sustained RTF, 60 s utterance | <= 0.65 | <= 0.45 |
| Mean frame compute latency | <= 52 ms | <= 36 ms |
| p95 frame compute latency | <= 65 ms | <= 50 ms |
| p99 frame compute latency | <= 75 ms | <= 60 ms |
| Maximum non-rebuild frame | < 80 ms | < 70 ms |
| Warm request-to-first-packet | <= 250 ms | <= 150 ms |
| Warm playback start latency | <= 350 ms | <= 225 ms |
| Playback underruns after start | 0 per 60 s | 0 per 10 min |
| Initial jitter buffer | <= 240 ms | <= 160 ms |
| Memory growth over 100 requests | <= 5% after warm plateau | <= 2% |
| Thermal 10-minute RTF regression | <= 15% | <= 8% |

The p99 target is intentionally below the 80 ms production cadence. A backend that only meets average RTF but regularly misses frame deadlines does not pass.

### 5.3 Quality gates

No optimized backend may ship without all of the following:

- No NaN, Inf, invalid token, or Mimi decode failure in the endurance corpus.
- No new repeated-frame or stuck-state failures relative to baseline.
- No material increase in word error rate on the fixed evaluation corpus.
- Speaker-similarity score remains within an agreed tolerance of CPU float32.
- Speaking-rate output remains within tolerance at configured rates 1 through 7.
- Human AB evaluation finds no systematic metallic artifacts, clicks, missing phonemes, or timing discontinuities.
- Deterministic greedy/debug mode meets defined tensor-level tolerances at backend boundaries.

Initial numerical tolerances must be derived empirically from MPS FP16 output. They must not be selected after seeing only the preferred backend's results.

## 6. Constraints and Assumptions

### 6.1 Hardware and software

- Target is Apple M5 Pro with 48 GB unified memory.
- Development and release benchmarks record exact macOS, Python, PyTorch, MLX, Orion, and package versions.
- PyTorch currently supports `>=2.4,<2.9`; Apple behavior varies materially by version.
- MPS commonly uses FP16 for performance and operator coverage.
- Unified memory does not remove synchronization or layout-conversion costs.
- Prompt enhancement may remain on CPU because Sidon contains float64/TorchScript behavior unsuitable for MPS.

### 6.2 Model invariants

- Model weights and token IDs remain unchanged.
- CFG creates conditional/unconditional batch size 2.
- Temporal KV cache and Mimi streaming state are request-stateful.
- The single generator is not safe for concurrent generation.
- Fifteen depth codebook predictions are serially dependent.
- Audio is emitted in fixed 80 ms frames at 24 kHz.

### 6.3 Orion/ANE constraints

Direct ANE work uses Orion and private Apple APIs. Current known constraints include:

- MIL tensors use channel-first IOSurface layouts, typically `[1, C, 1, S]`.
- ANE evaluation has a minimum practical IOSurface allocation near 49 KB; decode commonly uses a sequence bucket of 16.
- Multi-input and multi-output surfaces need equal allocation sizes.
- Surface binding follows alphabetical MIL parameter/variable names.
- Smaller declared tensors occupy a packed prefix, not a padded row-stride layout.
- MIL `concat` is rejected; multi-output or alternative graph structure is required.
- SDPA causal masks can be ignored; attention must be manually decomposed.
- Weights are baked into compiled programs.
- A process has an empirical compile-call ceiling near 119.
- Private framework behavior can change across macOS releases.

VoXtream's three transformers total 22 layers. A naive two-program-per-layer design plus separate variants can rapidly consume the compile budget. The Orion design must minimize program count and precompile only fixed required variants.

## 7. Current Architecture Findings

### 7.1 Device and precision

- `voxtream/generator.py` selects only `cuda` or `cpu`.
- `voxtream/utils/generator/helpers.py` maps CPU to float32 and CUDA to bfloat16.
- Autocast is enabled only for CUDA.
- All major models are placed on the same device and dtype.
- `moshi.utils.compile.CUDAGraphed` is imported unconditionally.

### 7.2 Transformer hot path

- `Model.generate_frame` performs one temporal step and 15 depth steps.
- `sample_acoustic_token` computes softmax before argmax, although argmax of logits is equivalent for positive temperature.
- `frame` grows through `torch.cat` in every depth iteration.
- `curr_pos`, masks, repeats, and small tensors are repeatedly allocated.
- `reorder_phone_emb` creates a CPU `torch.arange`, which is incorrect for accelerator indexing and costly per frame.
- Sink attention calls `.item()` on `input_pos.max()` each frame.
- `pred_shift.item()` is called in two runtime functions.

### 7.3 Mimi and prompt path

- Two Mimi model instances remain resident: one for prompt encoding and one for streaming decode.
- Every output frame is decoded, cast to float32, copied to CPU, and converted to NumPy.
- Prompt caching is disabled by default.
- Current prompt cache behavior is not sufficiently versioned or concurrency-safe for production reuse.

### 7.4 Streaming service

- Server generation runs in a background thread.
- The audio queue is bounded at eight frames, or about 640 ms.
- The server sends the config frame twice.
- No singleton semaphore protects shared generator state.
- Text input is unbounded.
- Cancellation does not reliably stop generation.
- The client blocks the async receive loop in `sounddevice.OutputStream.write`.
- The client has no separate jitter buffer, underrun count, or queue-depth telemetry.

### 7.5 Prior experimental implementation

The reference tree contains useful work to recover:

- MPS device selection and FP16 mapping.
- MPS autocast and optional MPS `torch.compile` paths.
- Lazy CUDA-only graph imports.
- Sidon CPU fallback on MPS.
- Host-maintained global position and one `pred_shift.item()` per frame.
- Cached, device-correct batch indices.
- Cached sink positions and masks.
- Fresh transformer factories in `MODEL_POOL`.
- More complete benchmark environment and JSON reports.
- A bounded server queue and singleton generation semaphore.
- Safer prompt cache metadata and non-pickle archive format.

These changes are inputs, not automatically trusted patches. They lack measured M-series results and require current-tree integration and validation.

## 8. Proposed Architecture

### 8.1 Backend strategy

Introduce explicit component backends rather than one global device string.

```text
Streaming session
  -> text and phoneme frontend (CPU)
  -> prompt feature provider (CPU/MPS, cached)
  -> phone encoder backend (MPS/MLX/ANE)
  -> frame generator backend (MPS/MLX/ANE)
       -> temporal transformer
       -> semantic sampler
       -> depth transformer loop
       -> acoustic sampler
  -> Mimi decode backend (MPS/CPU, later MLX if justified)
  -> bounded audio ring buffer
  -> CoreAudio callback
```

The frame generator boundary should accept and return tensors/state without NumPy conversion. Audio conversion belongs at the playback or transport boundary.

### 8.2 Backend modes

| Mode | Purpose | Initial status |
|---|---|---|
| `cpu` | Numerical reference and fallback | Existing |
| `mps` | Supported Apple production path | Required |
| `mps-compiled` | Opt-in selective compile experiment | Experimental |
| `hybrid` | Per-component CPU/MPS placement | Required for tuning |
| `mlx` | Apple GPU-native transformer backend | Spike |
| `orion-ane` | Direct ANE transformer kernels | Spike/private |

### 8.3 Configuration

Configuration must support:

```text
backend
model_device
model_dtype
mimi_encode_device
mimi_decode_device
speaker_encoder_device
compile_mode
prompt_cache_root
audio_queue_frames
playback_prefill_frames
benchmark_trace
```

Defaults must be safe. Do not default to `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`; disabling allocator safety can destabilize the entire system.

### 8.4 State ownership

Create one session state object per active generation containing:

- Temporal and depth KV-cache state.
- Sink-attention state.
- Mimi decoder streaming state.
- Semantic-code delay state.
- Phone position and repeat counters.
- Speaking-rate state.
- Cancellation token.
- Timing trace and queue telemetry.

The first release still allows one active session, but explicit ownership prevents accidental state sharing and makes backend testing tractable.

### 8.5 Playback architecture

The local playback path should use:

1. A receiver/generator producer.
2. A bounded single-producer/single-consumer audio ring buffer.
3. A CoreAudio callback that never blocks on network, disk, or inference.
4. Configurable startup prefill, initially two frames/160 ms.
5. Underrun, high-water, low-water, and callback timing counters.

Playback buffering must not hide compute regressions. Reports include both raw frame timing and user-visible underruns.

## 9. Backend Design

### 9.1 MPS baseline

The MPS implementation is the first production milestone:

- Explicit `auto`, `cpu`, `cuda`, and `mps` selection.
- FP16 model dtype on MPS, validated component by component.
- CPU fallback for unsupported auxiliary operations.
- Lazy CUDA-only imports.
- No MPS cache flush in the per-request default path.
- MPS synchronization only at benchmark boundaries or required host transfers.
- Optional eager versus selective compiled execution.

### 9.2 Hybrid placement

Measure at least these placements:

| ID | Transformer | Mimi prompt | Mimi decode | Speaker encoder |
|---|---|---|---|---|
| H1 | MPS FP16 | MPS FP16 | MPS FP16 | MPS/FP32 islands |
| H2 | MPS FP16 | CPU FP32 | MPS FP16 | CPU FP32 |
| H3 | MPS FP16 | CPU FP32 | CPU FP32 | CPU FP32 |
| H4 | CPU FP32 | CPU FP32 | MPS FP16 | CPU FP32 |

Prompt preparation is not a steady-state hot path, so CPU placement is acceptable if it reduces compatibility risk without materially harming warm first-packet latency. Mimi decode placement is critical because it runs every 80 ms.

### 9.3 MLX backend

MLX is the preferred GPU-native rewrite candidate if PyTorch MPS launch overhead remains high. Initial scope is transformer inference only:

- Import safetensors into MLX arrays.
- Implement Llama 3.2-compatible RMSNorm, RoPE, GQA, attention, and SwiGLU MLP.
- Match Torchtune projection layouts and state dictionary names.
- Implement explicit fixed-shape KV caches.
- Implement the temporal step and serial depth loop.
- Keep text, prompt, Mimi, and playback in existing Python/PyTorch paths initially.

Cross-framework transfers must be measured. A backend that saves transformer time but incurs one or more blocking copies per depth step is invalid. PyTorch-to-MLX exchange should occur at coarse boundaries, ideally through shared buffers or one conversion per frame, not per codebook.

### 9.4 Orion/ANE backend

Orion is evaluated as a direct ANE transformer accelerator. The likely practical boundary is hybrid:

- CPU performs text handling and control flow.
- MPS or CPU performs embeddings and operations that are inefficient to dispatch.
- ANE runs fused transformer layer programs.
- CPU or MPS performs sampling.
- MPS or CPU runs Mimi decode.

The first Orion spike must answer these questions before full porting:

1. Can a VoXtream Llama 3.2 layer be represented accurately in Orion MIL with RMSNorm, RoPE, GQA, and SwiGLU?
2. Can fixed decode bucket 16 produce lower end-to-end latency than MPS for batch 2 and width 1024?
3. Does IOSurface packing/unpacking dominate a one-token temporal step?
4. Can depth cache reset and 15 serial steps run within the frame budget?
5. How many compiled programs are needed for 6 phone, 12 temporal, and 4 depth layers?
6. Can program count remain below the compile ceiling with all required prefill/decode shapes?
7. Can cache state remain on ANE-compatible surfaces across steps?

Recommended program strategy:

- Compile fixed programs once at startup.
- Fuse complete layer operations where SRAM and compiler limits permit.
- Use one shared program per layer/shape with baked weights.
- Avoid separate programs for every codebook unless required by codebook-specific weights.
- Keep the codebook-specific output head outside ANE initially.
- Use explicit decomposed attention rather than ANE SDPA masks.
- Generate a binding plan with sorted names, dtypes, shapes, and allocation bytes.
- Treat every ANE call as fallible and preserve a complete MPS fallback.

Direct ANE is accepted only if it improves whole-frame p99 or energy at equivalent quality. Higher kernel TFLOPS alone is not sufficient.

## 10. Benchmark and Evaluation Plan

### 10.1 Benchmark layers

**Layer A: Operator microbenchmarks**

- RMSNorm.
- RoPE application.
- QKV projections.
- One-token GQA attention with KV cache.
- Temporal MLP.
- Depth MLP.
- Semantic head and sampling.
- Acoustic head and greedy sampling.
- Mimi one-frame decode.
- Device-to-host 1,920-sample transfer.

**Layer B: Component benchmarks**

- Phone encoder prefill by text length.
- Temporal prefill and decode.
- Full 15-step depth loop.
- Mimi prompt encode.
- Mimi streaming decode.
- Speaker encoder.
- Sink-cache rebuild.

**Layer C: Frame benchmark**

- One warmed frame with representative cache length.
- 750-frame synthetic endurance.
- Breakdown by stage.
- p50, p90, p95, p99, max, and histogram.

**Layer D: End-to-end stream**

- Real streamed text with configurable chunk cadence.
- Prompt preparation included and excluded.
- CoreAudio playback and underrun tracking.
- 10-minute thermal run.

### 10.2 Workload matrix

| Dimension | Values |
|---|---|
| Prompt length | 3 s, 10 s, 20 s |
| Text mode | Complete, word chunks, phrase chunks |
| Text cadence | Immediate, 50 ms, 100 ms, 250 ms |
| Speaking rate | Default, 2, 4, 7 syllables/s, dynamic sweep |
| Utterance duration | 5 s, 30 s, 60 s, repeated 10 min |
| Backend | CPU, MPS, compiled MPS, hybrid, MLX, Orion |
| Prompt cache | Cold, warm |
| Thermal state | Cold machine, warmed 10 min |

### 10.3 Benchmark provenance

Every machine-readable report records:

- Schema version and timestamp.
- Git revision and dirty state.
- Hardware model, chip, RAM, and power mode.
- macOS version and build.
- Python, PyTorch, torchaudio, Moshi, MLX, and Orion revisions.
- Backend and actual component placement.
- Dtypes and compile modes.
- Model, Mimi, and prompt hashes.
- Workload dimensions.
- Warmup count and measured sample count.
- Thermal and memory snapshots where available.
- Whether fallback occurred.

### 10.4 Regression policy

- Latency metrics are lower-is-better.
- Throughput and buffer headroom are higher-is-better.
- Quality metrics have explicit bounded tolerances.
- Benchmark failure or backend fallback cannot be recorded as a passing result for the requested backend.
- CI smoke tests check correctness; target-Mac scheduled tests enforce performance.
- Baselines are backend- and environment-scoped, append-only records with an explicitly selected comparison baseline.

## 11. Functional Requirements

### FR-1 Backend selection

The caller can select `auto`, `cpu`, `cuda`, `mps`, `mlx`, or `orion-ane`. Invalid or unavailable backends fail with a clear message. `auto` selects CUDA, then MPS, then CPU; experimental backends require opt-in.

### FR-2 Component placement

Transformer, Mimi encode, Mimi decode, and speaker encoder placements can be independently selected for benchmark experiments. Unsupported combinations fail during initialization, not mid-stream.

### FR-3 Streaming continuity

After playback begins, generation must continue until EOS, cancellation, or an explicit error. Buffer depth and underruns are observable.

### FR-4 Cancellation

Client disconnect or local cancellation stops text feeding, generation, transport, and playback promptly and releases session state.

### FR-5 Prompt reuse

Prompt cache entries are keyed by prompt content and all relevant model/preprocessing revisions. Writes are atomic and never use pickle.

### FR-6 Backend fallback

Experimental backend initialization failure may fall back only when explicitly configured. The actual backend is reported. Mid-session fallback must either be transactional or restart the request; it must not continue from partially mutated caches.

### FR-7 Diagnostics

The runtime exposes per-stage frame timings, current queue depth, underrun count, memory, backend, dtype, and cache-rebuild events without enabling per-frame blocking synchronizations in normal mode.

### FR-8 Quality comparison

A deterministic debug pathway emits intermediate tensors for CPU-versus-backend comparison at phone embeddings, temporal output, semantic logits, depth outputs, token frame, and Mimi PCM.

## 12. Reliability and Safety Requirements

- Do not use `PYTORCH_ENABLE_MPS_FALLBACK=1` in performance qualification; silent CPU fallback invalidates measurements.
- Do not default `PYTORCH_MPS_HIGH_WATERMARK_RATIO` to `0.0`.
- Do not call `torch.mps.empty_cache()` after every request by default.
- Do not expose one mutable generator to concurrent requests.
- Do not use pickle for prompt caches.
- Do not permit unbounded text or audio queues.
- Do not perform blocking playback writes in the event-loop receiver.
- Do not claim ANE execution when any required Orion program fell back.
- Do not continue after partial ANE cache mutation without rollback or full cache rebuild.
- Do not compile unbounded ANE shape variants in one process.
- Validate all ANE buffer sizes, sorted bindings, dtypes, and packed-prefix writes.

## 13. Detailed Backlog

Priorities use P0 (release blocker), P1 (high), P2 (medium), and P3 (research). Estimates are relative engineering days and exclude long hardware endurance runs.

### Epic A: Measurement Foundation

#### VXRT-A001: Define benchmark result schema

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** None
- **Work:** Add a versioned JSON schema covering environment, backend, placement, workload, stage metrics, quality metrics, and fallback state.
- **Acceptance:** A report can reproduce the exact command and distinguishes requested from actual backend.

#### VXRT-A002: Replace benchmark timing with monotonic clocks

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** A001
- **Work:** Standardize on `time.perf_counter_ns` in Python and monotonic Mach timing in native code.
- **Acceptance:** All durations use one documented monotonic source and are reported in nanoseconds internally.

#### VXRT-A003: Add request and frame timelines

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** A001
- **Work:** Instrument prompt load, phonemization, phone encode, temporal step, semantic sample, depth loop, Mimi decode, host transfer, queue wait, transport, and playback callback.
- **Acceptance:** A single trace reconciles to total wall time within 2% without changing RTF by more than 3% when summary tracing is enabled.

#### VXRT-A004: Add frame latency distribution reporting

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A003
- **Work:** Report p50/p90/p95/p99/max, cache-rebuild frames, and histograms rather than means alone.
- **Acceptance:** Reports identify every frame over 80 ms and its stage breakdown.

#### VXRT-A005: Measure true request-to-first-packet

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** A003
- **Work:** Separate end-to-end first packet from generator-internal first-frame time.
- **Acceptance:** Cold/warm and cached/uncached measurements are unambiguous.

#### VXRT-A006: Add memory telemetry

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** A001
- **Work:** Record RSS, MPS allocated/driver memory where APIs permit, and memory before/after initialization and requests.
- **Acceptance:** A 100-request run reports plateau and growth.

#### VXRT-A007: Add thermal endurance harness

- **Priority:** P1
- **Estimate:** 1.5 days
- **Dependencies:** A004, A006
- **Work:** Run repeated 60 s streams for at least 10 minutes with periodic performance and system telemetry.
- **Acceptance:** Report compares first and final two minutes and flags >15% RTF regression.

#### VXRT-A008: Add component microbenchmarks

- **Priority:** P1
- **Estimate:** 3 days
- **Dependencies:** A003
- **Work:** Isolate temporal step, depth loop, Mimi decode, host transfer, speaker encoder, and phone encoder.
- **Acceptance:** Component sums explain at least 90% of steady-state frame wall time.

#### VXRT-A009: Add target-Mac baseline command

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A001-A005
- **Work:** Provide one documented command that runs the canonical corpus and writes a report directory.
- **Acceptance:** Repeated warm runs vary by less than 10% at p50 under controlled conditions.

#### VXRT-A010: Add enforceable regression comparisons

- **Priority:** P1
- **Estimate:** 1.5 days
- **Dependencies:** A001, A009
- **Work:** Compare directional metrics, fail on incomplete runs/fallbacks, and support exploratory warn-only mode.
- **Acceptance:** A synthetic 20% latency regression fails; a 20% throughput improvement passes.

### Epic B: Quality and Correctness Baselines

#### VXRT-B001: Build fixed evaluation corpus

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** None
- **Work:** Select prompts, languages, text lengths, punctuation, rates, and dynamic-rate cases.
- **Acceptance:** Corpus covers at least 12 prompt/text pairs and all key stream modes.

#### VXRT-B002: Add deterministic greedy/debug generation mode

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** B001
- **Work:** Remove stochastic variance for backend tensor comparisons without changing normal defaults.
- **Acceptance:** CPU reruns produce stable token frames and PCM within exact or documented tolerance.

#### VXRT-B003: Capture intermediate golden tensors

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** B002
- **Work:** Save phone embeddings, temporal hidden state, semantic logits/token, selected depth states/tokens, and Mimi output.
- **Acceptance:** Goldens include shape, dtype, model hash, and fixture identity and load without pickle.

#### VXRT-B004: Define backend numerical tolerances

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B003, C005
- **Work:** Establish absolute/relative error and top-k/token agreement rules per boundary.
- **Acceptance:** Tolerances catch intentional perturbations but accept validated MPS FP16 drift.

#### VXRT-B005: Add objective quality metrics

- **Priority:** P1
- **Estimate:** 3 days
- **Dependencies:** B001
- **Work:** Compute intelligibility/WER, speaker similarity, duration/rate error, clipping, NaN, and repeated-frame rates.
- **Acceptance:** One report compares all backends to CPU reference.

#### VXRT-B006: Define human AB protocol

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** B001
- **Work:** Create randomized, blinded evaluation for artifacts, identity, naturalness, and timing.
- **Acceptance:** Protocol defines sample count, raters, acceptance threshold, and tie handling.

#### VXRT-B007: Add 10-minute stability corpus

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** B001
- **Work:** Chain requests and one long-running playback workload to detect cache corruption and repetition.
- **Acceptance:** Zero crashes, invalid tokens, NaNs, or persistent stuck frames.

### Epic C: MPS Correctness Foundation

#### VXRT-C001: Port explicit device selection

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A001
- **Work:** Add `select_device` with `auto`, `cpu`, `cuda`, and `mps`, constructor override, CLI flags, and environment fallback.
- **Acceptance:** Auto selects MPS on the target Mac; unavailable explicit devices fail clearly.

#### VXRT-C002: Add per-device dtype policy

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** C001
- **Work:** Add MPS FP16, CPU FP32, CUDA BF16 defaults and explicit experimental overrides.
- **Acceptance:** Runtime reports actual dtype for every component.

#### VXRT-C003: Lazy-load CUDA graph support

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** C001
- **Work:** Import `CUDAGraphed` and apply KV-cache patches only in CUDA branches.
- **Acceptance:** MPS initialization imports no CUDA-only graph machinery.

#### VXRT-C004: Add MPS autocast policy

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** C002
- **Work:** Enable MPS FP16 autocast only around validated components.
- **Acceptance:** No implicit float64 tensors enter MPS generation.

#### VXRT-C005: Run component compatibility matrix

- **Priority:** P0
- **Estimate:** 3 days
- **Dependencies:** C001-C004, B003
- **Work:** Test transformer, Mimi encode/decode, ReDimNet, VAD, and prompt enhancement separately.
- **Acceptance:** Each component has a supported placement/dtype and quality result.

#### VXRT-C006: Force Sidon prompt enhancement to CPU on MPS

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** C005
- **Work:** Port the reference workaround for float64/TorchScript behavior.
- **Acceptance:** Prompt enhancement works without MPS operator errors and is excluded from steady-state timing.

#### VXRT-C007: Fix model factory state sharing

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** None
- **Work:** Convert `MODEL_POOL` values to factories so each `Model` owns independent transformer/cache state.
- **Acceptance:** Two generators have distinct module and cache object identities.

#### VXRT-C008: Fix accelerator batch indexing

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** C001
- **Work:** Create and cache `reorder_phone_emb` batch indices on the input device.
- **Acceptance:** MPS path has no mixed-device indexing and no per-frame batch `arange` allocation.

#### VXRT-C009: Add MPS smoke and regression tests

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** C005, B004
- **Work:** Add initialization, prompt, short generation, rate control, repeated request, and teardown tests.
- **Acceptance:** Tests skip clearly without MPS and pass on the target Mac.

#### VXRT-C010: Document allocator policy

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** A006
- **Work:** Document safe memory controls and prohibit high-watermark disabling as default guidance.
- **Acceptance:** Runtime starts without unsafe allocator environment mutations.

### Epic D: Hot-Path Optimization

#### VXRT-D001: Collapse duplicate `pred_shift` synchronization

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** C005
- **Work:** Call `.item()` once per frame and pass the host integer to history and index updates.
- **Acceptance:** Profiler shows one fewer host synchronization per frame.

#### VXRT-D002: Track temporal global position on host

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** D001
- **Work:** Pass host `global_pos` into sink attention instead of `input_pos.max().item()`.
- **Acceptance:** No per-frame position `.item()` remains in sink attention.

#### VXRT-D003: Cache static sink mask tensors

- **Priority:** P1
- **Estimate:** 1.5 days
- **Dependencies:** D002
- **Work:** Cache positions and prompt mask; update only the moving recent-window boundary.
- **Acceptance:** Sink-mask allocation/kernel count drops in the frame profile with identical masks.

#### VXRT-D004: Preallocate depth frame output

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B003
- **Work:** Allocate `[batch, num_codebooks]` once per frame and write codebook samples by index instead of repeated concatenation.
- **Acceptance:** Token output matches debug baseline and depth-loop allocations fall.

#### VXRT-D005: Cache depth positions and masks

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** D004
- **Work:** Precompute fixed codebook positions and causal-mask slices for 16 codebooks.
- **Acceptance:** No `arange` or causal mask indexing allocation occurs inside the steady-state depth loop.

#### VXRT-D006: Remove softmax before acoustic argmax

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** B002
- **Work:** Apply greedy argmax directly to CFG-adjusted logits; account for positive temperature equivalence.
- **Acceptance:** Acoustic tokens exactly match baseline for all debug fixtures.

#### VXRT-D007: Reuse phone-index and Mimi-code buffers

- **Priority:** P1
- **Estimate:** 1.5 days
- **Dependencies:** D001
- **Work:** Replace per-frame `torch.tensor`, `repeat`, and short-lived list construction where safe.
- **Acceptance:** Allocation count falls and no state leaks across requests.

#### VXRT-D008: Keep device tensors through decode boundary

- **Priority:** P1
- **Estimate:** 2 days
- **Dependencies:** E001
- **Work:** Let generation return a device tensor internally; move float32/NumPy conversion to transport/playback adapter.
- **Acceptance:** Backend tests can consume device audio without mandatory host conversion.

#### VXRT-D009: Evaluate batched Mimi decode windows

- **Priority:** P2
- **Estimate:** 2 days
- **Dependencies:** A008, D008
- **Work:** Compare one-frame decode with two-frame microbatch while preserving streaming state.
- **Acceptance:** Adopt only if p99 and underruns improve without playback start exceeding target.

#### VXRT-D010: Optimize sink-cache rebuild buffers

- **Priority:** P1
- **Estimate:** 2 days
- **Dependencies:** D003
- **Work:** Replace lists and repeated concatenation with bounded preallocated circular buffers where valid.
- **Acceptance:** Rebuild p99 drops by at least 15% or task is closed with evidence that complexity is unjustified.

#### VXRT-D011: Incrementally cache streaming phone embeddings

- **Priority:** P1
- **Estimate:** 4 days
- **Dependencies:** B003
- **Work:** Avoid recomputing the full accumulated phone-transformer prefix for each text chunk.
- **Acceptance:** Word-at-a-time text cost scales approximately with new tokens, with quality parity.

#### VXRT-D012: Evaluate CFG cost and safe alternatives

- **Priority:** P2
- **Estimate:** 2 days
- **Dependencies:** A008, B005
- **Work:** Measure batch-2 CFG cost and test lower guidance/disabled acoustic CFG only as explicit quality-performance profiles.
- **Acceptance:** No default model behavior changes without passing quality gates.

### Epic E: Real-Time Audio and Server

#### VXRT-E001: Implement bounded playback ring buffer

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** A003
- **Work:** Separate producer and CoreAudio consumer with configurable frame capacity.
- **Acceptance:** Playback callback performs no inference, file, socket, or blocking queue operation.

#### VXRT-E002: Add startup prefill policy

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** E001
- **Work:** Begin playback after configurable 1-3 frame prefill, default two.
- **Acceptance:** Report includes prefill latency and zero underruns on canonical warm stream.

#### VXRT-E003: Add underrun and queue telemetry

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** E001
- **Work:** Track callback underruns, queued samples, low/high water marks, dropped frames, and producer stalls.
- **Acceptance:** Deliberately slowed generation produces measurable underruns and a failing benchmark.

#### VXRT-E004: Decouple WebSocket receive from playback

- **Priority:** P0
- **Estimate:** 1.5 days
- **Dependencies:** E001
- **Work:** Remove blocking `stream.write` from async receive loop.
- **Acceptance:** Network receive continues while playback callback consumes queued audio.

#### VXRT-E005: Add singleton generation semaphore

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** C007
- **Work:** Serialize use of the stateful generator and return busy/queue behavior explicitly.
- **Acceptance:** Two clients cannot mutate one session's caches concurrently.

#### VXRT-E006: Remove duplicate config frame

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** None
- **Work:** Emit protocol config exactly once before audio.
- **Acceptance:** Client and protocol tests observe one config frame.

#### VXRT-E007: Bound text input queue

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** None
- **Work:** Apply a configurable queue limit and backpressure/error policy.
- **Acceptance:** A flooding client cannot grow memory without bound.

#### VXRT-E008: Propagate cancellation

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** E005
- **Work:** Stop feeder, generator, queue writes, and playback on disconnect/cancel.
- **Acceptance:** Cancellation completes within 500 ms and the next request starts cleanly.

#### VXRT-E009: Make queue size configurable

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** E003
- **Work:** Configure server and playback capacities in frames/milliseconds.
- **Acceptance:** Benchmark reports effective capacities and rejects invalid values.

#### VXRT-E010: Add local in-process playback mode

- **Priority:** P1
- **Estimate:** 2 days
- **Dependencies:** E001, E002
- **Work:** Bypass WebSocket serialization for the primary single-machine use case while retaining server mode.
- **Acceptance:** In-process and WebSocket modes share buffering metrics; local mode has no socket copy.

### Epic F: Prompt and Model Lifecycle

#### VXRT-F001: Implement content-addressed prompt cache

- **Priority:** P1
- **Estimate:** 3 days
- **Dependencies:** C005
- **Work:** Cache Mimi codes and speaker embeddings using prompt content, model revision, preprocessing flags, and schema version.
- **Acceptance:** Changed prompt bytes or relevant settings always miss the cache.

#### VXRT-F002: Add atomic cache writes

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** F001
- **Work:** Write in cache directory to a temporary file, fsync as needed, and atomically rename.
- **Acceptance:** Interrupted writes are ignored and never loaded partially.

#### VXRT-F003: Remove pickle cache formats

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** F001
- **Work:** Use typed `allow_pickle=False` archives or safetensors.
- **Acceptance:** Cache loading never enables pickle.

#### VXRT-F004: Benchmark compressed versus raw prompt cache

- **Priority:** P2
- **Estimate:** 1 day
- **Dependencies:** F001
- **Work:** Measure warm latency and storage for NPZ compression versus uncompressed arrays/safetensors.
- **Acceptance:** Default minimizes warm first-packet time under reasonable storage use.

#### VXRT-F005: Evaluate one versus two Mimi instances

- **Priority:** P1
- **Estimate:** 2 days
- **Dependencies:** A006, C005
- **Work:** Test safe reuse, unloading prompt Mimi after preparation, and separate model residency.
- **Acceptance:** Selected lifecycle preserves streaming state and improves memory or latency measurably.

#### VXRT-F006: Add explicit warmup lifecycle

- **Priority:** P0
- **Estimate:** 1.5 days
- **Dependencies:** C005
- **Work:** Warm fixed shapes, report readiness, and avoid first-user-request compilation.
- **Acceptance:** Warm benchmark excludes no hidden first-request compile event.

#### VXRT-F007: Add clean resource teardown

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** E008
- **Work:** Close Mimi streaming context, audio stream, queues, and native backend programs using `try/finally`.
- **Acceptance:** Repeated create/destroy cycles show no growing live resources.

### Epic G: PyTorch MPS Compilation

#### VXRT-G001: Establish eager MPS baseline

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** C009, A009
- **Work:** Record canonical quality/performance before compile experiments.
- **Acceptance:** Baseline report is checked into benchmark artifacts with full provenance.

#### VXRT-G002: Compile temporal step selectively

- **Priority:** P2
- **Estimate:** 2 days
- **Dependencies:** G001, D002-D005
- **Work:** Test static-shape `torch.compile` modes for `_temp_former` only.
- **Acceptance:** Record cold compile, warm p99, recompiles, memory, and quality.

#### VXRT-G003: Compile depth init and step selectively

- **Priority:** P2
- **Estimate:** 3 days
- **Dependencies:** G001, D004-D006
- **Work:** Test static/dynamic variants while detecting graph breaks and recompilation.
- **Acceptance:** No hidden compile during measured stream and no cache corruption.

#### VXRT-G004: Test compiled full frame wrapper

- **Priority:** P3
- **Estimate:** 3 days
- **Dependencies:** G002, G003
- **Work:** Explore capturing sampling and fixed 15-step loop in one graph.
- **Acceptance:** Adopt only if p99 improves at least 10% over best selective mode.

#### VXRT-G005: Add compile cache identity

- **Priority:** P2
- **Estimate:** 1 day
- **Dependencies:** G002
- **Work:** Scope compiled artifacts by Torch/macOS/hardware/model/config identity.
- **Acceptance:** Incompatible artifacts are never silently reused.

#### VXRT-G006: Define compile stop/go gate

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** G002-G004
- **Work:** Select eager or compiled default based on warm p99, startup, memory, and reliability.
- **Acceptance:** Compile becomes default only with >=10% p99 gain and no quality/reliability regression.

### Epic H: MLX Transformer Backend

#### VXRT-H001: Define backend tensor/state interface

- **Priority:** P1
- **Estimate:** 2 days
- **Dependencies:** B003, D008
- **Work:** Specify phone prefill, temporal state, depth state, frame generation, reset, and debug outputs independent of PyTorch modules.
- **Acceptance:** Existing MPS backend can implement the interface without performance regression.

#### VXRT-H002: Build safetensors-to-MLX weight mapper

- **Priority:** P2
- **Estimate:** 3 days
- **Dependencies:** H001
- **Work:** Map embeddings, norms, Q/K/V/O, MLP, semantic head, audio heads, and speaker projection with shape validation.
- **Acceptance:** Every checkpoint tensor is consumed exactly once or explicitly excluded.

#### VXRT-H003: Implement Llama layer primitives in MLX

- **Priority:** P2
- **Estimate:** 5 days
- **Dependencies:** H002
- **Work:** RMSNorm, RoPE, GQA attention, SwiGLU, residuals, and FP16 accumulation policy.
- **Acceptance:** Layer outputs meet B004 tolerances on fixed fixtures.

#### VXRT-H004: Implement MLX KV cache

- **Priority:** P2
- **Estimate:** 3 days
- **Dependencies:** H003
- **Work:** Fixed-capacity temporal and 16-position depth caches with reset/rebuild semantics.
- **Acceptance:** Cache outputs match PyTorch debug generation across rebuild boundaries.

#### VXRT-H005: Implement phone encoder

- **Priority:** P2
- **Estimate:** 3 days
- **Dependencies:** H003, H004
- **Work:** Port dynamic look-ahead mask selection and phone embedding extraction.
- **Acceptance:** Phone embeddings meet tolerance over all text fixture lengths.

#### VXRT-H006: Implement temporal frame step

- **Priority:** P2
- **Estimate:** 3 days
- **Dependencies:** H003, H004
- **Work:** Port sink-context temporal decode and semantic head.
- **Acceptance:** Temporal hidden/logit output meets tolerance at short and rebuilt contexts.

#### VXRT-H007: Implement fixed depth loop

- **Priority:** P2
- **Estimate:** 4 days
- **Dependencies:** H003, H004
- **Work:** Keep all 15 dependent steps and sampling on MLX to avoid framework crossing.
- **Acceptance:** Full 16-codebook frames meet token agreement requirements.

#### VXRT-H008: Integrate hybrid MLX/PyTorch pipeline

- **Priority:** P2
- **Estimate:** 4 days
- **Dependencies:** H005-H007
- **Work:** Connect prompt/text inputs and Mimi output with no per-codebook framework copies.
- **Acceptance:** At most one coarse input and one output crossing occur per generated frame.

#### VXRT-H009: Benchmark and quality gate MLX

- **Priority:** P1
- **Estimate:** 2 days
- **Dependencies:** H008, B005, A009
- **Work:** Compare against best MPS mode.
- **Acceptance:** Continue productization only if MLX improves p99 >=15% or energy >=20% at equal quality.

#### VXRT-H010: Productize or archive MLX spike

- **Priority:** P2
- **Estimate:** 2 days
- **Dependencies:** H009
- **Work:** Add packaging/tests/docs if passing; otherwise preserve report and remove runtime complexity.
- **Acceptance:** Repository has one clear supported outcome, not an unmaintained half-backend.

### Epic I: Orion Direct-ANE Backend

#### VXRT-I001: Freeze Orion integration revision and API

- **Priority:** P2
- **Estimate:** 1 day
- **Dependencies:** H001
- **Work:** Record Orion commit, macOS compatibility, build command, native boundary, and private-API warning.
- **Acceptance:** VoXtream can detect and report Orion availability without loading it by default.

#### VXRT-I002: Add Llama 3.2 graph primitives to Orion

- **Priority:** P3
- **Estimate:** 7 days
- **Dependencies:** I001
- **Work:** Add RMSNorm, RoPE, GQA, SwiGLU, required casts, and weight layouts to Orion graph/compiler frontends.
- **Acceptance:** One width-1024 layer compiles and numerically matches a CPU reference.

#### VXRT-I003: Add generated binding plans

- **Priority:** P0 for ANE
- **Estimate:** 3 days
- **Dependencies:** I002
- **Work:** Emit sorted names, declared shapes/dtypes, common allocation sizes, and packed-prefix metadata from Orion codegen.
- **Acceptance:** Runtime binds by plan rather than hand-maintained array order.

#### VXRT-I004: Enforce Orion ANE validation in active pipeline

- **Priority:** P0 for ANE
- **Estimate:** 2 days
- **Dependencies:** I002
- **Work:** Run ANE-specific validation for inputs, outputs, allocation bytes, unsupported ops, and BLOBFILE offsets before compile.
- **Acceptance:** Deliberately invalid graphs fail before private compiler invocation.

#### VXRT-I005: Add checked IOSurface accessors

- **Priority:** P0 for ANE
- **Estimate:** 2 days
- **Dependencies:** I003
- **Work:** Reject out-of-bounds reads/writes and expose explicit packed-prefix operations.
- **Acceptance:** Tests cover undersized, oversized, mixed-dtype, and misordered surfaces.

#### VXRT-I006: Microbenchmark VoXtream temporal layer on ANE

- **Priority:** P3
- **Estimate:** 4 days
- **Dependencies:** I002-I005
- **Work:** Compile one representative temporal layer at batch 2/decode bucket 16 and measure packing, eval, unpacking, and total latency.
- **Acceptance:** Proceed only if total layer latency projects to a competitive 12-layer step.

#### VXRT-I007: Microbenchmark VoXtream depth layer on ANE

- **Priority:** P3
- **Estimate:** 4 days
- **Dependencies:** I002-I005
- **Work:** Test four-layer repeated decode with cache reset and 15 serial positions.
- **Acceptance:** Projected full depth loop leaves at least 20 ms/frame for temporal, Mimi, and transport.

#### VXRT-I008: Design ANE program-count budget

- **Priority:** P0 for ANE
- **Estimate:** 1 day
- **Dependencies:** I006, I007
- **Work:** Enumerate every phone prefill bucket, temporal prefill/decode, depth init/decode, and utility program.
- **Acceptance:** Startup plan remains below 90 compile calls, leaving safety margin below empirical ceiling.

#### VXRT-I009: Implement ANE program cache identity

- **Priority:** P0 for ANE
- **Estimate:** 2 days
- **Dependencies:** I008
- **Work:** Key programs by canonical weight hash, layer, shape, dtype, Orion revision, OS build, and hardware.
- **Acceptance:** Replacing weights or environment cannot reuse stale programs.

#### VXRT-I010: Implement transactional ANE state updates

- **Priority:** P0 for ANE
- **Estimate:** 4 days
- **Dependencies:** I006, I007
- **Work:** Stage KV/cache mutations and commit only after all required calls succeed, or rebuild from authoritative host state on failure.
- **Acceptance:** Injected failures at every layer recover via MPS without mixed cache state.

#### VXRT-I011: Implement temporal ANE backend

- **Priority:** P3
- **Estimate:** 6 days
- **Dependencies:** I006, I008-I010
- **Work:** Run temporal layers on ANE with fixed surfaces and host/MPS semantic head initially.
- **Acceptance:** Hidden states meet tolerance and the path reports zero hidden fallbacks.

#### VXRT-I012: Implement depth ANE backend

- **Priority:** P3
- **Estimate:** 7 days
- **Dependencies:** I007-I010
- **Work:** Execute four-layer depth transformer across 15 dependent steps while retaining cache surfaces.
- **Acceptance:** Full frame tokens meet quality gate and no per-step program compilation occurs.

#### VXRT-I013: Evaluate head and sampling placement

- **Priority:** P3
- **Estimate:** 3 days
- **Dependencies:** I011, I012
- **Work:** Compare CPU, MPS, and ANE projection placement, including layout-transfer cost.
- **Acceptance:** Select placement by whole-frame p99 rather than isolated kernel speed.

#### VXRT-I014: Integrate Orion backend adapter

- **Priority:** P3
- **Estimate:** 4 days
- **Dependencies:** I011-I013, H001
- **Work:** Add opt-in backend with startup compile/warmup, capability checks, telemetry, cancellation, and fallback policy.
- **Acceptance:** Canonical stream completes and actual ANE/MPS stage split is reported.

#### VXRT-I015: Run ANE quality qualification

- **Priority:** P0 for ANE
- **Estimate:** 3 days
- **Dependencies:** I014, B005-B007
- **Work:** Tensor, objective, endurance, and human comparison against MPS.
- **Acceptance:** All quality gates pass; no coarse top-1-only claim substitutes for sustained comparisons.

#### VXRT-I016: Run ANE performance and energy gate

- **Priority:** P1
- **Estimate:** 3 days
- **Dependencies:** I014, A007, I015
- **Work:** Compare p99, underruns, startup, memory, thermal behavior, and power to best MPS/MLX.
- **Acceptance:** Productize only if p99 improves >=15%, or energy improves >=25% with p99 no worse than 5%.

#### VXRT-I017: Add macOS compatibility guard

- **Priority:** P0 for ANE
- **Estimate:** 1 day
- **Dependencies:** I014
- **Work:** Allow known tested OS builds, fail closed otherwise unless an explicit unsafe override is supplied.
- **Acceptance:** Unsupported OS never silently loads private APIs.

#### VXRT-I018: Productize or archive Orion spike

- **Priority:** P2
- **Estimate:** 2 days
- **Dependencies:** I016, I017
- **Work:** Ship opt-in private backend with warnings and fallback if passing; otherwise retain benchmark report and disable build integration.
- **Acceptance:** No ambiguous unsupported backend remains active.

### Epic J: Packaging, Documentation, and Release

#### VXRT-J001: Add Apple install extra or lockfile

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** C009
- **Work:** Pin a validated Apple dependency set without loosening current constraints blindly.
- **Acceptance:** Fresh target-Mac environment installs reproducibly.

#### VXRT-J002: Add backend CLI and environment documentation

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** C001, E009
- **Work:** Document selection, placement, compile, queue, cache, and diagnostics.
- **Acceptance:** Every option has default, allowed values, and safety notes.

#### VXRT-J003: Add real-time quick-start

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** E010
- **Work:** Provide one local playback command and one WebSocket command.
- **Acceptance:** New user reaches audible streaming and a metrics summary without code edits.

#### VXRT-J004: Add known limitations document

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** G006, H010, I018
- **Work:** State backend status, OS support, private API risk, quality variance, and unsupported concurrency.
- **Acceptance:** Experimental status cannot be mistaken for portable production support.

#### VXRT-J005: Add release qualification command

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A010, B007, E003
- **Work:** Run tests, quality corpus, performance corpus, endurance, and report validation.
- **Acceptance:** Command returns nonzero on any required failure or fallback.

#### VXRT-J006: Publish target-machine baseline report

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** J005
- **Work:** Check in a summarized report plus raw artifact location and exact provenance.
- **Acceptance:** Claims in README link to reproducible measurements.

## 14. Delivery Phases and Gates

### Phase 0: Baseline and correctness

**Scope:** Epics A and B.
**Exit gate:** Reproducible CPU baseline, stage traces, quality corpus, and deterministic boundary comparisons exist.

### Phase 1: Supported MPS stream

**Scope:** Epic C, D001-D008, E001-E008, F006-F007.
**Exit gate:** MPS completes canonical full streams with zero underruns, passes quality gates, and reports actual placement.

### Phase 2: Tuned MPS and lifecycle

**Scope:** Remaining D, E, F, and G.
**Exit gate:** Best eager/compiled/hybrid configuration meets the primary performance targets or has a documented gap.

### Phase 3: MLX decision

**Scope:** Epic H.

**Start gate:** Best MPS p99 is above 65 ms, thermal headroom is poor, or profiling attributes >=40% of frame time to PyTorch dispatch/graph overhead.
**Exit gate:** Productize only with the H009 gain threshold.

### Phase 4: Orion/ANE decision

**Scope:** Epic I.

**Start gate:** Orion layer microbenchmarks project competitive whole-frame latency and program count remains safe.
**Exit gate:** Productize only after transactional fallback, OS guards, complete quality qualification, and I016 gain threshold.

### Phase 5: Release

**Scope:** Epic J.
**Exit gate:** One documented default backend meets requirements; experimental backends are clearly scoped; release qualification passes on the target Mac.

## 15. Prioritization and Critical Path

Critical path:

```text
A001 -> A003 -> A004 -> A009
                  |
B001 -> B002 -> B003 -> B004
                  |
C001 -> C005 -> C009
                  |
D001-D008 -> E001-E003 -> Phase 1 gate
                  |
G001-G006 -> Phase 2 gate
                  |
H001 or I001 research gates
```

The first implementation slice should not begin with MLX or ANE. Without trustworthy p99 stage timing and quality fixtures, backend rewrites cannot be judged and may optimize the wrong component.

## 16. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| MPS operator unsupported or silently falls back | Invalid performance and instability | Component matrix; disable fallback in qualification; explicit hybrid placement |
| FP16 changes generated tokens and quality | Voice or intelligibility regression | Deterministic boundary tests, objective metrics, human AB |
| `torch.compile` recompiles during stream | Severe latency spikes | Fixed shapes, compile counters, warmup, opt-in until proven |
| Depth loop remains launch-bound | Missed frame deadlines | Preallocation, selective compile, MLX/ANE spikes |
| Mimi dominates after transformer optimization | Diminishing return | Independent Mimi benchmark and placement matrix |
| Host transfer forces synchronization every frame | Tail latency | Keep device tensors longer; dedicated output boundary; assess microbatch decode |
| Prompt cache returns stale features | Wrong voice or corrupt output | Content/revision keys, atomic writes, no pickle |
| Shared generator receives concurrent requests | Cache corruption | Singleton semaphore and session ownership |
| Playback buffer hides poor backend performance | Misleading success | Report raw frame p99 and underruns separately |
| ANE private API changes | Crash or wrong output after OS update | Fail-closed OS allowlist, numerical self-test, MPS fallback |
| ANE compile ceiling reached | Runtime instability | Fixed program budget below 90, compile once, no arbitrary shape variants |
| ANE binding/layout error yields silent wrong data | Severe quality/correctness defect | Generated binding plans, checked buffers, golden tensor tests |
| ANE is slower due to dispatch/layout overhead | Wasted engineering | Mandatory layer microbench gates before full port |
| Thermal throttling erases initial gains | Dropouts in long sessions | 10-minute endurance and power-mode provenance |

## 17. Testing Strategy

### 17.1 Unit tests

- Device and dtype selection.
- Component placement validation.
- Independent model factory state.
- Buffer and cache reset semantics.
- Sink masks before and after rebuild.
- Sampling equivalence after softmax removal.
- Prompt cache keys, atomicity, and corruption handling.
- Queue bounds and cancellation.
- Benchmark schema and directional regression logic.
- Orion binding-plan ordering, sizes, and packed-prefix operations.

### 17.2 Integration tests

- CPU and MPS short stream.
- Repeated requests using one initialized generator.
- Dynamic speaking-rate changes.
- Prompt-cache cold/warm behavior.
- WebSocket protocol, one config frame, binary audio, EOS, and errors.
- Client disconnect during text feed and during audio generation.
- Forced backend initialization failure and fallback reporting.
- Sink-cache rebuild during a long stream.

### 17.3 Hardware tests

- Target M5 Pro canonical benchmark.
- Ten-minute thermal stream.
- One hundred sequential requests.
- Sleep/wake and app restart where applicable.
- Low-power and normal power modes recorded separately.
- Orion tests on every supported macOS build.

### 17.4 Performance test hygiene

- Warmup is explicit and excluded by rule, not manually deleted.
- Cold compile and warm steady-state are separate metrics.
- No other heavy workload runs during qualification.
- Raw per-frame samples are retained.
- Backend fallback invalidates the requested-backend result.
- At least three process-level repetitions are used for release claims.

## 18. Observability Output

A successful stream summary should resemble:

```text
backend=mps actual_model=mps:fp16 mimi_decode=mps:fp16
request_to_first_packet_ms=184 playback_start_ms=271
audio_seconds=60.0 rtf=0.48
frame_ms p50=34.1 p95=45.7 p99=58.2 max=71.0
depth_ms p50=22.4 temporal_ms p50=6.8 mimi_ms p50=4.0
sink_rebuilds=4 sink_rebuild_max_ms=66.9
playback_prefill_ms=160 underruns=0 queue_min_ms=91 queue_max_ms=312
rss_mb=6120 mps_driver_mb=4980 fallback=false
```

Normal production mode may aggregate counters to avoid measurement overhead. Trace mode retains frame events for diagnosis.

## 19. Open Questions

1. What exact macOS and PyTorch builds are installed on the target M5 Pro?
2. Does Mimi streaming decode support MPS FP16 without hidden CPU fallback or quality loss?
3. Is ReDimNet faster and stable on MPS when its spectral and batch-normalization islands remain FP32?
4. How often and how severely do sink-cache rebuilds affect p99 on 60 s output?
5. Can the depth loop be captured as one compiled PyTorch/MLX graph despite sampling dependencies?
6. Can PyTorch and MLX share storage without a blocking copy on the deployed versions?
7. Can Orion fuse enough of a width-1024 Llama layer to offset IOSurface layout conversion?
8. Can Orion retain temporal and depth KV state in reusable surfaces without host round trips?
9. What ANE program decomposition fits the compile budget for 22 total transformer layers?
10. Does the M5 Pro ANE generation materially change Orion's measured dispatch/throughput versus the existing M4 Max results?
11. Is two-frame Mimi decoding a net win after adding 80 ms of potential buffering?
12. What minimum startup prefill survives ordinary macOS scheduling noise with zero underruns?

## 20. Recommended First Sprint

The first sprint should complete:

1. VXRT-A001 through A005 and A009.
2. VXRT-B001 through B003.
3. VXRT-C001 through C005, C007, and C008.
4. VXRT-D001 and D002.
5. VXRT-E001 through E003.

Expected outcome: an honest CPU-versus-MPS report on the M5 Pro, audible buffered playback, and enough stage-level data to choose the next optimization rather than guessing.

## 21. Definition of Done

The Apple real-time project is complete when:

- A documented default Apple backend runs one 60 s full stream with zero underruns.
- Warm sustained RTF is <=0.65 and p99 frame compute is <=75 ms on the target M5 Pro.
- Warm playback begins within 350 ms under the canonical cached-prompt workload.
- Dynamic speaking rate works throughout a stream.
- Objective, deterministic, endurance, and human quality gates pass.
- A 10-minute run remains within thermal and memory-growth limits.
- Backend, placement, fallback, queue, and latency telemetry are available.
- CPU reference and MPS fallback remain operational.
- MLX and Orion are either productized behind explicit controls with passing evidence or cleanly archived with decision reports.
- All performance claims link to versioned, reproducible benchmark artifacts.

## Appendix A: Relevant Source Map

| Area | Current path |
|---|---|
| Generator orchestration | `voxtream/generator.py` |
| Model and frame loop | `voxtream/model.py` |
| Transformer factories/sampling | `voxtream/utils/model.py` |
| Runtime updates and Mimi decode | `voxtream/utils/generator/runtime.py` |
| Model/Mimi/speaker loading | `voxtream/utils/generator/setup.py` |
| Device helpers | `voxtream/utils/generator/helpers.py` |
| Sink attention | `voxtream/utils/sink_attention.py` |
| WebSocket server | `voxtream/server.py` |
| Playback client | `voxtream/client.py` |
| Benchmark | `voxtream/benchmark.py` |
| Generator configuration | `configs/generator.json` |
| Prior MPS helpers | `/Users/dekal/reference/Tooling/voxtream/voxtream/utils/generator/helpers.py` |
| Prior benchmark | `/Users/dekal/reference/Tooling/voxtream/voxtream/benchmark.py` |
| Orion overview | `/Users/dekal/tooling/Orion/README.md` |
| Orion constraints | `/Users/dekal/tooling/Orion/docs/ane_constraints.md` |
| Orion compiler/ABI review | `/Users/dekal/tooling/Orion/reports/05-mil-codegen-and-ane-abi.md` |
| Orion inference review | `/Users/dekal/tooling/Orion/reports/09-gpt2-ane-inference.md` |

## Appendix B: Decision Record Template

Each backend decision must record:

```text
Decision:
Date:
Hardware and OS:
Repository revisions:
Requested and actual backend:
Workload:
Quality result:
Cold startup result:
Warm p50/p95/p99/max frame latency:
RTF and underruns:
Memory and thermal result:
Fallbacks or unsupported operations:
Decision: adopt / continue spike / reject
Reason:
Follow-up tasks:
```
