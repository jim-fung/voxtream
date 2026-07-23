# VoXtream Orion / ANE Research and Integration PRD

**Status:** Proposed research and integration plan
**Owner:** VoXtream Apple-native inference workstream
**Target hardware:** Apple Silicon macOS, initially the M5 Pro 48 GB development machine
**Primary repositories:** the VoXtream repository and its sibling `../Orion` checkout
**Document type:** Product requirements document, technical design, research protocol, and implementation backlog
**Last updated:** 2026-07-23

## 1. Executive Summary

VoXtream already has a measured Apple-native MLX path that is faster than real time on the target M5 Pro. The current quality-gated production candidate uses an MLX transformer and MLX Mimi decoder, with depth-transformer INT4 group-size 32 quantization. The canonical result is approximately RTF `0.411`, frame median `35.17 ms`, and frame p99 `41.20 ms` for an 80 ms audio frame cadence.

This PRD defines a deliberately evidence-gated investigation of Orion, a direct private-API Apple Neural Engine runtime. Orion is not yet a VoXtream execution backend. The current VoXtream Orion code only generates and validates a preliminary fixed-shape binding plan. It must not be presented as ANE inference or enabled by default.

The first target is the **VoXtream depth transformer**, not the complete speech generator. The depth transformer is a four-layer, 1024-wide Llama 3.2-style decoder with an autoregressive loop across 15 acoustic codebooks per audio frame. It is the most plausible ANE target because it is repeated, compute-heavy, and latency-sensitive. It is also the riskiest target because each codebook step depends on the previous sampled token and because the current Orion graph primitives do not yet provide a complete RoPE-capable Llama layer.

The research must answer one question before any broad port:

> Can a mathematically complete, fixed-shape Orion depth-layer path improve whole-frame p99 latency or energy enough to justify private-API complexity, without compromising numerical quality, fallback correctness, or operational safety?

The default outcome is **not** “port everything to ANE.” The default outcome is to keep MLX as the supported Apple-native backend and archive Orion if it fails the gates. Orion can become an opt-in experimental backend only after it passes compiler, hardware, numerical, state, performance, energy, thermal, and fallback qualification.

## 2. Decision Summary

### 2.1 Product decision

Build Orion in stages:

1. Freeze the environment, checkpoint, MLX baseline, and evidence schema.
2. Make the Orion ABI explicit through generated binding plans and checked IOSurface helpers.
3. Implement and validate one mathematically complete VoXtream depth layer.
4. Resolve the production classifier-free-guidance batch-2 representation.
5. Measure one layer end to end, including packing, IOSurface setup, ANE evaluation, unpacking, and synchronization.
6. Measure the complete four-layer, 15-step depth loop.
7. Add transactional state and fail-closed fallback before any application integration.
8. Integrate only behind an explicit experimental flag if whole-frame gates pass.

### 2.2 Non-negotiable stop conditions

Stop the Orion port and retain MLX as the production path if any of the following remains unresolved:

- The graph cannot reproduce the Torch/MLX reference within the defined tensor and token tolerances.
- Input/output binding order, allocation size, dtype, or packed-prefix behavior cannot be represented in a generated plan.
- ANE failure can leave depth state, KV state, or emitted audio in a mixed backend condition.
- The projected complete depth loop does not leave at least `20 ms` of the `80 ms` frame budget for temporal generation, Mimi, orchestration, and transport.
- Whole-frame p99 does not improve by at least `15%`, or energy does not improve by at least `25%` with p99 no worse than `5%` from the MLX baseline.
- Private API behavior is not reproducible on the supported target OS/hardware pair.
- Compile count, cache identity, or process lifetime cannot be controlled safely.

### 2.3 Productization gate

Orion may become an opt-in backend only if all of the following are true:

- Compiler-only tests pass for all production graph shapes and prohibited-operation checks.
- Hardware tests pass for one layer, the complete depth loop, and forced-failure fallback.
- Numerical quality passes sustained tensor, logits, acoustic-token, audio, and human-listening checks.
- The runtime reports actual stage placement and zero silent fallback.
- The whole-stream benchmark passes the p99 or energy gate above.
- The tested OS/build/hardware matrix is explicitly guarded.
- The backend is isolated sufficiently that a private-API crash cannot take down the main streaming process, or the operational decision explicitly accepts that risk.

## 3. Current State and Evidence

### 3.1 VoXtream baseline

The relevant current baseline is:

| Property | Current measured value or design |
|---|---|
| Target | Apple M5 Pro, 48 GB unified memory |
| Audio cadence | 80 ms per Mimi frame at 24 kHz |
| Production candidate | MLX transformer + MLX Mimi decoder |
| Quantization | Depth transformer only, INT4, group size 32 |
| Mean RTF | Approximately 0.411 |
| Frame median | Approximately 35.17 ms |
| Frame p99 | Approximately 41.20 ms |
| Maximum observed frame interval | Approximately 59.64 ms |
| Request-to-first-packet | Approximately 860 ms in the canonical benchmark |
| Current Orion status | Preflight and binding-plan scaffold only; no execution backend |
| MPS role | Fallback and regression-control backend, not the optimization target |

The source artifact for the current result is:

```text
benchmarks/baseline-mlx-mps-q4g32.json
```

The report must record the exact benchmark artifact, Git revision, Orion revision, model revisions, Python/Torch/MLX versions, macOS build, thermal state, power mode, and process launch conditions for every Orion comparison.

### 3.2 VoXtream model target

The depth transformer is configured as follows:

| Parameter | Value |
|---|---:|
| Layers | 4 |
| Model width | 1024 |
| Query heads | 8 |
| KV heads | 2 |
| Head dimension | 128 |
| MLP width | 8192 |
| RMSNorm epsilon | `1e-5` |
| RoPE | Llama 3.2 scaled RoPE, base `500000`, factor `32` |
| Attention | Causal GQA |
| MLP | SwiGLU: `w2(silu(w1(x)) * w3(x))` |
| Codebooks per frame | 16 total, 15 dependent acoustic steps after semantic code |
| Runtime CFG batch | Usually 2 for conditional/unconditional guidance |
| Orion initial decode bucket | 16 sequence slots, minimum required by current Orion evidence |

### 3.3 Orion constraints that shape this PRD

The active Orion documentation and source establish these constraints:

- Direct ANE use is macOS-only and Apple-Silicon-only.
- ANE tensors use the `[1, C, 1, S]` logical layout in current helper APIs.
- A minimum decode allocation equivalent to sequence bucket 16 is required by current evidence.
- All surfaces within a multi-input or multi-output group need uniform allocation sizes.
- Logical data in oversized surfaces must be packed contiguously at the prefix; conceptual stride padding is incorrect.
- Input surfaces are supplied alphabetically by MIL parameter name.
- Output surfaces are supplied alphabetically by MIL variable name.
- MIL `concat` is prohibited.
- MIL causal SDPA masks are not trusted; attention must be decomposed into QK matmul, explicit additive mask, softmax, and value matmul.
- MIL `gelu` is prohibited; activation decomposition is required where applicable.
- Bias embedded in ANE convolution is prohibited by the active compiler conventions.
- BLOBFILE MIL references use offset `64`; the weight dictionary uses the complete blob with its own dictionary offset convention.
- MIL text must be passed as UTF-8 `NSData` to the private runtime.
- Weight data is baked at compile time; replacing files without recompilation is not a valid update mechanism.
- The process has an empirical compile budget of approximately 119 compilations; the implementation must maintain a safety margin and use cache/restart policy.
- The current Orion active compiler path does not automatically emit a complete binding plan or invoke every ANE-specific validation pass.
- Current IOSurface helper functions trust caller sizes; unchecked writes and reads are unacceptable for a production-facing integration.

## 4. Goals

### 4.1 Primary goals

- Determine whether direct ANE execution is competitive with the current MLX depth path when measured end to end.
- Produce a mathematically complete Orion graph for one VoXtream depth layer.
- Make all ANE ABI assumptions explicit, machine-checkable, and generated where possible.
- Establish a reproducible Torch/MLX/Orion numerical comparison harness.
- Demonstrate safe fallback to MLX without mixed or partially committed state.
- Measure latency distribution, first-packet impact, energy, thermal behavior, memory, compile cost, and playback effects.
- Leave a clear productization or archive decision with raw evidence.

### 4.2 Secondary goals

- Improve Orion’s reusable compiler/runtime infrastructure where the changes are generic and justified by the VoXtream spike.
- Establish a repeatable method for future ANE research on the phone or temporal transformers.
- Record private-API compatibility and failure behavior for future maintenance.

### 4.3 Explicit non-goals

- Do not port the phone transformer before the depth spike passes.
- Do not port the temporal transformer before the depth spike passes.
- Do not port Mimi to ANE as part of this initiative.
- Do not replace MLX or MPS as the default fallback.
- Do not claim “all-ANE inference” for a hybrid path.
- Do not add dynamic batching or multi-stream serving.
- Do not optimize isolated ANE kernel time while omitting host packing, IOSurface synchronization, sampling, and fallback overhead.
- Do not rely on private APIs without an explicit OS/hardware guard and an opt-in flag.

## 5. Users and Use Cases

### 5.1 Primary user

The primary user is a local single-stream realtime VoXtream deployment on Apple Silicon, where stable audio cadence, low p99 latency, low thermal load, and predictable fallback matter more than throughput across multiple concurrent requests.

### 5.2 Supported research use cases

1. Compile and structurally validate a fixed VoXtream depth layer without ANE execution.
2. Run a one-layer hardware spike with known inputs and weights.
3. Run the complete depth loop with production CFG behavior.
4. Compare MLX and Orion on identical hidden states and sampled codebook inputs.
5. Inject failures at each ANE stage and verify MLX recovery.
6. Run long-duration single-stream audio and measure p99, underruns, memory, and thermal behavior.

### 5.3 Unsupported use cases during research

- Multiple simultaneous mutable generator requests.
- Unauthenticated network exposure.
- Arbitrary third-party checkpoints without a validated export manifest.
- Automatic fallback that hides an ANE failure from benchmark results.

## 6. System Architecture

### 6.1 Current and target boundary

```mermaid
flowchart LR
    Text[Text stream] --> Phone[Phone frontend]
    Prompt[Prompt audio] --> PromptTorch[Torch prompt encode]
    Prompt --> Speaker[Speaker encoder]
    Phone --> MLXPhone[MLX phone transformer]
    MLXPhone --> Temporal[MLX temporal transformer]
    Temporal --> Semantic[Semantic sampling]
    Semantic --> DepthRouter{Depth backend}
    DepthRouter --> MLXDepth[MLX depth INT4]
    DepthRouter --> OrionDepth[Experimental Orion depth]
    MLXDepth --> Acoustic[Acoustic token selection]
    OrionDepth --> Acoustic
    Acoustic --> Mimi[MLX Mimi decode]
    Mimi --> Playback[Playback buffer]
    Playback --> Audio[CoreAudio output]
    Speaker --> Temporal
    PromptTorch --> Temporal
    OrionDepth -. failure .-> MLXDepth
```

The initial Orion integration boundary is intentionally narrow:

- Inputs: the depth layer hidden state and the current codebook embedding, represented according to the frozen production ABI.
- Work: one depth transformer layer, including normalization, projections, RoPE, causal attention, output projection, second normalization, SwiGLU, and residuals.
- Outputs: the layer hidden state only for the first spike.
- Host responsibility: sampling, depth-loop sequencing, codebook state, frame-level state, fallback decision, and audio decode.

### 6.2 Research-to-production flow

```mermaid
flowchart TD
    Freeze[Freeze revisions and baseline] --> Contract[Freeze graph and ABI contract]
    Contract --> Export[Export weights and reference tensors]
    Export --> Compiler[Compiler-only graph validation]
    Compiler --> Hardware[Single-layer ANE execution]
    Hardware --> Parity[Numerical parity gate]
    Parity --> LayerBench[End-to-end layer benchmark]
    LayerBench --> LoopBench[Four-layer x15 depth-loop benchmark]
    LoopBench --> Safety[Transactional state and fallback]
    Safety --> Whole[Whole-frame and long-stream qualification]
    Whole --> Decision{Product gate}
    Decision -->|Pass| OptIn[Opt-in Orion backend]
    Decision -->|Fail| Archive[Archive spike; keep MLX]
```

### 6.3 Repository ownership

| Concern | VoXtream repository | Orion repository |
|---|---|---|
| Model architecture and checkpoint interpretation | Own | Consume exported manifest |
| Torch/MLX reference tensors | Own | Consume fixtures |
| Weight conversion and export manifest | Own, with shared format review | Consume |
| Llama graph primitives | Review contract | Own active compiler/frontend implementation |
| Binding-plan generation | Consume and validate | Own codegen output |
| IOSurface allocation and checked access | Consume | Own runtime helper implementation |
| ANE compile/eval | Invoke through isolated boundary | Own private-runtime wrapper |
| Depth-loop orchestration | Own | Do not own |
| Transactional fallback | Own | Provide error/status information |
| Whole-stream benchmark and quality gates | Own | Provide stage timings and native counters |
| Private API compatibility guard | Coordinate | Own runtime capability details |

## 7. Technical Design

### 7.1 Backend-neutral depth interface

The production-facing interface must not expose Orion-specific IOSurfaces to the rest of VoXtream.

```python
class DepthLayerBackend(Protocol):
    def reset(self) -> None: ...

    def forward(
        self,
        hidden: TensorLike,
        positions: TensorLike,
        *,
        codebook_step: int,
        state: DepthLayerState,
    ) -> TensorLike: ...

    def close(self) -> None: ...

    @property
    def capabilities(self) -> BackendCapabilities: ...
```

The interface must define:

- Logical batch shape and physical ABI shape.
- dtype and quantization policy.
- position semantics and RoPE convention.
- whether state is internal or supplied by the caller.
- reset and close behavior.
- error classification: unavailable, compile failure, eval failure, numerical failure, cancellation, and invalid input.
- whether a call committed state or failed before commit.

### 7.2 Mathematically complete layer

The layer must implement the same ordering as the validated MLX/Torch reference:

```text
r1       = x
n1       = RMSNorm(x, rms1)
q, k, v  = Linear(n1, Wq), Linear(n1, Wk), Linear(n1, Wv)
q, k     = Llama3ScaledRoPE(q, k, positions)
attn     = ManualCausalAttention(q, k, v, mask)
attn_out = Linear(attn, Wo)
x2       = r1 + attn_out
r2       = x2
n2       = RMSNorm(x2, rms2)
h1       = Linear(n2, W1)
h3       = Linear(n2, W3)
ffn      = Linear(SiLU(h1) * h3, W2)
y        = r2 + ffn
```

The first single-input/single-output graph can omit external KV outputs because the depth decoder resets its cache per frame and uses a bounded codebook sequence. That simplification must not be confused with permission to omit the production position semantics or CFG batch behavior.

### 7.3 RoPE implementation requirement

The current Orion Stories-style frontend demonstrates RMSNorm, causal attention, and SwiGLU but does not provide complete Llama 3.2 scaled RoPE. The VoXtream spike must either:

1. Add a graph-native RoPE decomposition using supported elementwise, reshape, transpose, and constant operations; or
2. Prove a fixed-position host-side transformation that is mathematically equivalent and safe for the chosen packed ABI; or
3. Stop the ANE port if neither is possible without introducing unsupported or unvalidated operations.

The implementation must test:

- Position zero and nonzero positions.
- Interleaved versus non-interleaved rotation convention.
- Llama 3.2 low/high frequency scaling.
- GQA query/KV head layouts.
- Batch-2 positions with identical and differing positions.

### 7.4 CFG batch-2 ABI research

The production generator commonly evaluates conditional and unconditional branches together. The current preflight plan uses a single logical input `[1, 1024, 1, 16]`, which is insufficient evidence for production.

The research must compare at least these representations:

| Representation | Logical shape | Advantages | Risks to measure |
|---|---|---|---|
| Channel packing | `[1, B*C, 1, S]` | Preserves sequence bucket and one surface | Requires graph reshape/split without concat; channel ordering risk |
| Sequence packing | `[1, C, 1, B*S]` | Uses one channel width | Changes causal/position interpretation; packed branches may interact |
| Separate program inputs | Two logical branch inputs | Semantically direct | Multi-input uniform allocation and alphabetical binding complexity |
| Separate program evaluations | One branch per eval | Simplest graph | Doubles dispatch and may erase ANE benefit |
| Batch encoded in separate fixed channels | One graph-specific layout | May fit current builder | Requires explicit reversible layout contract |

No representation is selected by theory alone. Each candidate needs:

- A generated binding plan.
- A compiler-only graph check.
- A hardware shape/eval smoke test.
- A numerical comparison against two independent Torch branches.
- A dispatch and pack/unpack measurement.

The selected representation must be frozen in an ABI manifest and tested as a compatibility contract.

### 7.5 ABI and binding plans

Every compiled Orion program must have a generated binding plan containing:

- Program identity and schema version.
- Graph name and Orion revision.
- Input/output MIL names in sorted ABI order.
- Declared logical shape and dtype.
- Physical allocation shape and byte size.
- Packed-prefix byte count.
- Logical-to-physical layout mapping.
- Weight paths, offsets, hashes, and expected dtype.
- Position and mask conventions.
- Error and fallback semantics.

```mermaid
flowchart LR
    Graph[OrionGraph] --> Validate[Structural + ANE validation]
    Validate --> Codegen[MIL codegen]
    Codegen --> Plan[Generated binding plan]
    Plan --> InputSort[Alphabetical input bindings]
    Plan --> OutputSort[Alphabetical output bindings]
    Plan --> Alloc[Uniform allocation calculation]
    Plan --> Pack[Packed-prefix writer]
    InputSort --> Compile[ANE compile]
    OutputSort --> Eval[ANE eval]
    Alloc --> Eval
    Pack --> Eval
```

The runtime must bind by plan name, never by comments, declaration order, or manually duplicated array order.

### 7.6 Checked IOSurface access

The existing raw helpers do not reject every out-of-bounds write or read. The integration must add checked wrappers or an equivalent VoXtream-side guard that verifies:

- Surface is non-null.
- Expected dtype matches the plan.
- Requested byte count is within `IOSurfaceGetAllocSize`.
- Packed-prefix count does not exceed declared logical tensor bytes.
- Channel offsets and sequence offsets are nonnegative and bounded.
- Multi-surface allocation sizes match the plan.
- Writes are serialized where the private runtime requires it.
- Surface lock/unlock and error paths are balanced.

All unchecked APIs must be clearly marked internal and must not be called from the production adapter.

### 7.7 Weight export and identity

VoXtream checkpoint weights are F32 safetensors. ANE export will produce FP16 BLOBFILEs with an export manifest. The manifest must specify:

- Source checkpoint path and content hash.
- Source tensor key and shape.
- Target BLOBFILE path.
- Target shape/layout.
- Transpose or reshape operation.
- Target dtype and conversion policy.
- BLOBFILE header version.
- MIL offset, which must remain `64` unless Orion’s contract changes and is requalified.
- Export tool revision and environment.

The compiled program cache identity must include at least:

```text
VoXtream Git revision
Orion Git revision
model/checkpoint hash
weight-export manifest hash
graph/schema hash
binding-plan hash
OS version and build
hardware identifier
compiler/runtime configuration
logical shape and dtype
quantization policy
```

Changing any identity component must prevent stale program reuse.

### 7.8 Runtime state and fallback

The ANE path must use a transactional state model. A failed call cannot partially advance the authoritative depth state.

```mermaid
stateDiagram-v2
    [*] --> MLXReady
    MLXReady --> OrionPreparing: opt-in + capability check
    OrionPreparing --> OrionReady: plans and programs loaded
    OrionPreparing --> MLXReady: unavailable or compile failure
    OrionReady --> OrionEvaluating: begin frame/step
    OrionEvaluating --> OrionCommit: all required evals succeed
    OrionEvaluating --> Recovery: any eval/ABI/cancel failure
    OrionCommit --> OrionReady: commit staged state
    Recovery --> Rebuild: discard staged ANE state
    Rebuild --> MLXReady: rebuild from authoritative host state
    MLXReady --> MLXGenerating: fallback frame/step
    MLXGenerating --> MLXReady: successful fallback
    OrionReady --> Closing: request cancellation or end
    MLXReady --> Closing: request cancellation or end
    Closing --> [*]
```

Required rules:

- Keep authoritative logical positions and sampled tokens on the host/backend-neutral side.
- Stage ANE outputs and cache mutations until the entire layer or defined transaction succeeds.
- Do not emit an audio frame from an uncommitted state.
- On failure, discard staged surfaces and either restore a snapshot or rebuild the affected state using MLX.
- Mark the request as having fallen back; benchmarks must report it and must not silently include it as an ANE success.
- If recovery cannot prove state consistency, fail the request rather than continue with mixed state.
- Cancellation must release or quarantine private runtime resources without deadlocking the streaming server.

### 7.9 Process and isolation model

The preferred first integration is an isolated Orion worker or helper process rather than loading private ANE APIs directly into the Python process. Benefits include:

- A private-API crash does not necessarily terminate the speech server.
- Compile-budget restart can be implemented with process replacement.
- Native Objective-C/C code remains in Orion’s supported build environment.
- The VoXtream process communicates through a narrow, versioned protocol.

Costs include IPC latency, serialization, lifecycle complexity, and resource ownership. The one-layer and depth-loop benchmarks must measure both in-process/native and isolated-worker modes if both are considered.

## 8. Requirements

### 8.1 Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Orion must be unavailable by default unless explicitly selected. | P0 |
| FR-02 | Backend selection must report MLX, MPS, CPU, or Orion clearly. | P0 |
| FR-03 | The first ANE graph must implement a complete VoXtream depth layer. | P0 |
| FR-04 | All compiled programs must have generated binding plans. | P0 |
| FR-05 | Runtime input/output ordering must derive from the binding plan. | P0 |
| FR-06 | The selected CFG batch-2 ABI must be tested and frozen. | P0 |
| FR-07 | Weight export must be reproducible and content-addressed. | P0 |
| FR-08 | ANE state updates must be transactional. | P0 |
| FR-09 | Fallback must rebuild or restore state before MLX continuation. | P0 |
| FR-10 | Every ANE fallback must be observable in request and benchmark telemetry. | P0 |
| FR-11 | No per-codebook compile may occur in steady-state generation. | P0 |
| FR-12 | The backend must reject unsupported OS/hardware combinations. | P0 |
| FR-13 | Long-stream behavior must be tested beyond all relevant cache boundaries. | P1 |
| FR-14 | The backend must support clean close and cancellation. | P1 |
| FR-15 | The system must preserve the current MLX backend as a functional fallback. | P0 |

### 8.2 Performance requirements

| ID | Requirement | Target |
|---|---|---:|
| PR-01 | Audio frame cadence | 80 ms |
| PR-02 | Complete depth-loop projected budget | Leave >=20 ms/frame for non-depth work |
| PR-03 | Productization p99 improvement | >=15% versus canonical MLX baseline, or energy gate |
| PR-04 | Energy alternative gate | >=25% lower energy with p99 regression <=5% |
| PR-05 | Steady-state fallback overhead | Measure and report; no hidden fallback |
| PR-06 | Compile count | Stay below an agreed safety threshold, initially 90/process |
| PR-07 | Benchmark repetitions | At least 30 warm frames per case for steady-state statistics |
| PR-08 | Long session | 60-second generation and 10-minute playback qualification |

### 8.3 Quality requirements

- Hidden-state max absolute error and normalized RMSE must be measured at every layer boundary.
- Logit error must be reported before token selection.
- Acoustic token agreement must be reported for all 15 dependent codebooks, not only the first token.
- Audio quality must be evaluated with objective metrics and a human listening set.
- Deterministic test inputs must be used for backend parity; stochastic generation must be tested separately for distributional regressions.
- Quality gates must distinguish FP16 conversion loss, quantization loss, and ANE execution loss.

## 9. Measurement Protocol

### 9.1 Evidence hierarchy

```mermaid
flowchart TD
    Static[Static source inspection] --> Compile[Compiler-only structural test]
    Compile --> MIL[MIL and binding-plan inspection]
    MIL --> Hardware[Hardware eval smoke]
    Hardware --> Tensor[Tensor and logit parity]
    Tensor --> Loop[Depth-loop parity]
    Loop --> Audio[Audio quality]
    Audio --> Perf[Whole-frame latency]
    Perf --> Energy[Energy and thermal endurance]
    Energy --> Release[Release decision]
```

No later stage can compensate for a failed earlier correctness stage. In particular, a fast graph with incorrect causal masking is a failed experiment.

### 9.2 Benchmark tiers

#### Tier 0: Static and compiler-only

Measure graph construction, validation, optimization, MIL generation, binding-plan generation, export-manifest validation, and compile-count accounting without private hardware evaluation.

#### Tier 1: One-layer hardware spike

Measure:

- Process startup.
- Program lookup or compile time.
- Weight staging.
- Input conversion and pack.
- IOSurface allocation.
- ANE eval.
- Output readback and unpack.
- Host synchronization.
- Total call latency.
- Failure status and cleanup.

#### Tier 2: Complete depth loop

Run all four layers over all 15 dependent codebook steps, using production CFG semantics and the selected physical ABI. Measure per-layer, per-step, and whole-loop p50/p95/p99/max.

#### Tier 3: Whole-frame

Run temporal generation, depth generation, acoustic selection, Mimi decode, and host orchestration. Compare against the same prompt/text corpus under MLX.

#### Tier 4: Endurance

Run 60-second generated audio, 10-minute playback, repeated requests, cancellation, forced failures, thermal warm-up, and memory plateau checks.

### 9.3 Timing rules

- Use `perf_counter_ns` or native monotonic clock equivalents.
- Synchronize explicitly at backend boundaries.
- Separate cold compile, warm program load, warm inference, and fallback timings.
- Report request-to-first-packet separately from post-prompt first-frame time.
- Do not include consumer playback time in generator frame compute time.
- Record raw samples, not only percentile summaries.
- Record thermal state, power mode, display state, process priority, and active background load.

### 9.4 Required benchmark output

Every result must include:

- Schema version.
- Git and model identities.
- Orion revision and build flags.
- OS version/build and hardware identifier.
- Backend, codec, quantization, dtype, and placement.
- Graph and binding-plan hashes.
- Compile counts and cache hits/misses.
- Warm/cold state.
- Case and frame identifiers.
- Stage timings and distributions.
- Fallback counts and failure reasons.
- Audio quality metrics.
- Energy and thermal samples where available.
- Raw artifact paths.

## 10. Quality and Safety Gates

### 10.1 Compiler gate

Pass criteria:

- Graph validation succeeds.
- ANE-specific validation succeeds.
- No banned operation appears in graph or MIL.
- All weights have valid paths, shapes, offsets, and manifest hashes.
- Generated input/output binding names are sorted and complete.
- Allocation sizes are uniform where required.
- Packed-prefix metadata is internally consistent.
- MIL contains explicit manual causal attention and RoPE implementation.
- No dynamic graph shape or unbounded allocation reaches the runtime.

### 10.2 Numerical gate

Initial thresholds are proposal values and must be calibrated against Torch/MLX FP16 on real checkpoint fixtures:

| Signal | Initial gate |
|---|---:|
| One-layer hidden max absolute error | <= `0.03` |
| One-layer normalized RMSE | <= `0.005` |
| Depth-loop hidden normalized RMSE | <= `0.01` |
| Acoustic token agreement | >= `0.95` for deterministic reference cases |
| Audio finite/sample-rate/channel validity | 100% |
| Objective speech quality | No statistically significant regression in selected metric set |

If ANE FP16 makes these thresholds unrealistic, the thresholds may be revised only through a recorded decision with raw error distributions and listening evidence. “Top-1 token matches” alone is not sufficient.

### 10.3 State and fallback gate

Inject failures at:

- Program lookup.
- Program compile.
- Input surface creation.
- Input packing.
- Each layer evaluation.
- Output readback.
- Output unpacking.
- Cancellation during evaluation.
- Worker/process termination.

Pass criteria:

- No stale or partially committed state is consumed.
- MLX continuation matches a clean MLX reference from the same logical state.
- No duplicate or skipped codebook step occurs.
- No audio frame is emitted from an uncommitted ANE frame.
- Failure and fallback counters are visible.
- Resource cleanup completes within bounded time.

### 10.4 Performance and energy gate

Compare the exact same corpus and thermal protocol against the canonical MLX INT4 baseline. Productization requires either:

1. Whole-frame p99 improves by at least 15%; or
2. Energy per generated audio second improves by at least 25% while whole-frame p99 is no worse than 5%.

The comparison must include:

- Request-to-first-packet.
- Frame p50/p95/p99/max.
- Depth-loop p50/p95/p99/max.
- Mimi and transport stages.
- Playback underruns.
- Peak and plateau unified memory.
- Compile/warmup cost.
- Thermal drift over time.

## 11. Risks and Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Private API changes across macOS builds | Critical | Version/hardware guard, explicit opt-in, compatibility matrix, fail closed |
| Incorrect alphabetical binding order | Critical | Generated binding plan, sorted-name assertions, permutation tests |
| Unequal IOSurface allocations | Critical | Plan-derived allocation sizes, runtime checks, hardware tests |
| Stride-padded instead of packed-prefix data | Critical | Dedicated pack API, byte-count tests, sentinel fixtures |
| Incorrect RoPE or causal mask | Critical | Layer-level Torch/MLX/ANE parity at multiple positions |
| CFG batch representation silently swaps branches | Critical | Candidate ABI matrix and branch identity fixtures |
| Partial ANE state after failure | Critical | Transactional staging, forced-failure tests, MLX rebuild |
| Stale compiled weights | High | Content-addressed program identity and manifest hashes |
| Compile-budget exhaustion | High | Compile budget ledger, cache, prewarm plan, worker restart |
| ANE is fast in isolation but slow end to end | High | Include pack/eval/readback/synchronization and whole-frame p99 |
| Thermal throttling erases benefit | High | Long endurance runs and thermal-state reporting |
| ANE result differs after quantization/export | High | Separate FP16 export, quantization, and execution gates |
| Native worker crash affects service | High | Process isolation, watchdog, MLX fallback, safe request fencing |
| Memory corruption from unchecked accessors | Critical | Checked wrappers and negative tests |
| Benchmark includes hidden fallback | High | Explicit fallback fields and fail-on-fallback qualification mode |
| Scope expands to all transformers too early | Medium | Depth-only stop/go gate and deferred epic |

## 12. Open Research Questions

These are questions to answer with experiments, not assumptions:

1. Can the active Orion compiler express Llama 3.2 scaled RoPE without banned operations?
2. Which physical layout correctly represents CFG batch 2 while preserving causal semantics?
3. Does channel packing, sequence packing, or two evaluations minimize end-to-end latency?
4. Can a fixed sequence-16 graph execute the logical single-token/codebook step without incorrect reads from zero-padded slots?
5. Are all four depth layers best represented as four compiled programs, one reusable layer program, or another grouping?
6. Does ANE program reuse remain valid across identical graph shapes but different layer weights?
7. Can program cache identity and compile count remain bounded for repeated requests and model reloads?
8. What is the minimum data transfer/synchronization cost around an Orion call on the target M5 Pro?
9. Does ANE reduce energy after accounting for host CPU/MPS orchestration and IOSurface traffic?
10. Does thermal behavior remain better than MLX after 10 minutes of continuous generation?
11. Can a native worker expose enough telemetry to diagnose failures without private API leakage into Python?
12. Is the improvement large enough to justify private-API maintenance and distribution constraints?

## 13. Extensive Backlog

Backlog conventions:

- `P0`: blocking correctness, safety, or release gate.
- `P1`: required for a credible benchmark or opt-in experiment.
- `P2`: productization or maintainability work after the core gate.
- `P3`: deferred exploration.
- Estimates are engineering days for one experienced contributor and exclude unknown private-API failures.
- Every task must attach raw evidence or a reasoned “not applicable” result.

### Epic A: Freeze Revisions and Evidence

#### `VXANE-A001` Freeze VoXtream baseline

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** None
- **Work:** Record VoXtream Git revision, MLX baseline artifact, model paths/revisions, benchmark corpus, and environment.
- **Acceptance:** A machine-readable baseline manifest reproduces the exact canonical MLX result and points to raw JSON.

#### `VXANE-A002` Freeze Orion revision

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** None
- **Work:** Record Orion Git revision, local uncommitted-file state, compiler flags, ignored asset requirements, and build command.
- **Acceptance:** Every Orion result identifies the exact source revision and fails qualification when the revision is unknown.

#### `VXANE-A003` Capture hardware and OS identity

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** A001-A002
- **Work:** Capture chip, memory, macOS version/build, kernel, power mode, thermal state, and available private frameworks.
- **Acceptance:** The environment record is embedded in every benchmark result.

#### `VXANE-A004` Define evidence schema

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A001-A003
- **Work:** Extend the benchmark schema for native stage timings, compile counts, cache identities, fallback reasons, energy, and thermal samples.
- **Acceptance:** JSON schema validates one compiler-only, one layer, one loop, and one whole-stream result.

#### `VXANE-A005` Define raw artifact layout

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** A004
- **Work:** Define directories for manifests, exported weights, MIL, binding plans, tensors, logs, benchmark JSON, and plots.
- **Acceptance:** Artifacts from two runs cannot overwrite each other and each result links to its inputs.

#### `VXANE-A006` Freeze reference corpus

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A001
- **Work:** Select deterministic hidden states, positions, codebook embeddings, CFG branches, prompts, and text cases.
- **Acceptance:** Corpus contains short, medium, long, boundary-position, repeated-frame, and cancellation cases.

#### `VXANE-A007` Define thermal protocol

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** A003
- **Work:** Specify cool-start, warmed-state, fan/power/display/background-process conditions and sampling intervals.
- **Acceptance:** MLX and Orion runs use identical protocol text and output fields.

#### `VXANE-A008` Add result provenance validator

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** A004-A005
- **Work:** Reject results missing revisions, environment, backend, graph, plan, or fallback metadata.
- **Acceptance:** Deliberately incomplete result files fail validation.

### Epic B: Orion ABI and Binding Plans

#### `VXANE-B001` Specify binding-plan schema

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A004
- **Work:** Define program, input, output, logical shape, allocation shape, dtype, packed bytes, order, and weight fields.
- **Acceptance:** Schema can represent both single-I/O and CFG batch-2 candidate programs.

#### `VXANE-B002` Generate plans from graph metadata

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** B001
- **Work:** Extend Orion codegen or an adjacent generator to emit binding plans alongside MIL.
- **Acceptance:** Plan names and shapes are derived from the graph, not hand-entered separately.

#### `VXANE-B003` Enforce alphabetical inputs

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** B002
- **Work:** Add validator and generated sorted input list.
- **Acceptance:** Scrambled declaration order produces the same sorted plan; missing names fail.

#### `VXANE-B004` Enforce alphabetical outputs

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** B002
- **Work:** Add validator and generated sorted output list.
- **Acceptance:** Output order is independent of return tuple order and tested with permutations.

#### `VXANE-B005` Calculate exact allocation bytes

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B001-B004
- **Work:** Calculate dtype-aware logical bytes and common physical allocation bytes.
- **Acceptance:** Mixed logical shapes resolve to valid uniform allocations or fail before compile.

#### `VXANE-B006` Emit packed-prefix metadata

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B005
- **Work:** Record logical element count and packed byte range for every surface.
- **Acceptance:** Runtime can write a smaller logical tensor into an oversized surface without stride padding.

#### `VXANE-B007` Validate banned operations

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B002
- **Work:** Reject concat, masked SDPA, GELU, conv bias, unsupported dynamic shape, and unapproved casts.
- **Acceptance:** Negative compiler tests fail before private ANE compilation.

#### `VXANE-B008` Activate ANE validation in the compile path

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B003-B007
- **Work:** Ensure active frontend compilation invokes ANE-specific validation and passes.
- **Acceptance:** Invalid graph, binding, allocation, and offset fixtures never reach `ANECCompile`.

#### `VXANE-B009` Generate human-readable ABI reports

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** B002
- **Work:** Produce Markdown/JSON summaries for code review and benchmark provenance.
- **Acceptance:** A reviewer can inspect every surface and weight without reading generated C code.

### Epic C: Checked IOSurface and Runtime Safety

#### `VXANE-C001` Add checked surface creation

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B005
- **Work:** Validate channel, sequence, dtype, allocation, and minimum bucket before creation.
- **Acceptance:** Invalid shapes and sub-minimum allocations return structured errors.

#### `VXANE-C002` Add checked packed writes

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B006, C001
- **Work:** Write only the declared packed prefix and validate byte count.
- **Acceptance:** Undersized, oversized, negative-offset, and stride-padded fixtures fail safely.

#### `VXANE-C003` Add checked packed reads

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B006, C001
- **Work:** Read only the logical prefix and validate output allocation.
- **Acceptance:** Readback cannot exceed the surface allocation.

#### `VXANE-C004` Add checked offset copies

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** C002-C003
- **Work:** Guard channel-offset copy/write operations used by packed CFG layouts.
- **Acceptance:** Boundary and one-past-end tests pass without memory errors.

#### `VXANE-C005` Add surface lifecycle wrapper

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** C001-C004
- **Work:** Centralize retain/release, lock/unlock, zeroing, and error cleanup.
- **Acceptance:** Sanitizer or stress runs show no leaked or double-released surfaces.

#### `VXANE-C006` Add runtime error taxonomy

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** C005
- **Work:** Classify unavailable, compile, eval, ABI, timeout, cancellation, and cleanup errors.
- **Acceptance:** Every error maps deterministically to retry, fallback, or fail-request policy.

#### `VXANE-C007` Add compile-count guard

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** C006
- **Work:** Refuse new compilation near the configured safety threshold and expose count telemetry.
- **Acceptance:** A simulated count at threshold fails closed without calling the compiler.

#### `VXANE-C008` Add worker shutdown watchdog

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** C006-C007
- **Work:** Bound native worker shutdown and isolate stuck private-runtime calls.
- **Acceptance:** Cancellation and forced eval failure return control to the service without event-loop blockage.

### Epic D: VoXtream Reference and Weight Export

#### `VXANE-D001` Export depth-layer weights

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A006
- **Work:** Export RMSNorm, Q/K/V/O, MLP, and mask weights from the exact checkpoint.
- **Acceptance:** Export manifest enumerates every source tensor and target blob.

#### `VXANE-D002` Define linear weight orientation

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** D001
- **Work:** Verify PyTorch `[out, in]`, Orion conv/linear layout, and all required transposes with small fixtures.
- **Acceptance:** Identity and known-matrix tests prove orientation before real weights are used.

#### `VXANE-D003` Convert F32 to FP16

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** D001-D002
- **Work:** Convert weights and masks with recorded rounding and NaN/Inf checks.
- **Acceptance:** Conversion is deterministic and reports max conversion error per tensor.

#### `VXANE-D004` Produce BLOBFILEs

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** D003
- **Work:** Generate complete BLOBFILE headers and MIL references with offset 64.
- **Acceptance:** A parser verifies header, payload, target shape, and offset for every blob.

#### `VXANE-D005` Hash export artifacts

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** D004
- **Work:** Hash source tensors, converted data, manifests, and graph inputs.
- **Acceptance:** Any modified weight or manifest changes the export identity.

#### `VXANE-D006` Export deterministic golden inputs

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A006, D001
- **Work:** Save hidden state, positions, CFG branches, codebook embeddings, masks, and expected Torch/MLX outputs.
- **Acceptance:** Golden fixtures can be consumed without importing the full generator.

#### `VXANE-D007` Add export round-trip tests

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** D002-D006
- **Work:** Load exported tensors and compare to source values after expected dtype/layout conversion.
- **Acceptance:** All depth tensors pass shape, finite, hash, and tolerance checks.

### Epic E: Complete Orion Llama Layer

#### `VXANE-E001` Add VoXtream depth config

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** D001
- **Work:** Add fixed config for 1024 width, 8/2 heads, 128 head dimension, 8192 MLP, and bucket 16.
- **Acceptance:** Config is shared by frontend, export, binding plan, and benchmark.

#### `VXANE-E002` Implement RMSNorm graph

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** E001
- **Work:** Use the active Orion RMSNorm composite with epsilon `1e-5`.
- **Acceptance:** Compiler output contains expected reduction, epsilon, inverse-root, and scale operations.

#### `VXANE-E003` Implement GQA projections

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** E002, D002
- **Work:** Emit Q width 1024 and K/V width 256 projections with no bias.
- **Acceptance:** Shapes and head grouping match Torch/MLX for all batch candidates.

#### `VXANE-E004` Implement complete RoPE

- **Priority:** P0
- **Estimate:** 3 days
- **Dependencies:** E003
- **Work:** Add Llama 3.2 scaled RoPE using supported Orion operations and fixed shapes.
- **Acceptance:** RoPE outputs match a NumPy reference across positions 0, 1, 2, 8, and 15.

#### `VXANE-E005` Implement manual causal attention

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** E003-E004
- **Work:** Use explicit QK matmul, scale, additive mask, softmax, V matmul, and reshape.
- **Acceptance:** MIL contains no masked SDPA and causal outputs match reference.

#### `VXANE-E006` Implement output projection and residual

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** E005
- **Work:** Add Wo and residual using active graph patterns.
- **Acceptance:** Hidden output shape and residual ordering match MLX.

#### `VXANE-E007` Implement SwiGLU

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** E006
- **Work:** Add W1, W3, SiLU decomposition, multiply, W2, and second residual.
- **Acceptance:** Compiler output contains sigmoid-based SiLU decomposition and no GELU.

#### `VXANE-E008` Add fixed-shape layer frontend

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** E002-E007
- **Work:** Compose the complete layer graph with one input and one hidden output for the first spike.
- **Acceptance:** Graph validates, optimizes, emits MIL, and has a deterministic graph hash.

#### `VXANE-E009` Add layer frontend unit fixtures

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** E008
- **Work:** Test zero, one-hot, impulse, constant, and random inputs with small reference weights.
- **Acceptance:** CPU graph/reference fixtures agree before real ANE compilation.

### Epic F: Compiler-Only Validation

#### `VXANE-F001` Add graph structural tests

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** E008
- **Work:** Test node names, DAG structure, output count, shapes, dtypes, and layer count.
- **Acceptance:** All structural invariants are asserted, not only substring presence in MIL.

#### `VXANE-F002` Add MIL banned-op tests

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** E008
- **Work:** Scan generated MIL for concat, masked SDPA, GELU, and convolution bias.
- **Acceptance:** Test fails if any prohibited operation appears.

#### `VXANE-F003` Add weight reference tests

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** D004, E008
- **Work:** Assert every expected BLOBFILE path and offset 64.
- **Acceptance:** Missing, duplicate, or incorrect offset references fail.

#### `VXANE-F004` Add binding-plan tests

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** B001-B006, E008
- **Work:** Validate sorted names, allocation equality, packed prefixes, and declared shapes.
- **Acceptance:** Valid and deliberately invalid plans cover every ABI rule.

#### `VXANE-F005` Add CFG candidate compiler tests

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** H001-H004
- **Work:** Build every candidate batch-2 representation and validate graph/plan output.
- **Acceptance:** At least one candidate passes all compiler-only constraints.

#### `VXANE-F006` Add active ANE-pass invocation test

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** B008
- **Work:** Prove the actual compile path runs ANE-specific passes.
- **Acceptance:** A deliberately invalid graph is rejected before codegen/compile.

#### `VXANE-F007` Add compiler CI command

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** F001-F006
- **Work:** Add a documented `make test-compiler` or equivalent Orion-target command.
- **Acceptance:** Compiler-only validation runs without model blobs or ANE execution.

### Epic G: Single-Layer ANE Hardware Spike

#### `VXANE-G001` Build Orion layer spike runner

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** C001-C006, F001-F006
- **Work:** Build the native runner using validate, optimize, codegen, compile, plan, and eval.
- **Acceptance:** Runner emits structured status and never assumes return-tuple order.

#### `VXANE-G002` Add weight dictionary loader

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** D004-D005, G001
- **Work:** Load complete BLOBFILE data with correct dictionary offsets and identity checks.
- **Acceptance:** Missing or hash-mismatched blobs fail before compile.

#### `VXANE-G003` Add single-layer IOSurface path

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** C001-C005, G001
- **Work:** Allocate, pack, evaluate, read, and release one input/output surface.
- **Acceptance:** Sentinel data proves logical prefix behavior and no out-of-bounds access.

#### `VXANE-G004` Run first hardware compile/eval

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** G001-G003
- **Work:** Compile the real depth layer on the target M5 Pro and evaluate deterministic fixtures.
- **Acceptance:** Program compiles and returns finite output on the supported OS/build.

#### `VXANE-G005` Add one-layer numerical parity

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** D006, G004
- **Work:** Compare Torch, MLX, and ANE hidden states at every substage where observable.
- **Acceptance:** Numerical gate passes with raw tensors retained.

#### `VXANE-G006` Add one-layer latency breakdown

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** G004
- **Work:** Time compile, cache lookup, allocation, pack, eval, synchronization, readback, unpack, and total.
- **Acceptance:** End-to-end layer latency is available as distributions, not one average.

#### `VXANE-G007` Add one-layer failure injection

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** C006, G004
- **Work:** Force failures before and after eval and verify status/cleanup.
- **Acceptance:** No leaked surfaces or ambiguous success statuses.

#### `VXANE-G008` Decide single-layer continuation

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** G005-G007
- **Work:** Record a go/no-go decision against numerical, reliability, and projected timing gates.
- **Acceptance:** A signed result either starts loop work or archives the spike.

### Epic H: Production CFG Batch-2 ABI

#### `VXANE-H001` Define branch identity fixtures

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** A006
- **Work:** Use visibly distinct conditional/unconditional hidden states and embeddings.
- **Acceptance:** Any swap, broadcast, or cross-branch contamination is detectable.

#### `VXANE-H002` Implement channel-pack candidate

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** H001, E008
- **Work:** Define reversible B*C channel layout and graph unpack/processing semantics.
- **Acceptance:** Two independent branches produce independent outputs.

#### `VXANE-H003` Implement sequence-pack candidate

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** H001, E008
- **Work:** Define B*S sequence packing with explicit position and causal-mask semantics.
- **Acceptance:** No branch can attend to the other branch’s packed slots.

#### `VXANE-H004` Implement separate-eval control

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** G004
- **Work:** Provide a correct two-eval reference for comparison and fallback.
- **Acceptance:** Separate eval is numerically correct and benchmarked as the control.

#### `VXANE-H005` Benchmark candidate ABI pack/unpack

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** H002-H004
- **Work:** Measure layout conversion and surface overhead for every candidate.
- **Acceptance:** Candidate ranking includes host overhead, not just ANE eval time.

#### `VXANE-H006` Select and freeze CFG ABI

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** H005
- **Work:** Select the candidate with correct semantics and best measured whole-call cost.
- **Acceptance:** ABI manifest version is frozen; future changes require a new version.

### Epic I: Complete Depth Loop

#### `VXANE-I001` Define depth-step transaction

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** G008, H006
- **Work:** Specify inputs, outputs, staged state, commit point, and failure boundary for one codebook step.
- **Acceptance:** State diagram and implementation contract are reviewed.

#### `VXANE-I002` Add four-layer program set

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** I001
- **Work:** Generate and identify four depth-layer programs or the validated reusable equivalent.
- **Acceptance:** No layer weight can be accidentally reused under another layer identity.

#### `VXANE-I003` Implement 15-step orchestration

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** I002
- **Work:** Execute dependent codebook steps without per-step compilation.
- **Acceptance:** Exactly 15 acoustic steps execute with correct positions and codebook IDs.

#### `VXANE-I004` Add production CFG loop

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** H006, I003
- **Work:** Preserve conditional/unconditional branch semantics through every depth step.
- **Acceptance:** Token agreement matches MLX reference for deterministic fixtures.

#### `VXANE-I005` Add loop-level parity harness

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** I003-I004
- **Work:** Compare hidden states, logits, tokens, and state hashes after every layer/step.
- **Acceptance:** Failure identifies the exact layer, step, branch, and signal.

#### `VXANE-I006` Add loop-level latency benchmark

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** I003
- **Work:** Record per-step and complete-loop distributions, including host overhead.
- **Acceptance:** Projected depth loop leaves at least 20 ms/frame for remaining stages.

#### `VXANE-I007` Add loop-level energy benchmark

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** I006, A007
- **Work:** Measure energy or power proxy over matched MLX/Orion workloads.
- **Acceptance:** Energy result includes warmup and host orchestration.

#### `VXANE-I008` Add loop cancellation tests

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** I001-I003
- **Work:** Cancel before, during, and after each step.
- **Acceptance:** Cancellation leaves no state that can affect the next request.

### Epic J: Transactional Fallback and Program Lifecycle

#### `VXANE-J001` Define authoritative host state

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** I001
- **Work:** Specify logical positions, tokens, sampled values, and cache snapshots owned outside Orion.
- **Acceptance:** MLX can rebuild from the authoritative state without reading opaque ANE state.

#### `VXANE-J002` Implement staged ANE state

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** J001
- **Work:** Stage outputs and cache changes until a complete transaction succeeds.
- **Acceptance:** Injected failure leaves committed state unchanged.

#### `VXANE-J003` Implement MLX rebuild fallback

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** J001-J002
- **Work:** Recreate MLX depth state from authoritative hidden/token history.
- **Acceptance:** Post-fallback MLX output matches clean MLX continuation.

#### `VXANE-J004` Add fallback telemetry

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** C006, J003
- **Work:** Record backend attempted, failure stage, transaction status, rebuild duration, and result.
- **Acceptance:** Benchmark and request logs expose every fallback.

#### `VXANE-J005` Implement program cache identity

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** D005, B001, A004
- **Work:** Hash all graph, weight, environment, and ABI identity fields.
- **Acceptance:** Changed weights, plans, Orion revision, or OS cannot hit an old cache entry.

#### `VXANE-J006` Add compile-budget ledger

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** C007, J005
- **Work:** Track planned, completed, cached, failed, and remaining compile budget.
- **Acceptance:** Startup rejects a plan that exceeds the safety margin.

#### `VXANE-J007` Add worker restart/checkpoint policy

- **Priority:** P1
- **Estimate:** 2 days
- **Dependencies:** J005-J006
- **Work:** Restart isolated Orion worker before compile exhaustion while preserving logical host state.
- **Acceptance:** Restart does not duplicate or skip generated codebook steps.

#### `VXANE-J008` Add forced-failure matrix

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** J002-J004
- **Work:** Exercise failures at every layer and every step for both CFG branches.
- **Acceptance:** All failure cases either recover cleanly or fail the request explicitly.

### Epic K: VoXtream Adapter Integration

#### `VXANE-K001` Add explicit Orion capability probe

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** A002, C006
- **Work:** Detect OS, architecture, Orion checkout/build, private runtime, and supported graph manifest.
- **Acceptance:** Probe never loads Orion by default and returns actionable reasons.

#### `VXANE-K002` Add experimental backend flag

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** K001, J003
- **Work:** Add an explicit CLI/environment/API selection separate from `mlx` and `mps`.
- **Acceptance:** Default behavior remains unchanged; unsupported Orion selection fails clearly.

#### `VXANE-K003` Implement native worker protocol

- **Priority:** P1
- **Estimate:** 3 days
- **Dependencies:** B001, C006, J004
- **Work:** Define versioned request, response, error, telemetry, and cancellation messages.
- **Acceptance:** Protocol carries packed tensors or references without ambiguous ownership.

#### `VXANE-K004` Implement depth backend adapter

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** I005, J003, K003
- **Work:** Implement the backend-neutral depth interface with Orion transaction semantics.
- **Acceptance:** Existing generator can select Orion for depth only without knowing IOSurface details.

#### `VXANE-K005` Add MLX fallback selection

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** K004
- **Work:** Fall back to MLX only under explicit safe error policy.
- **Acceptance:** No silent CPU/MPS fallback is substituted for an ANE result.

#### `VXANE-K006` Add request lifecycle cleanup

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** K003-K005
- **Work:** Close worker, release surfaces, cancel pending tasks, and preserve telemetry on normal and abnormal exit.
- **Acceptance:** Repeated request/cancel cycles remain leak-free.

#### `VXANE-K007` Add server serialization compatibility

- **Priority:** P1
- **Estimate:** 0.5 day
- **Dependencies:** K004
- **Work:** Ensure the single-stream server lock covers all mutable backend state.
- **Acceptance:** Concurrent requests cannot enter the same Orion worker transaction.

### Epic L: Whole-Stream Qualification

#### `VXANE-L001` Add deterministic whole-frame comparison

- **Priority:** P0
- **Estimate:** 2 days
- **Dependencies:** K004-K005
- **Work:** Compare MLX and Orion frame outputs with identical upstream hidden states and tokens.
- **Acceptance:** Every case reports tensor, token, audio, and fallback outcomes.

#### `VXANE-L002` Add canonical corpus benchmark

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** L001, A006
- **Work:** Run current benchmark corpus under MLX and Orion with identical warmup rules.
- **Acceptance:** Result files are directly comparable and provenance-complete.

#### `VXANE-L003` Add 60-second generation test

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** L002
- **Work:** Generate long audio and cross all relevant cache/state boundaries.
- **Acceptance:** No drift, leak, deadlock, fallback, or frame-budget violation.

#### `VXANE-L004` Add 10-minute playback test

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** L003
- **Work:** Drive the actual playback buffer/CoreAudio path and collect underrun telemetry.
- **Acceptance:** Underrun rate meets the existing realtime product target.

#### `VXANE-L005` Add repeated-request endurance

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** L003
- **Work:** Run at least 100 sequential requests with prompt reuse and cancellation cases.
- **Acceptance:** Memory reaches a plateau and output quality remains stable.

#### `VXANE-L006` Add thermal comparison

- **Priority:** P1
- **Estimate:** 2 days
- **Dependencies:** A007, L003
- **Work:** Compare cool-start and warmed MLX/Orion runs with thermal sampling.
- **Acceptance:** Thermal and energy result is reproducible enough for a product decision.

#### `VXANE-L007` Add quality listening set

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** L001
- **Work:** Create blinded MLX/Orion audio pairs across languages, rates, and prompt voices.
- **Acceptance:** Reviewers can identify artifacts and results are recorded with corpus IDs.

#### `VXANE-L008` Run productization gate

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** L002-L007
- **Work:** Evaluate every required gate and produce pass/fail/unknown status.
- **Acceptance:** Productization cannot proceed with an unknown critical gate.

### Epic M: Compatibility, Release, and Archive

#### `VXANE-M001` Define tested OS matrix

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** A003, K001
- **Work:** Record supported macOS builds, hardware, and known failures.
- **Acceptance:** Unsupported combinations fail closed unless an unsafe research override is explicit.

#### `VXANE-M002` Add private-API warning and opt-in documentation

- **Priority:** P0
- **Estimate:** 0.5 day
- **Dependencies:** K002, M001
- **Work:** Document that Orion depends on private APIs and is not portable or guaranteed by Apple.
- **Acceptance:** CLI, README, and runtime diagnostics show the warning.

#### `VXANE-M003` Add clean-environment build instructions

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** K003, M001
- **Work:** Document Orion build, VoXtream installation, model export, and benchmark setup.
- **Acceptance:** A clean target Mac can reproduce the compiler-only and layer tests.

#### `VXANE-M004` Add release qualification command

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** F007, L008
- **Work:** Run tests, provenance checks, numerical gates, performance gates, and fallback tests.
- **Acceptance:** Command returns nonzero on any required failure, unknown, or hidden fallback.

#### `VXANE-M005` Productize Orion if gates pass

- **Priority:** P2
- **Estimate:** 2 days
- **Dependencies:** L008, M001-M004
- **Work:** Ship as explicit experimental opt-in with telemetry and rollback.
- **Acceptance:** MLX remains default and Orion status is unambiguous.

#### `VXANE-M006` Archive Orion if gates fail

- **Priority:** P0
- **Estimate:** 1 day
- **Dependencies:** L008
- **Work:** Preserve raw evidence and findings; disable incomplete runtime integration.
- **Acceptance:** Repository has no half-supported Orion backend and the reason for stopping is documented.

#### `VXANE-M007` Publish research report

- **Priority:** P1
- **Estimate:** 1 day
- **Dependencies:** M005 or M006
- **Work:** Summarize architecture, evidence, failures, benchmarks, and next recommendation.
- **Acceptance:** Report links every claim to a raw artifact or source location.

### Epic X: Deferred Transformer Expansion

#### `VXANE-X001` Phone transformer feasibility note

- **Priority:** P3
- **Estimate:** 1 day
- **Dependencies:** M005
- **Work:** Assess phone prefill shapes and startup-latency opportunity only after depth productization.
- **Acceptance:** No implementation begins without a new scope decision.

#### `VXANE-X002` Temporal transformer feasibility note

- **Priority:** P3
- **Estimate:** 1 day
- **Dependencies:** M005
- **Work:** Assess temporal cache and sink-attention compatibility only after depth productization.
- **Acceptance:** Includes cache rebuild, context length, and whole-frame projection.

#### `VXANE-X003` Full ANE architecture decision

- **Priority:** P3
- **Estimate:** 1 day
- **Dependencies:** X001-X002
- **Work:** Decide whether a multi-transformer ANE path is justified.
- **Acceptance:** Decision is based on measured end-to-end gains, not isolated kernel speed.

## 14. Dependency Overview

```mermaid
flowchart LR
    A[Revision and evidence freeze] --> B[ABI binding plans]
    A --> D[Reference and weight export]
    B --> C[Checked IOSurface]
    D --> E[Complete depth layer]
    C --> F[Compiler-only gate]
    E --> F
    F --> G[Single-layer hardware spike]
    G --> H[CFG batch-2 ABI]
    H --> I[Complete depth loop]
    I --> J[Transactional fallback]
    J --> K[VoXtream adapter]
    K --> L[Whole-stream qualification]
    L --> M{Product gate}
    M -->|Pass| N[Opt-in Orion release]
    M -->|Fail| O[Archive and retain MLX]
```

Critical path:

```text
A001-A008 -> B001-B008 -> C001-C008 -> D001-D007 -> E001-E009
-> F001-F007 -> G001-G008 -> H001-H006 -> I001-I008
-> J001-J008 -> K001-K007 -> L001-L008 -> M001-M007
```

Parallel work is allowed for documentation, export tooling, compiler tests, and reference harnesses, but no hardware benchmark may be treated as valid until its graph, plan, weights, and environment identities are frozen.

## 15. Deliverables

Required artifacts:

- `docs/orion-ane-research-integration-prd.md` (this document).
- Revision and environment manifest.
- Binding-plan schema and generated plan files.
- Checked IOSurface API and tests.
- VoXtream depth export tool and export manifest.
- Deterministic Torch/MLX/ANE golden fixtures.
- Complete fixed-shape Orion depth-layer frontend.
- Compiler-only test suite and generated MIL artifacts.
- Native one-layer and depth-loop spike runners.
- CFG ABI comparison report.
- Program-cache identity and compile-budget ledger.
- Transactional fallback test report.
- Whole-stream benchmark JSON and raw stage traces.
- Energy/thermal/endurance report.
- Productization or archive decision record.

## 16. Verification Commands

### VoXtream portable tests

```bash
.venv/bin/python -m pytest tests --ignore=tests/test_run_output_regression.py -q
.venv/bin/python -m compileall -q voxtream tests
git diff --check
```

### MLX reference validation

```bash
voxtream-mlx-validate \
  --weights /path/to/model.safetensors \
  --config /path/to/config.json
```

### Canonical MLX baseline

```bash
voxtream-baseline \
  --device mps \
  --transformer-backend mlx \
  --quantize 32 \
  --quantize-bits 4
```

### Orion compiler-only validation

Run from the Orion checkout:

```bash
make test-compiler
```

The VoXtream-specific frontend and tests must be added to Orion’s authoritative `Makefile` source/test lists before this command is considered complete.

### Orion native build and hardware spike

```bash
make
./orion --help
```

The eventual layer-spike command must print:

- Environment and revision identities.
- Graph and binding-plan hashes.
- Compile/cache counts.
- Input/output ABI summary.
- Pack/eval/readback timings.
- Numerical comparison summary.
- Explicit fallback/error status.

## 17. Decision Record Template

Each major gate should produce a short record with this structure:

```markdown
# VXANE Decision <ID>

Date:
VoXtream revision:
Orion revision:
Hardware and OS:
Question:
Hypothesis:
Inputs and fixtures:
Command:
Raw artifacts:
Observed result:
Numerical result:
Latency result:
Energy/thermal result:
Fallback result:
Decision: pass / fail / investigate
Follow-up tasks:
```

## 18. Final Product Position

MLX remains the production Apple-native path while Orion is researched. MPS remains the compatibility and regression-control fallback. Orion must earn a place through whole-system evidence; it is not assumed to be faster merely because it targets the ANE.

The first success condition is not a benchmark number. It is a trustworthy, reproducible, mathematically complete layer with an explicit ABI and safe failure behavior. Only after that condition is met can ANE latency or energy be meaningfully compared.

The intended final decision is one of two clear outcomes:

1. **Opt-in Orion depth backend:** all gates pass, the backend is guarded and observable, MLX remains the fallback, and the measured benefit justifies private-API maintenance; or
2. **Archived Orion spike:** one or more critical/product gates fail, all evidence is retained, the incomplete runtime path is disabled, and engineering focus returns to MLX startup latency, semantic sampling, prompt encoding, playback, and thermal optimization.

There is no acceptable third outcome in which an incomplete, unvalidated, silently falling-back ANE backend remains enabled.
