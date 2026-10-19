# Isolated Worker/Process Scaling Evaluation

> **OPS-BL-001** — Architectural evaluation of options for scaling the VoXtream
> WebSocket server beyond the current single-generator serialization model.

## Current architecture

The server creates a single `SpeechGenerator` instance during lifespan startup
and serializes all WebSocket requests through an `asyncio.Lock`
(`generation_lock`). This is necessary because the generator holds five
categories of **mutable state** that cannot be safely shared across concurrent
requests:

| State | Owner | Reset per-request? | Reset mechanism |
|---|---|---|---|
| Temporal transformer KV cache | `Model.temp_former` | Yes | `reset_caches()` → `temp_former.reset_caches()` ([`generator.py:727`](../../voxtream/generator.py#L727)) |
| Depth transformer KV cache | `Model.dep_former` | Yes (per-frame) | `dep_former.reset_caches()` ([`model.py:298`](../../voxtream/model.py#L298)) |
| Sink attention buffers | `SinkAttention` | Yes | `sink_attention.reset()` ([`model.py:470`](../../voxtream/model.py#L470)) |
| Mimi streaming codec state | `SpeechGenerator._mimi_stream_ctx` | Per-stream | `_ensure_mimi_streaming()` / `reset_streaming()` ([`generator.py:500-510`](../../voxtream/generator.py#L500-L510)) |
| In-memory prompt cache | `SpeechGenerator._prompt_cache` | No (shared) | Bounded LRU with byte budget ([`generator.py:276`](../../voxtream/generator.py#L276)) |

The prompt cache is the only state safe to share — it's keyed by (path, mtime,
device, dtype, enhance_prompt, apply_vad) and uses copy-on-read. All other
state is per-request and must be isolated.

## Scaling options evaluated

### Option A: Per-worker generator instances (thread pool)

**Design:** Maintain a pool of N `SpeechGenerator` instances, each with its own
KV cache, sink state, and Mimi context. The WebSocket handler acquires a free
worker from the pool instead of a global lock. Workers run in threads (the
generation work is already offloaded to a worker thread via
`threading.Thread`).

**Pros:**
- Conceptually simple — each worker is fully independent.
- The prompt cache can remain shared (it's already thread-safe).
- No IPC overhead — all workers share the same process memory.

**Cons:**
- **GPU memory:** Each generator instance allocates its own KV cache
  (`temp_former.setup_caches(max_batch_size, dtype)`), sink buffers, and Mimi
  graph. On CUDA, this multiplies VRAM usage by N. On MPS/MLX, unified memory
  pressure increases proportionally.
- **CUDAGraph isolation:** The current code uses `CUDAGraphed` wrappers for the
  temporal and depth formers. CUDA graphs are not shareable across threads —
  each worker needs its own graph capture, increasing startup time and VRAM.
- **Mimi streaming context:** Each worker needs its own `mimi.streaming()`
  context, which allocates codec buffers. On CUDA, this is ~100 MB per instance.
- **Thread safety of PyTorch:** PyTorch operations on the same device from
  multiple threads can serialize internally on the CUDA stream. On CPU,
  inter-thread contention is lower but still present.
- **Prompt cache contention:** The shared LRU cache is thread-safe but
  contended under high concurrency.

**Memory estimate (CUDA, compiled):**
- Base model: ~2.2 GB VRAM
- Per-worker overhead: ~200 MB (KV cache + sink + Mimi + CUDA graph)
- N=2: ~2.6 GB; N=4: ~3.0 GB; N=8: ~3.8 GB

**Verdict:** Viable for low-concurrency deployments (N=2-4) on high-VRAM GPUs.
Not recommended for Apple Silicon (MPS) where unified memory is shared with the
OS and other applications.

### Option B: Process pooling (multiprocessing)

**Design:** Launch N independent server processes, each with its own
`SpeechGenerator` instance. A front-end reverse proxy (nginx, HAProxy, or a
Python load balancer) distributes WebSocket connections across processes.

**Pros:**
- **Full isolation:** Each process has its own Python interpreter, GIL, CUDA
  context, and memory space. No thread-safety concerns.
- **Crash isolation:** A worker process crash does not affect other workers.
  This is the same isolation principle used by the Orion subprocess bridge.
- **Horizontal scaling:** Processes can run on different GPUs or machines.
- **No shared mutable state:** Each process owns its own KV cache, sink, and
  Mimi context. The prompt cache is per-process (slightly lower hit rate, but
  no contention).

**Cons:**
- **N× model loading:** Each process loads the full model (~2.2 GB) from disk.
  Startup time scales linearly with N. Model weights are not shared in memory
  (unlike threads).
- **N× VRAM:** Each process allocates its own model weights and KV caches.
  This is the most memory-expensive option.
- **Operational complexity:** Requires a process manager (systemd, supervisord,
  or Docker Compose) and a reverse proxy with WebSocket support.
- **No shared prompt cache:** Each process maintains its own LRU, so a prompt
  encoded in process A is not cached for process B.

**Memory estimate (CUDA, compiled):**
- Per process: ~2.4 GB (model + KV cache + Mimi)
- N=2: ~4.8 GB; N=4: ~9.6 GB

**Verdict:** Best for production deployments requiring crash isolation and
horizontal scaling. The memory cost is justified by the isolation benefit.
Recommended deployment pattern: N=2-4 processes behind an authenticated TLS
reverse proxy.

### Option C: KV-cache isolation within a single generator

**Design:** Keep a single `SpeechGenerator` instance but maintain a pool of KV
cache "slots" that can be swapped per-request. The temporal and depth
transformer KV caches are pre-allocated for N concurrent requests; each
request gets a slot index, and the cache is reset only for that slot.

**Pros:**
- **Single model instance:** Only one copy of model weights in memory.
- **Single Mimi context:** Codec state is shared (but still needs per-request
  reset).
- **Lowest memory overhead of all isolation options.**

**Cons:**
- **Requires deep model changes:** The `torchtune` TransformerDecoder's KV
  cache is designed for a single batch dimension. Supporting concurrent slots
  would require either:
  - Batch-packing multiple requests into a single forward pass (complex, risks
    attention bleed between requests)
  - Maintaining N separate cache tensors and swapping them per-call (high
    memory bandwidth, defeats the purpose)
- **Not supported by CUDAGraphed wrappers:** CUDA graphs capture a specific
  input shape and cache state; swapping caches would require re-capture.
- **Sink attention is stateful:** The `_TemporalSink` (MLX) and
  `SinkAttention` (Torch) objects hold per-request buffer state that would need
  to be pooled and swapped.
- **Mimi codec is stateful:** The streaming codec context cannot be pooled
  without re-initializing per-request.
- **High implementation risk:** This is a significant architectural change to
  the model's cache management, with no incremental path.

**Verdict:** Not recommended. The implementation complexity and risk far
outweigh the memory savings. The `torchtune` transformer, CUDAGraphed wrappers,
and Mimi codec are all designed for single-request processing.

## Recommendation

| Deployment | Recommended option | N | Rationale |
|---|---|---|---|
| Development / single-user | Current (singleton + lock) | 1 | Simplest, no overhead |
| Low-concurrency server (≤4 clients) | **Option A** (per-worker generators) | 2-4 | Good throughput, moderate memory |
| Production / multi-tenant | **Option B** (process pooling) | 2-4 | Best isolation, crash safety, horizontal scaling |
| Apple Silicon (MPS/MLX) | Current (singleton + lock) | 1 | Unified memory pressure makes N>1 impractical |

## Migration path (if pursued)

1. **Option A** can be prototyped by:
   - Replacing `app.state.generation_lock` with a
     `asyncio.Semaphore(max_workers)`.
   - Creating a `list[SpeechGenerator]` pool during lifespan.
   - Each request acquires a free generator from the pool.
   - The prompt cache is shared across the pool (already thread-safe).

2. **Option B** requires no code changes — simply launch N `voxtream-server`
   processes on different ports behind a reverse proxy. The admission control
   (`VOXTREAM_SERVER_MAX_CONCURRENT_REQUESTS`) and rate limiter
   (`VOXTREAM_SERVER_RATE_LIMIT_PER_MINUTE`) apply per-process; the reverse
   proxy handles global admission.

3. **Option C** is not recommended and has no migration path.

## What the current implementation already provides

The current server already has the infrastructure to support Option B without
code changes:

- **Admission control** (`AdmissionController`): bounds concurrent connections
  per process.
- **Rate limiting** (`RateLimiter`): bounds per-IP request rate per process.
- **Health/readiness endpoints** (`/health`, `/ready`): for load-balancer
  health checks.
- **Metrics** (`/metrics`): per-process observability for monitoring.
- **Graceful shutdown** (`SpeechGenerator.close()` in lifespan teardown):
  clean resource release on process termination.
- **Authentication hooks** (`VOXTREAM_SERVER_AUTH_TOKEN`): per-process bearer
  token auth, composable with reverse-proxy auth.

**Conclusion:** Option B (process pooling) is the recommended path for
production scaling. It requires no code changes, leverages existing
infrastructure, and provides the best isolation and horizontal scaling
properties. The current singleton + lock architecture is appropriate for
development and single-user deployments.
