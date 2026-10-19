# State, Caches, Concurrency, and Memory

## Scope and summary

This report reviews reset behavior, temporal sink retention, prompt caches, Mimi ownership, and WebSocket concurrency in [`generator.py`](../../voxtream/generator.py), [`model.py`](../../voxtream/model.py), [`sink_attention.py`](../../voxtream/utils/sink_attention.py), [`prompt.py`](../../voxtream/utils/generator/prompt.py), and [`server.py`](../../voxtream/server.py).

| Priority | Finding |
|---|---|
| **P1** | In-memory prompt cache is an unbounded dictionary retaining prompt result tuples, commonly on device. |
| **P1** | Disk prompt cache uses `np.load(..., allow_pickle=True)`. |
| **P1** | Singleton generation is globally serialized, so slow/stalled requests create head-of-line blocking. |
| **P1** | Initial input, base64, text queue, idle, total-time, waiting-client, and authentication controls are incomplete. |
| **P2** | Mimi streaming state is reused and depends on cleanup/reset correctness. |
| **P2** | No top-level `SpeechGenerator.close()` is called by lifespan teardown. |
| **P2** | Sink memory is bounded, but list/concat rollover causes synchronous allocation and latency spikes. |

No unconditional P0 is proven; pickle loading is P0 in a deployment where an attacker can write consumed cache files.

## State inventory

`SpeechGenerator` initializes a plain prompt cache ([`generator.py:263-270`](../../voxtream/generator.py#L263-L270)); request generation looks up by path, mtime, device, dtype, and preprocessing options and stores the full prompt tuple on miss ([`generator.py:627-665`](../../voxtream/generator.py#L627-L665)). Model reset clears temporal/depth/sink state ([`model.py:468-471`](../../voxtream/model.py#L468-L471)). Mimi streaming is entered once and reset between streams ([`generator.py:490-500`](../../voxtream/generator.py#L490-L500)). The server uses an unbounded text queue but an audio queue of eight ([`server.py:364-401`](../../voxtream/server.py#L364-L401)).

```mermaid
flowchart TD
 APP[FastAPI process] --> G[Singleton SpeechGenerator]
 APP --> L[Global generation lock]
 G --> PC[Unbounded prompt dict]
 G --> M[Model KV state]
 G --> MI[Mimi streaming context]
 M --> S[Sink prompt plus bounded tail]
 R[WebSocket request] --> TQ[Unbounded text queue]
 R --> AQ[Audio queue maxsize 8]
 R --> W[Generation worker]
 W --> L
 W --> G
 D[Sibling .prompt.npy] --> PC
 classDef risk fill:#ffd8d8,stroke:#a00
 class PC,TQ,D,L risk
```

### P1 — Unbounded in-memory prompt cache

There is no entry count, TTL, tensor-byte budget, eviction, or clear method. Mtime changes and option/device/dtype combinations create new keys, leaving prior tensors resident ([`generator.py:631-659`](../../voxtream/generator.py#L631-L659)).

Recommendation: use an LRU bounded by entries and estimated bytes; prefer CPU representations unless device reuse is proven; cache only expensive features where possible; expose clear, hit/miss, eviction, and retained-byte metrics. Add a memory soak with unique prompts and mtime churn.

### P1 — Pickle-enabled disk cache

When enabled, prompt preparation loads a sibling object array using `allow_pickle=True` ([`prompt.py:130-136`](../../voxtream/utils/generator/prompt.py#L130-L136)); it writes the object dictionary using `np.save` ([`prompt.py:201-210`](../../voxtream/utils/generator/prompt.py#L201-L210)). A malicious or altered cache can execute during load. Path confinement protects the audio path but does not prove sibling cache trust ([`server.py:86-95`](../../voxtream/server.py#L86-L95)).

Recommendation: migrate to `np.savez`, safetensors, or a validated binary schema with shapes, dtypes, finite values, model identity, source digest, version, atomic writes, and restrictive permissions. Do not silently retain pickle compatibility.

### P1 — Serialized concurrency and incomplete controls

The server explicitly protects shared mutable KV/sink/Mimi state with one lock ([`server.py:194-205`](../../voxtream/server.py#L194-L205)). The lock is held through generation, network pumping, cancellation, and worker join ([`server.py:432-459`](../../voxtream/server.py#L432-L459)). This is correct isolation but makes slow output or idle text block every later request. The app accepts WebSockets before model retrieval and has no application authentication ([`server.py:272-281`](../../voxtream/server.py#L272-L281)); full-stream text is placed into an unbounded queue ([`server.py:360-397`](../../voxtream/server.py#L360-L397)).

Recommendation: add admission limits, lock-acquisition timeout, structured busy response, input/base64/chunk/queue byte limits, idle and total deadlines, and an auth hook before accept. Scale using independent generator processes or fully isolated workers, never by removing the lock around shared state.

### P2 — Mimi lifecycle and close

`_ensure_mimi_streaming` enters a context once and otherwise calls `reset_streaming()` ([`generator.py:490-500`](../../voxtream/generator.py#L490-L500)). The wrapper exits the context only when `reset_streaming_state` is true ([`generator.py:555-563`](../../voxtream/generator.py#L555-L563)); the server lifespan currently has a placeholder instead of teardown ([`server.py:207-211`](../../voxtream/server.py#L207-L211)). Add idempotent `close()`, context manager support, shutdown rejection, backend worker close, Mimi context exit, and cache cleanup. Test idle, active, failed-init, early-close, and repeated-close paths.

### P2 — Bounded sink with rollover cost

Sink attention detaches prompt and per-step tensors, trims lists, and on rollover concatenates prompt plus tail and replays the retained context ([`sink_attention.py:37-43`](../../voxtream/utils/sink_attention.py#L37-L43), [`sink_attention.py:116-156`](../../voxtream/utils/sink_attention.py#L116-L156)). This is an important asymptotic memory win, but list overhead, concatenation, and synchronous replay cause latency spikes. Instrument retained bytes, rebuild count, and rebuild time; consider ring/preallocated storage.

## Performance and memory model

For a long-lived process, approximate retained memory as `M ≈ M_model + M_backend + M_mimi + M_sink + Σ prompt_cache_entries + active_queues`. Per-request latency is approximately prompt preparation plus lock wait plus frame inference, sink rebuild spikes, codec decode, and queue/network backpressure. The audio queue bounds egress buffering, but unbounded prompt/text retention and waiting sockets can dominate process memory. Global serialization bounds active mutable model state to one request, not accepted work.

## Lifecycle sequence

```mermaid
sequenceDiagram
 participant C1 as Client 1
 participant C2 as Client 2
 participant H as Handlers
 participant L as Lock
 participant G as Generator
 participant Q as Audio queue(8)
 C1->>H: init/text
 H->>L: acquire
 L->>G: start stream
 C2->>H: init
 H->>L: wait
 loop audio frames
  G->>Q: put
  Q->>H: send
 end
 Note over G,Q: Slow consumer applies backpressure
 C1-->>H: disconnect or text stalls
 H->>G: cancel and close
 H->>L: release after worker joins
 L->>C2: grant next request
```

## Memory model, strengths, and evidence

`M ≈ M_model + M_backend + M_mimi + M_sink + Σ prompt_cache_entries + active_queues`. Sink tail and audio queue are bounded, but prompt cache, text ingress, and waiting sockets are not globally byte-bounded. Strengths include model reset, explicit depth reset, bounded sink policy, cancellation-aware audio puts, nonblocking worker join, temporary-upload cleanup, and prompt-root confinement ([`server.py:149-159`](../../voxtream/server.py#L149-L159), [`server.py:162-177`](../../voxtream/server.py#L162-L177), [`server.py:480-490`](../../voxtream/server.py#L480-L490)). Tests cover path confinement, queue cancellation, join behavior, speaking-rate validation, audio before EOT, and serialization ([`tests/test_server_runtime.py:62-189`](../../tests/test_server_runtime.py#L62-L189)).

Recommended additions: cache LRU/schema tests, malicious cache rejection, unique-prompt memory soak, bounded ingress fuzzing, idle/lock/total timeouts, shutdown teardown, sink rollover parity/latency, and readiness states.

## Limitations

Exploitability depends on deployment permissions and whether caching is enabled; the unsafe primitive and unbounded designs remain. No live network, concurrency, memory, device, or model command was run.
