# VoXtream Code Review: Overview and Priorities

## Scope, method, and dirty-worktree caveat

This is a static review of the current checkout at `/Users/dekal/tooling/voxtream`. It covers the generator, three-transformer model, streaming text, sink attention, Torch/MLX boundary, prompt caches, WebSocket server, and existing tests. No live ANE, model, network, or device command was run.

At inspection time the worktree was dirty: `voxtream/backends/orion/export.py` and `voxtream/backends/orion/packed_export.py` were modified, and `docs/code-review/` was untracked. Those Orion files were not edited and are not treated as stable committed evidence. The central files reviewed here were not reported dirty.

## Review series

1. [00 — Overview and priorities](00-overview-and-priorities.md)
2. [01 — Core generation and streaming](01-core-generation-and-streaming.md)
3. [02 — Backend boundaries and ML performance](02-backend-boundaries-and-ml-performance.md)
4. [03 — State, caches, concurrency, and memory](03-state-caches-concurrency-and-memory.md)
5. [04 — Orion/ANE contract and artifacts](04-orion-ane-contract-and-artifacts.md)
6. [05 — Orion runtime provenance and failure safety](05-orion-runtime-provenance-and-failure-safety.md)
7. [06 — Orion performance and qualification](06-orion-performance-and-qualification.md)
8. [07 — Server API, security, and operability](07-server-api-security-and-operability.md)
9. [08 — Training, data, and reproducibility](08-training-data-and-reproducibility.md)
10. [09 — Benchmarks, tests, packaging, and CI](09-benchmarks-tests-packaging-and-ci.md)
11. [10 — Remediation backlog and acceptance criteria](10-remediation-backlog-and-acceptance-criteria.md)

## Executive assessment

VoXtream has a coherent streaming design. `SpeechGenerator.generate_stream` distinguishes completion, exception, and early close and finalizes execution traces ([`generator.py:502-564`](../../voxtream/generator.py#L502-L564)). The model has separate phone, temporal, and depth transformers ([`model.py:51-77`](../../voxtream/model.py#L51-L77)); request reset clears temporal, depth, and sink state ([`model.py:468-471`](../../voxtream/model.py#L468-L471)); depth state is reset per frame ([`model.py:297-300`](../../voxtream/model.py#L297-L300)). Sink attention bounds retained temporal history to prompt plus a recent tail ([`sink_attention.py:86-114`](../../voxtream/utils/sink_attention.py#L86-L114)). The server uses a bounded audio queue and cancellation-aware worker puts ([`server.py:162-177`](../../voxtream/server.py#L162-L177)).

The main risks are interacting resource, latency, and lifecycle issues rather than one proven catastrophic correctness failure.

| Priority | Finding | Impact | Evidence |
|---|---|---|---|
| **P1** | Streaming text re-embeds accumulated tokens | Repeated prefix work can approach quadratic growth over many bursts | [`text.py:294-371`](../../voxtream/utils/generator/text.py#L294-L371) |
| **P1** | Torch/MLX hot path materializes through CPU NumPy | Synchronization, copies, allocator pressure, and frequent framework crossings | [`adapter.py:32-39`](../../voxtream/backends/mlx/adapter.py#L32-L39), [`adapter.py:222-235`](../../voxtream/backends/mlx/adapter.py#L222-L235) |
| **P1** | Prompt cache is unbounded and device-resident | Long-lived processes retain tensors for every unique key | [`generator.py:266-270`](../../voxtream/generator.py#L266-L270), [`generator.py:627-665`](../../voxtream/generator.py#L627-L665) |
| **P1** | Disk prompt cache permits pickle loading | A modified sibling cache can become code execution | [`prompt.py:130-136`](../../voxtream/utils/generator/prompt.py#L130-L136) |
| **P1** | One singleton serializes all synthesis | Head-of-line blocking and poor tail latency under load | [`server.py:194-205`](../../voxtream/server.py#L194-L205), [`server.py:432-459`](../../voxtream/server.py#L432-L459) |
| **P1** | Input/idle/authentication limits are incomplete | Resource exhaustion and unsafe exposure depend on external controls | [`server.py:272-345`](../../voxtream/server.py#L272-L345), [`server.py:360-397`](../../voxtream/server.py#L360-L397) |
| **P2** | Runtime validation uses `assert` | `python -O` removes safety checks and errors are less actionable | [`generator.py:774-776`](../../voxtream/generator.py#L774-L776), [`model.py:236-238`](../../voxtream/model.py#L236-L238) |
| **P2** | Audio stride `2050` is a literal ABI | Config/checkpoint drift can select wrong embedding rows | [`adapter.py:231-235`](../../voxtream/backends/mlx/adapter.py#L231-L235), [`adapter.py:375-381`](../../voxtream/backends/mlx/adapter.py#L375-L381) |
| **P2** | No public generator close API | Server lifespan cannot deterministically release backend/Mimi state | [`server.py:207-211`](../../voxtream/server.py#L207-L211) |

No unconditional P0 is established. The pickle issue becomes P0 where an attacker can write cache files consumed by a privileged service.

## Performance model

For `F` generated frames, `C=16` codebooks, prompt length `P`, and cumulative streaming phone lengths `T1..Tk`:

* temporal inference is approximately `F` cached single-step calls plus occasional bounded sink rebuilds;
* depth inference is `F × (C-1)`, normally `15F` dependent steps ([`model.py:297-328`](../../voxtream/model.py#L297-L328));
* phone work is approximately `Σ cost(Ti)` because each accepted burst embeds the accumulated prefix ([`text.py:360-362`](../../voxtream/utils/generator/text.py#L360-L362));
* codec decode occurs after the configured audio delay ([`generator.py:819-841`](../../voxtream/generator.py#L819-L841));
* process throughput is capped at one active request by the global lock ([`server.py:194-196`](../../voxtream/server.py#L432-L436)).

```mermaid
flowchart LR
 C[Prompt and text] --> P[Prompt preparation]
 P --> R[Request cache reset]
 C --> X[Normalize and phonemize]
 X --> E[Phone transformer]
 E --> G[Phone reorder]
 R --> L[Per-frame loop]
 G --> L
 L --> T[Temporal transformer with cache]
 T --> S[Semantic c0 sampling]
 S --> D[15 dependent depth steps]
 D --> M[Mimi decode after delay]
 M --> Y[Yield / WebSocket]
 Y --> L
```

```mermaid
sequenceDiagram
 participant A as Client
 participant H as WebSocket handler
 participant K as Global lock
 participant G as Singleton generator
 participant Q as Audio queue(8)
 A->>H: init and text
 H->>K: acquire
 K->>G: generate_stream
 loop frames
  G->>Q: blocking put
  Q->>H: send PCM
 end
 A-->>H: disconnect or stop text
 H->>G: cancellation and close
 H->>K: release after worker join
 Note over K,G: Correct isolation, but all later clients wait
```

## Strengths

* Explicit generator finalization and execution-trace lifecycle ([`generator.py:537-560`](../../voxtream/generator.py#L537-L560)).
* Three-transformer separation with request/depth cache hygiene ([`model.py:51-77`](../../voxtream/model.py#L51-L77), [`model.py:297-300`](../../voxtream/model.py#L297-L300)).
* Bounded sink history and bounded audio egress queue ([`sink_attention.py:86-114`](../../voxtream/utils/sink_attention.py#L86-L114), [`server.py:400-405`](../../voxtream/server.py#L400-L405)).
* Existing tests cover stream draining, trace finalization, cancellation, and singleton serialization ([`tests/test_text_drain.py:47-110`](../../tests/test_text_drain.py#L47-L110), [`tests/test_server_runtime.py:117-189`](../../tests/test_server_runtime.py#L117-L189)).

## Recommendations

The priority order is to remove unsafe pickle loading and impose ingress/deadline limits, bound prompt/text retention, profile and reduce MLX boundary crossings, formalize close/lifespan ownership, replace asserts/literals with validated contracts, then scale only through isolated workers.

## Cross-cutting priorities

1. **Contain trust and resource boundaries:** replace pickle caches; cap initial JSON, base64, text chunks, queue depth, idle time, total request time, and waiting clients; add an authentication hook before accept.
2. **Bound retained state:** use an LRU with tensor-byte budget, invalidation, and metrics; add a bounded text ingress policy.
3. **Reduce hot-path crossings:** measure `_to_mx`/`_to_torch`; prototype direct interop and keep sampling/state in one backend where parity allows.
4. **Formalize lifecycle:** add idempotent `SpeechGenerator.close()` and context management; invoke it from server lifespan.
5. **Make invariants production-grade:** replace runtime asserts, centralize vocabulary metadata, and test stride/config compatibility.
6. **Scale only with isolation:** use independent generator workers/processes or explicit overload rejection; do not remove the lock around shared mutable KV/Mimi state.

## Evidence and tests

Existing tests cover text-source draining ([`tests/test_text_drain.py:47-110`](../../tests/test_text_drain.py#L47-L110)), tuple compatibility and trace finalization ([`tests/test_generator_execution_trace.py:158-274`](../../tests/test_generator_execution_trace.py#L158-L274)), path confinement, queue cancellation, worker joining, and serialized WebSockets ([`tests/test_server_runtime.py:62-189`](../../tests/test_server_runtime.py#L62-L189)). Missing evidence includes device-memory soak, copy/synchronization profiling, long streaming burst scaling, timeout fuzzing, sink rollover parity, and tests under `python -O`.

## Limitations

Static inspection does not establish model quality, real-time factor, actual MLX/ANE copy cost, deployment proxy authentication, filesystem permissions, dependency vulnerabilities, or behavior under real device-memory pressure. The dirty Orion export paths may differ from committed history.
