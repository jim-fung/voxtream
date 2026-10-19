# Core Generation and Streaming

## Scope and assessment

This report reviews the main request/frame loop in [`generator.py:502-882`](../../voxtream/generator.py#L502-L882), frame inference in [`model.py:210-334`](../../voxtream/model.py#L210-L334), and streaming text preparation in [`text.py:224-382`](../../voxtream/utils/generator/text.py#L224-L382). No live model or accelerator execution was performed.

| Priority | Finding |
|---|---|
| **P1** | Every accepted text burst appends to the full token prefix and re-runs phone embedding over the accumulated sequence. |
| **P1** | Lookahead acquisition can wait indefinitely; the retry loop sleeps a fixed 10 ms and has no generator deadline. |
| **P2** | Phone-embedding bounds validation is an `assert`. |
| **P2** | EOS is checked before index/token update, making final-frame semantics non-obvious. |
| **P2** | `pred_shift.item()` synchronizes device state to Python on every frame. |

No P0 issue is proven.

## Control flow

The wrapper delegates to `_generate_stream_impl`, while preserving two-/three-element yield shapes and finalizing traces on completion, exception, and early close ([`generator.py:517-564`](../../voxtream/generator.py#L517-L564)). The implementation prepares/reuses prompt state, resets caches, prepares text, then loops up to `max_seq_len` ([`generator.py:627-739`](../../voxtream/generator.py#L627-L739)). Each frame obtains enough lookahead, reorders phone embeddings, updates speaking-rate state, runs the model, decodes after codec delay, yields, and evaluates EOS ([`generator.py:744-877`](../../voxtream/generator.py#L744-L877)).

```mermaid
stateDiagram-v2
 [*] --> Prompt
 Prompt --> Reset
 Reset --> Text
 Text --> Lookahead: streaming
 Text --> Frame: static
 Lookahead --> Lookahead: insufficient phones / sleep 10ms
 Lookahead --> Frame: enough lookahead or EOT
 Frame --> Generate
 Generate --> Decode: past audio delay
 Generate --> Delay: before audio delay
 Decode --> Yield
 Delay --> Update
 Yield --> Update
 Update --> Lookahead: stream still open and low lookahead
 Update --> Frame: text ready
 Update --> Done: EOS or max length
 Generate --> Failed: exception
 Yield --> Closed: consumer closes
 Done --> [*]
 Failed --> [*]
 Closed --> [*]
```

## Findings

### P1 — Accumulated-text re-embedding

`prepare_streaming_text` drains one required chunk plus immediately buffered chunks ([`text.py:234-271`](../../voxtream/utils/generator/text.py#L234-L271)), appends their tokens to `phone_tokens` ([`text.py:294-321`](../../voxtream/utils/generator/text.py#L294-L321)), and then calls `ctx.extract_phone_embeddings(phone_tokens, ...)` over the complete prefix ([`text.py:361-362`](../../voxtream/utils/generator/text.py#L361-L362)). Punctuation removal is also applied to the accumulated embedding tensor ([`text.py:364-371`](../../voxtream/utils/generator/text.py#L364-L371)). This preserves context-dependent re-embedding semantics, but total work is `Σ cost(Ti)` rather than one `cost(Tfinal)`. With equal bursts and attention-heavy transformer cost, the prefix sum can approach quadratic growth.

Recommendation: introduce an explicit incremental contract with cached phone KV and a revisable overlap/lookahead suffix, or coalesce bursts by token/time thresholds. Preserve a full-recompute reference path and exact token/embedding parity tests before enabling the optimization.

### P1 — Indefinite lookahead wait

The generator retries while available phone length is below `min_look_ahead_phones`, sleeping 10 ms ([`generator.py:744-772`](../../voxtream/generator.py#L744-L772)). The first queue-backed read blocks in `_QueueIterator.__next__` ([`server.py:234-238`](../../voxtream/server.py#L234-L238)). Cancellation is checked by audio queue puts, but not by this text wait. A client that sends init and then stops sending text can retain the singleton lock indefinitely.

Recommendation: pass cancellation/deadline state into text acquisition, use deadline-aware queue reads, add configurable idle and total request timeouts, and replace polling with an event/condition where possible.

### P2 — Assert-based bounds check

The critical condition `frame_state.phone_emb_max_idx < phone_emb.shape[1]` is asserted ([`generator.py:774-776`](../../voxtream/generator.py#L774-L776)). Under `python -O`, the check disappears. Replace it with a typed exception carrying frame index, sequence length, index, and stream status. Keep assertions only for debug-only internal assumptions.

### P2 — EOS/update ordering

EOS is calculated from the current frame index before `update_indices_and_tokens` ([`generator.py:843-854`](../../voxtream/generator.py#L843-L854)). The frame may be decoded and yielded, while state is deliberately not advanced, then the loop breaks ([`generator.py:856-877`](../../voxtream/generator.py#L856-L877)). This may be correct, but the contract should explicitly state whether the EOS frame is emitted and how codec delay affects it. Add tests around EOS before, at, and after the delay boundary.

### P2 — Host synchronization

`pred_shift.item()` materializes a scalar for Python speaking-rate history ([`generator.py:809-817`](../../voxtream/generator.py#L809-L817)). It is currently structurally required, but must be included in frame profiling and possibly moved into a backend-native state transaction.

## Per-frame performance model

For each frame: phone embedding reorder ([`model.py:135-154`](../../voxtream/model.py#L135-L154)); temporal cached step ([`model.py:240-266`](../../voxtream/model.py#L240-L266)); semantic sample; 15 dependent depth steps ([`model.py:297-329`](../../voxtream/model.py#L297-L329)); host scalar extraction; and, after delay, Mimi decode and yield. The profiler ends inference timing before suspension at yield ([`generator.py:856-864`](../../voxtream/generator.py#L856-L864)).

```mermaid
flowchart TD
 A[Frame start] --> B{Lookahead sufficient?}
 B -->|No| C[Collect buffered text]
 C --> D[Append tokens]
 D --> E[Re-embed full accumulated prefix]
 E --> B
 B -->|Yes| F[Reorder phone embeddings]
 F --> G[Temporal cached transformer]
 G --> H[Semantic sample c0]
 H --> I[Reset depth cache]
 I --> J[Depth c1]
 J --> K[Depth c2..c15]
 K --> L[pred_shift.item]
 L --> M{Codec delay passed?}
 M -->|Yes| N[Mimi decode and yield]
 M -->|No| O[Delay output]
 N --> P[Update state]
 O --> P
 P --> Q{EOS?}
 Q -->|No| A
 Q -->|Yes| R[Finalize]
```

## Strengths and evidence

* Lifecycle and execution-trace semantics are explicit ([`generator.py:537-560`](../../voxtream/generator.py#L537-L560)).
* Text draining avoids blocking after the first required chunk and coalesces in-memory bursts ([`text.py:234-271`](../../voxtream/utils/generator/text.py#L234-L271)); this is tested in [`tests/test_text_drain.py:47-110`](../../tests/test_text_drain.py#L47-L110).
* Text and stream lengths are bounded/truncated with warnings ([`text.py:166-180`](../../voxtream/utils/generator/text.py#L166-L180), [`text.py:324-334`](../../voxtream/utils/generator/text.py#L324-L334)).
* Depth cache reset is explicit ([`model.py:297-300`](../../voxtream/model.py#L297-L300)).
* Yield tuple compatibility and early-close/exception trace behavior are covered ([`tests/test_generator_execution_trace.py:158-274`](../../tests/test_generator_execution_trace.py#L158-L274)).

## Recommended tests

1. Compare 1/10/100/500 bursts with identical final text and report phone-transformer time.
2. Test cancellation and idle timeout while blocked on first/next text.
3. Run invariant tests under `python -O`.
4. Test exact EOS behavior around codec delay and max length.
5. Compare any incremental implementation with full recomputation for embeddings, tokens, and audio.
6. Separate kernel, host synchronization, Python dispatch, and consumer time in profiling.

## Limitations

Static evidence cannot prove that a particular incremental phone-cache design preserves dynamic-lookahead semantics. No live model, device, or quality benchmark was run.
