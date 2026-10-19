# Backend Boundaries and ML Performance

## Scope and summary

This report covers the backend contracts in [`backends/interface.py:1-114`](../../voxtream/backends/interface.py#L1-L114), the Torch model frame path in [`model.py:210-334`](../../voxtream/model.py#L210-L334), and the MLX adapter in [`backends/mlx/adapter.py:1-395`](../../voxtream/backends/mlx/adapter.py#L1-L395). Orion export files were already modified and are excluded from stable conclusions.

| Priority | Finding |
|---|---|
| **P1** | MLX boundary helpers force Torch values through CPU NumPy in hot paths. |
| **P1** | Ownership is split: MLX runs phone/temporal/depth, while Torch/Python performs semantic sampling and state transitions each frame. |
| **P2** | Audio embedding stride `2050` is duplicated as a literal. |
| **P2** | Torch and MLX sink policies are duplicated and can drift. |
| **P2** | Protocols omit lifecycle, placement, cache ownership, and thread-safety capabilities. |

No P0 issue is proven.

## Current boundary

The intended interface says a frame should cross backend boundaries at most once each way ([`interface.py:1-5`](../../voxtream/backends/interface.py#L1-L5)). In practice `_to_mx` calls `detach().cpu().numpy()` and `_to_torch` calls `np.array(value)` followed by `torch.from_numpy(...).to(...)` ([`adapter.py:32-39`](../../voxtream/backends/mlx/adapter.py#L32-L39)). Phone inputs/outputs cross at [`adapter.py:215-226`](../../voxtream/backends/mlx/adapter.py#L215-L226); temporal inputs and masks at [`adapter.py:286-297`](../../voxtream/backends/mlx/adapter.py#L286-L297); semantic logits return to Torch at [`adapter.py:299-311`](../../voxtream/backends/mlx/adapter.py#L299-L311); final depth frames return at [`adapter.py:383-389`](../../voxtream/backends/mlx/adapter.py#L383-L389).

```mermaid
sequenceDiagram
 participant P as Generator/Python
 participant T as Torch state
 participant N as CPU NumPy
 participant X as MLX
 P->>T: phone tokens, positions, masks
 T->>N: detach, CPU, numpy
 N->>X: mx.array
 X->>X: phone and temporal transformers
 X->>N: materialize logits
 N->>T: torch tensor
 T->>P: semantic sample and rate state
 T->>N: c0 sample conversion
 N->>X: depth inputs
 X->>N: final tokens
 N->>T: frame tensor
 Note over N: synchronization and allocation at each crossing
```

### P1 — CPU NumPy conversion in hot path

Even on unified memory, NumPy materialization is an explicit host-visible boundary, not a backend-native shared ownership guarantee. It can synchronize producers and allocate or rewrap buffers. The cost repeats for masks, hidden/logit tensors, tokens, and frames. Diagnostic capture additionally converts depth intermediates back to Torch inside the loop ([`adapter.py:375-377`](../../voxtream/backends/mlx/adapter.py#L375-L377)).

Recommendation: instrument bytes, call counts, and elapsed conversion/synchronization time. Prototype DLPack or backend-specific shared-buffer interop behind a feature flag with lifetime, dtype, device, and parity tests. If zero-copy is unavailable, minimize crossings by keeping sampling and frame state in MLX.

### P1 — Split ownership and synchronization frequency

MLX produces semantic logits, which return to Torch for `sample_semantic_token` ([`adapter.py:299-311`](../../voxtream/backends/mlx/adapter.py#L299-L311)); c0 then returns to MLX for embedding ([`adapter.py:317-321`](../../voxtream/backends/mlx/adapter.py#L317-L321)); depth output returns to Torch ([`adapter.py:383-389`](../../voxtream/backends/mlx/adapter.py#L383-L389)). This is a defensible migration strategy preserving shared sampling behavior, but it adds per-frame synchronization.

Recommendation: define a backend-native frame transaction returning only small host control values, or move sampling/rate/index transitions behind an explicit backend capability. Establish token parity before changing ownership.

### P2 — Hardcoded stride

`2050` is used to shift codebook indices in `_audio_embeddings` ([`adapter.py:231-235`](../../voxtream/backends/mlx/adapter.py#L231-L235)) and again in the depth loop ([`adapter.py:375-381`](../../voxtream/backends/mlx/adapter.py#L375-L381)). It currently matches `mimi_vocab_size + 2`, but special-token count is an ABI assumption. Derive the stride from validated model/config metadata and verify embedding-table dimensions at load time.

### P2 — Duplicated sink policy

Torch sink attention exposes configuration fields ([`sink_attention.py:7-13`](../../voxtream/utils/sink_attention.py#L7-L13)); MLX `_TemporalSink` independently implements similar arithmetic ([`adapter.py:42-87`](../../voxtream/backends/mlx/adapter.py#L42-L87)). Extract backend-neutral retained-range planning, then construct masks/tensors per backend. Add cross-backend golden tests at rollover.

### P2 — Narrow protocol

`DecoderBackend` exposes reset/decode and `DepthBackend` exposes a depth transaction, but no standard close, placement, zero-copy, cache ownership, or thread-safety metadata ([`interface.py:32-83`](../../voxtream/backends/interface.py#L32-L83)). Add optional capability objects and reject incompatible backend compositions early.

## Performance model

Let `K` be accelerator kernel time, `B` total bytes crossing, `S` synchronization points, and `H` host dispatch. A useful model is:

`T_frame ≈ K_phone+temporal+depth + T_sampling + copy(B) + sync(S) + H`

The MLX depth loop correctly remains in MLX for all 15 dependent steps ([`adapter.py:356-381`](../../voxtream/backends/mlx/adapter.py#L356-L381)); reducing semantic round trips is the higher-value target.

```mermaid
flowchart LR
 subgraph Host[Torch and Python]
  PT[Phone tensors]
  SS[Semantic sampling]
  RS[Rate/index state]
  FT[Final frame]
 end
 subgraph Boundary[Current host boundary]
  A[CPU NumPy in]
  B[CPU NumPy out]
 end
 subgraph MLX[MLX ownership]
  PH[Phone former]
  TE[Temporal former]
  LG[Semantic logits]
  DP[Depth loop c1..c15]
 end
 PT-->A-->PH-->TE-->LG-->B-->SS
 SS-->A-->DP-->B-->FT
 SS-->RS
 classDef risk fill:#ffd8d8,stroke:#a00
 class A,B risk
```

## Strengths, tests, and limitations

Strengths include explicit backend validation in generator construction ([`generator.py:74-90`](../../voxtream/generator.py#L74-L90)), checkpoint-derived MLX window/lookahead refusal when metadata is absent ([`adapter.py:157-176`](../../voxtream/backends/mlx/adapter.py#L157-L176)), cached batch indices ([`adapter.py:192-198`](../../voxtream/backends/mlx/adapter.py#L192-L198)), and depth reset/continuation semantics ([`adapter.py:323-354`](../../voxtream/backends/mlx/adapter.py#L323-L354)). Existing parity tests include `tests/test_orion_adapter.py`, `tests/test_orion_mlx_replay_parity.py`, and `tests/test_mlx_mimi.py`; they do not quantify boundary-copy cost.

Add interop lifetime/dtype tests, stride/schema checks, sink rebuild parity, fallback transaction tests, and production-disabled capture assertions. No live MLX/ANE benchmark was run; severity is inferred from explicit materialization and hot-path frequency.
