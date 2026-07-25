# ORX-103 — Sequence-Packed CFG Correctness Proof

**Status:** Proof only (compiler-only, zero ANE budget consumed). No production code
edited, no ANE tests run, no commit.
**Decision target:** `ORX-103` acceptance gate — *"Causal mask and position proof
shows no cross-branch attention"* (`docs/orion-ane-backend-execution-prd.md:337`).
**Verdict (up front):** Sequence-packing is **correctness-provable WITHOUT weight
re-engineering**, but it is **NOT free** — it requires a new **block-diagonal causal
mask constant** and a **per-branch (duplicated) RoPE cos/sin constant set**. It is
strictly cheaper to *implement* than channel-packing (no block-diagonal weight
matrices) but **costlier to *run*** than channel-packing at the same channel count,
because it grows the sequence axis rather than the channel axis. **Recommendation:
keep it as the documented ORX-103 fallback; do NOT reject it outright, but do NOT
promote it ahead of the channel-pack probe (ORX-102).** Detailed reasoning in §5.

---

## 0. Scope, vocabulary, and the oracle we prove against

### 0.1 Vocabulary (pin this — the codebase is inconsistent)

The two CFG branches are referred to three ways across the repos. We pin one:

| This proof | MLX/Torch split | Orion test docs |
|---|---|---|
| **branch 0** = conditional | `logits[0:1]` cond | "guidance" / batch0 |
| **branch 1** = unconditional | `logits[1:2]` uncond | "generation" / batch1 |

Source of truth is the `[0:1]` / `[1:2]` split at
`voxtream/backends/mlx/adapter.py:312-315`. Branch identity is determined by the
batch axis of the *input*, not by any label.

### 0.2 The separate-evaluation oracle (what "correct" means)

ORX-100 defines the oracle: each branch executes all four depth layers **as an
independent `[1,1024,1,32]` surface** with the existing baked constants, and the
two branch outputs are compared against independent MLX references
(`docs/orion-ane-backend-execution-prd.md:334`). Sequence-packing is correct **iff**
for every layer `ℓ ∈ {0,1,2,3}` and the final norm, the packed single-eval output,
when **unpacked** back to two `[1,1024,1,16]` logical-token slices, is bitwise-equal
(within the existing parity tolerance `max_abs ≤ 0.015625`, `rel_l2 ≤ 4.21e-4`) to the
two separate-eval outputs.

There is no third branch and no cross-branch data dependency *inside* one eval —
CFG mixing (`cond·γ + (1−γ)·uncond`) happens **after** the depth former, on logits,
at `adapter.py:315`. So isolation inside the depth layer is both necessary and
sufficient.

### 0.3 The fixed model geometry (all baked at compile time)

From `Orion/compiler/frontends/voxtream_depth.h:8-19` and
`voxtream/backends/interface.py:60-68`:

| Quantity | Value |
|---|---|
| layers | 4 |
| num_heads / num_kv_heads | 8 / 2 (GQA, 4 query heads per kv group) |
| head_dim | 128 (`dim // num_heads`) |
| dim | 1024 |
| hidden_dim | 8192 |
| `ORION_VOXTREAM_DEPTH_BUCKET` = `max_seq_len` = `DECODE_BUCKET` | **16** (logical tokens) |
| `ORION_VOXTREAM_DEPTH_ANE_SEQ` = `ORION_ANE_SEQ` | **32** (physical, = 16 logical + 16 zero pad) |
| per-branch ANE surface | `[1, 1024, 1, 32]` |

The reason seq is padded 16→32 is a **hardware constraint**, not a model choice:
the private ANE runtime rejects channel counts > 768 when `seq < 32`
(`Orion/compiler/frontends/voxtream_depth.h:15-18`,
`voxtream/backends/orion/blobs.py:20-25`). Slots `[16,32)` are zero padding whose
outputs are discarded.

### 0.4 The Orion path has NO incremental KV cache

This is load-bearing for §3 and worth stating up front: the Orion depth-layer eval
is a **single stateless full-bucket forward** over `[1,1024,1,32]`. There is no K/V
state carried between `orion_eval` calls
(`Orion/tests/test_voxtream_depth_loop_ane.m:579-611` loops `orion_eval` per stage
with no cache argument). Equivalence to the MLX reference (which *does* accumulate
an incremental KV cache across the 15 codebook steps,
`voxtream/backends/mlx/decoder.py:72-77`, `adapter.py:299-307`) rests on the standard
identity **"full causal recompute over the prefix ≡ incremental KV with the same K/V
and the same positions."** The position-assignment consequence is covered in §2 and
the cross-step consequence in §3.

---

## 1. Attention isolation — the block-causal mask

### 1.1 What the current mask is

The single existing mask constant is built at
`voxtream/backends/orion/blobs.py:180-189`:

```python
mask = np.full((1, 1, ORION_ANE_SEQ, ORION_ANE_SEQ), np.finfo(np.float16).min, dtype=np.float16)
mask[0, 0, arange(32)[:,None], arange(32)[None,:]] = np.where(
    arange(32)[None,:] <= arange(32)[:,None], np.float16(0), np.float16(np.finfo(np.float16).min))
```

Properties:
- Shape `[1, 1, 32, 32]`, dtype `float16`, registered as an **additive bias**
  (`"additive-causal-mask-zero-or-fp16-min"`, `blobs.py:136-137`).
- It is a **strict lower-triangular-allowed** mask: entry `(i,j) = 0` when `j ≤ i`
  (allowed), `−65504` (= `fp16.min`) when `j > i` (blocked). Equivalently, the
  blocked region is the **upper triangle**.
- It spans **all 32 physical slots**, including padding slots `[16,32)` — padding
  slot `i ∈ [16,32)` is allowed to attend to every `j ≤ i`, including all of
  `[0,16)`.

It is wired into the graph as an additive bias added to the scaled `QKᵀ` before
softmax, with `seq` hard-coded to the frontend constant at
`Orion/compiler/patterns.c:199-206`:

```c
int mask_shape[4] = {1, 1, seq, seq};
int mask   = orion_gb_const_weight(g, buf, ORION_DTYPE_FP16, mask_shape, mask_path, 64);
int masked = orion_gb_add(g, scaled, mask, buf);
int probs  = orion_gb_softmax(g, masked, -1, buf);
```

(`seq` resolves to `ORION_VOXTREAM_DEPTH_ANE_SEQ = 32` from the frontend.)

### 1.2 The 64-slot packed mask — construction and the block-diagonal invariant

Under ORX-103 the two branches are packed into physical slots
`[0,32)` (branch 0: 16 logical + 16 pad) and `[32,64)` (branch 1: 16 logical + 16
pad), on one `[1,1024,1,64]` surface. (The alternative 16+16-into-32 geometry is
treated in §4.) Let `B = 32` be the per-branch block width. The required mask
`M* ∈ {0, −65504}^{64×64}` is the **block-diagonal of two independent `B×B`
lower-triangular masks**, with the two off-diagonal `B×B` blocks set entirely to
`−65504`:

```
              j ∈ [0,32)              j ∈ [32,64)
i ∈ [0,32)   [  tril_32 (B×B)      |  −65504 (all blocked)  ]
i ∈ [32,64)  [  −65504 (all blocked)|  tril_32 (B×B)         ]
```

i.e.

```
M*[i,j] = 0        if (i<32, j<32, j≤i)          — branch 0 intra-branch causal
        = 0        if (i≥32, j≥32, j≤i)          — branch 1 intra-branch causal
        = −65504   otherwise                     — all cross-branch AND upper-triangular intra
```

Concretely, `tril_32` is **exactly** the current `blobs.py:180-189` mask (a 32×32
lower-triangular-allowed additive mask). So `M*` is a 2×2 block matrix whose
diagonal blocks are copies of the *existing* 32-slot mask and whose off-diagonal
blocks are solid `−65504`.

### 1.3 Correctness argument: `M*` ⇒ exact separate-eval attention

Denote the per-branch scaled score matrices (after `QKᵀ/√128`) as
`S⁽⁰⁾ ∈ ℝ^{32×32}` (branch 0) and `S⁽¹⁾ ∈ ℝ^{32×32}` (branch 1). In separate-eval,
each branch computes `softmax(S⁽ᵏ⁾ + tril_32)` independently over rows, then
multiplies by its own `V⁽ᵏ⁾`.

In the packed eval the score matrix is the `64×64` block matrix
`S = [[S⁽⁰⁾, X], [Y, S⁽¹⁾]]` where `X = Q⁽⁰⁾(K⁽¹⁾)ᵀ/√128` and
`Y = Q⁽¹⁾(K⁽⁰⁾)ᵀ/√128` are the cross-branch score blocks that separate-eval **never
forms**. Adding `M*` yields `S + M*` whose off-diagonal blocks are
`X − 65504·𝟙` and `Y − 65504·𝟙`.

Because `softmax` is shift-invariant and acts **per row**, the branch-0 rows of
`softmax(S + M*)` are:

```
softmax_row_i( [ S⁽⁰⁾[i,:] ,  X[i,:] − 65504 ] )
```

For row `i ∈ [0,32)`, the allowed branch-0 entries are `S⁽⁰⁾[i,j]` for `j ≤ i`
(mask 0) and the blocked branch-0 entries plus all branch-1 entries are at
`−65504`. Since `e^{−65504}` underflows to 0 in fp16 (and even in fp32,
`exp(−65504) = 0` exactly), the softmax denominator for row `i` reduces to
`Σ_{j≤i} e^{S⁽⁰⁾[i,j]}`, which is **exactly** the separate-eval branch-0 row-i
softmax denominator. The same holds row-for-row for branch 1 (`i ∈ [32,64)`).

Therefore the packed attention output restricted to slots `[0,32)` is bitwise-equal
to branch-0 separate-eval, and restricted to `[32,64)` is bitwise-equal to branch-1
separate-eval. **No cross-branch attention occurs** — this is precisely the ORX-103
acceptance criterion. The argument is the standard "blocked softmax row factorizes"
lemma; the only thing to verify numerically is that the sentinel `−65504` is large
enough that `e^{best_score − (−65504)}` is representable as 0, which holds for any
plausible fp16 score magnitude (the mask constant deliberately uses `fp16.min`, not
the approximate `−1e4` used elsewhere — see §1.5).

### 1.4 Answers to the specific §1 questions

- **Does a block-causal mask preserve exact separate-eval semantics?** **Yes.**
  Proven in §1.3. The mask is (a) **upper-triangular-blocked within each branch's
  32-slot block** (intra-branch causal, identical to the current per-branch mask),
  and (b) **block-diagonal across branches** (the two off-diagonal blocks are solid
  `−65504`). Both properties are necessary and together are sufficient.
- **Is the existing `causal_mask` constant format compatible?** **The format
  (`[1,1,S,S]` additive fp16, semantics `"additive-causal-mask-zero-or-fp16-min"`)
  is compatible; the *value* is not.** You cannot reuse `constants/causal_mask.bin`
  (it is a 32×32 full triangle and would let branch-1 slot 32 attend to branch-0
  slots `[0,32)`). A **new 64×64 block-diagonal constant** is required
  (`constants/causal_mask_packed64.bin`). The MIL wiring at `patterns.c:199-206`
  needs no change other than the `seq`/`mask_shape` dimension and the BLOBFILE path.

### 1.5 Sentinel value note (correctness-critical)

The depth layer uses `fp16.min = −65504` as the blocked sentinel
(`blobs.py:182,188`). The Orion *generic* helper uses `−1e4`
(`Orion/core/mil_builder.m:369`, `voxtream/model/convert/hf_to_blobs_llama.py:117`).
**Only `−65504` is bitwise-exact after softmax**; `−1e4` leaves a residual
`e^{score+1e4}` tail. The packed mask **must** use `−65504` to preserve the §1.3
factorization exactly, and the manifest semantics string must stay
`"additive-causal-mask-zero-or-fp16-min"`. Do not copy the `−1e4` Stories/GPT-2
convention into the packed constant.

---

## 2. Position isolation — RoPE must reset per branch

### 2.1 How positions are currently baked

RoPE is Llama-3.2 scaled, interleaved, and **fully baked into three constant sets**
per of {Q, K} at `voxtream/backends/orion/blobs.py:157-198`:

- `rope_{q,k}_cos`, `rope_{q,k}_sin`: shape `[1, width, 1, 32]` fp16, where
  `width = dim` for Q (1024) and `kv_dim = 256` for K. The position axis is the
  **last** axis (seq). Per-position values come from
  `angles = arange(ORION_ANE_SEQ)[:,None] * inv_freq[None,:]`
  (`blobs.py:161`) — i.e. **physical slot `t` is assigned position-id `t`**,
  uniformly `0..31`, including padding slots `[16,32)`.
- `rope_{q,k}_perm`: `[width, width, 1, 1]` signed pair-swap conv1x1 realizing the
  interleaved half-rotation `rotate(x)` so that `rope(x) = x·cos + perm(x)·sin`.

The MIL realisation (`Orion/compiler/patterns.c:299-330`,
`orion_pattern_rope_interleaved_elementwise`) is:

```c
cos = const_weight(..., {1,width,1,seq}, cos_path, 64);
sin = const_weight(..., {1,width,1,seq}, sin_path, 64);
perm = const_weight(..., {width,width,1,1}, perm_path, 64);
swapped   = conv1x1(input, perm);          // rotate(x)
cos_scaled = mul(input, cos);
sin_scaled = mul(swapped, sin);
return add(cos_scaled, sin_scaled);         // x*cos + rotate(x)*sin
```

There is **no runtime position argument** — positions exist only as the indexing of
the baked cos/sin tables along the seq axis. Whatever position-id you want slot `t`
to use, you bake it into column `t` of the cos/sin constant.

### 2.2 Why a single contiguous numbering is WRONG for packing

In separate-eval, **both branches use the same position-ids** `0..15` for their
logical tokens (they are two CFG views of the *same* autoregressive prefix; the MLX
reference advances `depth_step` identically for both batches at
`adapter.py:301-307`, and the branch distinction is only in the *input hidden
state*, not in position). Concretely:

- separate-eval branch 0: logical slot `t ∈ [0,16)` → position-id `t`
- separate-eval branch 1: logical slot `t ∈ [0,16)` → position-id `t`  (**identical**)

If the packed `[1,1024,1,64]` graph used a single contiguous numbering
`arange(64)`, then branch 1's logical slot 0 (now at physical slot 32) would receive
position-id 32, branch 1's logical slot 1 → position-id 33, etc. Because RoPE is a
**bijection in position** (different position ⇒ different cos/sin ⇒ different
rotated Q and K), branch 1's `Q⁽¹⁾(K⁽¹⁾)ᵀ` products would differ from
separate-eval, and even though the §1 mask blocks cross-branch attention, the
**intra-branch** attention pattern would be wrong. The result would *not* match the
separate-eval oracle.

### 2.3 The required position assignment for bit-equivalence

For bit-equivalence, the packed graph must assign position-ids **per branch,
restarting at 0**, mirroring the `[0,16)` logical structure of each branch (with
each branch's own 16-slot padding tail taking position-ids `16..31`, exactly as the
current single-branch constants do):

```
physical slot t ∈ [0,32)   →  position-id t            (branch 0: identical to today)
physical slot t ∈ [32,64)  →  position-id (t − 32)     (branch 1: RESTART at 0)
```

Equivalently, the packed cos/sin constant along the seq axis must be the
**concatenation of two identical 32-column tables**:
`[cos(0..31) , cos(0..31)]` (and likewise for sin). The `perm` constant is
position-independent (it only depends on channel pairing) and is **reused
unchanged**.

### 2.4 Can the Orion MIL graph represent this? — Yes

Because RoPE positions are *not* a runtime input but the seq-axis indexing of baked
constants (§2.1), the packed graph represents per-branch position reset **purely by
choosing a different baked cos/sin constant set**:

- new constants `rope_{q,k}_cos_packed64`, `rope_{q,k}_sin_packed64` of shape
  `[1, width, 1, 64]`, built as `np.concatenate([table32, table32], axis=3)`;
- the `perm` constants reused as-is;
- the MIL builder call at `patterns.c:299-330` invoked with `seq = 64` and the new
  paths.

No new op, no new MIL construct, no runtime position feedthrough is needed. The
cost is a second BLOBFILE per RoPE role and a 64-slot rebuild of the frontend.
**This is the single largest implementation cost of ORX-103** and it is a
*constant-baking* cost, not a weight-re-engineering cost (weights `Wq/Wk/Wv/Wo`,
`q_proj/k_proj/v_proj/output_proj`, the SwiGLU MLP, and all RMSNorm scales are
**reused verbatim** — they are per-token and position-independent).

### 2.5 Answers to the specific §2 questions

- **Does the packed graph need separate RoPE tables per branch (positions reset)?**
  **Yes** — reset to `[0,16)` per branch (with each branch's padding tail at
  `[16,32)`), per §2.3. A single contiguous `[0,64)` numbering breaks intra-branch
  attention and is **not** bit-equivalent.
- **Can the Orion MIL graph (RoPE baked as constants) represent it?** **Yes**, by
  baking a duplicated `[table32, table32]` constant set along the seq axis (§2.4).
  No graph-structure change is required; only the constant values and the `seq`
  dimension passed to the builder.

---

## 3. KV-cache interaction in the dependent loop

### 3.1 The Orion path has no KV cache, so the in-eval question is empty

As established in §0.4, the Orion depth eval is a **stateless full-bucket forward**
with no K/V state. Within a single `orion_eval` there is nothing to corrupt — the
mask (§1) and RoPE tables (§2) fully determine the attention. Packing changes
nothing about this: the packed eval is equally stateless, just over 64 slots instead
of 32.

### 3.2 The cross-step question: does packing corrupt autoregressive positions?

The real dependent loop runs 15 codebook steps per frame
(`voxtream/backends/mlx/adapter.py:304-326`,
`Orion/tests/test_voxtream_depth_loop_ane.m:52-53`). In the **MLX reference**, each
step appends one token and the KV cache grows; positions are monotonic via
`depth_step` (`adapter.py:301,306`). In the **Orion path**, each step is a
**full-prefix recompute** (the standard identity from §0.4): at step `k` the entire
prefix `[token_0 … token_k]` is fed with positions `[0…k]` and a causal mask, and
the last logical token's output is taken. (This is why the baked constants index
positions as `arange(32)` starting at 0 and why the parity gate compares only the
logical token range — `Orion/tests/test_voxtream_depth_loop_ane.m:65-67`,
`298-321`.)

Under packing, **both branches recompute their own full prefix at every step on the
same `[1,1024,1,64]` surface**, with branch 0 occupying slots `[0,32)` and branch 1
slots `[32,64)`. The §2.3 position assignment restarts branch 1 at 0 *at every
step*. The consequence:

- Branch 0's autoregressive positions across steps are `[0..k]` at step `k`,
  identical to separate-eval branch 0. ✅
- Branch 1's autoregressive positions across steps are `[0..k]` at step `k`,
  identical to separate-eval branch 1. ✅
- There is **no shared KV stream** between the branches (there is no KV stream at
  all), so the worry "branch 1 always starts one position behind branch 0 in the
  packed layout" does **not** apply on the Orion path — branch 1 does *not* inherit
  branch 0's positions. The `+32` physical offset is purely a slot-allocation
  convention stripped out by the duplicated RoPE table.

So the answer to the literal §3 question — *"does the packed layout corrupt
autoregressive positions as the cache grows?"* — is **no, because there is no cache
to grow on the Orion path, and because per-step full-prefix recompute with the §2.3
duplicated position table reproduces each branch's independent position sequence
exactly.** The packed layout is a per-step, per-eval allocation; it carries no state
between steps.

### 3.3 Caveat if a future implementation adds KV caching

If ORX-200+ ever introduces real incremental KV state on-device (it currently does
not — `backends/orion/__init__.py:1-6` states the package is preflight/export only),
then packing would force both branches to share one physical KV buffer indexed by
slot, and branch 1's keys would have to be kept physically disjoint from branch 0's
by the `+32` offset at every step. That is *representable* (the KV tensor would
simply be `[1, kv_dim, 1, 64]` with the same block structure as the activations),
but it would couple the two branches' cache lifetimes and complicate any future
variable-length / early-exit work. **This is a forward-looking risk, not a current
correctness blocker.** The proof's scope is the stateless full-recompute ABI, which
is what ORX-103 ships against.

---

## 4. Padding interaction

### 4.1 The two geometries

There are two viable sequence-pack geometries; ORX-103 as scoped uses the first:

**(a) `[1,1024,1,64]` — 32 + 32 physical (the geometry in the ORX-103 scope).**
Each branch keeps its own 16-logical + 16-zero-pad. Branch 0: logical `[0,16)`,
padding `[16,32)`. Branch 1: logical `[32,48)`, padding `[48,64)`.

**(b) `[1,1024,1,32]` — 16 + 16 logical (the denser variant).**
Branch 0: logical `[0,16)`. Branch 1: logical `[16,32)`. No padding — the two
16-token branches exactly fill the existing 32-slot bucket.

### 4.2 Which is "correct"?

Both are correct *if* the mask and RoPE constants match the chosen geometry.
They are not interchangeable: the mask and the cos/sin tables are geometry-specific.
The deciding factor is **hardware acceptance**, not correctness:

- **Geometry (b) is preferable if it compiles**, because it reuses the existing
  `seq = 32` execution width (the very width the hardware already mandates for
  1024-channel layers, `voxtream_depth.h:15-18`), adds **zero padding waste**, and
  needs only a 32×32 **block-diagonal** mask (two 16×16 triangles on the diagonal,
  off-diagonal 16×16 blocks solid `−65504`) and a duplicated `[table16, table16]`
  32-column RoPE table. It is the strictly cheaper option.
- **Geometry (a)** doubles the sequence axis to 64. The hardware constraint that
  forced 16→32 padding was a *lower bound* on seq (`seq ≥ 32` for >768 channels);
  `seq = 64` may or may not be accepted by the private runtime, and even if
  accepted it roughly doubles the matmul work in every attention and MLP stage. It
  is the geometry named in the ORX-103 scope, so the proof's §1/§2 constants are
  written for it, but **the implementation should probe geometry (b) first** and
  fall back to (a) only if (b)'s block-diagonal mask is rejected by the compiler.

### 4.3 Does padding-zero attention within a branch break anything?

**No.** This is the existing **padding-exactness lemma** already relied upon by the
un-packed layer, and packing inherits it unchanged:

- Padding slots carry zero input (`voxtream/backends/orion/fixtures.py:93-108`,
  `pack_orion_hidden` fills `[0,16)` and leaves `[16,32)` zero).
- All ops are either **per-token** (RMSNorm, the Q/K/V/Output/SwiGLU projections,
  RoPE — which is an elementwise/conv1x1 per slot) or **causally masked**
  (attention).
- Per-token ops on zero padding produce well-defined (zero or norm-stabilized)
  outputs that **never feed back** into logical-slot outputs, because the causal
  mask forbids logical slot `i < 16` from attending to any `j > i`, and the logical
  outputs at `[0,16)` are the only ones read back (`unpack_orion_hidden` discards
  `[16,32)`, `fixtures.py:111-119`; the parity gate iterates `t ∈ [0,16)` only,
  `Orion/tests/test_voxtream_depth_loop_ane.m:298-321`).

Under packing this lemma applies **per branch**: branch 0's padding `[16,32)` cannot
contaminate branch 0's logical `[0,16)` (same proof as today), and the §1
block-diagonal mask additionally guarantees branch 0's padding cannot contaminate
branch 1 (the cross-branch blocks are solid `−65504`). The only new requirement is
that **branch 1's padding (`[48,64)` in geometry (a)) must also be zero-filled at
pack time** — `pack_orion_hidden` must be generalized to a two-branch packer that
zero-fills both padding tails. If a branch-1 padding slot were left non-zero it
would still be masked away from branch 0 and discarded for branch 1, so even that
would not break correctness — but zero-filling is required to keep the parity
reference (which assumes zero padding) matched.

---

## 5. Verdict

### 5.1 Is sequence-packing correctness-provable WITHOUT weight re-engineering?

**Yes.** Unlike channel-packing (ORX-102), which requires the weight matrices
`Wq, Wk, Wv, Wo` (and the SwiGLU `W1/W2/W3`) to be restructured into
block-diagonal form so that two branches sharing one `[1,2048,1,32]` channel surface
cannot mix — a genuine weight re-engineering task — sequence-packing leaves **every
weight tensor unchanged**. All projections are per-token and channel-complete; they
operate identically on slot `t` whether `t` belongs to branch 0 or branch 1. The
*only* things that change are constants that encode position/mask structure:

1. A **new causal mask constant** (64×64 block-diagonal for geometry (a), or 32×32
   block-diagonal for geometry (b)) — §1.2.
2. A **new (duplicated) RoPE cos/sin constant set** per of {Q, K} that restarts
   branch 1's positions at 0 — §2.3. The `perm` constant is reused unchanged.

No production weight is touched. This is the sense in which ORX-103 is
"correctness-provable without weight re-engineering."

### 5.2 What it DOES require (be explicit)

- A 64-slot (or 32-slot block-diagonal) `causal_mask` BLOBFILE — **mandatory**.
- Duplicated `[table, table]` RoPE cos/sin BLOBFILEs — **mandatory**.
- A 64-slot (or 32-slot-block-diagonal) variant of the depth frontend
  (`Orion/compiler/frontends/voxtream_depth*.c`) that calls the existing
  `orion_pattern_gqa_attention` and `orion_pattern_rope_interleaved_elementwise`
  with `seq = 64` and the new constant paths — mandatory, but it is plumbing, not
  new math.
- Plan-validation changes: `voxtream/backends/orion/plan.py:78-108` currently
  hard-asserts `declared_shape[3] == 16`, `allocation_shape[3] == 32`, and
  `attention == "manual_qk_softmax_v"`. A packed ABI needs a new plan variant
  (e.g. `allocation_shape[3] == 64`, `requires_block_diagonal_mask == True`) and a
  matching manifest section. The `attention` constraint ("no masked SDPA")
  **stays** — packing does not relax any MIL op ban.
- ABI contamination tests (ORX-106, `prd.md:340`): swapped-branch, swapped-position,
  partial-write cases must fail deterministically. The block-diagonal mask makes
  cross-branch leakage a *detectable* failure (output mismatches the oracle), not a
  silent one.

### 5.3 Cheaper or costlier than channel-packing?

- **Implementation cost: sequence-pack is CHEAPER.** No weight restructuring; only
  constants + frontend plumbing. Channel-pack requires block-diagonalizing six
  weight matrices per layer × 4 layers and proving the block structure compiles.
- **Runtime cost: sequence-pack is COSTLIER at equal channel count.** Attention and
  the QKᵀ / PV matmuls are `O(seq² · head_dim)` and `O(seq² · head_dim)`
  respectively; doubling `seq` (32→64) multiplies attention cost by ~4×, while
  channel-packing keeps `seq = 32` and instead doubles the channel axis of the
  projection matmuls (linear in channels). MLP (SwiGLU) is `O(seq · dim ·
  hidden_dim)` either way, so it is ~unchanged for both. **Net: per-eval,
  sequence-pack is meaningfully more expensive in the attention stages than
  channel-pack**, and the whole point of ORX-103 is to *cut* the number of evals
  (2 → 1). Whether one sequence-packed eval beats two channel-packed evals on M5 Pro
  is an empirical question for ORX-104; it is not decidable in this proof.
- **Risk posture: sequence-pack is LOWER correctness risk.** No weight mutation
  means no risk of a botched block-diagonal reshape silently mixing branches; the
  isolation guarantee lives entirely in two constants that are cheap to
  hash/validate (`blobs.py` already SHA-256s every constant,
  `validate_depth_blobs` re-reads and re-hashes).

### 5.4 Recommendation

**Do not reject sequence-packing outright. Do not promote it ahead of the
channel-pack probe. Keep it as the documented ORX-103 fallback.**

Rationale:
- The correctness proof closes (§1 + §2 satisfy the ORX-103 gate "no cross-branch
  attention" with a constructive mask and a constructive position table).
- It requires no weight re-engineering, so if the channel-pack probe (ORX-102) fails
  the compiler — e.g. the private runtime rejects the 2048-channel surface, or the
  block-diagonal weights do not pass `pass_ane_validate` — sequence-pack is the
  lower-risk recovery path that still collapses 2 evals → 1.
- But because its attention cost scales with `seq²`, it is unlikely to be the
  *fastest* candidate; the PRD already names channel-pack the "leading optimization
  candidate" (`prd.md:343-345`) and sequence-pack as conditional on isolation being
  proven. This proof provides that isolation proof, satisfying the *precondition*
  for selecting it, without establishing that it should be selected.

**Decision rule for ORX-104:** sequence-pack is QUALIFIED (correctness-proven) and
eligible for benchmarking; it is SELECTED only if (a) channel-pack fails its probe,
or (b) sequence-pack benchmarks strictly faster than channel-pack on the
whole-step p99. Otherwise it remains the documented fallback ABI and channel-pack is
frozen in ORX-105.

---

## Appendix A — Concrete implementation checklist (for the engineer who implements ORX-103)

All of the following are **new constants / new plumbing**, no production weight
edits. Geometry (a) `[1,1024,1,64]` shown; geometry (b) is the same with `64→32`
and `B=16`.

1. **Mask.** In `voxtream/backends/orion/blobs.py`, add a generator alongside
   `generate_depth_constants()` (do **not** mutate the existing one — the separate-
   eval path must stay intact):
   ```python
   def generate_packed64_causal_mask() -> np.ndarray:
       B = ORION_ANE_SEQ  # 32
       tri = np.full((1,1,B,B), np.finfo(np.float16).min, dtype=np.float16)
       tri[0,0, arange(B)[:,None], arange(B)[None,:] ] = np.where(
           arange(B)[None,:] <= arange(B)[:,None], np.float16(0), np.finfo(np.float16).min)
       off = np.full((1,1,B,B), np.finfo(np.float16).min, dtype=np.float16)
       top = np.concatenate([tri, off], axis=3)
       bot = np.concatenate([off, tri], axis=3)
       return np.concatenate([top, bot], axis=2)   # [1,1,64,64]
   ```
   Register it with a new mapping (`causal_mask_packed64`,
   `"additive-block-diagonal-causal-mask-zero-or-fp16-min"`) — **not** as a
   replacement for `causal_mask`.

2. **RoPE.** Add a packed generator that concatenates the existing 32-column table
   with itself along the seq axis:
   ```python
   def generate_packed64_rope_tables():
       base = generate_depth_constants()  # reuse the verified 32-slot tables
       out = {}
       for role in ("rope_q_cos","rope_q_sin","rope_k_cos","rope_k_sin"):
           out[role + "_packed64"] = np.concatenate([base[role], base[role]], axis=3)
       # perm constants are position-independent — reuse base["rope_{q,k}_perm"] unchanged
       return out
   ```

3. **Frontend.** Add `orion_frontend_voxtream_depth_layer_packed64(layer)` in
   `Orion/compiler/frontends/voxtream_depth*.c` that mirrors the existing layer
   builder but calls `orion_pattern_gqa_attention` and
   `orion_pattern_rope_interleaved_elementwise` with `seq = 64` and the packed
   constant paths. No change to `patterns.c` — the builders are already `seq`-
   parameterized (`patterns.c:199-206`, `:299-330`).

4. **Packer.** Generalize `pack_orion_hidden` (`fixtures.py:93-108`) to a two-branch
   packer writing branch 0 into `[0,16)` + zero `[16,32)` and branch 1 into
   `[32,48)` + zero `[48,64)`.

5. **Plan.** Add a packed plan variant in `plan.py` with
   `allocation_shape=(1,1024,1,64)`, `requires_block_diagonal_mask=True`, and extend
   `validate_plan` (`plan.py:78-108`) to accept exactly this variant in addition to
   the existing 32-slot one. Keep `attention == "manual_qk_softmax_v"`.

6. **Parity gate.** Extend the existing layer-parity harness
   (`Orion/tests/test_voxtream_aggregate_plan_verified.m` shape) to a **zero-compile
   contamination test** (ORX-106 style): feed a packed input where branch 0 and
   branch 1 carry *distinguishable* identity fixtures, run the reference depth layer
   on each branch separately, and assert the packed unpacked output equals the two
   separate references within `max_abs ≤ 0.015625`. Also assert that *swapping* the
   branch order in the pack produces a deterministically different (and still
   correct-under-relabel) output — this is the contamination test that proves no
   cross-branch attention empirically. (This test, if run against the MLX reference
   only, consumes zero ANE compile budget; the compiled variant is gated behind the
   90-compile safety threshold per `AGENTS.md`.)

7. **Manifest.** Add a `packed_contract` section to the depth manifest mirroring
   `depth_contract` (`blobs.py:336-349`) with
   `"mask": "block-diagonal-two-branches"`, `"position_semantics":
   "restart-per-branch"`, and the per-branch logical/padding slot ranges.

---

## Appendix B — File:line index (verification anchors)

**VoXtream (`/Users/dekal/tooling/voxtream`):**
- DEPTH_SPEC: `voxtream/backends/interface.py:60-68` (layers 4, heads 8, kv 2, dim 1024, max_seq 16).
- MLX Attention (reference causal + RoPE): `voxtream/backends/mlx/decoder.py:43-101` (mask branch `:80-95`, RoPE `:66-67`).
- MLX interleaved RoPE impl: `voxtream/backends/mlx/decoder.py:233-242`.
- MLX depth loop / positions / KV reset: `voxtream/backends/mlx/adapter.py:299-326` (`depth_step` `:301,306-307`; CFG split `:312-315`).
- CFG batch doubling: `voxtream/generator.py:65`.
- Orion seq constants + padding rationale: `voxtream/backends/orion/__init__.py:21,29`; `voxtream/backends/orion/blobs.py:20-28`.
- Causal mask construction (32×32, `fp16.min`, additive): `voxtream/backends/orion/blobs.py:180-189`; mapping `:132-139`.
- RoPE cos/sin/perm construction + Llama-3.2 scaled inv_freq: `voxtream/backends/orion/blobs.py:143-198` (positions `arange(32)` `:161`; duplicated `:165-170`; perm `:172-178`).
- Padding contract / discard `[16,32)`: `voxtream/backends/orion/blobs.py:336-349`; pack/unpack `voxtream/backends/orion/fixtures.py:93-119`.
- Plan validation (hard-asserts 16/32, manual attention): `voxtream/backends/orion/plan.py:48-108`.
- Orion goldens computed statelessly: `voxtream/backends/orion/export.py:124-130,143-187,190-218`.

**Orion (`/Users/dekal/tooling/Orion`):**
- Fixed depth constants (bucket 16, ANE_SEQ 32, padding rationale): `compiler/frontends/voxtream_depth.h:8-19`.
- GQA attention builder (additive mask → softmax → PV, `seq`-parameterized): `compiler/patterns.c:133-232` (mask wiring `:199-206`).
- Interleaved RoPE elementwise builder (`x*cos + perm(x)*sin`, `seq`-parameterized): `compiler/patterns.c:299-330`.
- `CONCAT` banned / masked-SDPA absent (enforced structurally): `compiler/graph.h:42`; `compiler/pass_ane_validate.c:25-39,60-64,72-75`; `tests/test_compiler_equiv.m:329-351`.
- Generic causal mask helper (uses `−1e4`, NOT used by depth layer): `core/mil_builder.m:352-374`.
- Two-branch separate-eval depth loop (no KV cache arg): `tests/test_voxtream_depth_loop_ane.m:52-53,579-611`; logical-token parity `:65-67,298-321`.
- Aggregate layer parity contract (logical `[0,16)` of 32): `tests/test_voxtream_aggregate_layer_ane.m:270-275,519`.

**PRD / decisions:**
- ORX-103 acceptance ("no cross-branch attention"): `docs/orion-ane-backend-execution-prd.md:337`.
- ORX-106 contamination tests: `docs/orion-ane-backend-execution-prd.md:340`.
- Selection policy ("sequence packing selected only if isolation proven"): `docs/orion-ane-backend-execution-prd.md:342-345`.
- Prior rejection rationale (now superseded by this proof): `docs/orion-ane-cfg-resolution.md:48-50`.
- Epic-I separate-eval budget failure (motivates revisiting packing): `docs/orion-ane-epic-i-result.md:5-7`.

---

*This document is a compiler-only correctness proof. It consumes zero ANE compile
budget, edits no production code, and makes no runtime claim. Any selection of
sequence-packing as the CFG ABI remains gated on ORX-104 benchmarking and ORX-105
freeze.*
