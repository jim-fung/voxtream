# Repository Agent Guide

## Hindsight Memory

Use the local Hindsight server proactively to preserve continuity across sessions.

- Server: `http://localhost:8888`
- Bank: `voxtream`
- Never store secrets, credentials, access tokens, private keys, passwords, or regulated personal data.
- Use the installed Hindsight skills and their helper scripts. Do not hand-write API requests when a helper is available.

### Recall Before Work

At the start of any non-trivial task, recall relevant project knowledge before planning or editing. Recall again when encountering unfamiliar architecture, prior decisions, hardware behavior, benchmark results, or historical context.

Load the `recall` skill and query the `voxtream` bank through:

```bash
~/.agents/skills/recall/scripts/hindsight.sh recall \
  "<specific natural-language question>" \
  --bank voxtream
```

Use a high retrieval budget for architectural or historical questions. Treat recalled content as context to verify against the current worktree, not as a substitute for reading current code.

### Reflect Before Decisions

Use Hindsight reflection before consequential or ambiguous decisions, including:

- changing model semantics, tensor layouts, cache behavior, or streaming contracts;
- choosing between Torch, MLX, MPS, CUDA, or Orion/ANE approaches;
- interpreting benchmark, quality, parity, or hardware evidence;
- changing a PRD milestone, acceptance gate, stop condition, or architectural direction;
- revisiting an approach that may already have been tested or rejected.

Load the `reflect` skill and ask a focused question grounded in the `voxtream` bank. Verify the resulting synthesis against source files and current evidence before acting.

### Retain During and After Work

Retain durable learnings whenever work produces information future agents would benefit from. Do this after meaningful discoveries and again at the end of a substantial task. Useful memories include:

- user intent, product behavior, and operational workflows;
- architectural contracts, tensor shapes, cache semantics, and component ownership;
- decisions and their alternatives, rationale, dependencies, and stop conditions;
- reproduced bugs, root causes, failed approaches, and hardware/compiler constraints;
- benchmark commands, environment identity, results, limitations, and evidence paths;
- commits, schema changes, migrations, test status, and unresolved follow-ups.

Load the `retain` skill and store rich source context in the `voxtream` bank:

```bash
~/.agents/skills/retain/scripts/hindsight.sh retain \
  "<rich source material with context, uncertainty, and causal detail>" \
  --context "<specific source or activity>" \
  --doc-id "<stable-project-document-id>" \
  --tag "project:voxtream" \
  --bank voxtream
```

Prefer stable document IDs so updated knowledge replaces stale versions. Split distinct topics into separate records so recall remains precise. Preserve relevant details rather than reducing work to bare conclusions.

### Memory Discipline

- Recall first, inspect the repository, then decide.
- Reflect when evidence is mixed or the decision changes project direction.
- Retain facts and outcomes after verification, not intentions presented as completed work.
- Record uncertainty, failed experiments, dirty-worktree status, and diagnostic-only evidence explicitly.
- Do not treat Hindsight memories as authoritative when they conflict with current code, committed artifacts, or reproducible tests.

## ZCode Sub-Agents (specialist plugin)

Seven domain-gate sub-agents are registered as the **`voxtream-orion-agents`** plugin (enabled in `~/.zcode/cli/config.json`, source at `~/.zcode/cli/plugins/cache/zcode-plugins-official/voxtream-orion-agents/0.1.0/`). Invoke them by their exact `subagent_type` names — they are NOT `general-purpose`:

- **`voxtream-ane-budget-gatekeeper`** — fail-closed gate around every live-ANE compile. Use BEFORE any `make -C Orion test`, any `test_voxtream_*_ane.m` runner, or any budget-consuming ORX task. Pass the exact command + ORX ID. Refuses undeclared runs and ledger breaches.
- **`voxtream-evidence-validator`** — validates benchmark evidence against PRD acceptance gates + §13 checklist. Use after any evidence-producing run, before committing evidence JSON, before marking any ORX task `[x]`. Fails closed on Unknown / missing raw tensors.
- **`voxtream-memory-curator`** — makes recall/reflect/retain routine against the `voxtream` bank. Use at task start (recall), before §5.1-class decisions (reflect), after discoveries (retain).
- **`voxtream-orion-contract-guardian`** — defends the cross-repo ABI (PRD §11, §10.4, G009). Use before any change to `binding_plan.h`, `voxtream/backends/orion/{plan,blobs,export}.py`, schema-version constants, or any cross-repo test/commit. Read-only.
- **`voxtream-parity-gate`** — runs/interprets three-way Torch/MLX/ANE parity, isolating drift to ANE FP16. Use after layer/loop/CFG changes, before ORX-100/205/206/507. Routes ANE runs through the budget-keeper.
- **`voxtream-prd-steward`** — keeps the PRD backlog (§8/§9/§4.3) honest; gates every `[x]` on an Evidence-Validator PASS. Use at session start/end, before milestones, when asked "what's next / status". Never marks done on code-merge alone.
- **`voxtream-redesign-author`** — authors bounded redesign records (§6.2-§6.4) when a gate fails. Use on Fail-* verdicts, missed targets, or rejected approaches. Produces `docs/orion-ane-orx-decision-<NNN>.md`. One budget-consuming hypothesis at a time.

**Registration gotcha:** standalone `.md` files at `~/.zcode/agents/` do NOT auto-register. They must be packaged as a plugin (`.claude-plugin/plugin.json` + `agents/` dir, registered in a marketplace `marketplace.json` as `source:"filesystem"`, enabled in `config.json`). Discovery happens at ZCode startup, not mid-session.

## Orion Sibling Repository

The Orion direct-ANE runtime lives at `/Users/dekal/tooling/Orion` and is fully accessible — compiled binary, compiler source, test suite, and the M5 Pro ANE hardware. Cross-repo work is expected; the PRD (`docs/orion-ane-research-integration-prd.md` §6.3) splits ownership between the two repos.

### Key facts for cross-repo work

- **Build:** `make -C /Users/dekal/tooling/Orion` (already compiled; `xcrun clang` + Foundation/IOSurface/Accelerate frameworks).
- **Compiler-only tests** (no ANE budget consumed): `make -C /Users/dekal/tooling/Orion test-compiler` — 4 tests (graph_ir, passes, ane_passes, compiler_equiv).
- **Full test suite:** `make -C /Users/dekal/tooling/Orion test` — includes ANE tests that consume the private compiler budget.
- **Compile budget:** tracked via `orion_compile_count()` (`core/ane_runtime.m`). **M5 Pro has NO practical compile limit** — tested 1000 consecutive compilations without failure (Orion commit `2de120a`). This supersedes the M4 Max (~119) and M4 Pro (~239) limits. The 90/process safety threshold and the 10-bounded-diagnostic budget were M4-era constraints that do NOT apply to M5 Pro. The full live-ANE campaign can proceed without budget anxiety. The `CompileLedger` fail-closed guard remains as defense-in-depth but the threshold can be raised. **Dynamic weight pipeline** (pack weights into IOSurface spatial dim, `matmul` instead of `conv`) is the fallback if weight-baking ever fails.
- **Plan-verified compile path:** `compiler/binding_plan.h` defines `OrionBindingPlan` with `OrionBindingPlanWeight` entries that already carry `offset` and `path` fields — multi-chunk aggregate BLOBFILEs are natively representable. Use `orion_binding_plan_generate` → `orion_binding_plan_validate_finalized` → `orion_compile_mil` for the production path.
- **Legacy compile path (diagnostic only):** the aggregate-layer probe (`tests/test_voxtream_aggregate_layer_ane.m`) bypasses plan validation via raw `wdict()` + `rewrite_blob_refs()`. This is the diagnostic format the G009 contract is meant to replace.
- **VoXtream-specific tests:** `tests/test_voxtream_depth_ane.m`, `test_voxtream_depth_chain_ane.m`, `test_voxtream_multichunk_blob_ane.m`, `test_voxtream_aggregate_layer_ane.m`, `test_voxtream_aggregate_plan_verified.m` (G009 production path), `test_voxtream_g008_failure_injection.m` (G008 reliability), `test_voxtream_depth_loop_ane.m` (Epic I depth loop). Each consumes ANE compile budget except the failure-injection test (zero-compile mode).

### Orion depth backend (2026-07-26): foundation done, real recurrence being built — seq-pack evidence was overstated

**Honest current state.** The runtime-safety + compiler foundations are complete and retained (transaction state, compile ledger, watchdog, leak accounting, capability probe, compatibility matrix, protocol versioning, cache identity, CFG ABI documents). What is **not** done: a real 15-step autoregressive token loop running end-to-end on the ANE.

**ORX-005 correction (2026-07-26, commit `ac4c1f9`).** The previous "seq-pack 5/5 gates PASS, p99=32.0ms production-track" claim was **withdrawn — Evidence Validator returned FAIL-correctness / UNKNOWN**. The native test `/Users/dekal/tooling/Orion/tests/test_voxtream_seqpack_depth_loop_ane.m`:
- aliases `layer_programs[1..3] = layer_programs[0]` (layers 1-3 use layer-0 weights, no patch);
- reuses a fixed `chain[0]` across all 15 nominal steps (no prefix feedback);
- performs **no** audio_head projection, CFG combine, argmax, token sampling, or embedding lookup;
- parity covers only layer-0 logical slots `[0,16)`;
- final norm is optional/raw and uses a seq=32 graph on seq=64 surfaces;
- reports 75 evaluations when final norm exists, not the widely cited 60;
- has empty `step_records` and null graph/plan/weight identities.

So the 32ms figure is **diagnostic fixed-input/layer-0 topology timing only** — it is neither a dependent 15-token loop nor evidence that the 60ms budget passes. Do **not** cite it as a production-loop or budget result. The full correction record is `docs/orion-ane-orx-decision-005.md`; both repos must use decision ID `ORX-005` for this correction.

**Channel-pack (ORX-102) is RETIRED** — failed at the full depth-layer graph. Sequence-pack is **compiler-viable** (the plan-verified compile path with real export weights did pass for layer 0, ORX-103), but the *full packed loop* is unproven and seq-pack is deferred until after the separate-CFG full-prefix baseline qualifies.

**What the experiment is now — in-flight work (build, not more research).** Implementing the real backend end-to-end. Order:
1. **A2 — Protocol break fix (Orion C, 0 compiles).** `apps/cli/commands/depth_eval.m` parses `--protocol-version N`, `--protocol-info`, and echoes numeric `protocol_version` in evidence JSON. Closes the ORX-405 integration break (current CLI rejects unknown flags with exit 1).
2. **A1 — Real recurrence in `depth-eval` (Orion C, the actual work).** Accept `last_hidden_cond/uncond` + `c0_token` + `cfg_gamma` + `audio_embeddings` path. Compile **four real layer programs + final norm** (no aliasing; M5 Pro has no practical compile limit, not conserving them). Run the real 15-step loop: build prefix `[last_hidden, c0_embed]`, pack into slots `0..i`, zero-pad, run 4 layers + final norm, read position `i`, GEMV via `cblas_sgemv` (Accelerate already linked) against `audio_head[i-1]`, CFG combine `cond*γ + (1-γ)*uncond` (γ=3.0 default), argmax, look up `audio_embeddings[token + i*2050]`, append to both branches. Write `tokens.bin` (15 LE int32) — one authoritative CFG-combined token sequence. Uses host-side full-prefix recomputation; no KV-cache ABI needed.
3. **A4/A5 — Wire Python (VoXtream, 0 compiles).** `runner.py` writes `last_hidden`, `c0`, `audio_embeddings_path`; reads `tokens.bin`. `adapter.py`'s `_extract_tokens` already handles the case — wire it to fire on success instead of falling back to MLX.
4. **Iterate** until tokens match MLX within tolerance.

**The real blocker (was hidden behind the overstated claim):** a real loop needs `audio_embeddings.weight [32800,1024]` for token feedback — the current depth export has `audio_head` but **not** the embeddings table. Load it from the full checkpoint at `/Users/dekal/.cache/huggingface/hub/models--herimor--voxtream2/blobs/...` (manifest key `source.checkpoint.path` in `depth_export.manifest.json`).

**Frozen invariants still stand (ORX-001):** G009 parity thresholds (max_abs ≤ 0.03, rel_l2 ≤ 0.005 per layer; depth-loop rel_l2 ≤ 0.01; token agreement ≥ 0.95); plan-verified production compile path only; zero steady-state compiles; host-authoritative state; no failed-frame audio; truthful placement; bounded redesign.

**Decision (ORX-001, 2026-07-25): UN-ARCHIVE.** The execution PRD (`docs/orion-ane-backend-execution-prd.md`) supersedes the prior auto-archive policy (VXANE-M006). A latency miss opens a bounded redesign record, not a program stop. `docs/orion-ane-orx-decision-001.md` records the decision; invariants that cannot regress are listed there. The leading redesign candidate is **channel-packed CFG** (halves ANE evaluations; PRD §6.3 ordering item 3), with sequence-packing and 4-layer fusion as fallbacks. G009 (production-path multi-chunk BLOBFILE contract) still stands — the failure is latency, not correctness.

**Phase 0 complete (ORX-001..005):** projection formulas relabeled as one-layer-equivalent in g008 doc + 3 Orion tests; DepthLoopEvidence schema added (SCHEMA_VERSION 2.2.0, 2.0/2.1 readable); all four layer aggregate blobs now exported and validated (ORX-003); MLX baseline reference contract pinned (ORX-005).

**Phase 1/2/4/5 complete (ORX-100..106, 200/403, 400/408, 500..508):** Orion is now a **selectable experimental depth backend**. The Python-to-Orion bridge is a subprocess CLI (`orion depth-eval`, zero ctypes/pybind — chosen for crash isolation; WORKER_DIED maps to process exit code). The full runtime stack: `DepthAdapter` (wraps MLX adapter; phone/temporal stay on MLX, depth runs on Orion via `OrionRunner`, falls back to MLX on any failure via the `depth_override`-returns-None mechanism — byte-identical to a clean MLX run, ORX-404); `select_depth_backend()` (fail-closed selector); `probe_capability()` (platform/macOS/binary/export/cache gates); `DepthFrameTransaction` (host-authoritative copy-on-write state); `OrionError` taxonomy + `CompileLedger` (fail-closed at 90); `SeparateEvalCfgABI` + sequence-pack proof. Wire format: input=`hidden_{cond,uncond}.fp16.bin`, output=`final_norm_{cond,uncond}.fp16.bin`+`index.json`, evidence=JSON{compile_count,timing_ms}. BackendTelemetry honestly reports hybrid placement (PRD §3.1). 479 tests pass, zero ANE budget consumed by the Python/C scaffolding.

**ORX-103 sequence-pack COMPILES through production path (2026-07-25).** The Code=10 rejections (ORX-003 channel-pack + ORX-004 seq-pack raw diagnostic) were **synthetic-weight artifacts** — the raw `orion_compile_mil` path with fake blobs failed, but the **production plan-verified path** (`orion_compile_mil_with_plan`) with real export weights **PASSED** (delta=1, plan + weight dict validated, Orion commit c7a34e9). Sequence-packed CFG at 1024ch × seq=64 is **COMPILER-VIABLE**. All production weights reused unchanged; only constants differ (block-diagonal mask + duplicated RoPE). Packed export generator: `voxtream/backends/orion/packed_export.py`. **ORX-203 host-side token synthesis** (`voxtream/backends/orion/acoustic.py`) lets the adapter produce 15 acoustic tokens from ANE final-norm outputs — unblocks ORX-502 from serving real frames. 506 tests pass.

**Channel-pack is retired** at 2048 channels (ORX-003 failed-design). Seq-pack is the leading ABI candidate.

**ORX-207 seq-pack timing (2026-07-25): diagnostic projection only — NOT a budget result.**
Per-eval latency of the seq-pack depth-layer at seq=64: mean=0.492ms, p99=0.521ms.
The 31.3ms "full loop" number is `per_eval × 60` **arithmetic projection from independent
evaluations** — it is not a measurement of a dependent 15-token loop and cannot establish
that the 60ms budget passes. The actual separate-eval measured loop (with real per-step
work but still fixed inputs) was p99=70.8ms (over budget). Seq-pack's full-loop latency
is **Unknown** until a real recurrence loop is built (see ORX-005 above). Orion commit 622878d. Evidence: `VOXTREAM_DEPTH_EXPORT=<seqpack> ./build/tests/test_voxtream_seqpack_timing`.

**Deferred:** the real seq-pack depth-loop measurement (ORX-207) + boundary reduction (ORX-300..307) which require a qualified full-prefix baseline first; long endurance/corpus qualification (ORX-601..609).

### G009 multi-chunk BLOBFILE contract (VoXtream-side)

The production-path multi-chunk format is in `voxtream/backends/orion/blobs.py`:
- Schema `voxtream.orion.depth-blobs/1.5` (1.4 back-compatible for single-tensor files).
- Aggregate schema `voxtream.orion.aggregate-blobs/1.1`.
- `write_multi_chunk_blob()` / `read_multi_chunk_blob()` — pack N fp16 tensors into one physical BLOBFILE with **inline 64-byte per-chunk headers** before each payload. The manifest `offset` field points to the chunk-header position (the MIL `blob_offset`); tensor data is at `offset + 64`. This is required because the Orion compiler reads payload data at `blob_offset + 64`.
- Physical layout: `[BLOB_HEADER(128)][chunk_0_hdr(64)][chunk_0_payload][chunk_1_hdr(64)][chunk_1_payload]...` with 64-byte alignment between chunks.
- `validate_aggregate_blob()` — re-reads, re-hashes, checks non-overlapping chunk spans (header + payload), chunk-header magic, payload hash, tensor hash, file-level hash.
- `export_aggregate_depth_blobs()` — produces `layer{N}_aggregate.blob` + manifest section with per-chunk `source_key`, `offset`, `chunk_sha256`, `tensor_sha256`.
- `export_aggregate_depth_blobs()` is wired into `export_depth_artifacts()` in `export.py`, producing `aggregate_blob_export` manifest section. **ORX-003:** the orchestrator now loops over all four depth layers, emitting `layer0..3_aggregate.blob`; the manifest gains a `layers[]` inventory while preserving layer-0 legacy keys. `validate_all_layer_aggregates(export_dir)` re-reads/re-hashes all four (compile-free); `regenerate_layer_aggregates(export_dir)` rebuilds them from `depth_weights.npz`.
- `voxtream/backends/orion/plan.py` `OrionBinding` carries `blob_source`/`blob_path`/`chunk_offset`/`chunk_payload_bytes`; `validate_plan` enforces no source-mixing, offset ≥128, non-overlapping (accounting for the 64-byte chunk header in each span).
- **G009 QUALIFIED** (2026-07-25): v16 export consumed through `orion_binding_plan_generate_with_identity` → `validate_finalized` → `orion_compile_mil_with_plan`. Parity max_abs=0.015625, rel_l2=0.000421, p99=0.543ms. *(ORX-001 correction: the projected depth=16.3ms was a one-layer-equivalent value; the four-layer lower bound is 63.7ms and the real measured loop was p99=70.8ms. Layer-0 parity itself is unaffected.)* VXANE-G008 signed: PROCEED to Epic H (CFG) and Epic I (depth loop).

### Benchmark infrastructure changes (this session)

- **Schema version:** `SCHEMA_VERSION = "2.2.0"` (2.0.0 and 2.1.0 remain readable). The `aggregate.fpl_ms` keys changed from `mean/min/max` to `warm_mean/warm_min/warm_max/cold_ms/cold_n` in 2.1.0. **ORX-004 (2.2.0):** added `DepthLoopEvidence` dataclasses + `DEPTH_LOOP_SCHEMA_ID = "voxtream.orion.depth-loop/1.1"` capturing per-step/branch/layer timing+parity, host-stage samples, whole-frame aggregates, program identity, fallback status, and gate results. `validate_depth_loop_evidence()` in `evidence.py`. The depth-budget projection validator now accepts both legacy and ORX-002-renamed one-layer-equivalent projection keys.
- **Orion evidence validator:** `validate_orion_chain_result()` in `utils/benchmark/evidence.py` + `orion_gates.py` — validates Orion diagnostic artifacts against committed gates. CLI: `python -m voxtream.benchmark validate-orion-evidence <path.json>`.
- **Endurance harness:** `utils/benchmark/endurance.py` — `run_endurance()` loops `generate_stream` for a sustained duration, collecting frame distributions, thermal drift, deadline misses, rebuild candidates, and optional underrun telemetry. CLI: `python -m voxtream.benchmark endurance --duration 60 ...`.
- **Quantization guardrail:** `SpeechGenerator._warn_unquantized_mlx()` warns when MLX runs without INT4 quantization.
- **In-memory prompt cache:** `SpeechGenerator._prompt_cache` (enabled via `config.cache_prompt`) skips prompt re-encoding on warm requests.
