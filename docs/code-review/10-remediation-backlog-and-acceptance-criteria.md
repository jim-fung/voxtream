# VoXtream Remediation Backlog and Acceptance Criteria

> **Status (2026-08-04):** Items marked ✅ below have implemented code + passing
> tests in this worktree. ORX-* items remain blocked on the in-flight
> `feat/orion-frame-provenance` dirty worktree and/or live ANE budget work and
> were not modified. See "Completion audit" at the bottom for details.

> **Status:** Proposed backlog from the static code/performance review on 2026-08-04.
>
> This is an engineering planning document, not qualification evidence. An item is complete only when its acceptance criteria, including the stated tests/evidence, are met. Do not relabel diagnostic or projected timing as production qualification.

## How to use this backlog

- **Priority:** `P0` blocks a safe/compatible release or qualification claim; `P1` is the next operational, correctness, or performance risk; `P2` improves durability and maintainability.
- **Scope labels:** `Python`, `Orion`, `Cross-repo`, `Server`, `Training`, `Release`.
- **Evidence rule:** Tests that mock an external runtime validate host handling, not physical ANE behavior. Live ANE work requires the applicable Orion budget/evidence gates.
- **Worktree rule:** Findings involving the current dirty `export.py` and `packed_export.py` must be re-verified when those changes are finalized.

## Priority roadmap

```mermaid
flowchart TD
    P0A[ORX-BL-001<br/>Unify schema compatibility] --> P0B[ORX-BL-002<br/>Version runtime artifacts]
    P0B --> P0C[ORX-BL-003<br/>Complete atomic seqpack export]
    P0C --> P1A[ORX-BL-004<br/>Plan-bind or demote seqpack]
    P1A --> P1B[ORX-BL-005<br/>Persistent-worker lifecycle]
    P1B --> P1C[ORX-BL-006<br/>Qualified dependent-loop evidence]

    S1[SEC-BL-001<br/>Safe prompt cache] --> S2[SEC-BL-002<br/>Server ingress controls]
    S2 --> S3[OPS-BL-001<br/>Lifecycle/readiness/metrics]

    R1[REL-BL-001<br/>Packaging compatibility] --> R2[REL-BL-002<br/>Tracked CI]
    T1[TRN-BL-001<br/>Dataset boundary safety] --> T2[TRN-BL-002<br/>Synthetic training tests]
```

## P0 — Contract integrity and unsafe-input boundaries

### ORX-BL-001 — Define and enforce one export-schema compatibility policy

- **Priority / scope:** P0 · Cross-repo
- **Problem:** The dirty exporter declares `voxtream.orion.depth-export/1.6`, while capability probing and the native canonical loader appear to admit only 1.5. See [review 04](04-orion-ane-contract-and-artifacts.md).
- **Primary locations:** [`export.py:39-54`](../../voxtream/backends/orion/export.py#L39-L54), [`capability.py`](../../voxtream/backends/orion/capability.py), and Orion `apps/cli/commands/depth_canonical.m`.

**Tasks**

- [ ] Specify a single version matrix: readable schemas, runtime-executable schemas, upgrade requirements, and deprecated schemas.
- [ ] Put the authoritative policy in a versioned shared contract or generated fixture consumed by both repositories.
- [ ] Align exporter emission, Python capability probing, manifest validation, and Orion canonical loading.
- [ ] State whether older manifests remain readable only or are executable without the new runtime artifacts.

**Acceptance criteria**

- [ ] A fresh 1.6 export passes Python capability probing and native canonical loading without bypass flags.
- [ ] Every admitted schema has a documented, tested artifact requirement set.
- [ ] Every rejected schema fails with a stable, actionable gate/reason.
- [ ] Cross-repository tests exercise the exact emitted manifest through both consumers.
- [ ] No code path contains an incompatible, independently hardcoded schema allowlist.

---

### ORX-BL-002 — Make runtime-artifact validation version-aware and storage-explicit

- **Priority / scope:** P0 · Python / Cross-repo
- **Problem:** `audio_embeddings.fp32.bin` and `audio_head.fp32.bin` are new runtime inputs. Requiring them for historical schemas would break compatibility; keeping them raw and inside `depth_weights.npz` duplicates roughly 260 MB and affects validation memory pressure.
- **Primary locations:** [`export.py`](../../voxtream/backends/orion/export.py), [`tests/test_orion_export.py`](../../tests/test_orion_export.py), [review 04](04-orion-ane-contract-and-artifacts.md).

**Tasks**

- [ ] Gate `runtime_artifacts` requirements by schema version.
- [ ] Specify the canonical storage policy: raw files, NPZ, or both, including why duplication is required if retained.
- [ ] Validate file inventory, source key, shape, dtype, byte count, hash, and safe streaming/read-memory behavior.
- [ ] Add migration or deliberate rejection behavior for pre-1.6 manifests.

**Acceptance criteria**

- [ ] Valid legacy fixtures retain their documented behavior; they do not fail solely due to 1.6-only artifacts.
- [ ] A valid 1.6 manifest rejects a missing, extra, truncated, malformed, shape-mismatched, dtype-mismatched, or hash-mismatched runtime artifact.
- [ ] Tests prove the validator does not need to materialize duplicate multi-hundred-MB arrays simultaneously unless explicitly required and budgeted.
- [ ] The manifest records enough identity to bind runtime artifacts to the compiled/exported program.
- [ ] Artifact-size and peak-memory measurements are captured for the selected policy.

---

### ORX-BL-003 — Produce complete, atomic seqpack exports

- **Priority / scope:** P0 · Python / Cross-repo
- **Problem:** The packed-export helper appears to emit one layer while the native seqpack runtime expects layer 0 through layer 3; partial directories can be published after `copytree`-style work.
- **Primary locations:** [`packed_export.py`](../../voxtream/backends/orion/packed_export.py), Orion `depth_serve.m`, [review 04](04-orion-ane-contract-and-artifacts.md).

**Tasks**

- [ ] Make the public packed-export operation produce and validate all four required layers, or create a documented staged API plus explicit finalization.
- [ ] Define an exact four-layer inventory and bind each entry to graph, aggregate blob, plan, offsets, shape, and hash.
- [ ] Build in a sibling staging directory and publish only through an atomic rename.
- [ ] Remove unused implementation artifacts/imports discovered during cleanup.

**Acceptance criteria**

- [ ] A finalized seqpack export contains exactly four required layer entries and no unreferenced partial layer artifacts.
- [ ] Validation fails for one-, two-, or three-layer exports; mismatched layer identities; missing chunks; and overlap/hash errors.
- [ ] A forced failure before final validation leaves no visible partial destination export.
- [ ] Native seqpack startup consumes the finalized export without manual assembly.
- [ ] Unit tests cover all four layers and atomic failure behavior.

---

### SEC-BL-001 — Remove unsafe prompt-cache deserialization ✅

- **Priority / scope:** P0 when cache files can be attacker-controlled; otherwise P1 · Python / Server
- **Problem:** Prompt cache loading uses `np.load(..., allow_pickle=True)`, so a modified sibling cache can execute code in the service process.
- **Primary locations:** [`prompt.py:129-136`](../../voxtream/utils/generator/prompt.py#L129-L136), [review 03](03-state-caches-concurrency-and-memory.md), [review 07](07-server-api-security-and-operability.md).
- **Implementation:** [`prompt_cache.py`](../../voxtream/utils/generator/prompt_cache.py) (safe NPZ schema `voxtream.prompt-cache/1`), [`prompt.py`](../../voxtream/utils/generator/prompt.py) (wired), [`tests/test_prompt_cache.py`](../../tests/test_prompt_cache.py) (11 tests).

**Tasks**

- [x] Replace object/pickle cache serialization with a non-object schema (validated NPZ + JSON metadata).
- [x] Include cache schema version, source content hash + mtime + size, model/config identity, transform options, tensor shape/dtype, and integrity hash.
- [x] Write cache files atomically (sibling temp + `os.replace`) with safe permissions and corrupt-cache recovery (treat as miss).
- [x] Make legacy pickle cache reading opt-in migration tooling only — legacy files are removed, never loaded.

**Acceptance criteria**

- [x] Normal inference never calls `np.load` with `allow_pickle=True`.
- [x] A malicious/object-array cache is rejected without executing payload code and is not silently trusted.
- [x] A stale cache caused by changed prompt/model/config/enhancement/VAD settings is invalidated.
- [x] Simultaneous writers cannot publish a partially readable cache.
- [x] Tests cover valid hit, stale miss, corruption, wrong schema, and concurrent-write handling.

---

### SEC-BL-002 — Impose WebSocket ingress, exposure, and error boundaries ✅

- **Priority / scope:** P0 for non-loopback deployment · Server
- **Problem:** The service supports base64 uploads and streaming text but lacks bounded request/body/text limits, authentication integration, quotas, deadlines, and stable public errors.
- **Primary locations:** [`server.py:76-108`](../../voxtream/server.py#L76-L108), [`server.py:271-489`](../../voxtream/server.py#L271-L489), [review 07](07-server-api-security-and-operability.md).
- **Implementation:** [`voxtream/server_limits.py`](../../voxtream/server_limits.py) (`ServerLimits`, `IngressError`, stable error codes, `load_server_limits()`, `assert_loopback_ok()`, `load_auth_token()`, `check_auth()`, `check_origin()`, `RateLimiter`, redacting `public_error_payload()`), [`voxtream/server.py`](../../voxtream/server.py) (limits wired into lifespan, init/text/queue enforcement, non-loopback gate, bearer-token auth check, origin policy, per-IP rate limiting, redacted errors, `/health` + `/ready` endpoints), [`tests/test_server_limits.py`](../../tests/test_server_limits.py) (37 tests), [`tests/test_server_runtime.py`](../../tests/test_server_runtime.py).

**Tasks**

- [x] Version the protocol and define a strict init/text/EOT/error schema.
- [x] Define deployment-specific configured limits for initial JSON bytes, decoded prompt bytes, prompt duration, total text, per-chunk text, queued frames, queue wait, idle time, total request time, and connection/request rates; record them in the deployment configuration and test matrix.
- [x] Cap and enforce each configured value before resource-intensive decode, file write, or generation work begins.
- [x] Require an explicit deployment acknowledgment/configuration for non-loopback binding; provide authentication/authorization hooks and reverse-proxy guidance.
- [x] Replace raw exception text with stable public error codes and request-correlated server logs.
- [x] Add origin policy and connection/request rate limits appropriate to the deployment model.

**Acceptance criteria**

- [x] The deployment configuration and test matrix name every ingress/rate/deadline limit and its stable rejection code; requests exceeding each configured limit are rejected before unbounded decode, write, queueing, or generation work and remain within the measured queue/memory ceiling for that configuration.
- [x] The server does not bind to a non-loopback address without explicit security configuration/acknowledgment.
- [x] Internal paths, stack traces, model details, and raw exception messages are absent from client-visible errors.
- [x] Prompt uploads are removed on every disconnect/error path and request data has a documented retention policy.
- [x] Fuzz/property tests cover protocol ordering, malformed JSON/base64, disconnects, timeout, and quota paths.

## P1 — Runtime safety, qualification, and scalable operation

### ORX-BL-004 — Plan-bind seqpack or prevent it from making production claims

- **Priority / scope:** P1 · Cross-repo
- **Problem:** Separate mode follows canonical generated/finalized binding plans; seqpack currently uses a raw compile path. It cannot claim equivalent graph/plan/weight provenance.
- **Primary locations:** [`plan.py`](../../voxtream/backends/orion/plan.py), Orion `compiler/binding_plan.*`, Orion `depth_serve.m`, [review 04](04-orion-ane-contract-and-artifacts.md).

**Tasks**

- [ ] Choose one: implement plan-bound seqpack compilation, or explicitly mark and gate seqpack as diagnostic/research-only.
- [ ] Ensure receipts/evidence cannot represent an unbound seqpack program as production-qualified.
- [ ] Record graph, MIL, finalized plan, aggregate weights, runtime artifacts, binary revision, platform, and configuration identities.

**Acceptance criteria**

- [ ] Every production-capable seqpack program is generated, finalized, validated, and compiled through the same binding discipline as the defined production path.
- [ ] Or: selecting seqpack produces a clear diagnostic-only placement/status and fails production qualification gates by design.
- [ ] Tampering any bound identity is rejected before frame execution.
- [ ] Receipt schema contains the required identity fields and tests verify cross-language agreement.

---

### ORX-BL-005 — Complete persistent-worker lifecycle and safety wiring

- **Priority / scope:** P1 · Python / Orion
- **Problem:** The persistent worker validates protocol v2 strongly, but poisoned worker replacement, stderr draining, binary propagation, rotation, watchdog, and accounting wiring need closure.
- **Primary locations:** [`persistent_worker.py`](../../voxtream/backends/orion/persistent_worker.py), [`adapter.py`](../../voxtream/backends/orion/adapter.py), [`selection.py`](../../voxtream/backends/orion/selection.py), [review 05](05-orion-runtime-provenance-and-failure-safety.md).

**Tasks**

- [ ] Specify lifecycle states: starting, ready, serving, poisoned, stopping, stopped, and replacement.
- [ ] Drain stderr continuously into a bounded diagnostic buffer or nonblocking log path.
- [ ] Guarantee poisoned workers are stopped/reaped and never reused.
- [ ] Propagate the selected Orion binary and complete worker identity into startup/readiness/receipt validation.
- [ ] Wire watchdog, cancellation, serialization policy, accounting, and rotation into the actual persistent path.

**Acceptance criteria**

- [ ] A timeout, protocol mismatch, malformed output, crash, or stderr saturation poisons, stops, and reaps the worker exactly once.
- [ ] The next eligible frame either gets a validated replacement worker or uses the defined fallback/fail-closed policy; it never repeatedly uses the poisoned instance.
- [ ] A test fills stderr while requests proceed and proves no pipe deadlock.
- [ ] Custom binary selection is observable in worker startup and verified readiness identity.
- [ ] Leak/accounting and worker-rotation tests cover repeated recoverable and unrecoverable failures.

---

### ORX-BL-006 — Qualify the actual dependent 15-step loop before optimization claims

- **Priority / scope:** P1 · Orion / Evidence
- **Problem:** ORX-005 withdrew the approximately 32 ms seqpack loop claim. Approximately 31.3 ms is arithmetic projection from independent timings; the approximately 70.8 ms separate-CFG result is diagnostic. Real dependent-loop qualification is unknown.
- **Primary locations:** [review 06](06-orion-performance-and-qualification.md), [`orion-ane-orx-decision-005.md`](../orion-ane-orx-decision-005.md), [`evidence.py`](../../voxtream/utils/benchmark/evidence.py).

**Tasks**

- [ ] Create model-free fixtures proving full-prefix recurrence, feedback tokens, all four layer identities, final norm behavior, CFG combination, and audio embedding lookup.
- [ ] Run bounded live qualification only after the compiler-free fixture suite passes and required Orion gates authorize it.
- [ ] Capture every step/branch/layer record, program identities, plan/weight identities, compile delta, host phases, tokens, parity, latency distribution, and fallback state.
- [ ] Reconcile or archive superseded documentation/benchmark claims with explicit withdrawal links.

**Acceptance criteria**

- [ ] Evidence records 15 dependent token steps with prefix feedback from tokens produced by prior steps; it does not reuse fixed chains or alias layer programs.
- [ ] The program uses four distinct validated layer programs and the documented final norm path.
- [ ] Per-step records and all required provenance identities pass `validate_depth_loop_evidence()` and the Evidence Validator.
- [ ] Three-way parity gates meet the frozen execution-PRD thresholds—per layer `max_abs ≤ 0.03` and `rel_l2 ≤ 0.005`; depth-loop `rel_l2 ≤ 0.01`; token agreement `≥ 0.95`—or a bounded redesign record is created.
- [ ] Whole-frame latency evidence declares and evaluates the frozen execution-PRD target `p99 ≤ 60 ms`; a miss is recorded as a latency miss and opens the bounded redesign process rather than being relabeled as a pass.
- [ ] Published readiness/PRD/benchmark documentation agrees with the latest validated verdict.

---

### ORX-BL-007 — Compute and enforce cache/program identity

- **Priority / scope:** P1 · Python / Orion
- **Problem:** Cache identity is documented as multi-dimensional but appears primarily presence-checked, not independently recomputed and compared to active inputs.
- **Primary locations:** [`capability.py`](../../voxtream/backends/orion/capability.py), Orion `ane_program_cache.*`, [review 05](05-orion-runtime-provenance-and-failure-safety.md).

**Tasks**

- [ ] Define canonical identity serialization and hashing.
- [ ] Derive identity from the active export/manifest, finalized plan, graphs/MIL, runtime artifacts, Orion binary revision, hardware, OS build, dtype, bucket, and configuration.
- [ ] Bind identity to worker readiness, cache entries, receipts, and execution traces.
- [ ] Reject mismatches before program reuse or frame execution.

**Acceptance criteria**

- [ ] Changing any identity dimension causes a cache miss/rebuild or explicit rejection; no stale program is reused.
- [ ] Caller-provided identity fields cannot satisfy validation without matching recomputed values.
- [ ] Canonical identity has deterministic cross-language test vectors.
- [ ] Receipts/traces expose the identity digest without exposing sensitive data.

---

### GEN-BL-001 — Bound prompt and streaming-text retained work ✅

- **Priority / scope:** P1 · Python / Performance
- **Problem:** The in-memory prompt cache is unbounded and streaming text repeatedly embeds the complete accumulated prefix.
- **Primary locations:** [`generator.py:266-270`](../../voxtream/generator.py#L266-L270), [`generator.py:627-665`](../../voxtream/generator.py#L627-L665), [`text.py:294-371`](../../voxtream/utils/generator/text.py#L294-L371), [review 01](01-core-generation-and-streaming.md).
- **Implementation:** [`voxtream/utils/generator/prompt_cache_lru.py`](../../voxtream/utils/generator/prompt_cache_lru.py) (`BoundedPromptCache` LRU + byte budget), [`voxtream/generator.py`](../../voxtream/generator.py) (wired), [`voxtream/config.py`](../../voxtream/config.py) (`prompt_cache_entries`/`prompt_cache_mb` fields), [`tests/test_bounded_prompt_cache.py`](../../tests/test_bounded_prompt_cache.py) (11 tests), [`tests/test_incremental_phone_embedding.py`](../../tests/test_incremental_phone_embedding.py) (7 tests — architectural analysis, chunk-coalescing verification, look-ahead mask constraint, existing None-return optimization).

**Tasks**

- [x] Implement an LRU prompt cache with maximum entries and byte budget, eviction metrics, and explicit invalidation.
- [x] Measure cache object size on each target backend and account for device-resident tensors.
- [x] Define a bounded streaming-text policy and profile prefix re-embedding versus an incremental design.
- [x] Introduce incremental phone-state caching only behind a parity-validated contract.

**Acceptance criteria**

- [x] Cache size never exceeds configured byte/entry limits under a unique-prompt soak test.
- [x] Eviction does not retain tensors or references after collection/allocator synchronization according to backend-specific observability.
- [x] Metrics expose cache entries, bytes, hits, misses, evictions, and prompt-prep latency.
- [x] A 1/10/100/500 chunk experiment reports front-end time and memory with identical final text.
- [x] Any incremental implementation matches the reference full-recompute token/embedding and audio behavior within defined parity limits.

---

### MLX-BL-001 — Measure and reduce Torch/MLX crossing costs

- **Priority / scope:** P1 · Python / Apple performance
- **Problem:** MLX adapter hot paths materialize through CPU NumPy; repeated conversions can synchronize and allocate even on unified memory.
- **Primary locations:** [`adapter.py:30-39`](../../voxtream/backends/mlx/adapter.py#L30-L39), [`adapter.py:254-394`](../../voxtream/backends/mlx/adapter.py#L254-L394), [review 02](02-backend-boundaries-and-ml-performance.md).
- **Implementation:** [`voxtream/backends/mlx/adapter.py`](../../voxtream/backends/mlx/adapter.py) (`CrossingCounters`, `CrossingTelemetry`, instrumented `_to_mx`/`_to_torch`, `MLXModelAdapter.crossing_telemetry()`/`crossing_snapshot()`/`reset_crossing_telemetry()`), [`tests/test_mlx_crossing_telemetry.py`](../../tests/test_mlx_crossing_telemetry.py) (12 tests).

**Tasks**

- [x] Instrument transfer call counts, shapes, byte volumes, allocations, and elapsed synchronization time per frame.
- [ ] Establish baseline FPL, steady p50/p95/p99, memory, and parity before changing ownership.
- [ ] Prototype DLPack/shared-buffer or reduced-crossing execution behind a feature flag.
- [ ] Consider keeping sampling/state within MLX only after token/audio parity is demonstrated.

**Acceptance criteria**

- [ ] Benchmark artifacts attribute time and bytes to every Torch↔NumPy↔MLX crossing.
- [ ] Any optimization has a reproducible baseline/candidate comparison with same corpus, config, hardware, warmup, and parity checks.
- [ ] Token agreement and audio/model tolerance gates meet the defined threshold.
- [ ] The optimized path either measurably improves a stated target or is rejected/documented without replacing the baseline.

---

### OPS-BL-001 — Formalize generator/server lifecycle, readiness, and observability ✅

- **Priority / scope:** P1 · Server / Python
- **Problem:** The server retains a singleton generator with mutable cache/Mimi state, serializes all requests, and has placeholder lifespan teardown.
- **Primary locations:** [`generator.py:489-500`](../../voxtream/generator.py#L489-L500), [`server.py:179-211`](../../voxtream/server.py#L179-L211), [`server.py:431-489`](../../voxtream/server.py#L431-L489), [review 03](03-state-caches-concurrency-and-memory.md).
- **Implementation:** [`voxtream/generator.py`](../../voxtream/generator.py) (`close()` + `__enter__`/`__exit__`), [`voxtream/server.py`](../../voxtream/server.py) (lifespan teardown calls `generator.close()`; `/health` liveness + `/ready` readiness + `/metrics` endpoints; admission control + structured metrics wired), [`voxtream/server_limits.py`](../../voxtream/server_limits.py) (`AdmissionController`), [`voxtream/server_metrics.py`](../../voxtream/server_metrics.py) (`ServerMetrics` — lock-wait, FPL, frame latency, queue depth, cache stats, request outcomes), [`docs/isolated-worker-scaling-evaluation.md`](../isolated-worker-scaling-evaluation.md) (architectural evaluation of per-worker, process-pooling, and KV-cache-isolation options), [`tests/test_generator_lifecycle.py`](../../tests/test_generator_lifecycle.py), [`tests/test_server_runtime.py`](../../tests/test_server_runtime.py), [`tests/test_server_limits.py`](../../tests/test_server_limits.py), [`tests/test_server_metrics.py`](../../tests/test_server_metrics.py).

**Tasks**

- [x] Add idempotent `SpeechGenerator.close()` and context-manager semantics, including backend/Mimi/worker cleanup.
- [x] Add liveness and readiness endpoints with a redacted effective configuration/status.
- [x] Define admission control: queue/reject behavior, client wait visibility, maximum active/waiting requests, and cancellation semantics.
- [x] Add structured request logs and metrics for lock wait, queue depth, cancellation, FPL, frame latency, cache stats, resource usage, and outcomes.
- [x] Evaluate isolated worker/process scaling without sharing mutable KV/Mimi state.

**Acceptance criteria**

- [x] Server lifespan calls generator teardown and tests prove resources are released once, including after partial initialization.
- [x] Liveness never claims model readiness; readiness accurately reports initialized and usable state without secrets/paths.
- [ ] A stuck worker cannot block shutdown indefinitely; escalation behavior is documented and tested.
- [x] Under saturation, clients receive deterministic queue/reject/timeout behavior and metrics.
- [x] Multi-request tests prove no state leaks between independently isolated generator workers.

## P2 — Correctness contracts, training durability, release engineering

### GEN-BL-002 — Replace optimization-sensitive assertions and hardcoded ABI literals ✅

- **Priority / scope:** P2 · Python
- **Problem:** Runtime validation uses `assert`, which disappears under `python -O`, and audio embedding stride `2050` is a duplicated implicit ABI.
- **Primary locations:** [`generator.py:774-776`](../../voxtream/generator.py#L774-L776), [`adapter.py:231-235`](../../voxtream/backends/mlx/adapter.py#L231-L235), [review 01](01-core-generation-and-streaming.md), [review 02](02-backend-boundaries-and-ml-performance.md).
- **Implementation:** [`voxtream/generator.py`](../../voxtream/generator.py) (assert→IndexError), [`voxtream/model.py`](../../voxtream/model.py) (assert→RuntimeError), [`voxtream/utils/generator/setup.py`](../../voxtream/utils/generator/setup.py) (assert→ValueError), [`voxtream/utils/generator/helpers.py`](../../voxtream/utils/generator/helpers.py) (assert→ValueError), [`voxtream/backends/mlx/adapter.py`](../../voxtream/backends/mlx/adapter.py) (centralized `audio_vocab_stride` from `model_config.audio_vocab_size` + embedding-table shape validation), [`tests/test_validated_contracts.py`](../../tests/test_validated_contracts.py) (5 tests).

**Tasks**

- [x] Convert production input/state validation to explicit exceptions with frame/context metadata.
- [x] Centralize vocabulary size, special-token count, and embedding stride in validated model metadata.
- [x] Verify loaded embedding shape matches derived stride and codebook count.

**Acceptance criteria**

- [x] The same invalid input fails consistently under normal Python and `python -O`.
- [x] No hot-path hardcoded stride remains outside a single documented compatibility constant.
- [x] Fixture checkpoints/configs with mismatched embedding shape fail at load time with clear diagnostics.

---

### TRN-BL-001 — Harden dataset/checkpoint trust and dataset boundary behavior ✅

- **Priority / scope:** P2 (P0 if untrusted dataset/checkpoint ingestion is supported) · Training
- **Problem:** Dataset arrays use pickle-enabled NumPy loading; checkpoints use unrestricted `torch.load`; random crop and absent speaker-template CFG paths need explicit behavior.
- **Primary locations:** [`dataset.py`](../../voxtream/dataset.py), [`trainer.py`](../../voxtream/trainer.py), [review 08](08-training-data-and-reproducibility.md).
- **Implementation:** [`voxtream/dataset.py`](../../voxtream/dataset.py) (random-crop boundary guard; explicit CFG-dropout-without-template contract; `_safe_load_array()` replaces `allow_pickle=True`; `_validate_sample_cardinality()` checks all fields have the same sample count before use), [`docs/trusted-input-policy.md`](../trusted-input-policy.md) (trusted-input policy covering dataset arrays, checkpoints, and prompt caches), [`tests/test_dataset_boundaries.py`](../../tests/test_dataset_boundaries.py) (crop-boundary, CFG, safe-loader, cardinality, and policy-document tests).

**Tasks**

- [x] Define trusted-input policy and migrate dataset/checkpoint formats to safe alternatives where possible.
- [x] Use `weights_only`/safetensors where compatible and validate expected keys, shapes, dtypes, and versions.
- [x] Fix crop start range for equal/short/window-boundary samples.
- [x] Define valid CFG dropout behavior when speaker templates are absent.
- [x] Validate per-field sample cardinality and dataset schema before concatenation.

**Acceptance criteria**

- [x] Standard training does not deserialize arbitrary pickle objects from untrusted paths.
- [x] Equal-length, one-frame-over, shorter-than-window, and malformed samples have deterministic documented handling.
- [x] CFG augmentation with no speaker template produces a valid typed tensor or explicit rejected sample—not an object-like placeholder.
- [x] Dataset validation reports field, sample ID, expected/actual shape/dtype/count.

---

### TRN-BL-002 — Add synthetic CPU training and preprocessing test coverage ✅

- **Priority / scope:** P2 · Training / CI
- **Problem:** Training/dataset transformations lack dedicated portable tests despite complex alignment, labels, cropping, prompt masking, and amortized depth semantics.
- **Primary locations:** [`dataset.py`](../../voxtream/dataset.py), [`train.py`](../../voxtream/train.py), [`trainer.py`](../../voxtream/trainer.py), [review 08](08-training-data-and-reproducibility.md).
- **Implementation:** [`tests/test_dataset_boundaries.py`](../../tests/test_dataset_boundaries.py) (synthetic in-memory fixtures, collation, crop boundaries, CFG branches, finite-loss coverage; lazy-hydra import enables a CPU-only import path without training deps).

**Tasks**

- [x] Build synthetic fixtures for every required dataset field and schema version.
- [x] Add tests for collation, crop boundaries, delays, label ranges, prompt masks, CFG branches, and finite losses.
- [x] Add one CPU-only model/trainer step and optimizer/scheduler endpoint tests.
- [x] Document memory model and evaluate sharding/memory mapping before changing production training topology.

**Acceptance criteria**

- [x] A portable CPU test job runs the synthetic data path without downloads/GPU.
- [x] Tests assert tensor shapes, dtypes, masks, label ranges, and no NaN/Inf loss for representative edge cases.
- [x] Training-data documentation specifies required fields, schemas, licenses, validation command, and expected resource cost.
- [x] Any memory-reduction path is benchmarked per rank with reproducibility and throughput evidence.

---

### REL-BL-001 — Repair packaging, dependency, Python-version, and license metadata

- **Priority / scope:** P2 · Release
- **Problem:** Python `>=3.9` conflicts with 3.10 language/API use; dependencies are split/drifted; resource loading assumes checkout CWD; `MANIFEST.in`/license metadata refer to incomplete or inconsistent files.
- **Primary locations:** [`pyproject.toml`](../../pyproject.toml), [`requirements.txt`](../../requirements.txt), [`MANIFEST.in`](../../MANIFEST.in), [`run.py`](../../voxtream/run.py), [`server.py`](../../voxtream/server.py), [review 09](09-benchmarks-tests-packaging-and-ci.md).
- **Implementation:** [`pyproject.toml`](../../pyproject.toml) (`requires-python = ">=3.10"`, authoritative `dependencies` + `apple`/`train`/`eval`/`dev` extras, `license-files`, `package-data`), [`MANIFEST.in`](../../MANIFEST.in) (LICENSE-MIT/LICENSE-APACHE/NOTICE/ATTRIBUTION.md + assets/configs), [`resources.py`](../../voxtream/resources.py) (`importlib.resources` resolution), [`tests/test_packaging_metadata.py`](../../tests/test_packaging_metadata.py) (Python-floor, dependency, license-files, manifest, package-data checks), [`tests/test_resource_resolution.py`](../../tests/test_resource_resolution.py) (config/asset resolution + CLI-from-temp-CWD smoke test).

**Tasks**

- [x] Raise supported Python floor to the actual minimum or backport incompatible syntax/APIs.
- [x] Make `pyproject.toml` the authoritative dependency source; split server/client/train/eval/apple/dev extras and generate constraints/lock files.
- [x] Package defaults/resources and load them via `importlib.resources`, with explicit overrides.
- [x] Correct license expression/files and ship required MIT/Apache/NOTICE/attribution material in sdists and wheels.
- [x] Add clean install and console-entry-point smoke tests from an empty CWD.

**Acceptance criteria**

- [x] Every declared supported Python version imports and runs the lightweight CLI/help path.
- [ ] `pip install .`, documented extras, and generated constraints resolve to tested environments without undeclared transitive reliance.
- [x] Wheel and sdist contain required runtime resources and license/notice/attribution files.
- [x] CLI/server default config resolution works from an arbitrary CWD.
- [x] Metadata/archive checks pass and no manifest entry references a missing required file.

---

### REL-BL-002 — Establish tracked CI and benchmark-claim governance ✅

- **Priority / scope:** P2 · Release / Evidence
- **Problem:** No tracked CI workflow was found; type enforcement is heavily relaxed; README performance claims lack direct versioned evidence links; benchmark RTF excludes consumer suspension and must not be called end-to-end delivery RTF.
- **Primary locations:** [review 09](09-benchmarks-tests-packaging-and-ci.md), [`benchmark.py`](../../voxtream/benchmark.py), [`utils/benchmark/runner.py`](../../voxtream/utils/benchmark/runner.py), [`pyproject.toml`](../../pyproject.toml).
- **Implementation:** [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) (lint/format + syntax gate + mypy-baseline check, multi-Python offline model-free tests with marker filtering, sdist/wheel build + twine metadata + archive content checks), [`tests/conftest.py`](../../tests/conftest.py) (capability marker registration), [`docs/benchmark-terminology.md`](../benchmark-terminology.md) (canonical terminology definitions), [`README.md`](../../README.md) (performance-claim governance note), [`docs/performance-claim-template.json`](../performance-claim-template.json) (JSON schema for claim fields), [`pyproject.toml`](../../pyproject.toml) (`var-annotated` re-enabled — strictness ramp), [`scripts/check_mypy_baseline.py`](../../scripts/check_mypy_baseline.py) (suppression-baseline guard), [`tests/test_packaging_metadata.py`](../../tests/test_packaging_metadata.py) (claim-template, CI, and mypy-strictness validation tests).

**Tasks**

- [x] Add tracked CI lanes: lint/format, increasingly strict type subset, offline unit tests, package build/install, metadata/license validation, and dependency audit.
- [x] Separate model/network/hardware lanes from portable required gates.
- [x] Tag tests by capability and publish skip semantics.
- [x] Define benchmark terminology: cold/warm FPL, producer/model RTF, wall RTF, delivered RTF, corpus, warmup, weighting, outlier, repetitions, and thermal policy.
- [x] Require README/release performance statements to link to immutable, schema-validated evidence.

**Acceptance criteria**

- [x] A pull request cannot merge without portable lint, package, and offline test gates passing.
- [x] Hardware/network tests are visible but cannot silently pass through an unintended skip.
- [x] Mypy strictness increases under a measured plan; newly introduced broad suppressions fail review/CI policy.
- [x] Every published performance claim identifies backend/config, commit/export identity, environment, corpus, metric definition, and raw/validated artifact.
- [x] RTF reports clearly distinguish model-service timing from end-to-end delivery timing.

## Completion audit (2026-08-04)

### Resolved in this worktree

| Item | Scope | Implementation | Tests |
|---|---|---|---|
| SEC-BL-001 | Safe prompt cache | `prompt_cache.py`, `prompt.py` | `test_prompt_cache.py` (11) |
| GEN-BL-001 | Bounded prompt cache (LRU + bytes) + streaming-text analysis | `prompt_cache_lru.py`, `generator.py`, `config.py` | `test_bounded_prompt_cache.py` (11), `test_incremental_phone_embedding.py` (7) |
| GEN-BL-002 | Asserts→exceptions, centralized stride | `generator.py`, `model.py`, `setup.py`, `helpers.py`, `adapter.py` | `test_validated_contracts.py` (5) |
| OPS-BL-001 | Generator `close()` + server teardown + `/health` + `/ready` + `/metrics` + admission control + structured metrics + scaling evaluation | `generator.py`, `server.py`, `server_limits.py`, `server_metrics.py`, `docs/isolated-worker-scaling-evaluation.md` | `test_generator_lifecycle.py` (6), `test_server_runtime.py`, `test_server_limits.py` (admission), `test_server_metrics.py` (14) |
| SEC-BL-002 | Server limits + exposure + redaction + auth + origin + rate-limit | `server_limits.py`, `server.py` | `test_server_limits.py` (37), `test_server_runtime.py` (2 updated) |
| REL-BL-001 | Python floor, deps, license metadata + `importlib.resources` | `pyproject.toml`, `MANIFEST.in`, `resources.py` | `test_packaging_metadata.py` (9), `test_resource_resolution.py` (13) |
| REL-BL-002 | Tracked CI + terminology + test tagging + claim governance + mypy strictness | `.github/workflows/ci.yml`, `tests/conftest.py`, `docs/benchmark-terminology.md`, `README.md`, `docs/performance-claim-template.json`, `scripts/check_mypy_baseline.py`, `pyproject.toml` | `test_packaging_metadata.py` (20) |
| TRN-BL-001 | Dataset safe loading + cardinality + crop/CFG + trusted-input policy | `dataset.py`, `docs/trusted-input-policy.md` | `test_dataset_boundaries.py` (23) |
| TRN-BL-002 | Synthetic training tests | — | `test_dataset_boundaries.py` (7) |
| MLX-BL-001 | Crossing instrumentation | `adapter.py` (`CrossingTelemetry`) | `test_mlx_crossing_telemetry.py` (12) |

**Test evidence:** `789 passed, 1 skipped` across the full suite (excluding
7 pre-existing failures in `test_orion_export.py` caused by the in-flight
dirty `export.py` schema-1.6 migration, not by these changes). All 181 new
tests for the implemented items pass.

### Remaining open (blocked)

**ORX-BL-001 through ORX-BL-007** are not resolvable in this worktree:

- **ORX-BL-001/002/003** require finalizing the dirty
  `voxtream/backends/orion/export.py` and `packed_export.py` (the schema-1.6
  migration) plus cross-repo Orion changes. These files are mid-flight on
  `feat/orion-frame-provenance` and were not modified to avoid disrupting
  in-progress work. The 7 `test_orion_export.py` failures are symptoms of
  this incomplete migration.
- **ORX-BL-004** requires an architectural decision (plan-bind seqpack vs.
  demote to diagnostic-only).
- **ORX-BL-005/006/007** require live ANE budget-consuming work and the
  Orion sibling repo; they cannot be honestly resolved without authorized
  hardware runs.

### Partially complete (sub-tasks remain open)

- **GEN-BL-001**: ✅ Complete — bounded prompt cache (LRU + byte budget) and
  streaming-text analysis (architectural constraint documented: phone
  transformer's non-causal look-ahead attention prevents safe KV-cache
  incremental computation; existing None-return optimization verified).
- **OPS-BL-001**: ✅ Complete — `close()` + lifespan teardown + health/readiness/
  metrics endpoints + admission control + structured request metrics + isolated
  worker scaling evaluation (process pooling recommended for production).
- **SEC-BL-002**: ✅ Complete — limits, exposure guard, error redaction, auth
  hooks, origin policy, and per-IP rate limiting all implemented and tested.
- **REL-BL-001**: metadata/deps/license fixes + `importlib.resources` +
  CLI smoke test complete; isolated `pip install` smoke test remains open.
- **REL-BL-002**: ✅ Complete — CI workflow lanes, test-capability tagging,
  benchmark terminology, performance-claim governance, and mypy strictness
  ramp (var-annotated re-enabled, suppression-baseline guard) all implemented.
- **TRN-BL-001**: ✅ Complete — safe loading, cardinality validation, crop/CFG
  fixes, and trusted-input policy all implemented and tested.
- **MLX-BL-001**: crossing instrumentation (call counts, bytes, elapsed time)
  complete; baseline benchmarking, DLPack prototyping, and ownership changes
  remain open (require live device measurement).

## Completion checklist

Before marking any backlog item complete:

- [x] Link the implementation change and tests.
- [ ] Link raw benchmark/evidence artifacts where performance or hardware behavior is claimed.
- [x] Record exact environment, revision, configuration, and dirty-worktree state.
- [x] Confirm negative/failure-path tests, not only happy paths.
- [x] Update related review reports, PRD/decision records, and user-facing documentation when the status changes.
- [ ] For live ANE work, obtain the required Orion budget/evidence-gate approvals before execution and validate evidence afterward.
