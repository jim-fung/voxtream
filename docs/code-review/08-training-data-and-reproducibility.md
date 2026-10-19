# 08 — Training Data and Reproducibility Review

## Scope and method

This report statically reviews the training entry point, dataset loader/transforms, trainer/checkpoint loading, configuration, container setup, and dataset-preparation instructions. No dataset, checkpoint, model, network download, accelerator, or training command was run.

## Executive assessment

The training path records the resolved Hydra configuration, seeds Lightning, declares the primary dataset/model repositories, uses explicit core hyperparameters, and saves checkpoints and TensorBoard logs ([`voxtream/train.py:22-32`](../../voxtream/train.py#L22-L32), [`configs/train.yaml:6-30`](../../configs/train.yaml#L6-L30), [`voxtream/train.py:58-77`](../../voxtream/train.py#L58-L77)). These are useful reproducibility foundations.

The path is not yet safely reproducible from untrusted artifacts or fully reconstructible from provenance. Dataset `.npy` files and prompt caches use `allow_pickle=True`, and finetune checkpoints use unrestricted `torch.load`, all of which can execute code when artifacts are malicious ([`voxtream/dataset.py:98-109`](../../voxtream/dataset.py#L98-L109), [`voxtream/utils/generator/prompt.py:130-135`](../../voxtream/utils/generator/prompt.py#L130-L135), [`voxtream/trainer.py:30-37`](../../voxtream/trainer.py#L30-L37)). The training crop has an exclusive upper-bound/off-by-one failure at exact window size and excludes the last valid crop otherwise ([`voxtream/dataset.py:182-184`](../../voxtream/dataset.py#L182-L184)). Classifier-free speaker dropout calls `np.zeros_like(None)` when speaker templates are absent ([`voxtream/dataset.py:178-181`](../../voxtream/dataset.py#L178-L181), [`voxtream/dataset.py:241-243`](../../voxtream/dataset.py#L241-L243)). Training-specific automated tests are sparse to absent in the tracked `tests/` suite.

The published operational constraint is severe: the default dataset is approximately 80 GB and is loaded into RAM, with the README advising roughly 80 GB RAM per GPU ([`README.md:192-204`](../../README.md#L192-L204)). This materially limits independent reproduction and should be represented as an explicit resource model.

## Training and provenance DAG

```mermaid
flowchart TD
    Raw[Raw speech + transcripts\nlicenses/consent/source IDs] --> Filter[Filtering\ncurrently TBD]
    Filter --> Phones[extract_phonemes.py]
    Phones --> AlignTS[clap_ipa_aligner.py]
    AlignTS --> Align[align.py]
    Filter --> Mimi[mimi.py]
    Filter --> Speaker[speaker_encoder.py]
    Phones --> Punct[Punctuation/token mapping]
    Align --> Arrays[phone tokens/indices/shifts]
    Mimi --> Arrays
    Speaker --> Arrays
    Punct --> Arrays
    Arrays --> NPY[Six .npy artifacts per corpus]
    NPY --> Loader[TrainDataset\nallow_pickle=True]
    Config[Hydra config + seed] --> Loader
    Base[Model/depth weights] --> Trainer
    Loader --> DDP[Lightning DDP training]
    Trainer --> DDP
    DDP --> Logs[TensorBoard + resolved config]
    DDP --> CKPT[Weights-only checkpoints]

    Hashes[Recommended: hashes, revisions, schemas, licenses] -.-> Raw
    Hashes -.-> NPY
    Hashes -.-> Base
    Hashes -.-> CKPT
```

The dataset README lists the extraction order but leaves filtering as `TBD` ([`voxtream/utils/dataset/README.md:3-9`](../../voxtream/utils/dataset/README.md#L3-L9)). Therefore the left side of the DAG—the most consequential data-quality, consent, deduplication, and split-leakage stage—is not reproducible from tracked instructions.

## Strengths

- **Resolved configuration capture:** Hydra run configuration is saved to the experiment directory ([`voxtream/train.py:24-26`](../../voxtream/train.py#L24-L26)).
- **Seed declaration:** `seed: 42` is tracked and passed to `L.seed_everything` ([`configs/train.yaml:22`](../../configs/train.yaml#L22), [`voxtream/train.py:28-29`](../../voxtream/train.py#L28-L29)).
- **Explicit hyperparameters:** optimizer, precision, gradient clipping, DDP strategy, compile flag, model dimensions, prompt range, CFG probability, and source file names are configuration-controlled ([`configs/train.yaml:14-30`](../../configs/train.yaml#L14-L30), [`configs/train.yaml:32-81`](../../configs/train.yaml#L32-L81)).
- **Safer depth-weight format:** the default depth-former uses `safetensors` loading rather than pickle ([`voxtream/trainer.py:39-49`](../../voxtream/trainer.py#L39-L49)).
- **Checkpoint/log output:** TensorBoard logging and epoch checkpoints are configured in one run directory ([`voxtream/train.py:58-65`](../../voxtream/train.py#L58-L65)).
- **Memory-conscious checkpoint option:** `save_weights_only: true` reduces artifact size ([`configs/train.yaml:27`](../../configs/train.yaml#L27)).
- **Resource warning:** the README honestly states the ~80 GB dataset/RAM constraint and gives an RTX 3090 batch-size example ([`README.md:199-204`](../../README.md#L199-L204)).

## Findings

### P0 — None established

No direct P0 was established without assuming malicious artifact ingestion in a privileged environment. The following P1 deserialization issues can become critical supply-chain execution if untrusted datasets/checkpoints are routinely downloaded and loaded on developer or training hosts.

### P1 — Unsafe pickle-enabled dataset and prompt-cache loading

Every configured dataset field is loaded with `np.load(..., allow_pickle=True)[()]` ([`voxtream/dataset.py:98-109`](../../voxtream/dataset.py#L98-L109)). Prompt caches similarly call `np.load(..., allow_pickle=True).item()` ([`voxtream/utils/generator/prompt.py:130-135`](../../voxtream/utils/generator/prompt.py#L130-L135)). NumPy object arrays rely on Python pickle; opening a malicious artifact can execute arbitrary code.

The risk is amplified because training automatically obtains a dataset snapshot when `dataset_base_dir` is unset ([`voxtream/train.py:34-39`](../../voxtream/train.py#L34-L39)) and prompt caches are colocated beside audio, a location that may be writable or distributed with a dataset.

**Recommendation:** replace object-dict `.npy` files with non-pickle formats and explicit schemas: safetensors/NPZ with `allow_pickle=False` for numeric tensors, JSON/JSONL or Parquet for structured metadata, and content-addressed manifests. Until migrated, require pinned revisions and verified hashes, treat artifacts as executable, and isolate loading in a least-privileged conversion sandbox.

### P1 — Unrestricted `torch.load` for finetune checkpoints

When `model_weight_path` is supplied, the trainer executes `torch.load` and assumes a Lightning-style `weights["state_dict"]` ([`voxtream/trainer.py:30-37`](../../voxtream/trainer.py#L30-L37)). Traditional PyTorch checkpoint loading is pickle-capable.

**Recommendation:** prefer safetensors for model state; where supported use `torch.load(..., weights_only=True)` and validate the resulting mapping, key allowlist, tensor shapes/dtypes, and a cryptographic digest before loading. Document that legacy checkpoints are trusted code artifacts.

### P1 — Crop boundary is incorrect and can fail valid samples

The crop start is selected by:

```python
start = np.random.randint(0, audio_code.shape[1] - self.audio_window_size)
```

([`voxtream/dataset.py:182-184`](../../voxtream/dataset.py#L182-L184)). If sample length equals `audio_window_size`, the upper bound is zero and NumPy raises. If the sample is longer, the last valid start (`T - window`) is never selected. There is no explicit short-sample validation.

**Recommendation:** validate `T >= window`; use an inclusive last start such as `randint(0, T - window + 1)`; define policy for short samples (filter, pad, or fail during dataset validation); and add boundary tests for `T=window-1`, `T=window`, and `T=window+1`.

### P1 — Absent speaker templates break classifier-free dropout

`spk_template` remains `None` when the configured field is absent ([`voxtream/dataset.py:178-181`](../../voxtream/dataset.py#L178-L181)). With probability `cfg_prob`, the code calls `np.zeros_like(spk_template)` ([`voxtream/dataset.py:241-243`](../../voxtream/dataset.py#L241-L243)); `np.zeros_like(None)` creates an object scalar rather than a valid speaker vector. Separately, `collate_fn` decides the entire batch based only on `_spk_templates[0]` ([`voxtream/dataset.py:58-62`](../../voxtream/dataset.py#L58-L62)), so mixed presence is not validated.

**Recommendation:** either make speaker templates required when speaker CFG is enabled, or guard dropout with `spk_template is not None` and define a model-supported unconditional embedding. Validate all batch members consistently and test `spk_templates=None`, CFG hit/miss, and mixed-invalid input.

### P1 — Artifact provenance is not sufficient to reconstruct a run

`snapshot_download` is called without a pinned `revision`; `hf_hub_download` for depth weights is also unpinned ([`voxtream/train.py:35-39`](../../voxtream/train.py#L35-L39), [`voxtream/trainer.py:39-45`](../../voxtream/trainer.py#L39-L45)). The saved Hydra config records repository names, not the resolved commit IDs, file hashes, environment/package lock, git revision/dirty state, dataset manifest, or preprocessing tool/model versions.

**Impact:** two runs with the same config can consume different remote artifacts; later audit cannot prove which data and weights produced a checkpoint.

**Recommendation:** pin HF revisions; record resolved snapshot commit, every input hash, git revision and dirty flag, container digest, Python/CUDA/driver/GPU topology, exact package lock, command line, world size, and output hashes in an immutable run manifest.

### P1 — Data preparation is incomplete and lacks a declared quality/license pipeline

The preparation guide says `Filter dataset: TBD` and only lists script names ([`voxtream/utils/dataset/README.md:3-9`](../../voxtream/utils/dataset/README.md#L3-L9)). It does not define transcript normalization, language/speaker filtering, consent, licenses, acoustic thresholds, deduplication, train/eval speaker separation, failure handling, expected schemas, units, shapes, vocab/version compatibility, or deterministic sharding.

The README states that weights were trained on CC BY 4.0 data and refers to `ATTRIBUTION.md` ([`README.md:223-229`](../../README.md#L223-L229)); provenance should identify source-level attribution and transformation lineage, not only a repository-level statement.

**Recommendation:** publish machine-readable dataset cards/manifests and deterministic preprocessing recipes with pinned model revisions. Include source IDs, licenses/consent, transcript hash, audio hash, transformations, rejection reason, speaker/split identity, extractor versions, and generated-array hashes.

### P2 — Reproducibility controls are partial

`L.seed_everything(cfg.seed)` is useful, but no `workers=True` argument is visible and the DataLoader supplies neither an explicit `generator` nor `worker_init_fn` ([`voxtream/train.py:28-29`](../../voxtream/train.py#L28-L29), [`voxtream/train.py:50-56`](../../voxtream/train.py#L50-L56)). Dataset sampling uses both NumPy and Python `random` ([`voxtream/dataset.py:182-190`](../../voxtream/dataset.py#L182-L190), [`voxtream/dataset.py:241-245`](../../voxtream/dataset.py#L241-L245)). `torch.set_float32_matmul_precision("medium")`, compilation, bf16, and distributed execution may introduce platform-dependent results ([`voxtream/train.py:17-19`](../../voxtream/train.py#L17-L19), [`configs/train.yaml:20-30`](../../configs/train.yaml#L20-L30)). No deterministic-algorithm mode is offered.

**Recommendation:** provide a reproducible mode that seeds workers explicitly, records RNG states, disables or records nondeterministic kernels/compile behavior, and runs a small two-run determinism smoke test with documented tolerances.

### P2 — Dataset concatenation and schema validation are fragile

Data for the same key is concatenated in configuration iteration order ([`voxtream/dataset.py:98-109`](../../voxtream/dataset.py#L98-L109)), but there is no validation that all required arrays have equal sample counts, compatible dtypes/shapes, aligned source order, legal token ranges, or valid punctuation/index boundaries. Missing keys fail later via attributes; malformed samples fail deep in `__getitem__`.

**Recommendation:** add a dataset validation command that emits a manifest and fails fast on schema, count, range, duration, and alignment errors before allocating the whole training job.

### P2 — Checkpoint semantics can silently diverge from intent

The main checkpoint path is strict, while the depth-former load uses `strict=False` ([`voxtream/trainer.py:30-49`](../../voxtream/trainer.py#L30-L49)). Missing/unexpected keys are not reported. Freezing then assumes selected modules represent the intended pretrained component ([`voxtream/trainer.py:51-58`](../../voxtream/trainer.py#L51-L58)).

**Recommendation:** capture and validate `missing_keys`/`unexpected_keys`, maintain an expected allowlist, log trainable parameter counts by module, and fail when a requested finetune component was not actually initialized.

### P2 — No validation split or held-out training metrics in the entry point

`trainer.fit(pl_module, train_dataloader)` receives only a training loader ([`voxtream/train.py:67-77`](../../voxtream/train.py#L67-L77)). The module logs training losses and top-10 accuracies only ([`voxtream/trainer.py:79-113`](../../voxtream/trainer.py#L79-L113)). This impairs overfitting detection and checkpoint selection.

**Recommendation:** define immutable train/validation/test splits, speaker leakage checks, validation losses and task metrics, and checkpoint selection based on a declared validation objective.

## Data and training state model

```mermaid
stateDiagram-v2
    [*] --> Discovered
    Discovered --> Rejected: license/consent/quality failure
    Discovered --> Filtered: accepted by pinned policy
    Filtered --> Extracted: phoneme/alignment/Mimi/speaker tools
    Extracted --> Validated: schema, hashes, ranges, split checks
    Validated --> Frozen: immutable dataset manifest
    Frozen --> Loaded: safe non-pickle reader
    Loaded --> Batched: deterministic crop/mask/collate
    Batched --> Training
    Training --> Checkpointed: weights + run manifest
    Checkpointed --> Evaluated: held-out metrics
    Evaluated --> Released: model card + attribution + hashes
    Rejected --> [*]
```

The tracked flow currently jumps from script-generated files to pickle-enabled loading without an explicit `Validated/Frozen` gate.

## Performance and resource model

The default sources are loaded eagerly into process memory in `TrainDataset.__init__` ([`voxtream/dataset.py:97-113`](../../voxtream/dataset.py#L97-L113)). Under DDP, each process generally owns a dataset object, so host-memory demand can scale approximately as:

`RAM_host ≈ N_processes × (dataset arrays + Python/object overhead) + DataLoader worker copy-on-write/page-cache effects + model/runtime overhead`.

The README's operational guidance is approximately **80 GB dataset and ~80 GB RAM per GPU** ([`README.md:199-204`](../../README.md#L199-L204)). The configured batch size is 64, with eight workers, bf16 mixed precision, compilation, and all GPUs by default ([`configs/train.yaml:14-30`](../../configs/train.yaml#L14-L30)). GPU memory additionally includes parameters, gradients, optimizer states, activations, compiler workspaces, and communication buffers. Batch size 12 is stated to fit an RTX 3090, but this is not encoded as a tested profile.

Recommendations for accessibility and performance:

- memory-map or shard numeric arrays rather than unpickling/eager-concatenating the corpus;
- use streaming/indexed storage with locality-aware shuffling;
- measure samples/sec, loader wait, page faults, host/GPU peak memory, and scaling efficiency;
- publish small/medium/full reproducibility profiles and a tiny synthetic fixture;
- avoid downloading 80 GB implicitly unless explicitly confirmed.

## Tests and evidence gaps

The tracked `tests/` directory contains extensive backend and benchmark work, but no obvious focused test module for `TrainDataset`, `collate_fn`, `Trainer.training_step`, checkpoint loading, or the end-to-end training entry point. High-priority tests should cover:

- crop boundaries and last-start reachability;
- short/empty/malformed sample rejection;
- absent/mixed speaker templates and both CFG masks;
- punctuation/index boundary invariants;
- equal array counts, shapes, token ranges, and dtypes;
- safe artifact loaders rejecting pickle/object content;
- pinned snapshot/checkpoint provenance;
- checkpoint missing/unexpected keys and trainable-module audit;
- deterministic two-run tiny training smoke test;
- one CPU batch forward/backward and one multi-GPU smoke test where available;
- resume semantics and equality of uninterrupted versus resumed schedules.

## Prioritized recommendations

1. **P1:** Eliminate or sandbox `allow_pickle=True` and unrestricted `torch.load`; verify hashes and schemas.
2. **P1:** Fix and test crop boundaries and absent-template CFG behavior.
3. **P1:** Pin and record dataset/model revisions and complete immutable run provenance.
4. **P1:** Specify filtering, consent/license, deduplication, split, and preprocessing contracts.
5. **P2:** Add dataset validation, deterministic mode, validation splits, and checkpoint-load audits.
6. **P2:** Introduce sharded/memory-mapped loading and reproducible small-scale profiles.
7. **P2:** Build a focused training test suite before advertising finetuning guarantees.

## Limitations

This review did not download the referenced dataset or weights, inspect their actual schemas/licenses, execute preprocessing, or measure the stated 80 GB RAM behavior. It therefore evaluates the tracked code and documentation contract, not the integrity of remote artifacts or numerical quality of trained models.
