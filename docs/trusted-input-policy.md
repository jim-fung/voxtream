# Trusted-Input Policy

> **Version:** 1.0 (TRN-BL-001)
>
> This document defines which dataset and checkpoint sources are trusted by
> VoXtream, what validation is applied to each, and what risks remain.

## Scope

VoXtream consumes three categories of untrusted-or-semi-trusted input at
different lifecycle stages:

1. **Training dataset arrays** (`.npy` files loaded by `TrainDataset`)
2. **Model checkpoints** (`.safetensors` / `.pt` loaded by trainer/inference)
3. **Prompt audio caches** (`.prompt.npz` / `.prompt.npy` loaded by the server)

Each category has a distinct trust boundary and validation regime.

## 1. Training dataset arrays

**Source:** The default dataset is downloaded automatically from Hugging Face
Hub to the local cache directory during training (see README §Training). Custom
datasets are prepared by the operator using the scripts in
`voxtream/utils/dataset/`.

**Trust level:** Semi-trusted. The default dataset is published by the model
authors. Custom datasets are operator-controlled. Neither is trusted against
malicious tampering.

**Validation applied** (`voxtream/dataset.py`, `_safe_load_array()`):

| Field | Expected format | Validation |
|---|---|---|
| `audio_codes` | Numeric `.npy`, integer dtype | `allow_pickle=False`; dtype checked |
| `phoneme_embedding_indices` | Numeric `.npy`, integer dtype | `allow_pickle=False`; dtype checked |
| `semantic_label_shifts` | Numeric `.npy`, integer dtype | `allow_pickle=False`; dtype checked |
| `phoneme_sequence_map` | Numeric `.npy`, integer dtype | `allow_pickle=False`; dtype checked |
| `spk_templates` | Numeric `.npy`, floating dtype | `allow_pickle=False`; dtype checked |
| `punctuation` | Object `.npy`, array of 3-tuples | `allow_pickle=True` but `_validate_punctuation_array()` rejects non-tuple/malformed records |

**Cardinality validation:** After loading, all non-None fields must have the
same number of samples (first dimension). Mismatched cardinality is rejected
before concatenation with a `ValueError` naming the field, expected count, and
actual count.

**Residual risk:** If an attacker can replace a `.npy` file with a maliciously
crafted numeric array of the correct dtype and shape, the data is loaded. This
is not a code-execution risk (numeric arrays cannot carry arbitrary pickle),
but it is a data-poisoning risk. Operators should verify dataset integrity via
content hashes when accepting external data.

## 2. Model checkpoints

**Source:** Hugging Face Hub (`herimor/voxtream2`). Downloaded to the local HF
cache.

**Trust level:** Semi-trusted. The checkpoint is published by the model
authors. It is a `safetensors` file for inference weights.

**Validation applied:**
- Inference: loaded via `safetensors` (no pickle execution). Missing/unexpected
  keys are checked in `setup.py:load_generator_model()` and raise `ValueError`.
- Training: `torch.load` is used for resumed checkpoints. This is an accepted
  risk for operator-controlled training-state files; production inference does
  not call `torch.load` on user-provided paths.

**Residual risk:** `torch.load` on training checkpoints can execute pickle.
This is standard PyTorch behavior. Only trusted, operator-controlled checkpoint
paths should be passed to training. Never pass externally-sourced `.pt` files
to training without inspecting them first.

## 3. Prompt audio caches

**Source:** Generated locally by VoXtream during prompt preparation. Stored as
sibling files next to the prompt audio.

**Trust level:** Operator-local. The files are written by VoXtream itself.

**Validation applied** (`voxtream/utils/generator/prompt_cache.py`):
- Legacy `.prompt.npy` (pickle object array): **refused and removed**. Never
  loaded.
- Safe `.prompt.npz` (schema `voxtream.prompt-cache/1`): loaded with
  `allow_pickle=False`. Identity fields (source mtime, size, SHA-256, model
  identity, transform options) are validated before use. Mismatches cause a
  cache miss, not a trust failure.

**Residual risk:** None for code execution. A corrupt NPZ is treated as a
cache miss and the prompt is re-encoded from source audio.

## Operator checklist

Before training on or distributing a dataset or checkpoint:

- [ ] Verify the content hash of each downloaded artifact.
- [ ] Do not accept `.npy` files from untrusted sources without inspecting them.
- [ ] Never pass externally-sourced `.pt` files to `torch.load` without inspection.
- [ ] Document the provenance and license of every dataset and checkpoint.
- [ ] For custom datasets, run `TrainDataset` construction in a test before full
      training to catch cardinality/dtype errors early.
