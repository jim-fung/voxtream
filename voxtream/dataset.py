import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


# TRN-BL-001: fields that are legitimately object arrays (punctuation stores
# per-sample tuples of (ins_idx, punct_del_idx, tokens) arrays). All other
# fields must be plain numeric arrays and are loaded with allow_pickle=False.
_OBJECT_ARRAY_FIELDS = frozenset({"punctuation"})

# TRN-BL-001: expected dtypes for numeric fields. Used to validate that a
# loaded file has the expected structure and is not a tampered object array.
_NUMERIC_FIELD_DTYPES = {
    "audio_codes": np.integer,
    "phoneme_embedding_indices": np.integer,
    "semantic_label_shifts": np.integer,
    "phoneme_sequence_map": np.integer,
    "spk_templates": np.floating,
}


def _safe_load_array(path: Path, key: str) -> np.ndarray:
    """Load a dataset array without arbitrary pickle deserialization.

    TRN-BL-001: numeric fields are loaded with ``allow_pickle=False``, which
    rejects object arrays that could carry malicious pickle payloads. The
    ``punctuation`` field is the only legitimate object array; it is loaded
    with ``allow_pickle=True`` but the result is validated to contain
    well-formed ``(ins_idx, punct_del_idx, tokens)`` tuples rather than
    arbitrary objects.

    Raises :class:`ValueError` if the file contains an unexpected object
    array or fails structural validation.
    """
    if key in _OBJECT_ARRAY_FIELDS:
        # Punctuation is a legitimate object array of per-sample tuples.
        arr = np.load(path, allow_pickle=True)
        _validate_punctuation_array(arr)
        return arr

    # All other fields must be plain numeric arrays.
    try:
        arr = np.load(path, allow_pickle=False)
    except ValueError as exc:
        raise ValueError(
            f"Dataset field {key!r} at {path} contains an object array or "
            f"malformed data (allow_pickle=False rejected it). Only the "
            f"'punctuation' field may be an object array. "
            f"Error: {exc}"
        ) from exc

    # Validate dtype for known numeric fields.
    expected_kind = _NUMERIC_FIELD_DTYPES.get(key)
    if expected_kind is not None and not np.issubdtype(arr.dtype, expected_kind):
        raise ValueError(
            f"Dataset field {key!r} at {path} has dtype {arr.dtype}, "
            f"expected a {expected_kind.__name__} subtype."
        )
    return arr


def _validate_punctuation_array(arr: np.ndarray) -> None:
    """Validate that a punctuation object array contains well-formed records.

    Each element must be a 3-tuple of array-like values
    ``(ins_idx, punct_del_idx, tokens)``. This prevents an attacker from
    embedding arbitrary objects in a punctuation file.
    """
    if arr.dtype != object:
        return  # plain array, not object — safe
    if arr.ndim != 1:
        raise ValueError(
            f"Punctuation object array must be 1-D, got shape {arr.shape}"
        )
    for i, item in enumerate(arr[:3]):  # check first 3 for performance
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError(
                f"Punctuation record {i} is not a 3-tuple of "
                f"(ins_idx, punct_del_idx, tokens); got type {type(item).__name__}."
            )
        for j, part in enumerate(item):
            try:
                np.asarray(part)
            except Exception as exc:
                raise ValueError(
                    f"Punctuation record {i}, element {j} is not array-like: {exc}"
                ) from exc


def _validate_sample_cardinality(data: dict) -> None:
    """Validate that all non-None dataset fields have the same sample count.

    TRN-BL-001: checks that every loaded array's first dimension matches.
    Raises :class:`ValueError` naming the mismatched fields and counts so the
    operator can identify the corrupted dataset file.
    """
    counts: dict[str, int] = {}
    for key, val in data.items():
        if val is None:
            continue
        if not hasattr(val, "shape") or val.ndim < 1:
            raise ValueError(
                f"Dataset field {key!r} has invalid shape {getattr(val, 'shape', None)}; "
                f"expected at least 1-D array."
            )
        counts[key] = int(val.shape[0])

    if not counts:
        return  # nothing loaded

    expected = next(iter(counts.values()))
    mismatched = {k: v for k, v in counts.items() if v != expected}
    if mismatched:
        details = ", ".join(
            f"{k}={v}" for k, v in sorted(mismatched.items())
        )
        raise ValueError(
            f"Dataset sample-count mismatch: expected {expected} samples "
            f"(from {next(iter(counts))}), but fields disagree: {details}. "
            f"Check that all dataset .npy files have the same number of "
            f"samples along axis 0."
        )


def collate_fn(
    batch,
    phone_pad_token: int,
) -> Tuple[torch.Tensor, ...]:
    """Collate function for batching phoneme and audio data.

    Args:
        batch: List of tuples containing
            (phoneme_sequence, phoneme_embedding_index,
             audio_code, semantic_label, audio_label, spk_template).
        phone_pad_token: Padding token used for phoneme sequences.

    Returns:
        A tuple of batched tensors:
        (phoneme_sequences, phoneme_embedding_indices,
         audio_codes, semantic_labels, audio_labels, spk_templates).
    """
    (
        phoneme_sequences,
        phoneme_embedding_indices,
        audio_codes,
        semantic_labels,
        audio_labels,
        punct_del_indices,
        _spk_templates,
    ) = zip(*batch, strict=False)

    # Pad phoneme sequences
    phoneme_sequences = pad_sequence(
        [torch.tensor(seq) for seq in phoneme_sequences],
        batch_first=True,
        padding_value=phone_pad_token,
    )

    # Pad punctuation deletion indices
    punct_del_indices = pad_sequence(
        [torch.tensor(seq) for seq in punct_del_indices],
        batch_first=True,
        padding_value=-1,
    )

    # Convert to tensors
    phoneme_embedding_indices = torch.as_tensor(np.array(phoneme_embedding_indices))
    audio_codes = torch.as_tensor(np.array(audio_codes))
    semantic_labels = torch.as_tensor(np.array(semantic_labels))
    audio_labels = torch.as_tensor(np.array(audio_labels))

    # Handle optional speaker templates
    if _spk_templates[0] is None:
        spk_templates = None
    else:
        spk_templates = torch.as_tensor(np.array(_spk_templates))

    return (
        phoneme_sequences,
        phoneme_embedding_indices,
        audio_codes,
        semantic_labels,
        audio_labels,
        punct_del_indices,
        spk_templates,
    )


class TrainDataset(Dataset):
    """Custom training dataset for phoneme based TTS model."""

    def __init__(
        self,
        base_dir: Path,
        datasets: Dict[str, Dict[str, str]],
        phone_vocab_size: int,
        audio_vocab_size: int,
        audio_pad_size: int,
        num_codebooks: int,
        audio_delay_frames: int,
        dtype: str,
        audio_window_size: int,
        pad_len: int,
        semantic_label_pad: int,
        num_phones_per_frame: int,
        phoneme_index_map: Dict[str, int],
        cfg_prob: float,
        prompt_length_sec: List[int],
        mimi_tps: float,
    ):
        # Load data
        data = {}
        for name, dataset in datasets.items():
            for key, path in dataset.items():
                if path is None:
                    data[key] = None
                    continue

                val = _safe_load_array(base_dir / name / path, key)
                if key not in data:
                    data[key] = val
                else:
                    data[key] = np.concatenate((data[key], val), axis=0)

        # TRN-BL-001: validate per-field sample cardinality before use.
        # All non-None fields must have the same number of samples (axis 0).
        _validate_sample_cardinality(data)

        # Store loaded arrays as attributes
        for key, val in data.items():
            setattr(self, key, val)

        self.phone_bos_token = phone_vocab_size - 2  # <BOS>
        self.phone_eos_token = phone_vocab_size - 1  # <EOS>
        self.phone_unk_token = phone_vocab_size - 3  # <UNK>
        self.audio_pad_token = audio_vocab_size - 1  # <PAD>
        self.audio_unk_token = audio_vocab_size - 2  # <UNK>
        self.audio_pad_size = audio_pad_size
        self.num_codebooks = num_codebooks
        self.audio_delay_frames = audio_delay_frames
        self.dtype = dtype
        self.audio_window_size = audio_window_size
        self.pad_len = pad_len
        self.semantic_label_pad = semantic_label_pad
        self.phoneme_index_map = phoneme_index_map
        self.num_phones_per_frame = num_phones_per_frame
        self.cfg_prob = cfg_prob
        self.prompt_length_sec = prompt_length_sec
        self.mimi_tps = mimi_tps

    def __len__(self) -> int:
        return len(self.audio_codes)

    def _pad_audio(self, audio_code: np.ndarray) -> np.ndarray:
        """Apply padding and delay to audio codes."""

        padded_audio = np.zeros(
            (
                self.num_codebooks,
                audio_code.shape[1] + self.audio_delay_frames + self.pad_len,
            )
        ).astype(self.dtype)

        pad_semantic_code = [
            [self.audio_pad_token],
            audio_code[0, :],
            [self.audio_pad_token for _ in range(self.audio_delay_frames)],
        ]
        pad_semantic_code = np.concatenate(pad_semantic_code)

        pad_prefix = np.full(
            (self.num_codebooks - 1, self.audio_delay_frames + self.pad_len),
            fill_value=self.audio_pad_token,
        )
        pad_audio_code = np.concatenate([pad_prefix, audio_code[1:]], axis=1).astype(
            self.dtype
        )

        padded_audio[0, :] = pad_semantic_code
        padded_audio[1:, :] = pad_audio_code

        return padded_audio

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, ...]:
        """Preprocess single training sample."""

        audio_code = self.audio_codes[idx].astype(self.dtype)  # [num_cb, T]
        phoneme_embedding_index = self.phoneme_embedding_indices[idx].astype(
            self.dtype
        )  # [T, N]
        semantic_label_shift = self.semantic_label_shifts[idx].astype(self.dtype)  # [T]
        phoneme_sequence = self.phoneme_sequence_map[idx].astype(
            self.dtype
        )  # [num_phonemes]

        spk_template = None
        if self.spk_templates is not None:
            spk_template = self.spk_templates[idx]  # [spk_template_dim,]

        # Crop. TRN-BL-001: guard boundary cases.
        # When length == window there is exactly one valid start (0); when
        # length < window the sample is too short and must be rejected rather
        # than crash inside np.random.randint with an empty range.
        length = audio_code.shape[1]
        if length < self.audio_window_size:
            raise ValueError(
                f"audio sample {idx} length {length} < window "
                f"{self.audio_window_size}; cannot crop."
            )
        # randint high is exclusive; +1 includes the last valid start.
        start = np.random.randint(0, length - self.audio_window_size + 1)
        end = start + self.audio_window_size

        # Audio
        audio_code = audio_code[: self.num_codebooks, start:end]

        # Prompt text masking
        prompt_sec = np.random.randint(*self.prompt_length_sec)
        prompt_length = int(prompt_sec * self.mimi_tps)
        start += prompt_length

        # Phoneme embedding index
        phoneme_embedding_index = phoneme_embedding_index[start:end]
        min_idx = phoneme_embedding_index[0, 0]
        max_idx = max(phoneme_embedding_index[-1])
        phoneme_embedding_index -= min_idx - 1

        # Phoneme sequence
        phoneme_sequence = phoneme_sequence[min_idx : max_idx + 1]

        # Semantic label shift
        semantic_label_shift = semantic_label_shift[start:end]

        # Punctuation
        ins_idx, punct_del_idx, tokens = self.punctuation[idx]
        ins_idx = np.array(ins_idx).astype(self.dtype)
        punct_del_idx = np.array(punct_del_idx).astype(self.dtype)
        tokens = np.array(tokens).astype(self.dtype)

        mask = (ins_idx > min_idx) & (ins_idx <= max_idx + 1)
        ins_in_slice = ins_idx[mask] - min_idx
        phoneme_sequence = np.insert(phoneme_sequence, ins_in_slice, tokens[mask])
        punct_del_idx = (ins_in_slice + np.arange(mask.sum())).astype(
            self.dtype
        ) + 1  # <BOS>

        # Add prompt <UNK> phone tokens
        phoneme_sequence = np.concatenate(
            [
                np.full(
                    (prompt_length,),
                    self.phone_unk_token,
                    self.dtype,
                ),
                phoneme_sequence,
            ]
        )
        punct_del_idx += prompt_length

        prompt_phone_emb_idx = np.repeat(
            np.expand_dims(np.arange(1, prompt_length + 1, dtype=self.dtype), axis=1),
            self.num_phones_per_frame,
            axis=1,
        )
        phoneme_embedding_index = np.concatenate(
            [prompt_phone_emb_idx, phoneme_embedding_index + prompt_length]
        )

        if random.random() < self.cfg_prob:
            # TRN-BL-001: spk_template may be None when self.spk_templates is
            # None. CFG dropout requires a valid zero vector of the correct
            # dimension rather than np.zeros_like(None).
            if spk_template is None:
                raise ValueError(
                    "CFG speaker dropout requested but no speaker templates "
                    "are available (self.spk_templates is None)."
                )
            spk_template = np.zeros_like(spk_template)

        if random.random() < self.cfg_prob:
            audio_code[:, :prompt_length] = self.audio_unk_token  # <UNK>

        # Padding
        # Phoneme sequence
        phoneme_sequence = np.concatenate(
            [
                [self.phone_bos_token],  # <BOS>
                phoneme_sequence,
                [self.phone_eos_token],  # <EOS>
            ]
        ).astype(self.dtype)

        # Phoneme embedding index
        bos_tokens = [0] * self.num_phones_per_frame
        pad_tokens = [
            len(phoneme_sequence) - len(punct_del_idx) - 1
        ] * self.num_phones_per_frame

        phoneme_embedding_index = np.concatenate(
            [
                [bos_tokens],  # <BOS>
                phoneme_embedding_index,
                np.full(
                    (max(0, self.audio_delay_frames - 1), self.num_phones_per_frame),
                    pad_tokens,
                    self.dtype,
                ),  # <PAD> audio_delayed audio tokens
            ]
        )

        # Audio
        audio_code = self._pad_audio(audio_code)
        audio_label = audio_code[1:, 1:]

        # Semantic label shift
        semantic_label_shift[0] = self.phoneme_index_map[str(semantic_label_shift[0])]
        semantic_label_shift = np.concatenate(
            [
                semantic_label_shift,
                [
                    self.semantic_label_pad
                    for _ in range(max(self.audio_delay_frames, self.pad_len))
                ],
            ]
        ).astype(self.dtype)

        semantic_label_shift = np.concatenate(
            [
                np.full(
                    (prompt_length,),
                    self.semantic_label_pad,
                    self.dtype,
                ),
                semantic_label_shift,
            ]
        )

        # Update semantic label
        semantic_label = audio_code[0, 1:]
        semantic_label = (
            semantic_label_shift
            * (self.audio_pad_token + self.pad_len + self.audio_pad_size)
            + semantic_label
        )

        return (
            phoneme_sequence,
            phoneme_embedding_index,
            audio_code,
            semantic_label,
            audio_label,
            punct_del_idx,
            spk_template,
        )


from functools import partial

from torch.utils.data import DataLoader

# Hydra is only needed by the CLI entrypoint. Make the import lazy so the
# TrainDataset/collate_fn classes are importable without training deps
# installed (TRN-BL-002 test isolation). The decorator is applied in
# ``_hydra_main`` below so module import never requires hydra.
_hydra = None


def _get_hydra():
    global _hydra
    if _hydra is None:
        import hydra as _h

        _hydra = _h
    return _hydra


def main(cfg):
    train_dataset = TrainDataset(
        base_dir=Path(cfg.dataset_base_dir),
        phone_vocab_size=cfg.model.phone_vocab_size,
        audio_vocab_size=cfg.model.audio_vocab_size,
        num_codebooks=cfg.model.num_codebooks,
        audio_window_size=cfg.model.audio_window_size,
        audio_pad_size=cfg.model.audio_pad_size,
        **cfg.dataset,
    )

    collate_func = partial(collate_fn, phone_pad_token=cfg.model.phone_vocab_size - 1)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=collate_func,
        drop_last=True,
    )

    for batch in train_dataloader:
        print(batch)
        break


if __name__ == "__main__":
    _get_hydra().main(
        version_base=None, config_path="../configs", config_name="train.yaml"
    )(main)()
