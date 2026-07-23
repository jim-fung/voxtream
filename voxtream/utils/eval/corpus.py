"""Evaluation corpus loader for VoXtream Apple Silicon optimization.

The corpus is a fixed JSON manifest (``assets/eval/corpus.json``) that pins
speakers, texts, speaking rates and text modes. It is used to:

* Detect quality regressions across devices/backends (CPU vs MPS vs ANE).
* Produce golden tensors for bitwise comparison (see ``golden_subset``).
* Drive the canonical benchmark/baseline runner.

The manifest is intentionally versioned; changing any entry must bump
``version`` so downstream golden artifacts can be invalidated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from typing import Any, Iterator

_CORPUS_PATH = Path(__file__).resolve().parents[3] / "assets" / "eval" / "corpus.json"


@dataclass(frozen=True)
class Speaker:
    name: str
    prompt_audio: str
    language: str


@dataclass(frozen=True)
class EvalCase:
    id: str
    speaker: Speaker
    text: str
    text_mode: str
    speaking_rate: float | None

    @property
    def is_streaming(self) -> bool:
        return self.text_mode == "streaming"

    def speaking_rate_iterator(self) -> Iterator[float] | None:
        if self.speaking_rate is None:
            return None
        return repeat(self.speaking_rate)


@dataclass(frozen=True)
class Corpus:
    version: str
    speakers: dict[str, Speaker]
    texts: dict[str, str]
    cases: list[EvalCase]
    golden_subset: list[str]
    rate_levels: list[int]
    default_rate: float

    def golden_cases(self) -> list[EvalCase]:
        by_id = {c.id: c for c in self.cases}
        return [by_id[i] for i in self.golden_subset if i in by_id]


def load_corpus(path: Path | str | None = None) -> Corpus:
    path = Path(path) if path is not None else _CORPUS_PATH
    with open(path) as f:
        raw: dict[str, Any] = json.load(f)

    speakers = {
        name: Speaker(
            name=name,
            prompt_audio=info["prompt_audio"],
            language=info["language"],
        )
        for name, info in raw["speakers"].items()
    }

    texts = dict(raw["texts"])

    cases: list[EvalCase] = []
    for entry in raw["cases"]:
        speaker = speakers[entry["speaker"]]
        text_key = entry["text"]
        text = texts[text_key]
        cases.append(
            EvalCase(
                id=entry["id"],
                speaker=speaker,
                text=text,
                text_mode=entry["text_mode"],
                speaking_rate=entry.get("speaking_rate"),
            )
        )

    return Corpus(
        version=raw["version"],
        speakers=speakers,
        texts=texts,
        cases=cases,
        golden_subset=list(raw.get("golden_subset", [])),
        rate_levels=list(raw.get("rate_levels", [])),
        default_rate=float(raw.get("default_rate", 4.0)),
    )
