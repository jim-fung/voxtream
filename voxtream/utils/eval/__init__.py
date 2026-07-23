"""Evaluation utilities: corpus loading, deterministic mode, golden tensors."""

from voxtream.utils.eval.corpus import Corpus, EvalCase, Speaker, load_corpus
from voxtream.utils.eval.golden import (
    CapturedTensor,
    GoldenCapture,
    compare_golden,
)

__all__ = [
    "Corpus",
    "EvalCase",
    "Speaker",
    "load_corpus",
    "CapturedTensor",
    "GoldenCapture",
    "compare_golden",
]
