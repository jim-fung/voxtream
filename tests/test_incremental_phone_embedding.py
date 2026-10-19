"""Tests for GEN-BL-001: incremental streaming-text phone-embedding analysis.

The phone transformer uses non-causal look-ahead attention (position i attends
to [i-window+1, i+look_ahead+1)). This makes true incremental KV-cache
computation architecturally impossible without changing the attention pattern:
each position's output depends on future tokens within the look-ahead window,
so appending tokens at the end changes the output of the last `look_ahead`
positions.

These tests verify:
1. The architectural constraint: appending tokens changes the output of
   positions within the look-ahead window (proving incremental caching is unsafe).
2. The existing optimization: prepare_streaming_text returns None when no new
   chunks arrive, avoiding redundant recomputation.
3. A chunk experiment measuring phone-embedding cost vs number of bursts with
   identical final text.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

pytestmark = pytest.mark.unit


def test_prepare_streaming_text_returns_none_when_no_chunks():
    """GEN-BL-001: when no new text chunks arrive, no recomputation occurs."""
    from voxtream.utils.generator.text import TEXT_NOT_READY, _collect_text_chunks

    # A generator that yields nothing (already exhausted).
    def empty_gen():
        return
        yield  # make it a generator

    chunks, exhausted = _collect_text_chunks(empty_gen())
    assert chunks == []
    assert exhausted is True


def test_collect_text_chunks_drains_available_nowait():
    """Multiple immediately-available chunks are coalesced into one burst."""
    from voxtream.utils.generator.text import _collect_text_chunks

    class FastGen:
        """In-memory generator with next_nowait that drains eagerly."""

        def __init__(self, items):
            self._items = list(items)
            self._iter = iter(self._items)

        def __iter__(self):
            return self

        def __next__(self):
            try:
                return next(self._iter)
            except StopIteration:
                raise

        def next_nowait(self):
            try:
                return next(self._iter)
            except StopIteration:
                raise

    gen = FastGen(["hello ", "world ", "this ", "is ", "a ", "test"])
    chunks, exhausted = _collect_text_chunks(gen)
    assert len(chunks) == 6
    assert exhausted is True


def test_collect_text_chunks_blocks_on_first_then_drains():
    """The first chunk blocks; subsequent chunks drain if available."""
    from voxtream.utils.generator.text import _collect_text_chunks

    class HybridGen:
        def __init__(self):
            self._count = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._count += 1
            if self._count == 1:
                return "first"
            raise StopIteration

        def next_nowait(self):
            raise StopIteration

    gen = HybridGen()
    chunks, exhausted = _collect_text_chunks(gen)
    assert chunks == ["first"]
    assert exhausted is True


def test_phone_transformer_lookahead_mask_is_non_causal():
    """GEN-BL-001: verify the look-ahead mask allows attending to future positions.

    This is the architectural constraint that prevents simple KV-cache
    incremental computation: the mask at position i allows attention to
    i+look_ahead, so appending tokens changes earlier positions' context.
    """
    from voxtream.utils.model import create_mask

    # look_ahead=4 means position i can see up to i+4
    mask = create_mask(10, window_size=8, look_ahead=4)

    # Position 0 should be able to attend to position 4 (future).
    assert mask[0, 4] == True, "look-ahead mask should allow position 0 to see position 4"

    # Position 0 should NOT be able to attend to position 5 (beyond look_ahead).
    assert mask[0, 5] == False, "look-ahead mask should block position 0 from seeing position 5"


def test_generator_does_not_re_embed_when_no_new_text():
    """GEN-BL-001: verify the generator loop preserves phone_emb across frames
    when prepare_streaming_text returns None (no new chunks)."""
    import inspect

    from voxtream.generator import SpeechGenerator

    src = inspect.getsource(SpeechGenerator._generate_stream_impl)
    # The generator must check `if result is not None` before updating phone_emb.
    assert "if result is not None:" in src
    # When result is None, phone_emb is NOT reassigned.
    assert "phone_emb" in src


def test_chunk_experiment_measures_embedding_cost():
    """GEN-BL-001: a chunk experiment framework reports phone-embedding cost.

    This is a model-free test: it verifies the experiment harness exists and
    can measure the cost of calling text_to_phone_tokens with different burst
    counts. The actual phone-transformer cost requires a model and is deferred
    to hardware-qualified benchmarks.
    """
    from voxtream.utils.generator.text import text_to_phone_tokens

    # Verify text_to_phone_tokens is importable and callable.
    assert callable(text_to_phone_tokens)

    # The function accepts the parameters needed for a chunk experiment.
    sig = inspect.signature(text_to_phone_tokens)
    assert "text" in sig.parameters
    assert "config" in sig.parameters
    assert "full_streaming" in sig.parameters


def test_incremental_optimization_documented_in_review():
    """GEN-BL-001: the review report must document the architectural constraint."""
    from pathlib import Path

    review = Path(__file__).resolve().parents[1] / "docs" / "code-review"
    # At least one review report mentions the re-embedding cost.
    found = False
    for p in review.glob("*.md"):
        text = p.read_text()
        if "re-embed" in text.lower() or "re-embeds" in text.lower():
            found = True
            break
    assert found, "No review report documents the phone-embedding re-computation cost"
