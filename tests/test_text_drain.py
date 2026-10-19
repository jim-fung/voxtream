"""Unit tests for the streaming-text drain policy.

These lock in the contract that live (queue-backed) text sources only yield
chunks that are already buffered, while pure in-memory generators are
drained eagerly so the phone transformer runs once per burst.
"""

import itertools

import pytest


pytestmark = pytest.mark.unit

from voxtream.utils.generator.text import TEXT_NOT_READY, _collect_text_chunks


class FakeQueueIterator:
    """Simulates the server-side blocking queue iterator.

    ``__next__`` "blocks" (here: instant, but the drain policy must not call
    it more than once per collection round); ``next_nowait`` reports only
    what is buffered.
    """

    def __init__(self, buffered: list[str], eot: bool = False):
        self.buffered = list(buffered)
        self.eot = eot
        self.blocking_calls = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.blocking_calls += 1
        if self.buffered:
            return self.buffered.pop(0)
        if self.eot:
            raise StopIteration
        raise AssertionError("__next__ would block; must not be called")

    def next_nowait(self):
        if self.buffered:
            return self.buffered.pop(0)
        if self.eot:
            raise StopIteration
        return TEXT_NOT_READY


def test_plain_generator_is_drained_eagerly():
    chunks, exhausted = _collect_text_chunks(iter(["a ", "b ", "c "]))
    assert chunks == ["a ", "b ", "c "]
    assert exhausted is True


def test_plain_generator_none_means_not_ready():
    gen = itertools.chain(["a "], itertools.repeat(None))
    chunks, exhausted = _collect_text_chunks(gen)
    assert chunks == ["a "]
    assert exhausted is False


def test_empty_generator_is_exhausted():
    chunks, exhausted = _collect_text_chunks(iter([]))
    assert chunks == []
    assert exhausted is True


def test_queue_iterator_only_drains_buffered_chunks():
    it = FakeQueueIterator(buffered=["hello ", "world "])
    chunks, exhausted = _collect_text_chunks(it)
    assert chunks == ["hello ", "world "]
    assert exhausted is False
    # Exactly one blocking call: the mandatory first chunk.
    assert it.blocking_calls == 1


def test_queue_iterator_waits_for_first_chunk_only():
    it = FakeQueueIterator(buffered=["hello "])
    chunks, exhausted = _collect_text_chunks(it)
    assert chunks == ["hello "]
    assert exhausted is False


def test_queue_iterator_eot_after_buffered():
    it = FakeQueueIterator(buffered=["hello "], eot=True)
    chunks, exhausted = _collect_text_chunks(it)
    assert chunks == ["hello "]
    assert exhausted is True


def test_queue_iterator_immediate_eot():
    it = FakeQueueIterator(buffered=[], eot=True)
    chunks, exhausted = _collect_text_chunks(it)
    assert chunks == []
    assert exhausted is True


def test_drain_matches_sequential_single_chunk_consumption():
    """Draining N chunks must yield the same sequence as N separate calls."""
    source = ["one ", "two ", "three ", "four "]

    drained, _ = _collect_text_chunks(iter(source))

    sequential: list[str] = []
    gen = iter(source)
    for _ in source:
        chunks, exhausted = _collect_text_chunks(gen)
        sequential.extend(chunks)
        if exhausted:
            break

    assert drained == sequential == source
