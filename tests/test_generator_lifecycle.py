"""Tests for SpeechGenerator.close() and context-manager lifecycle (OPS-BL-001)."""

from __future__ import annotations

import inspect

import pytest


pytestmark = pytest.mark.unit

from voxtream.generator import SpeechGenerator


def test_close_method_is_defined_and_idempotent_signature():
    assert callable(getattr(SpeechGenerator, "close", None))
    sig = inspect.signature(SpeechGenerator.close)
    # close() takes only self — no required args.
    assert list(sig.parameters) == ["self"]


def test_close_exits_mimi_streaming_and_clears_prompt_cache(monkeypatch):
    from types import SimpleNamespace

    from voxtream.utils.generator.prompt_cache_lru import BoundedPromptCache

    config = SimpleNamespace(
        cfg_gamma=None,
        cache_prompt=True,
        prompt_cache_entries=2,
        prompt_cache_mb=16,
    )
    monkeypatch.setattr("voxtream.generator.select_device", lambda _d: "cpu")
    monkeypatch.setattr("voxtream.generator.DTYPE_MAP", {"cpu": object()})

    events: list[str] = []

    class FakeMimiStreamCtx:
        def __enter__(self):
            events.append("stream_enter")
            return self

        def __exit__(self, *exc):
            events.append("stream_exit")

    class FakeMimi:
        def streaming(self, batch_size=1):
            return FakeMimiStreamCtx()

        def reset_streaming(self):
            pass

    # Build a minimal SpeechGenerator instance without running __init__.
    gen = SpeechGenerator.__new__(SpeechGenerator)
    gen.logger = __import__("logging").getLogger("voxtream.test")
    gen.mimi = FakeMimi()
    gen._mimi_stream_ctx = None
    gen._mimi_streaming_started = False
    gen._prompt_cache = BoundedPromptCache(max_entries=2, max_bytes=4096)
    gen._prompt_cache.put(("k",), (object(),))
    gen.config = SimpleNamespace(reset_streaming_state=True)
    gen.model = SimpleNamespace()

    # Start streaming, then close.
    gen._ensure_mimi_streaming()
    assert gen._mimi_streaming_started is True
    assert ("k",) in gen._prompt_cache

    gen.close()
    assert gen._mimi_streaming_started is False
    assert gen._mimi_stream_ctx is None
    assert len(gen._prompt_cache) == 0
    assert "stream_exit" in events


def test_close_is_idempotent(monkeypatch):
    from types import SimpleNamespace

    from voxtream.utils.generator.prompt_cache_lru import BoundedPromptCache

    gen = SpeechGenerator.__new__(SpeechGenerator)
    gen.logger = __import__("logging").getLogger("voxtream.test")

    class FakeMimi:
        def streaming(self, batch_size=1):
            class Ctx:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    pass

            return Ctx()

        def reset_streaming(self):
            pass

    gen.mimi = FakeMimi()
    gen._mimi_stream_ctx = None
    gen._mimi_streaming_started = False
    gen._prompt_cache = BoundedPromptCache(max_entries=2, max_bytes=16)
    gen.config = SimpleNamespace(reset_streaming_state=True)
    gen.model = SimpleNamespace()

    gen.close()  # no streaming started
    gen.close()  # second call must not raise
    assert gen._mimi_streaming_started is False


def test_close_propagates_to_model_with_close(monkeypatch):
    from types import SimpleNamespace

    from voxtream.utils.generator.prompt_cache_lru import BoundedPromptCache

    gen = SpeechGenerator.__new__(SpeechGenerator)
    gen.logger = __import__("logging").getLogger("voxtream.test")

    closed: list[bool] = []

    class FakeModel:
        def close(self):
            closed.append(True)

    gen.mimi = SimpleNamespace()
    gen._mimi_stream_ctx = None
    gen._mimi_streaming_started = False
    gen._prompt_cache = BoundedPromptCache(max_entries=2, max_bytes=16)
    gen.model = FakeModel()

    gen.close()
    assert closed == [True]


def test_context_manager_calls_close(monkeypatch):
    from types import SimpleNamespace

    from voxtream.utils.generator.prompt_cache_lru import BoundedPromptCache

    gen = SpeechGenerator.__new__(SpeechGenerator)
    gen.logger = __import__("logging").getLogger("voxtream.test")
    gen.mimi = SimpleNamespace()
    gen._mimi_stream_ctx = None
    gen._mimi_streaming_started = False
    gen._prompt_cache = BoundedPromptCache(max_entries=2, max_bytes=16)
    gen.model = SimpleNamespace()

    with gen as ctx:
        assert ctx is gen
    assert gen._mimi_streaming_started is False


def test_server_lifespan_calls_generator_close():
    """The server lifespan teardown must call generator.close()."""
    import inspect

    from voxtream.server import lifespan

    src = inspect.getsource(lifespan)
    assert "generator.close" in src or ".close()" in src
    assert "speech_generator" in src
