"""Tests for SEC-BL-002: server ingress limits, exposure guard, and redaction."""

from __future__ import annotations

import os
import time

import pytest


pytestmark = pytest.mark.server

from voxtream.server_limits import (
    ERROR_AT_CAPACITY,
    ERROR_INIT_TOO_LARGE,
    ERROR_INTERNAL,
    ERROR_PROMPT_TOO_LARGE,
    ERROR_RATE_LIMITED,
    ERROR_TEXT_TOO_LONG,
    ERROR_UNAVAILABLE,
    AdmissionController,
    IngressError,
    RateLimiter,
    ServerLimits,
    assert_loopback_ok,
    check_chunk_text,
    check_init_size,
    check_origin,
    check_prompt_duration,
    check_prompt_size,
    check_total_text,
    load_server_limits,
    new_request_id,
    public_error_payload,
)


def _limits(**kw) -> ServerLimits:
    base = dict(
        max_init_bytes=None,
        max_prompt_bytes=None,
        max_total_text_chars=None,
        max_chunk_text_chars=None,
        max_prompt_sec=None,
        idle_timeout_s=None,
        total_request_timeout_s=None,
        max_queue_frames=None,
        max_concurrent_requests=None,
        allow_non_loopback=False,
        allowed_origins=None,
        rate_limit_per_minute=None,
    )
    base.update(kw)
    return ServerLimits(**base)


def test_public_error_payload_omits_raw_exception_text():
    payload = public_error_payload(ERROR_INTERNAL, "req-123")
    assert payload["type"] == "error"
    assert payload["code"] == ERROR_INTERNAL
    assert payload["request_id"] == "req-123"
    # Generic message only; no traceback/path/internal detail.
    assert "internal" in payload["message"].lower()
    assert "{" not in payload["message"]
    assert ".py" not in payload["message"]


def test_public_error_payload_does_not_echo_detail():
    """The detail/exception text must never be serialized into the payload."""
    # An IngressError carries a server-side detail; only the code/id are public.
    err = IngressError(ERROR_INTERNAL, "secret filesystem path /etc/passwd")
    payload = public_error_payload(err.code, "req-1")
    assert err.detail not in payload["message"]
    assert "secret" not in payload["message"]
    assert "/etc/passwd" not in payload["message"]


def test_check_init_size_rejects_oversized_init():
    with pytest.raises(IngressError) as exc:
        check_init_size(2048, _limits(max_init_bytes=1024))
    assert exc.value.code == ERROR_INIT_TOO_LARGE


def test_check_init_size_passes_when_under_limit():
    check_init_size(100, _limits(max_init_bytes=1024))  # no raise


def test_check_prompt_size_rejects_oversized_prompt():
    with pytest.raises(IngressError) as exc:
        check_prompt_size(5000, _limits(max_prompt_bytes=1000))
    assert exc.value.code == ERROR_PROMPT_TOO_LARGE


def test_check_total_text_rejects_oversized_text():
    with pytest.raises(IngressError) as exc:
        check_total_text(2000, _limits(max_total_text_chars=1000))
    assert exc.value.code == ERROR_TEXT_TOO_LONG


def test_check_chunk_text_rejects_oversized_chunk():
    with pytest.raises(IngressError) as exc:
        check_chunk_text(500, _limits(max_chunk_text_chars=100))
    assert exc.value.code == ERROR_TEXT_TOO_LONG


def test_check_prompt_duration_rejects_overlong_prompt():
    with pytest.raises(IngressError):
        check_prompt_duration(30.0, _limits(max_prompt_sec=20))


def test_limits_not_enforced_when_none():
    # When a limit is None (not configured), nothing is rejected.
    check_init_size(10**12, _limits(max_init_bytes=None))
    check_prompt_size(10**12, _limits(max_prompt_bytes=None))
    check_total_text(10**9, _limits(max_total_text_chars=None))
    check_chunk_text(10**9, _limits(max_chunk_text_chars=None))
    check_prompt_duration(10**6, _limits(max_prompt_sec=None))


def test_loopback_guard_refuses_non_loopback_by_default():
    with pytest.raises(IngressError) as exc:
        assert_loopback_ok("0.0.0.0", _limits(allow_non_loopback=False))
    assert exc.value.code == ERROR_UNAVAILABLE


def test_loopback_guard_allows_loopback():
    for host in ("127.0.0.1", "::1", "localhost"):
        assert_loopback_ok(host, _limits(allow_non_loopback=False))


def test_loopback_guard_allows_non_loopback_when_acknowledged():
    # Does not raise when explicitly acknowledged.
    assert_loopback_ok("0.0.0.0", _limits(allow_non_loopback=True))


def test_load_server_limits_reads_env(monkeypatch):
    monkeypatch.setenv("VOXTREAM_SERVER_MAX_INIT_BYTES", "4096")
    monkeypatch.setenv("VOXTREAM_SERVER_MAX_PROMPT_BYTES", "8192")
    monkeypatch.setenv("VOXTREAM_SERVER_MAX_TOTAL_TEXT_CHARS", "500")
    monkeypatch.setenv("VOXTREAM_SERVER_ALLOW_NON_LOOPBACK", "1")
    limits = load_server_limits()
    assert limits.max_init_bytes == 4096
    assert limits.max_prompt_bytes == 8192
    assert limits.max_total_text_chars == 500
    assert limits.allow_non_loopback is True


def test_load_server_limits_defaults_when_unset(monkeypatch):
    for var in (
        "VOXTREAM_SERVER_MAX_INIT_BYTES",
        "VOXTREAM_SERVER_MAX_PROMPT_BYTES",
        "VOXTREAM_SERVER_ALLOW_NON_LOOPBACK",
    ):
        monkeypatch.delenv(var, raising=False)
    limits = load_server_limits()
    assert limits.max_init_bytes is None
    assert limits.allow_non_loopback is False


def test_load_server_limits_ignores_invalid_env(monkeypatch):
    monkeypatch.setenv("VOXTREAM_SERVER_MAX_INIT_BYTES", "not-a-number")
    limits = load_server_limits()
    assert limits.max_init_bytes is None


def test_new_request_id_is_unique():
    ids = {new_request_id() for _ in range(100)}
    assert len(ids) == 100


def test_auth_token_not_required_by_default(monkeypatch):
    """When no token is configured, auth is not enforced."""
    monkeypatch.delenv("VOXTREAM_SERVER_AUTH_TOKEN", raising=False)
    from voxtream.server_limits import check_auth, load_auth_token

    token = load_auth_token()
    assert token is None
    # check_auth with None token must never raise, regardless of request.
    class FakeWS:
        headers = {}
        query_params = {}

    check_auth(FakeWS(), token)


def test_auth_token_required_when_configured(monkeypatch):
    """When a token is configured, missing/mismatched tokens are rejected."""
    monkeypatch.setenv("VOXTREAM_SERVER_AUTH_TOKEN", "secret-token")
    from voxtream.server_limits import check_auth, load_auth_token

    token = load_auth_token()
    assert token == "secret-token"

    class FakeWSNoAuth:
        headers = {}
        query_params = {}

    with pytest.raises(IngressError):
        check_auth(FakeWSNoAuth(), token)

    class FakeWSWrongToken:
        headers = {"authorization": "Bearer wrong"}
        query_params = {}

    with pytest.raises(IngressError):
        check_auth(FakeWSWrongToken(), token)


def test_auth_token_accepted_via_header(monkeypatch):
    """A valid Bearer token header passes auth."""
    monkeypatch.setenv("VOXTREAM_SERVER_AUTH_TOKEN", "secret-token")
    from voxtream.server_limits import check_auth, load_auth_token

    token = load_auth_token()

    class FakeWSHeader:
        headers = {"authorization": "Bearer secret-token"}
        query_params = {}

    check_auth(FakeWSHeader(), token)  # must not raise


def test_auth_token_accepted_via_query(monkeypatch):
    """A valid ?token= query parameter passes auth."""
    monkeypatch.setenv("VOXTREAM_SERVER_AUTH_TOKEN", "secret-token")
    from voxtream.server_limits import check_auth, load_auth_token

    token = load_auth_token()

    class FakeWSQuery:
        headers = {}
        query_params = {"token": "secret-token"}

    check_auth(FakeWSQuery(), token)  # must not raise


def test_server_synthesis_uses_public_error_codes():
    """The WebSocket handler must not send raw exception text."""
    import inspect

    from voxtream.server import synthesis

    src = inspect.getsource(synthesis)
    # Stable public error payloads replace raw {"message": str(e)}.
    assert "public_error_payload" in src
    assert 'json.dumps({"type": "error", "message": err})' not in src
    assert 'json.dumps({"type": "error", "message": str(e)})' not in src


def test_server_main_refuses_non_loopback_without_opt_in():
    """main() must guard non-loopback binding before uvicorn.run."""
    import inspect

    from voxtream.server import main

    src = inspect.getsource(main)
    assert "assert_loopback_ok" in src


# --- Origin policy tests (SEC-BL-002) ---


def test_origin_allowed_when_no_policy_configured():
    """When allowed_origins is None, any origin passes."""
    limits = _limits(allowed_origins=None)
    check_origin("https://evil.example.com", limits)  # no raise
    check_origin(None, limits)  # no raise


def test_origin_allowed_when_in_allowlist():
    limits = _limits(allowed_origins={"https://app.example.com"})
    check_origin("https://app.example.com", limits)  # no raise


def test_origin_rejected_when_not_in_allowlist():
    limits = _limits(allowed_origins={"https://app.example.com"})
    with pytest.raises(IngressError, match="not in allowed origins"):
        check_origin("https://evil.example.com", limits)


def test_origin_rejected_when_missing_with_policy_active():
    """A missing Origin header must be rejected when a policy is active."""
    limits = _limits(allowed_origins={"https://app.example.com"})
    with pytest.raises(IngressError, match="Origin header required"):
        check_origin(None, limits)


def test_origin_policy_loaded_from_env(monkeypatch):
    monkeypatch.setenv("VOXTREAM_SERVER_ALLOWED_ORIGINS", "https://a.com,https://b.com")
    limits = load_server_limits()
    assert limits.allowed_origins == {"https://a.com", "https://b.com"}


def test_origin_policy_unset_defaults_to_none(monkeypatch):
    monkeypatch.delenv("VOXTREAM_SERVER_ALLOWED_ORIGINS", raising=False)
    limits = load_server_limits()
    assert limits.allowed_origins is None


# --- Rate limiter tests (SEC-BL-002) ---


def test_rate_limiter_disabled_when_not_configured():
    rl = RateLimiter(rate_limit_per_minute=None)
    assert not rl.enabled
    # check() is a no-op when disabled.
    rl.check("1.2.3.4")  # no raise


def test_rate_limiter_allows_under_limit():
    rl = RateLimiter(rate_limit_per_minute=10)
    assert rl.enabled
    # Use a fixed time to avoid flakiness.
    base = 1000.0
    for i in range(10):
        rl.check("1.2.3.4", now=base)  # all 10 allowed within capacity


def test_rate_limiter_rejects_over_limit():
    rl = RateLimiter(rate_limit_per_minute=3)
    base = 2000.0
    for _ in range(3):
        rl.check("1.2.3.4", now=base)
    with pytest.raises(IngressError, match="Rate limit exceeded"):
        rl.check("1.2.3.4", now=base)


def test_rate_limiter_refills_over_time():
    """Tokens refill at rate_limit_per_minute / 60 per second."""
    rl = RateLimiter(rate_limit_per_minute=60)  # 1 token/sec
    base = 3000.0
    # Exhaust all 60 tokens.
    for _ in range(60):
        rl.check("1.2.3.4", now=base)
    with pytest.raises(IngressError):
        rl.check("1.2.3.4", now=base)
    # After 2 seconds, 2 tokens refilled.
    rl.check("1.2.3.4", now=base + 2.0)
    rl.check("1.2.3.4", now=base + 2.0)
    with pytest.raises(IngressError):
        rl.check("1.2.3.4", now=base + 2.0)


def test_rate_limiter_tracks_per_ip_independently():
    rl = RateLimiter(rate_limit_per_minute=2)
    base = 4000.0
    # IP A exhausts its bucket.
    rl.check("10.0.0.1", now=base)
    rl.check("10.0.0.1", now=base)
    with pytest.raises(IngressError):
        rl.check("10.0.0.1", now=base)
    # IP B still has its full allowance.
    rl.check("10.0.0.2", now=base)
    rl.check("10.0.0.2", now=base)


def test_rate_limiter_stats_tracked():
    rl = RateLimiter(rate_limit_per_minute=2)
    base = 5000.0
    rl.check("1.2.3.4", now=base)
    rl.check("1.2.3.4", now=base)
    try:
        rl.check("1.2.3.4", now=base)
    except IngressError:
        pass
    stats = rl.stats()
    assert stats["total_allowed"] == 2
    assert stats["total_rejected"] == 1
    assert stats["tracked_ips"] == 1


def test_rate_limit_loaded_from_env(monkeypatch):
    monkeypatch.setenv("VOXTREAM_SERVER_RATE_LIMIT_PER_MINUTE", "30")
    limits = load_server_limits()
    assert limits.rate_limit_per_minute == 30


def test_rate_limit_unset_defaults_to_none(monkeypatch):
    monkeypatch.delenv("VOXTREAM_SERVER_RATE_LIMIT_PER_MINUTE", raising=False)
    limits = load_server_limits()
    assert limits.rate_limit_per_minute is None


def test_server_synthesis_checks_origin_and_rate():
    """The WebSocket handler must check origin and rate-limit before accept."""
    import inspect

    from voxtream.server import synthesis

    src = inspect.getsource(synthesis)
    assert "check_origin" in src
    assert "rate_limiter" in src


# --- Admission control tests (OPS-BL-001) ---


def test_admission_disabled_when_not_configured():
    """When max_concurrent is None, admission control is a no-op."""
    ac = AdmissionController(max_concurrent=None)
    assert not ac.enabled
    ac.try_acquire()  # no raise
    ac.promote_to_active()  # no-op
    ac.release()  # no-op


def test_admission_allows_under_limit():
    """Connections under the limit are admitted."""
    ac = AdmissionController(max_concurrent=3)
    assert ac.enabled
    ac.try_acquire()
    ac.try_acquire()
    ac.try_acquire()
    stats = ac.stats()
    assert stats["total_admitted"] == 3
    assert stats["total_rejected"] == 0


def test_admission_rejects_over_limit():
    """The (N+1)th connection is rejected with ERROR_AT_CAPACITY."""
    ac = AdmissionController(max_concurrent=2)
    ac.try_acquire()
    ac.try_acquire()
    with pytest.raises(IngressError, match="at capacity"):
        ac.try_acquire()
    stats = ac.stats()
    assert stats["total_rejected"] == 1


def test_admission_release_allows_new_connection():
    """After releasing a slot, a new connection can be admitted."""
    ac = AdmissionController(max_concurrent=1)
    ac.try_acquire()
    with pytest.raises(IngressError):
        ac.try_acquire()
    ac.release()
    ac.try_acquire()  # now succeeds


def test_admission_promote_demote_tracks_active_and_waiting():
    """Promoting moves a slot from waiting to active; demoting reverses."""
    ac = AdmissionController(max_concurrent=3)
    ac.try_acquire()
    ac.try_acquire()
    stats = ac.stats()
    assert stats["waiting"] == 2
    assert stats["active"] == 0
    ac.promote_to_active()
    stats = ac.stats()
    assert stats["active"] == 1
    assert stats["waiting"] == 1
    ac.demote_to_waiting()
    stats = ac.stats()
    assert stats["active"] == 0
    assert stats["waiting"] == 2


def test_admission_release_from_active():
    """Release from active state decrements active, not waiting."""
    ac = AdmissionController(max_concurrent=2)
    ac.try_acquire()
    ac.promote_to_active()
    assert ac.stats()["active"] == 1
    ac.release()
    assert ac.stats()["active"] == 0
    assert ac.stats()["waiting"] == 0


def test_admission_stats_track_totals():
    """Stats track total_admitted and total_rejected cumulatively."""
    ac = AdmissionController(max_concurrent=1)
    ac.try_acquire()
    try:
        ac.try_acquire()
    except IngressError:
        pass
    ac.release()
    ac.try_acquire()
    stats = ac.stats()
    assert stats["total_admitted"] == 2
    assert stats["total_rejected"] == 1


def test_admission_thread_safe():
    """Concurrent acquire/release must not corrupt counters."""
    import threading

    ac = AdmissionController(max_concurrent=10)
    errors = []

    def worker():
        try:
            for _ in range(50):
                ac.try_acquire()
                ac.promote_to_active()
                ac.demote_to_waiting()
                ac.release()
        except IngressError:
            pass  # expected when at capacity
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    # All workers finished; no slots should be held.
    stats = ac.stats()
    assert stats["active"] + stats["waiting"] == 0


def test_server_synthesis_uses_admission_control():
    """The WebSocket handler must check admission control."""
    import inspect

    from voxtream.server import synthesis

    src = inspect.getsource(synthesis)
    assert "admission" in src
    assert "try_acquire" in src
    assert "capacity" in src.lower()


def test_admission_max_concurrent_loaded_from_env(monkeypatch):
    monkeypatch.setenv("VOXTREAM_SERVER_MAX_CONCURRENT_REQUESTS", "5")
    limits = load_server_limits()
    assert limits.max_concurrent_requests == 5


def test_public_error_payload_includes_at_capacity_code():
    payload = public_error_payload(ERROR_AT_CAPACITY, "req-1")
    assert payload["code"] == "at_capacity"
    assert "capacity" in payload["message"].lower()
