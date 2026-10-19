"""Deployment-configured ingress limits and redacting error helpers.

SEC-BL-002. The WebSocket server reads a :class:`ServerLimits` instance from
environment variables at startup. Every limit is named, has a stable rejection
code, and is enforced before resource-intensive work begins. Internal
exceptions are translated to stable public error codes; raw exception text is
never sent to clients.

All limits are deployment-specific. There are no hardcoded universal defaults
that pretend to be safe for every deployment; operators must explicitly
configure the values appropriate to their environment.
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass

log = logging.getLogger("voxtream.server")


# Stable, documented public error codes. The ``message`` sent to the client is
# generic; the correlated ``request_id`` lets operators find the real exception
# in server logs.
ERROR_PROTOCOL = "protocol_error"
ERROR_INVALID_INIT = "invalid_init"
ERROR_INVALID_PROMPT = "invalid_prompt"
ERROR_TEXT_TOO_LONG = "text_too_long"
ERROR_INIT_TOO_LARGE = "init_too_large"
ERROR_PROMPT_TOO_LARGE = "prompt_too_large"
ERROR_PROMPT_TOO_LONG = "prompt_too_long"
ERROR_RATE_LIMITED = "rate_limited"
ERROR_TIMEOUT = "request_timeout"
ERROR_AT_CAPACITY = "at_capacity"
ERROR_INTERNAL = "internal_error"
ERROR_UNAVAILABLE = "unavailable"


@dataclass
class ServerLimits:
    """Deployment-specific ingress/rate/deadline limits.

    Every field is a configured value with a stable rejection code. A value of
    ``None`` means "not enforced"; that must be an explicit deployment choice.
    """

    # Bytes
    max_init_bytes: int | None
    max_prompt_bytes: int | None
    # Characters
    max_total_text_chars: int | None
    max_chunk_text_chars: int | None
    # Seconds
    max_prompt_sec: int | None
    idle_timeout_s: int | None
    total_request_timeout_s: int | None
    # Counts
    max_queue_frames: int | None
    max_concurrent_requests: int | None
    # Whether non-loopback binding is explicitly acknowledged as insecure.
    allow_non_loopback: bool
    # Origin policy (SEC-BL-002): comma-separated allowed origins from env.
    allowed_origins: set[str] | None = None
    # Rate limiting (SEC-BL-002): max requests per window per IP.
    rate_limit_per_minute: int | None = None

    def describe(self) -> dict[str, object]:
        """Return the effective limit set for startup logging (no secrets)."""
        return {
            "max_init_bytes": self.max_init_bytes,
            "max_prompt_bytes": self.max_prompt_bytes,
            "max_total_text_chars": self.max_total_text_chars,
            "max_chunk_text_chars": self.max_chunk_text_chars,
            "max_prompt_sec": self.max_prompt_sec,
            "idle_timeout_s": self.idle_timeout_s,
            "total_request_timeout_s": self.total_request_timeout_s,
            "max_queue_frames": self.max_queue_frames,
            "max_concurrent_requests": self.max_concurrent_requests,
            "allow_non_loopback": self.allow_non_loopback,
            "allowed_origins": sorted(self.allowed_origins)
            if self.allowed_origins
            else None,
            "rate_limit_per_minute": self.rate_limit_per_minute,
        }


class IngressError(Exception):
    """Raised when a request violates a configured limit.

    ``code`` is the stable public error code; ``detail`` is logged server-side
    only and never sent to the client.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def load_server_limits() -> ServerLimits:
    """Load limits from the VOXTREAM_SERVER_* environment variables.

    Unset values are not enforced (None) so existing deployments are not
    broken by default; operators must explicitly configure limits appropriate
    to their environment. Non-loopback binding requires explicit opt-in.
    """

    def _env_int(name: str) -> int | None:
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return None
        try:
            value = int(raw)
        except ValueError:
            log.warning("Invalid %s=%r; ignoring limit", name, raw)
            return None
        if value <= 0:
            return None
        return value

    def _env_bool(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        return raw.strip().lower() in {"1", "true", "yes", "on"}

    def _env_str(name: str) -> str | None:
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            return None
        return raw.strip()

    def _env_origins(name: str) -> set[str] | None:
        raw = _env_str(name)
        if raw is None:
            return None
        origins = {o.strip() for o in raw.split(",") if o.strip()}
        return origins or None

    return ServerLimits(
        max_init_bytes=_env_int("VOXTREAM_SERVER_MAX_INIT_BYTES"),
        max_prompt_bytes=_env_int("VOXTREAM_SERVER_MAX_PROMPT_BYTES"),
        max_total_text_chars=_env_int("VOXTREAM_SERVER_MAX_TOTAL_TEXT_CHARS"),
        max_chunk_text_chars=_env_int("VOXTREAM_SERVER_MAX_CHUNK_TEXT_CHARS"),
        max_prompt_sec=_env_int("VOXTREAM_SERVER_MAX_PROMPT_SEC"),
        idle_timeout_s=_env_int("VOXTREAM_SERVER_IDLE_TIMEOUT_S"),
        total_request_timeout_s=_env_int("VOXTREAM_SERVER_TOTAL_TIMEOUT_S"),
        max_queue_frames=_env_int("VOXTREAM_SERVER_MAX_QUEUE_FRAMES"),
        max_concurrent_requests=_env_int("VOXTREAM_SERVER_MAX_CONCURRENT_REQUESTS"),
        allow_non_loopback=_env_bool("VOXTREAM_SERVER_ALLOW_NON_LOOPBACK", False),
        allowed_origins=_env_origins("VOXTREAM_SERVER_ALLOWED_ORIGINS"),
        rate_limit_per_minute=_env_int("VOXTREAM_SERVER_RATE_LIMIT_PER_MINUTE"),
    )


def new_request_id() -> str:
    """Generate a per-request correlation id for log/client matching."""
    return uuid.uuid4().hex


def public_error_payload(
    code: str, request_id: str, *, message: str | None = None
) -> dict[str, str]:
    """Build a client-safe error payload with a stable code and request id.

    Never include raw exception text, filesystem paths, model details, or
    internal state. Generic messages map each code to human-readable guidance.
    """
    messages = {
        ERROR_PROTOCOL: "Malformed or out-of-order protocol message.",
        ERROR_INVALID_INIT: "The init message was missing required fields or invalid.",
        ERROR_INVALID_PROMPT: "The prompt audio was invalid or could not be read.",
        ERROR_TEXT_TOO_LONG: "The provided text exceeds the configured length limit.",
        ERROR_INIT_TOO_LARGE: "The init message exceeds the configured size limit.",
        ERROR_PROMPT_TOO_LARGE: "The prompt audio exceeds the configured size limit.",
        ERROR_PROMPT_TOO_LONG: "The prompt audio exceeds the configured duration limit.",
        ERROR_RATE_LIMITED: "Too many requests; please retry later.",
        ERROR_TIMEOUT: "The request exceeded the configured time limit.",
        ERROR_AT_CAPACITY: "Server at capacity; too many concurrent requests.",
        ERROR_INTERNAL: "An internal error occurred.",
        ERROR_UNAVAILABLE: "The service is unavailable; try again later.",
    }
    return {
        "type": "error",
        "code": code,
        "request_id": request_id,
        "message": message or messages.get(code, "Request rejected."),
    }


def assert_loopback_ok(host: str, limits: ServerLimits) -> None:
    """Refuse non-loopback binding unless explicitly acknowledged.

    The default loopback posture is a first-line control; exposing voice
    cloning without explicit acknowledgment is unsafe.
    """
    if not host:
        return
    loopback = {"127.0.0.1", "::1", "localhost", "0.0.0.0"}
    # 0.0.0.0 is ambiguous; treat as non-loopback unless acknowledged.
    strictly_loopback = host in {"127.0.0.1", "::1", "localhost"}
    if not strictly_loopback and not limits.allow_non_loopback:
        raise IngressError(
            ERROR_UNAVAILABLE,
            (
                f"Refusing to bind non-loopback host {host!r} without "
                "VOXTREAM_SERVER_ALLOW_NON_LOOPBACK=1. Exposing voice cloning "
                "requires an authenticated/TLS reverse proxy or explicit opt-in. "
                "Set VOXTREAM_SERVER_AUTH_TOKEN to require a bearer token, or "
                "front the service with an authenticating reverse proxy."
            ),
        )


def load_auth_token() -> str | None:
    """Load the optional bearer auth token from the environment.

    When ``VOXTREAM_SERVER_AUTH_TOKEN`` is set, every WebSocket connection must
    include it as a ``token`` query parameter or ``Authorization`` header.
    When unset, authentication is not enforced (loopback-only deployments).
    SEC-BL-002.
    """
    return os.environ.get("VOXTREAM_SERVER_AUTH_TOKEN") or None


def check_auth(ws: WebSocket, auth_token: str | None) -> None:
    """Verify the request's auth token if one is configured.

    Checks ``Authorization: Bearer <token>`` header first, then ``?token=``
    query parameter. Raises :class:`IngressError` if a token is configured but
    missing or mismatched.
    """
    if auth_token is None:
        return  # auth not enforced

    # Header: Authorization: Bearer <token>
    header = ws.headers.get("authorization", "")
    if header.startswith("Bearer "):
        provided = header[len("Bearer ") :]
        if _consttime_eq(provided, auth_token):
            return

    # Query parameter: ?token=<token>
    provided = ws.query_params.get("token")
    if provided is not None and _consttime_eq(provided, auth_token):
        return

    raise IngressError(
        ERROR_UNAVAILABLE,
        "Authentication required: set VOXTREAM_SERVER_AUTH_TOKEN on the server "
        "and provide it as a Bearer token or ?token= query parameter.",
    )


def _consttime_eq(a: str, b: str) -> bool:
    """Constant-time string comparison to avoid timing side-channels."""
    import hmac

    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def check_init_size(n_bytes: int, limits: ServerLimits) -> None:
    if limits.max_init_bytes is not None and n_bytes > limits.max_init_bytes:
        raise IngressError(
            ERROR_INIT_TOO_LARGE,
            f"init message {n_bytes} bytes > limit {limits.max_init_bytes}",
        )


def check_prompt_size(n_bytes: int, limits: ServerLimits) -> None:
    if limits.max_prompt_bytes is not None and n_bytes > limits.max_prompt_bytes:
        raise IngressError(
            ERROR_PROMPT_TOO_LARGE,
            f"decoded prompt {n_bytes} bytes > limit {limits.max_prompt_bytes}",
        )


def check_prompt_duration(duration_sec: float, limits: ServerLimits) -> None:
    if limits.max_prompt_sec is not None and duration_sec > limits.max_prompt_sec:
        raise IngressError(
            ERROR_PROMPT_TOO_LONG,
            f"prompt duration {duration_sec:.1f}s > limit {limits.max_prompt_sec}s",
        )


def check_total_text(n_chars: int, limits: ServerLimits) -> None:
    if limits.max_total_text_chars is not None and n_chars > limits.max_total_text_chars:
        raise IngressError(
            ERROR_TEXT_TOO_LONG,
            f"total text {n_chars} chars > limit {limits.max_total_text_chars}",
        )


def check_chunk_text(n_chars: int, limits: ServerLimits) -> None:
    if limits.max_chunk_text_chars is not None and n_chars > limits.max_chunk_text_chars:
        raise IngressError(
            ERROR_TEXT_TOO_LONG,
            f"chunk {n_chars} chars > limit {limits.max_chunk_text_chars}",
        )


# --- Origin policy (SEC-BL-002) ---


def check_origin(origin: str | None, limits: ServerLimits) -> None:
    """Verify the request Origin header against the configured allowlist.

    When ``allowed_origins`` is None (unset), origin checking is not enforced.
    Browser WebSocket connections always send an Origin header; non-browser
    clients may omit it. Missing origins are rejected when a policy is active
    to prevent bypass via header omission.
    """
    if limits.allowed_origins is None:
        return  # no origin policy configured

    if not origin:
        raise IngressError(
            ERROR_RATE_LIMITED,
            "Origin header required but missing; configured origin policy "
            f"allows {sorted(limits.allowed_origins)}.",
        )

    if origin not in limits.allowed_origins:
        raise IngressError(
            ERROR_RATE_LIMITED,
            f"Origin {origin!r} not in allowed origins "
            f"{sorted(limits.allowed_origins)}.",
        )


# --- Per-IP token-bucket rate limiter (SEC-BL-002) ---


@dataclass
class _TokenBucket:
    """A simple token bucket for one client."""

    capacity: float
    refill_per_sec: float
    tokens: float = 0.0
    last_refill: float = 0.0


class RateLimiter:
    """Per-IP token-bucket rate limiter.

    Thread-safe. When ``rate_limit_per_minute`` is configured, each client IP
    gets a bucket refilled at ``rate_limit_per_minute / 60`` tokens per second
    with capacity equal to the per-minute limit (allowing short bursts up to
    the full per-minute allowance).
    """

    def __init__(self, rate_limit_per_minute: int | None) -> None:
        self.rate_limit_per_minute = rate_limit_per_minute
        self._buckets: dict[str, _TokenBucket] = {}
        self._lock = threading.Lock()
        # Track for observability.
        self.total_allowed = 0
        self.total_rejected = 0

    @property
    def enabled(self) -> bool:
        return self.rate_limit_per_minute is not None and self.rate_limit_per_minute > 0

    def check(self, client_ip: str, *, now: float | None = None) -> None:
        """Consume one token for ``client_ip``; raise if rate exceeded.

        Raises :class:`IngressError` with ``ERROR_RATE_LIMITED`` if the bucket
        is empty. Does nothing if rate limiting is not configured.
        """
        if not self.enabled:
            return

        import time

        ts = now if now is not None else time.monotonic()
        capacity = float(self.rate_limit_per_minute)
        refill = self.rate_limit_per_minute / 60.0

        with self._lock:
            bucket = self._buckets.get(client_ip)
            if bucket is None:
                bucket = _TokenBucket(
                    capacity=capacity,
                    refill_per_sec=refill,
                    tokens=capacity,
                    last_refill=ts,
                )
                self._buckets[client_ip] = bucket

            # Refill tokens based on elapsed time.
            elapsed = max(0.0, ts - bucket.last_refill)
            bucket.tokens = min(
                bucket.capacity, bucket.tokens + elapsed * bucket.refill_per_sec
            )
            bucket.last_refill = ts

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                self.total_allowed += 1
            else:
                self.total_rejected += 1
                raise IngressError(
                    ERROR_RATE_LIMITED,
                    f"Rate limit exceeded for {client_ip}: "
                    f"{self.rate_limit_per_minute}/min.",
                )

    def stats(self) -> dict[str, int]:
        """Return rate-limiter statistics for observability."""
        with self._lock:
            return {
                "tracked_ips": len(self._buckets),
                "total_allowed": self.total_allowed,
                "total_rejected": self.total_rejected,
            }


# threading is needed by RateLimiter; import at module level.
import threading  # noqa: E402


# --- Admission control (OPS-BL-001) ---


class AdmissionController:
    """Bounded concurrent-connection admission control.

    Limits how many WebSocket connections can be active or waiting
    simultaneously. When the configured limit is reached, new connections are
    rejected with a stable error code rather than queuing unboundedly.

    Thread-safe. Designed for asyncio use (call from the event loop thread).

    The controller distinguishes between:
    - **Active** connections: holding the generation lock and generating audio.
    - **Waiting** connections: accepted but queued behind the generation lock.
    - **Rejected** connections: exceeding the total capacity (active + waiting).
    """

    def __init__(self, max_concurrent: int | None) -> None:
        self.max_concurrent = max_concurrent
        self._active = 0
        self._waiting = 0
        self._lock = threading.Lock()
        # Observability counters.
        self.total_admitted = 0
        self.total_rejected = 0

    @property
    def enabled(self) -> bool:
        return self.max_concurrent is not None and self.max_concurrent > 0

    def try_acquire(self) -> None:
        """Reserve a slot for a new connection.

        Raises :class:`IngressError` with ``ERROR_AT_CAPACITY`` if the total
        (active + waiting) exceeds the configured limit. The caller must call
        :meth:`release` when the connection ends.
        """
        if not self.enabled:
            self.total_admitted += 1
            return
        with self._lock:
            total = self._active + self._waiting
            if total >= self.max_concurrent:
                self.total_rejected += 1
                raise IngressError(
                    ERROR_AT_CAPACITY,
                    f"Server at capacity: {total}/{self.max_concurrent} "
                    f"connections (active={self._active}, waiting={self._waiting}).",
                )
            self._waiting += 1
            self.total_admitted += 1

    def promote_to_active(self) -> None:
        """Mark the connection as actively generating (acquired the lock)."""
        if not self.enabled:
            return
        with self._lock:
            if self._waiting > 0:
                self._waiting -= 1
            self._active += 1

    def demote_to_waiting(self) -> None:
        """Mark the connection as waiting again (released the lock)."""
        if not self.enabled:
            return
        with self._lock:
            if self._active > 0:
                self._active -= 1
            self._waiting += 1

    def release(self) -> None:
        """Release the slot held by this connection."""
        if not self.enabled:
            return
        with self._lock:
            if self._active > 0:
                self._active -= 1
            elif self._waiting > 0:
                self._waiting -= 1

    def stats(self) -> dict[str, int]:
        """Return admission-control statistics for observability."""
        with self._lock:
            return {
                "max_concurrent": self.max_concurrent or 0,
                "active": self._active,
                "waiting": self._waiting,
                "total_admitted": self.total_admitted,
                "total_rejected": self.total_rejected,
            }
