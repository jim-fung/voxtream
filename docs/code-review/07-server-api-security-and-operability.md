# 07 — Server API Security and Operability Review

## Scope and review method

This report reviews the FastAPI/WebSocket service and its model-free regression tests. It is a static review: no server, model, accelerator, or network command was run. References are repository-relative links with line anchors.

## Executive assessment

The server has several good local-safety properties: it binds to loopback by default, confines server-side prompt paths to a configured root, removes uploaded temporary prompts, serializes access to mutable generator state, and applies bounded audio-queue backpressure. Those are meaningful strengths ([`voxtream/server.py:86-109`](../../voxtream/server.py#L86-L109), [`voxtream/server.py:191-206`](../../voxtream/server.py#L191-L206), [`voxtream/server.py:400-459`](../../voxtream/server.py#L400-L459), [`voxtream/server.py:480-491`](../../voxtream/server.py#L480-L491), [`voxtream/server.py:494-500`](../../voxtream/server.py#L494-L500)).

The service should nevertheless be treated as a trusted, single-tenant component rather than an Internet-facing API. It has no authentication, authorization, origin policy, or in-process TLS contract; accepts unbounded init/base64/text traffic; has no request/session deadline, admission quota, or queue-wait limit; and exposes free-form exception strings rather than a stable structured error taxonomy. The root page is only a liveness-like response, not model readiness ([`voxtream/server.py:258-269`](../../voxtream/server.py#L258-L269)).

No P0 issue was found under the documented loopback/private-proxy deployment assumption. Exposing the process directly to untrusted networks would elevate several P1 findings toward incident-level risk because synthesis is expensive and prompt audio is sensitive biometric material.

## Architecture and trust boundaries

```mermaid
flowchart LR
    U[Untrusted client] -->|WebSocket init/text/base64| G[Trusted gateway\nTLS, auth, origin, quotas]
    G -->|Private WS| S[VoXtream FastAPI process]
    S --> P{Prompt source}
    P -->|confined path| R[VOXTREAM_PROMPT_ROOT]
    P -->|decoded upload| T[OS temp directory]
    S --> L[Single generation lock]
    L --> W[Worker thread]
    W --> M[Singleton SpeechGenerator\nmutable KV/codec state]
    W -->|bounded queue: 8| A[Async socket writer]
    A --> G
    T -->|finally unlink| X[Cleanup]

    classDef untrusted fill:#fee,stroke:#b00
    classDef control fill:#eef,stroke:#36c
    class U untrusted
    class G,L control
```

The gateway in this diagram is a required production control, not an implemented repository component. The code itself accepts a socket before validating identity or origin ([`voxtream/server.py:272-293`](../../voxtream/server.py#L272-L293)).

## Strengths

- **Loopback default (P2 positive):** `VOXTREAM_HOST` defaults to `127.0.0.1`, reducing accidental LAN exposure ([`voxtream/server.py:494-500`](../../voxtream/server.py#L494-L500)).
- **Filesystem path confinement (P1 positive):** relative paths are rooted under `VOXTREAM_PROMPT_ROOT`; resolved paths outside it are rejected, including `..` traversal and symlink escapes ([`voxtream/server.py:86-96`](../../voxtream/server.py#L86-L96)). A focused test covers traversal rejection ([`tests/test_server_runtime.py:82-89`](../../tests/test_server_runtime.py#L82-L89)).
- **Temporary upload cleanup (P1 positive):** base64 prompts use `mkstemp`, are closed before model use, and are unlinked in the outer `finally` ([`voxtream/server.py:101-109`](../../voxtream/server.py#L101-L109), [`voxtream/server.py:480-491`](../../voxtream/server.py#L480-L491)).
- **Shared-state correctness:** a global async lock serializes requests because generator caches and streaming state are mutable ([`voxtream/server.py:194-196`](../../voxtream/server.py#L194-L196), [`voxtream/server.py:432-436`](../../voxtream/server.py#L432-L436)); a regression test proves maximum generator concurrency is one ([`tests/test_server_runtime.py:173-189`](../../tests/test_server_runtime.py#L173-L189)).
- **Backpressure and disconnect handling:** the audio bridge is bounded to eight entries, thread-to-loop puts poll cancellation, feeder tasks are cancelled, and worker joins are moved off the event loop ([`voxtream/server.py:149-177`](../../voxtream/server.py#L149-L177), [`voxtream/server.py:400-430`](../../voxtream/server.py#L400-L430), [`voxtream/server.py:456-459`](../../voxtream/server.py#L456-L459)). Tests cover non-blocking joins and cancellation of a blocked producer ([`tests/test_server_runtime.py:92-137`](../../tests/test_server_runtime.py#L92-L137)).
- **Input validation for speaking rate:** non-finite, non-positive, and incompatible use are rejected ([`voxtream/server.py:321-330`](../../voxtream/server.py#L321-L330)), with tests ([`tests/test_server_runtime.py:140-170`](../../tests/test_server_runtime.py#L140-L170)).

## Findings

### P1 — No authentication, authorization, origin, or TLS enforcement contract

The endpoint accepts every connection and immediately consumes an init message ([`voxtream/server.py:272-293`](../../voxtream/server.py#L272-L293)). There is no API key/session identity, tenant authorization, browser `Origin` allowlist, or TLS configuration in `main`; only host and port are configurable ([`voxtream/server.py:494-500`](../../voxtream/server.py#L494-L500)). A reverse proxy can supply these controls, but the application does not enforce or document trusted forwarded-identity headers.

**Impact:** unauthorized voice synthesis, prompt exfiltration through path access within an overly broad prompt root, cross-site WebSocket abuse from browsers, compute exhaustion, and transmission of voice biometrics/plaintext over the network.

**Recommendation:** retain loopback/private binding; publish a deployment contract requiring TLS and authenticated upgrade at a gateway; reject unapproved origins; pass a verified principal/tenant ID; scope prompt access per tenant; and fail startup when configured as externally reachable without an explicit unsafe override.

### P1 — Unbounded request bodies and stream lifetime permit memory/disk/compute exhaustion

Base64 is decoded as a whole byte string and written without a byte limit ([`voxtream/server.py:71-74`](../../voxtream/server.py#L71-L74), [`voxtream/server.py:101-109`](../../voxtream/server.py#L101-L109)). Init JSON has no maximum size in application code; streaming text uses an unbounded `asyncio.Queue` ([`voxtream/server.py:364-392`](../../voxtream/server.py#L364-L392)); raw text is accepted; binary messages are silently ignored. Although downstream generation may trim prompt/text, limits applied after decoding/queueing do not protect transport memory, temporary disk, parsing CPU, or wait time.

**Recommendation:** set gateway and ASGI/WebSocket frame limits; enforce decoded prompt bytes, MIME/extension allowlists, text bytes/chars, chunk count, queued-text bytes, output frames/duration, and per-principal daily/concurrent quotas before expensive processing. Reject binary input rather than silently consuming it.

### P1 — No request deadline, idle timeout, or bounded lock wait

The first `receive_text`, streaming receive loop, generation queue wait, and generation lock have no `asyncio.timeout` boundary ([`voxtream/server.py:291-293`](../../voxtream/server.py#L291-L293), [`voxtream/server.py:367-392`](../../voxtream/server.py#L367-L392), [`voxtream/server.py:432-441`](../../voxtream/server.py#L432-L441)). A client can connect and never initialize, hold an unfinished full-stream request, or wait indefinitely behind a long request. `_join_worker` ultimately waits forever after logging if cooperative cancellation fails ([`voxtream/server.py:149-159`](../../voxtream/server.py#L149-L159)).

**Impact:** with a singleton generator and one-request lock, one stalled request can block all service capacity.

**Recommendation:** enforce init, inter-chunk idle, queue-wait, generation, send, and total-session deadlines; add an output-frame ceiling; reject excess admission before sending `config`; and use a process-level watchdog/recycle strategy for an uncooperative worker.

### P1 — Admission control is implicit serialization, not a quota or bounded queue

Every accepted socket can wait on the single `generation_lock` ([`voxtream/server.py:432-436`](../../voxtream/server.py#L432-L436)). There is no semaphore with a bounded waiter count, overload response, tenant fairness, or retry metadata. The code correctly protects mutable state, but under load it converts connections into an unbounded queue managed by the server/runtime.

**Recommendation:** place a bounded admission semaphore before prompt decoding; return an explicit overload code with retry guidance; expose active/waiting counters; and use per-principal concurrency/rate limits at the gateway.

### P2 — Readiness, health, and shutdown semantics are incomplete

`GET /` always says the WebSocket is running ([`voxtream/server.py:258-269`](../../voxtream/server.py#L258-L269)); it does not distinguish process liveness from loaded-model readiness. Model construction occurs during lifespan before normal serving ([`voxtream/server.py:180-206`](../../voxtream/server.py#L180-L206)), but there is no `/readyz`, dependency status, warmup state, or draining state. The intended 503 path uses `HTTPException` from a helper, while the WebSocket handler catches `AttributeError`, not `HTTPException` ([`voxtream/server.py:112-120`](../../voxtream/server.py#L112-L120), [`voxtream/server.py:277-282`](../../voxtream/server.py#L277-L282)). This mismatch makes the rare initialization/shutdown behavior less predictable.

**Recommendation:** add distinct `/livez` and `/readyz`; represent `starting/ready/draining/failed`; reject upgrades before `accept()` when unavailable where the framework permits; and exercise startup failure and shutdown-drain tests.

### P2 — Errors are unstable and may disclose internals

Errors are ad-hoc JSON with only `type` and free-form `message`; generation exceptions are returned verbatim ([`voxtream/server.py:426-448`](../../voxtream/server.py#L426-L448), [`voxtream/server.py:471-478`](../../voxtream/server.py#L471-L478)). There is no machine-readable code, request ID, retryability, phase, close-code mapping, or server-side structured log context.

**Recommendation:** define a versioned error envelope (`code`, safe `message`, `request_id`, `retryable`, optional limits); map validation/overload/timeout/internal failures to stable WebSocket close codes; log stack traces server-side with redaction; never send raw exceptions.

### P2 — Content validation and sensitive-data handling need a contract

The upload suffix is inferred only from whether a data URL starts with `data:audio/ogg`; all other data defaults to `.wav` ([`voxtream/server.py:101-108`](../../voxtream/server.py#L101-L108)). There is no magic-byte validation, decode sandbox, retention policy, disk-encryption expectation, or guarantee that logs exclude prompts/text. Path errors include resolved server filesystem paths ([`voxtream/server.py:92-95`](../../voxtream/server.py#L92-L95)).

**Recommendation:** validate supported formats by content, decode defensively, use a dedicated mode-0700 temp directory, redact filesystem paths, document zero-retention behavior, and ensure proxy/access logs do not capture init payloads.

## Request state model

```mermaid
stateDiagram-v2
    [*] --> Connected
    Connected --> Rejected: auth/origin/admission failure\n(recommended)
    Connected --> AwaitInit: accepted by current code
    AwaitInit --> Closed: invalid JSON/event
    AwaitInit --> PromptPrepared: valid init + prompt
    PromptPrepared --> WaitingForGenerator: config currently sent here
    WaitingForGenerator --> Generating: generation_lock acquired
    Generating --> Streaming: first audio frame
    Streaming --> Streaming: audio frames / text chunks
    Streaming --> Cancelling: disconnect, timeout, or error
    Generating --> Cancelling: worker failure
    Streaming --> EOS: generator completes
    Cancelling --> Cleanup: cancel feeder + join worker
    EOS --> Cleanup
    Cleanup --> Closed: unlink temporary prompt
    Rejected --> Closed
    Closed --> [*]
```

A safer implementation sends `config` only after admission succeeds and includes explicit `TimedOut`, `Overloaded`, and `Draining` states.

## Deployment model

```mermaid
flowchart TB
    Internet --> LB[Load balancer / WAF\nTLS termination, body/frame caps]
    LB --> IDP[AuthN/AuthZ + Origin policy\nprincipal and tenant]
    IDP --> RL[Rate limit / quota / bounded queue]
    RL --> RP[Private reverse proxy\ntimeouts, request IDs]
    RP --> VS[VoXtream bound to loopback/private IP]
    VS --> PR[Read-only tenant prompt volume]
    VS --> TMP[Dedicated ephemeral temp volume]
    VS --> OBS[Metrics/logs/traces\npayload redaction]
    K[Orchestrator] -->|livez| VS
    K -->|readyz/drain| VS
```

## Performance and capacity model

The server has effective generation concurrency **C = 1** per process because of the global lock. Let `S` be mean synthesis service time, `Q` queued admitted requests, and `B=8` the audio-frame bridge depth. Approximate sustainable throughput is `1/S` requests/second per process; a newly admitted request can wait roughly `Q × S` before generation. Slow clients apply backpressure after at most eight queued frames, extending `S` and therefore every wait behind them. This is correct for memory safety but creates head-of-line blocking.

Capacity planning should separately measure:

1. prompt decode/preparation time and memory;
2. lock wait time;
3. first packet latency after lock acquisition;
4. steady frame generation and socket-send latency;
5. disconnect/cancellation duration;
6. temporary bytes and text-queue bytes;
7. rejected/overloaded/timeout counts.

Horizontal scaling requires one independent generator per worker/process and enough accelerator memory; blindly increasing ASGI workers duplicates model memory.

## Tests and evidence

Existing model-free tests cover early streaming, path confinement, non-blocking worker join, queue cancellation, speaking-rate validation, and serialized concurrency ([`tests/test_server_runtime.py:62-189`](../../tests/test_server_runtime.py#L62-L189)). Missing high-value tests include:

- authentication/origin policy at the deployment boundary;
- oversized init/base64/text and malformed audio;
- init, idle, queue-wait, generation, and send timeouts;
- overload and fairness behavior;
- temp cleanup on every failure/disconnect point;
- readiness during startup/failure/draining;
- stable error codes and redaction;
- symlink-race and prompt-root permission scenarios;
- a deliberately non-cooperative worker and process recycle behavior.

## Prioritized recommendations

1. **P1:** Make a TLS/authenticated/origin-restricted gateway mandatory and keep the app private.
2. **P1:** Add byte/chunk/output limits, per-principal quotas, bounded admission, and overload responses.
3. **P1:** Add phase-specific timeouts and a worker/process watchdog.
4. **P2:** Add liveness/readiness/draining endpoints and metrics.
5. **P2:** Version the protocol and structured error schema; redact internals.
6. **P2:** Validate audio content and document sensitive-data retention/logging.
7. **P2:** Expand model-free adversarial and lifecycle tests.

## Limitations

This review did not inspect external reverse-proxy configuration because none is tracked with the service, did not run the server, and did not load the TTS model. Framework/server defaults may impose some transport limits, but they are not an explicit VoXtream API contract and should not be relied upon as tenant security controls.
