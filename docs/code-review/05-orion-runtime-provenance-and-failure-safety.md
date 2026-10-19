# Orion Runtime Provenance and Failure-Safety Review

## Scope and evidence status

This review evaluates the host/native runtime boundary, protocol-v2 receipts, execution tracing, process failure handling, cache identity, and persistent-worker lifecycle. It is a static review only; no Orion process or ANE operation was launched.

At review time, VoXtream HEAD was `d6fab6450cf4450d466373dc1cb58cd5ea09feb0` with dirty changes in the exporter and packed exporter. Orion HEAD was `4be8b241c0f15eb6ca2c1209ade65ffb66a98c1a` with a dirty native source file. The protocol-v2 Python files reviewed here were not listed as dirty, but end-to-end claims still depend on the current Orion binary and dirty sibling tree.

## Executive findings

| Severity | Finding | Assessment |
|---|---|---|
| **P0** | Capability/cache checks are optional and later bypassed by the adapter's own probe; cache identity is declarative, not enforced against a current computed identity or actual native program cache. | Confirmed |
| **P1** | Poisoning is fail-closed inside one worker, but there is no integrated worker rotation/recreation path in `DepthAdapter`; a poisoned cached worker can remain permanently selected and repeatedly fail to MLX fallback. | Confirmed |
| **P1** | Persistent worker accepts a custom binary parameter, but `DepthAdapter` does not pass the selection-time custom binary to it. Selection may probe one executable and persistent execution may launch another. | Confirmed |
| **P1** | `stderr=PIPE` is never drained or surfaced by the persistent worker. A verbose native process can block on a full pipe, and diagnostics are discarded during termination. | Confirmed |
| **P2** | Protocol-v2 typed request hashes, exact schemas, chained receipts, compile counters, program-set digest, output hashes, and trace validation are strong evidence of coherent native control flow. | Strength |
| **P1** | Those receipts still do not prove physical execution occurred on ANE silicon; they attest calls/counters reported by the private runtime wrapper, not independent hardware telemetry. | Evidentiary limitation |

## Runtime sequence and trust boundaries

```mermaid
sequenceDiagram
    participant H as Python host
    participant W as Orion depth-serve
    participant R as Private runtime wrapper
    participant D as tokens.bin
    participant T as Execution trace

    H->>W: launch challenge + export/runtime paths
    W-->>H: strict readiness receipt + program_set_digest
    H->>H: hash cond/uncond + typed semantic request
    H->>W: protocol-v2 request, nonce, sequence, hashes
    W->>R: private program evaluations
    R-->>W: success/failure counters
    W->>D: atomic token artifact
    W-->>H: chained operational receipt
    H->>H: exact schema, identity, counters, digest, chain
    H->>D: byte-for-byte + SHA-256 validation
    H->>T: receipt and reproducibility metadata

    Note over R: Reported private invocations are strong provenance,
    but not independent proof of physical ANE residency.
```

## Strengths

1. **Normative typed hashing.** Request and receipt digests encode field names, types, domains, and values rather than hashing ambiguous JSON ([`persistent_worker.py:144-185`](../../voxtream/backends/orion/persistent_worker.py#L144), [`persistent_worker.py:188-221`](../../voxtream/backends/orion/persistent_worker.py#L188), [`persistent_worker.py:224-291`](../../voxtream/backends/orion/persistent_worker.py#L224)).
2. **Exact schemas.** Readiness and frame receipts reject missing and unknown keys ([`persistent_worker.py:736-815`](../../voxtream/backends/orion/persistent_worker.py#L736), [`persistent_worker.py:867-905`](../../voxtream/backends/orion/persistent_worker.py#L867), [`persistent_worker.py:1203-1212`](../../voxtream/backends/orion/persistent_worker.py#L1203)).
3. **Replay and reordering defense.** Every request carries a session, logical frame, request ID/sequence, nonce, exact input hashes, semantic hash, and program-set digest; receipts must match all of them and chain to the prior accepted digest ([`persistent_worker.py:638-670`](../../voxtream/backends/orion/persistent_worker.py#L638), [`persistent_worker.py:907-927`](../../voxtream/backends/orion/persistent_worker.py#L907), [`persistent_worker.py:1020-1031`](../../voxtream/backends/orion/persistent_worker.py#L1020)).
4. **Operational accounting.** Success requires exact per-program invocation counts, zero failures, and zero compile delta ([`persistent_worker.py:931-989`](../../voxtream/backends/orion/persistent_worker.py#L931)).
5. **Host-owned output validation.** Receipt tokens, token digest, disk bytes, and disk digest must agree; post-acceptance output mismatch poisons the process ([`persistent_worker.py:824-858`](../../voxtream/backends/orion/persistent_worker.py#L824), [`persistent_worker.py:697-705`](../../voxtream/backends/orion/persistent_worker.py#L697)).
6. **Trace-chain validation.** Offline execution traces validate the receipt-chain anchor, continuity, stable worker/stream/program identity, contiguous frame/request sequence, and reproducibility hashes ([`execution_trace.py:1207-1242`](../../voxtream/execution_trace.py#L1207), [`execution_trace.py:1245-1282`](../../voxtream/execution_trace.py#L1245)).
7. **Protocol tests are pure and extensive.** Known-answer cross-language hashes, malformed receipts, artifact mismatches, timeouts, poisoning, and startup failures are exercised without ANE ([`test_persistent_worker_protocol.py:1-4`](../../tests/test_persistent_worker_protocol.py#L1), [`test_persistent_worker_protocol.py:233-239`](../../tests/test_persistent_worker_protocol.py#L233), [`test_persistent_worker_protocol.py:379-445`](../../tests/test_persistent_worker_protocol.py#L379)).

## Detailed findings

### P0 — Cache identity is optional, presence-only, and bypassed after selection

The capability API accepts `cache_identity=None`; if omitted, the gate is skipped ([`capability.py:102-125`](../../voxtream/backends/orion/capability.py#L102), [`capability.py:228-240`](../../voxtream/backends/orion/capability.py#L228)). When supplied, validation checks only that seven fields are truthy ([`capability.py:315-323`](../../voxtream/backends/orion/capability.py#L315), [`capability.py:376-395`](../../voxtream/backends/orion/capability.py#L376)). It does not compute current Orion revision, graph hash, plan hash, weight manifest hash, OS build, hardware, and config signature and compare them to the candidate cache entry.

Selection forwards a supplied identity to its initial probe ([`selection.py:161-171`](../../voxtream/backends/orion/selection.py#L161)), but `DepthAdapter._probe()` later calls `probe_capability(export_manifest=None)` with neither manifest nor cache identity ([`adapter.py:232-239`](../../voxtream/backends/orion/adapter.py#L232)). More importantly, `_get_persistent_worker()` receives no cache identity at all ([`adapter.py:252-268`](../../voxtream/backends/orion/adapter.py#L252)). Thus the identity is metadata at a preflight boundary, not an enforced key on program creation/reuse.

**Risk:** a syntactically complete but stale or fabricated identity passes. Any native program cache that exists below this layer is not proven to be indexed or invalidated by the declared seven dimensions.

**Recommendation:** introduce a concrete `ProgramCacheIdentity` assembled from current values, compare exact expected versus observed values, and pass its digest into native startup/readiness. The native program-set digest should include that identity. Make omission fail closed when cache reuse is enabled; distinguish “cache disabled/fresh compile” from “cache verified.”

### P1 — Poisoning is local; rotation is not integrated

The worker correctly poisons and force-terminates on startup failure, transport failure, malformed/unaccepted receipt, timeout, or post-acceptance output failure ([`persistent_worker.py:534-536`](../../voxtream/backends/orion/persistent_worker.py#L534), [`persistent_worker.py:681-705`](../../voxtream/backends/orion/persistent_worker.py#L681), [`persistent_worker.py:1142-1169`](../../voxtream/backends/orion/persistent_worker.py#L1142)). Accepted native failure receipts are the one case that leaves the chain in a known state and permits reuse.

However, `DepthAdapter` memoizes one worker and returns it whenever non-`None` ([`adapter.py:252-268`](../../voxtream/backends/orion/adapter.py#L252)). It does not check `worker.poisoned`, discard it, create a replacement, or apply `WorkerRotationPolicy`. The rotation policy exists as a standalone decision helper ([`safety.py:38-86`](../../voxtream/backends/orion/safety.py#L38)), but no reviewed call site connects it to the persistent worker. `close()` is the only adapter path that clears the cached object ([`adapter.py:270-276`](../../voxtream/backends/orion/adapter.py#L270)).

```mermaid
stateDiagram-v2
    [*] --> NotStarted
    NotStarted --> Ready: readiness validated
    Ready --> Ready: accepted success receipt
    Ready --> Ready: accepted native failure receipt
    Ready --> Poisoned: timeout / malformed receipt / output mismatch / broken pipe
    Poisoned --> Closed: force terminate + cleanup
    Closed --> Closed: cached adapter still holds object
    Closed --> Ready: missing integrated recreate/rotation path
```

The dashed conceptual transition from closed/poisoned to a fresh ready worker is not implemented by the adapter.

**Recommendation:** make worker acquisition health-aware. On poison/exit/threshold, atomically detach and close the old worker, create a fresh worker, establish a new session and trace anchor, and retry only according to explicit transaction policy. Add generation/rotation telemetry and bounded retry counts.

### P1 — Custom binary provenance is lost on the persistent path

`select_depth_backend()` can probe and construct `OrionRunner` with a custom `orion_binary` ([`selection.py:165-190`](../../voxtream/backends/orion/selection.py#L165)). `PersistentOrionWorker` also supports a custom binary ([`persistent_worker.py:445-470`](../../voxtream/backends/orion/persistent_worker.py#L445)). But `DepthAdapter._get_persistent_worker()` does not pass one, so it defaults to `ORION_ROOT / "orion"` ([`adapter.py:259-265`](../../voxtream/backends/orion/adapter.py#L259)).

**Risk:** capability and provenance may refer to executable A while persistent frames execute executable B. Tests of the subprocess runner's custom binary do not close this separate persistent-worker wiring gap.

**Recommendation:** store the resolved, probed binary path and SHA-256 in the adapter, pass it to every execution mechanism, and require readiness to echo a binary/build identity included in `program_set_digest` and execution traces.

### P1 — Persistent `stderr` is piped but never consumed

Startup creates the child with `stderr=subprocess.PIPE` ([`persistent_worker.py:517-523`](../../voxtream/backends/orion/persistent_worker.py#L517)). Only stdout receives a reader thread ([`persistent_worker.py:524-525`](../../voxtream/backends/orion/persistent_worker.py#L524), [`persistent_worker.py:1108-1129`](../../voxtream/backends/orion/persistent_worker.py#L1108)). Termination simply closes stderr ([`persistent_worker.py:1163-1169`](../../voxtream/backends/orion/persistent_worker.py#L1163)).

**Risk:** enough diagnostic output can fill the OS pipe and block the native process, presenting as a frame timeout. The subsequent error lacks the native diagnostics needed to distinguish compiler/runtime/artifact failures. The stateless runner does capture and return stderr ([`runner.py:767-799`](../../voxtream/backends/orion/runner.py#L767)), so behavior is inconsistent across runtime modes.

**Recommendation:** continuously drain stderr into a bounded ring buffer on a daemon thread; attach the tail to startup, timeout, EOF, and protocol errors; redact paths if needed. Include an overflow counter rather than permitting unbounded memory use.

### P1 — Receipts/traces do not independently prove physical ANE execution

Protocol v2 proves that:

- the host and worker agreed on exact inputs and request semantics;
- a specific program set was reported;
- the worker reported expected private invocation counts, zero fallback, stable compile count, timing, and outputs;
- the transcript was not silently reordered or replayed.

This is excellent operational provenance. It does **not** independently establish that private runtime calls were scheduled on physical ANE rather than another execution path inside opaque/private layers. `private_invocation_known=True` and `native_fallback_used=False` are worker assertions validated for consistency, not silicon telemetry ([`persistent_worker.py:907-924`](../../voxtream/backends/orion/persistent_worker.py#L907)).

**Recommendation:** phrase claims as “validated private-runtime invocation receipts” rather than “proof of physical ANE.” If stronger qualification is required, add independent platform evidence such as supported performance counters, power/trace correlation, runtime placement APIs, or controlled negative tests that distinguish ANE-disabled behavior. Keep that evidence separate from protocol correctness.

## Failure-safety model

The host's safest property is that failed Orion attempts do not directly commit model/audio state. `DepthAdapter` wraps a `DepthFrameTransaction` and falls back through MLX; a receipted failure is distinguished from an unreceipted transport/protocol recovery ([`adapter.py:344-355`](../../voxtream/backends/orion/adapter.py#L344), [`adapter.py:358-376`](../../voxtream/backends/orion/adapter.py#L358)). The standalone rotation/failure matrix also models host-authoritative state and rollback ([`safety.py:120-140`](../../voxtream/backends/orion/safety.py#L120)).

The remaining operational gap is lifecycle orchestration: transaction rollback is stronger than worker recovery. A system can remain correct by falling back to MLX while silently losing Orion availability after one poison event.

## Required tests and evidence

1. **Custom-binary end-to-end test:** selection probes a temporary executable; persistent worker launch argv must contain that exact resolved path and trace the same SHA-256.
2. **Stderr saturation test:** child writes more than pipe capacity to stderr before/while replying; host must not deadlock and must expose a bounded tail.
3. **Poison-and-rotate test:** timeout or malformed receipt poisons worker N; adapter creates worker N+1 with a new session and valid chain anchor; retry policy is explicit.
4. **No-rotation-on-receipted-failure test:** a valid chained native failure may remain reusable if native policy allows it.
5. **Cache mismatch tests:** mutate each of seven identity dimensions independently and prove native startup/cache lookup misses or fails closed—not merely the Python dict checker.
6. **Binary replacement test:** replace executable contents at the same path between probe and launch; launch must detect SHA mismatch.
7. **Crash-loop bound:** repeated startup/poison events must stop after a configured limit and clean all processes/temp directories.
8. **Physical-placement qualification:** if the project needs an ANE claim, define separate hardware evidence and do not infer it solely from receipt counters.

## Limitations

- No child process, native build, live ANE evaluation, or network command was run.
- This review does not prove whether Orion's private runtime can internally fall back; it only establishes what the host receipt can and cannot attest.
- The current Orion worktree is dirty, so binary/source correspondence was not independently verified.
- Hindsight recall was attempted as requested by repository guidance but the local server was unavailable; all conclusions were re-derived from current source and committed evidence files.
