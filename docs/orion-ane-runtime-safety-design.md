# Runtime Safety Design (ORX-401/402/405/406/407)

## ORX-401: Private-eval failure injection
**Status: design (G008 native test exists; Python harness built).**
The Orion `test_voxtream_g008_failure_injection.m` injects 6 failure scenarios
on the native side (IOSurface leak, invalid eval, program release, compile-
budget tracking, surface integrity, large allocation). The Python `safety.py`
`run_failure_matrix` exercises 10 transaction-level scenarios. Real private-eval
failure injection on the running stack requires the live ANE — the design is
complete, the Python matrix is runnable, the native test is committed.

## ORX-402: IOSurface/resource leak accounting
**Status: design (native test has manual accounting).**
The G008 test tracks `g_surfaces_allocated`/`g_surfaces_freed` via wrapper
functions. Success, failure, cancellation, and worker death must all return
to a measured resource baseline. The Python `CancellationGuard` tracks frame
lifecycle state. Full IOSurface leak accounting on the live stack requires
the worker process (ORX-405) to expose surface counts in telemetry.

## ORX-405: Versioned native worker protocol
**Status: implemented (subprocess bridge).**
The `OrionRunner` (`runner.py`) is a subprocess bridge to the Orion `depth-eval`
CLI. The wire format is: serialize hidden states to temp files → invoke the
binary with `--export-dir`, `--input`, `--output`, `--evidence`, `--max-compile`
→ deserialize outputs + evidence JSON. Exit codes map to `OrionError` enum
values. Cancellation is via SIGTERM/timeout (300s). The protocol is
implicitly versioned by the Orion binary revision + the manifest schema version.

## ORX-406: Worker crash/hang watchdog
**Status: partial (timeout exists; no separate watchdog process).**
The runner has a 300s timeout (`_DEPTH_EVAL_TIMEOUT_S`). A timeout maps to
`ERR_TIMEOUT` → `WORKER_REPLACE`. A signal-killed child maps to
`ERR_WORKER_DIED`. A separate watchdog process that monitors worker health
independent of the caller is future work — the current timeout is sufficient
for experimental use.

## ORX-407: Program cache identity
**Status: design (capability probe validates identity fields).**
The capability probe (`capability.py:_validate_cache_identity`) checks 6
required identity fields: `orion_revision`, `graph_hash`, `plan_hash`,
`weight_manifest_sha256`, `macos_build`, `hardware`. A cached program cannot
be reused if any field changes. The ANE's own MIL-content cache (identical
MIL text is free) provides the hardware-level cache identity. The binding
plan's `graph_identity` + `mil_identity` provide the software-level identity.
