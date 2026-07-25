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
**Status: implemented (host-side accountant wired into the runner).**
The G008 native test tracks `g_surfaces_allocated`/`g_surfaces_freed` via
wrapper functions on the ANE side; `voxtream/backends/orion/leaks.py` mirrors
that discipline on the Python side for the resources the host owns and can
observe. `ResourceBaseline` is a frozen copy-on-write snapshot of five counters
(temp dirs, temp files, subprocesses, ANE surfaces mirrored from the evidence
JSON's `resources.surfaces_live`, and bytes in temp); `ResourceAccountant` is
the single mutable owner with `track_*`/`release_*` calls and an
`assert_at_baseline` gate that raises `ResourceLeakError` (carrying a
`ResourceDelta` + per-counter `ResourceLeak` post-mortem records) when any
counter grows above baseline + tolerance. The `OrionRunner` tracks the
per-frame temp dir and the depth-eval subprocess around their lifetimes
(release in the `finally` block) and folds the worker-reported live surface
count out of the evidence JSON, so success, failure, cancellation
(`TimeoutExpired`), and worker death (signal-killed / `FileNotFoundError`)
all return to a measured zero delta. Accounting is opt-in
(`OrionRunner(accountant=...)`) and zero-overhead when no accountant is
attached. See `tests/test_orion_leaks.py` for the four-outcome gate coverage.

## ORX-405: Versioned native worker protocol
**Status: implemented (subprocess bridge).**
The `OrionRunner` (`runner.py`) is a subprocess bridge to the Orion `depth-eval`
CLI. The wire format is: serialize hidden states to temp files → invoke the
binary with `--export-dir`, `--input`, `--output`, `--evidence`, `--max-compile`
→ deserialize outputs + evidence JSON. Exit codes map to `OrionError` enum
values. Cancellation is via SIGTERM/timeout (300s). The protocol is
implicitly versioned by the Orion binary revision + the manifest schema version.

## ORX-406: Worker crash/hang watchdog
**Status: implemented (WorkerWatchdog + opt-in runner integration).**
The runner's 300s `subprocess.run` timeout (`_DEPTH_EVAL_TIMEOUT_S`) remains
the absolute hard cap, but a dedicated observer now supplements it.
`voxtream/backends/orion/watchdog.py` defines `WorkerWatchdog`, which wraps a
frame lifecycle (`begin_frame` / `end_frame`) and, when a worker process is
attached via `start_monitor`, spawns a DAEMON thread that polls the worker's
heartbeat and process status independently of the in-line call:

* a frame BUSY past the configured `hard_ms` heartbeat (default 5000ms — the
  PRD "bound") is declared HUNG, fires `on_hung`, and raises `WatchdogTimeout`
  (caught inside the monitor); the runner maps this to `ERR_TIMEOUT`.
* a non-zero / signal-killed process exit is declared DEAD and fires
  `on_dead` (a clean exit-0 is handled by `end_frame`).
* the monitor exits on frame end, disable, stop, or process exit; threads are
  DAEMON and joined via `stop_monitor`, so no thread leaks across frames.

Composition contract: the watchdog reports state; it does not enforce
rotation itself. `on_hung`/`on_dead` callbacks drive
`WorkerRotationPolicy` (ORX-409) — `ERR_TIMEOUT` maps to `WORKER_HUNG`,
`ERR_WORKER_DIED` to `WORKER_CRASHED`. The watchdog does not duplicate
`SerializationGuard` (ORX-506); it only records the busy invariant
(`begin_frame` raises `WatchdogBusy` on double-entry).

Runner integration is opt-in and backward-compatible: `OrionRunner(watchdog=…)`
switches `eval_depth_frame` from `subprocess.run` to `Popen` +
`watchdog.start_monitor` + a bounded `proc.communicate(timeout=hard_deadline)`.
The watchdog path is gated on `self._watchdog is not None AND not
_subprocess_is_mocked()`, so the mocked-subprocess test contract and the
no-watchdog default are unchanged. The clock is injectable so tests exercise
the HUNG path without real sleeps > 50ms.

## ORX-407: Program cache identity
**Status: implemented (capability probe requires all 7 identity dimensions).**
The capability probe (`capability.py:_validate_cache_identity`) requires
seven identity fields before a program cache entry may be reused:
`orion_revision`, `graph_hash`, `plan_hash`, `weight_manifest_sha256`,
`macos_build`, `hardware`, and `config_signature`. A cached program cannot be
reused if any field changes or is absent (the gate fails closed). The ANE's
own MIL-content cache (identical MIL text is free) provides the
hardware-level cache identity; the binding plan's `graph_identity` +
`mil_identity` provide the software-level identity. The seventh dimension,
`config_signature`, is produced by `compute_config_signature` — a stable
SHA-256 over canonical JSON of the config fields that affect execution but
might not alter the graph or plan (`cfg_ac_gamma`, `decode_bucket`, `dtype`).
Adding it closes the stale-reuse gap: a config-only change (e.g. a CFG-gamma
or dtype bump) that would otherwise reuse a stale program cache now
invalidates the identity and forces revalidation.
