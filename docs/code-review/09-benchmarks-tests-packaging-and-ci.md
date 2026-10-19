# 09 — Benchmarks, Tests, Packaging, and CI Review

## Scope and method

This static review covers benchmark methodology and evidence, automated tests, packaging metadata/resources, dependency declarations, typing/lint policy, and tracked CI configuration. No model, ANE, accelerator, network, or live benchmark command was run.

## Executive assessment

The repository has substantially improved benchmark infrastructure: structured JSON schemas, environment/backend placement, cold-versus-warm FPL separation, percentile distributions, thermal protocols, input freezing, hash manifests, and provenance validation are implemented and tested ([`voxtream/benchmark.py:43-87`](../../voxtream/benchmark.py#L43-L87), [`voxtream/utils/benchmark/runner.py:302-349`](../../voxtream/utils/benchmark/runner.py#L302-L349), [`tests/test_benchmark_infra.py:265-336`](../../tests/test_benchmark_infra.py#L265-L336)). The test suite also contains many model-free backend/protocol regressions.

Important release-engineering gaps remain. The reported RTF is computed from yielded producer `gen_time` values and does not include consumer suspension/socket/playback backpressure, so it is not end-to-end streaming RTF ([`voxtream/utils/benchmark/runner.py:141-178`](../../voxtream/utils/benchmark/runner.py#L141-L178)). README headline claims and RTX 3090 values are not linked to immutable benchmark artifacts ([`README.md:14-18`](../../README.md#L14-L18), [`README.md:210-217`](../../README.md#L210-L217)). No tracked `.github/workflows` or equivalent CI pipeline was found. `requires-python = ">=3.9"` conflicts with Python 3.10 syntax/API use such as `str | Iterator[str]` and `zip(..., strict=False)` ([`pyproject.toml:17`](../../pyproject.toml#L17), [`voxtream/server.py:360-365`](../../voxtream/server.py#L360-L365), [`voxtream/dataset.py:28-36`](../../voxtream/dataset.py#L28-L36)). Dependencies drift between `requirements.txt` and package metadata; package resource lookup assumes the current working directory; license/MANIFEST metadata is inconsistent; and mypy has been weakened by broad error-code suppression.

## Benchmark measurement model

```mermaid
sequenceDiagram
    participant H as Benchmark harness
    participant G as SpeechGenerator
    participant P as Producer/model
    participant C as Consumer/socket/playback

    H->>G: generate_stream(prompt, text, profiler)
    G->>P: prompt prep + frame generation
    P-->>G: frame + gen_time
    G-->>H: yield(frame, gen_time)
    Note over H: Current RTF samples gen_time after first frame
    H->>H: loop body is nearly empty
    Note over C: Real deployment may block on queue/send/playback
    H-xC: Consumer suspension is not represented
    Note over H,C: Therefore current RTF is producer-service RTF,\nnot end-to-end delivered-audio RTF
```

The runner separately brackets total case wall time ([`voxtream/utils/benchmark/runner.py:141-147`](../../voxtream/utils/benchmark/runner.py#L141-L147)) but computes RTF from steady `gen_times_ms` divided by frame duration ([`voxtream/utils/benchmark/runner.py:160-178`](../../voxtream/utils/benchmark/runner.py#L160-L178)). If generator timing excludes time suspended at the yield while a real consumer is slow, RTF omits a critical operational cost.

## Strengths

- **Structured, reviewable outputs:** benchmark results capture environment, backend, placement, distributions, stage breakdowns, memory where supported, and aggregate metrics ([`voxtream/benchmark.py:174-229`](../../voxtream/benchmark.py#L174-L229)).
- **Cold/warm separation:** the warmup row's FPL is retained as cold FPL but excluded from warm aggregates ([`voxtream/utils/benchmark/runner.py:269-315`](../../voxtream/utils/benchmark/runner.py#L269-L315)); a model-free test verifies it ([`tests/test_benchmark_infra.py:265-336`](../../tests/test_benchmark_infra.py#L265-L336)).
- **Input freezing and hashes:** qualifying runs freeze config, corpus, prompts, and model assets, then write manifests with hashes ([`voxtream/benchmark.py:43-87`](../../voxtream/benchmark.py#L43-L87), [`voxtream/benchmark.py:248-281`](../../voxtream/benchmark.py#L248-L281)).
- **Overwrite protection:** requested benchmark outputs refuse to overwrite and become symlinks to immutable run output ([`voxtream/benchmark.py:282-288`](../../voxtream/benchmark.py#L282-L288)).
- **Thermal/endurance work:** the harness measures frame distributions, deadline misses, thermal drift, and optional playback underruns ([`voxtream/benchmark.py:539-578`](../../voxtream/benchmark.py#L539-L578)); tests cover looping, outlier/deadline detection, and underrun collection ([`tests/test_benchmark_infra.py:339-441`](../../tests/test_benchmark_infra.py#L339-L441)).
- **Packaging uses modern metadata:** PEP 517/621 setuptools configuration and console entry points are centralized in `pyproject.toml` ([`pyproject.toml:1-17`](../../pyproject.toml#L2-L17), [`pyproject.toml:71-83`](../../pyproject.toml#L71-L83)).
- **Pinned formatting hooks:** pre-commit revisions are pinned ([`.pre-commit-config.yaml:2-21`](../../.pre-commit-config.yaml#L2-L21)).

## Findings

### P0 — None established

No P0 was found in the static release tooling. The P1 findings can still produce unsupported installations, misleading performance claims, or silent regression because no tracked CI gate enforces the intended contract.

### P1 — RTF excludes consumer suspension and is not end-to-end delivery performance

The benchmark appends each yielded `gen_time`, excludes the first frame, averages the rest, and divides by `mimi_frame_ms` ([`voxtream/utils/benchmark/runner.py:128-178`](../../voxtream/utils/benchmark/runner.py#L128-L178)). The consumer performs no socket send, bounded queue, audio-device write, or intentional suspension. This is useful producer/model service time, but it does not measure:

- blocking while a yielded frame is consumed;
- server queue backpressure and WebSocket serialization;
- audio output buffer scheduling and underruns;
- actual audio duration delivered per wall-clock interval;
- end-to-end request completion under realistic flow control.

The separate endurance harness can attach a playback sink, but the default headline benchmark does not ([`tests/test_benchmark_infra.py:414-441`](../../tests/test_benchmark_infra.py#L414-L441)).

**Recommendation:** rename the existing metric `producer_rtf` or `model_service_rtf`; add `wall_rtf = request_wall_time / generated_audio_duration`; add server-delivery and playback-sink tiers; report queue wait, send time, blocked-yield time, underruns, and effective delivered RTF. Do not compare tiers without labels.

### P1 — README performance claims are not linked to immutable evidence

The README says “4x faster than real-time” and “74 ms” FPL ([`README.md:14-18`](../../README.md#L14-L18)) and lists RTX 3090 compiled/uncompiled numbers ([`README.md:210-217`](../../README.md#L210-L217)). These rows do not link to committed result JSON, input manifest, exact revision, command, corpus, environment, sample count, distributions, or thermal protocol. The repository now contains benchmark artifacts and provenance machinery, but the user-facing claims do not identify which artifact substantiates them.

**Recommendation:** link every headline table row to an immutable, schema-validated artifact and manifest; include commit, dirty state, hardware/driver, package lock, corpus hash, text mode, warm/cold policy, sample count, distribution, and metric definition. Mark historical/paper numbers separately from current-code measurements.

### P1 — No tracked CI pipeline

No `.github/workflows` or other conventional tracked CI configuration was found during repository inspection. Pre-commit config is local tooling, not proof that checks run on pushes/releases. Consequently tests, Python-version compatibility, package builds, metadata validation, and artifact-provenance checks are not visibly enforced.

**Recommendation:** add CI with a fast model-free required lane, packaging lane, platform/version matrix, and optional hardware/nightly lanes. Protect releases on passing CI and publish test/build attestations.

### P1 — Declared Python 3.9 support conflicts with Python 3.10 language/API requirements

Package metadata declares `requires-python = ">=3.9"` ([`pyproject.toml:17`](../../pyproject.toml#L17)), but code uses PEP 604 union syntax (`str | Iterator[str]`) ([`voxtream/server.py:360-365`](../../voxtream/server.py#L360-L365)) and `zip(..., strict=False)` ([`voxtream/dataset.py:28-36`](../../voxtream/dataset.py#L28-L36)), both Python 3.10-era requirements. Tooling targets Python 3.11 for Black and mypy ([`pyproject.toml:86-101`](../../pyproject.toml#L86-L101)), so a Python 3.9 incompatibility can pass local checks.

**Impact:** installers on 3.9 may accept the wheel/sdist and fail during import or execution.

**Recommendation:** raise `requires-python` to the actual minimum, likely `>=3.10` after a complete syntax/API scan, add classifiers, and test the minimum and newest supported versions. Alternatively backport syntax/APIs and enforce 3.9 CI.

### P1 — Dependency declarations drift and do not define a reproducible install

`requirements.txt` includes training/runtime packages such as `lightning`, `hydra-core`, and `tensorboard` ([`requirements.txt:7-18`](../../requirements.txt#L7-L18)), while project dependencies omit them but add `pandas`, `websockets`, and `sounddevice` ([`pyproject.toml:33-60`](../../pyproject.toml#L33-L60)). Installing from pip may therefore expose `voxtream/train.py` in the source package without its dependencies; installing requirements produces a different environment. Many dependencies are exact pins, others broad ranges, and there is no lockfile with transitive hashes.

**Recommendation:** define one source of truth with extras such as `server`, `train`, `eval`, `apple`, and `dev`; generate a hash-locked environment for supported platforms; test each documented install path; automate drift detection between generated requirements and project metadata.

### P1 — Package/resource lookup assumes repository current working directory

The server opens `configs/generator.json` and `configs/speaking_rate.json` as relative paths during lifespan ([`voxtream/server.py:180-188`](../../voxtream/server.py#L180-L188)). Benchmark defaults similarly use relative `configs/...` and `assets/...` paths ([`voxtream/benchmark.py:102-118`](../../voxtream/benchmark.py#L102-L118)). `MANIFEST.in` includes config JSON and benchmark WAV/CSV files ([`MANIFEST.in:2-6`](../../MANIFEST.in#L2-L6)), but inclusion in an sdist does not make top-level files reliably available relative to an arbitrary user's CWD, and wheel data configuration is not explicit.

**Impact:** installed console scripts can fail unless launched from a checkout/repository-like directory.

**Recommendation:** place defaults inside the `voxtream` package, declare package data, and resolve with `importlib.resources`; allow explicit CLI/env overrides; build a wheel and run every lightweight entry point from an empty temporary directory in CI.

### P1 — License and manifest metadata are inconsistent

`pyproject.toml` asks setuptools to include `LICENSE` ([`pyproject.toml:5-6`](../../pyproject.toml#L5-L6)) and declares MIT text/classifier ([`pyproject.toml:13-30`](../../pyproject.toml#L13-L30)), while the repository has `LICENSE-MIT` and `LICENSE-APACHE`, not the referenced singular file. `MANIFEST.in` does not include either license, `NOTICE`, or attribution files ([`MANIFEST.in:2-7`](../../MANIFEST.in#L2-L7)). The README describes Apache-licensed Depth Transformer code, a `NOTICE`, and `ATTRIBUTION.md` obligations ([`README.md:223-229`](../../README.md#L223-L229)), but packaging rules do not visibly ensure those files ship.

**Recommendation:** adopt an SPDX-compatible license expression/metadata appropriate to the distribution, explicitly include all required license/notice/attribution files in sdist and wheel, and verify with `twine check` plus archive-content tests. Resolve any references to absent files.

### P2 — Mypy enforcement is substantially weakened

Mypy is configured with `ignore_missing_imports`, implicit optional behavior, unused-ignore warnings disabled, and a broad list of disabled error codes including argument, assignment, attribute, operator, override, return, and union errors ([`pyproject.toml:99-119`](../../pyproject.toml#L99-L119)). These suppress classes of defects especially relevant to optional templates, device/backend polymorphism, and protocol payloads.

**Recommendation:** establish a typed core baseline, re-enable categories incrementally, use per-module overrides for unavoidable third-party gaps, require explicit `Any` boundaries, and fail CI on regressions in the tightened subset.

### P2 — Test breadth is uneven and hardware evidence is not a portable CI contract

The suite is rich in Orion/backend/protocol tests and benchmark-infrastructure unit tests, but training tests are sparse; package-install tests, Python-minimum tests, server abuse/timeout tests, and documented-command smoke tests are not evident. Some tests necessarily depend on Apple or model assets, which should be isolated from fast portable gates rather than making CI all-or-nothing.

**Recommendation:** mark tests by capability (`unit`, `package`, `network`, `model`, `cuda`, `mps`, `ane`, `slow`), ensure the default lane is fully offline/model-free, and publish separate hardware evidence with explicit skip/failure semantics.

### P2 — Benchmark corpus and claim governance need explicit versioning

The CLI freezes the corpus for each qualified run ([`voxtream/benchmark.py:43-70`](../../voxtream/benchmark.py#L43-L70)), which is strong, but the README table does not state corpus version or whether the first row is warmup. Aggregate RTF averages per-case RTF values equally ([`voxtream/utils/benchmark/runner.py:316-321`](../../voxtream/utils/benchmark/runner.py#L316-L321)); this differs from a frame-weighted or audio-duration-weighted aggregate when case lengths differ.

**Recommendation:** define canonical corpus versions, aggregation weighting, warmup policy, outlier policy, thermal state, repetitions, confidence intervals, and pass/fail thresholds in a versioned benchmark specification.

## CI and dependency flow

```mermaid
flowchart TD
    PR[Pull request] --> Fast[Offline fast lane\nruff/black/mypy subset/unit tests]
    PR --> Py[Python matrix\nminimum + newest]
    PR --> Pkg[Build sdist + wheel]
    Pkg --> Meta[twine metadata/license checks]
    Pkg --> Clean[Install in clean env/CWD\nentry-point smoke tests]
    PR --> Sec[Dependency audit + lock drift\nartifact safe-loading tests]
    Fast --> Gate[Required merge gate]
    Py --> Gate
    Meta --> Gate
    Clean --> Gate
    Sec --> Gate
    Gate --> Nightly[Nightly model/eval benchmarks]
    Nightly --> GPU[CUDA lane]
    Nightly --> Apple[MPS/ANE lane]
    GPU --> Evidence[Signed immutable result + manifest]
    Apple --> Evidence
    Evidence --> Claims[README/release claims link to evidence]
```

## Release state model

```mermaid
stateDiagram-v2
    [*] --> Source
    Source --> Checked: lint/type/unit gates pass
    Checked --> Built: sdist + wheel
    Built --> Rejected: metadata/license/resource failure
    Built --> Installed: clean isolated install
    Installed --> Smoked: console scripts from non-repo CWD
    Smoked --> Tested: supported Python/platform matrix
    Tested --> Benchmarked: optional hardware evidence
    Benchmarked --> Released: signed artifacts + linked claims
    Tested --> Released: release without new hardware claim
    Rejected --> Source: fix
    Released --> [*]
```

## Performance and evidence model

A complete streaming report should distinguish:

- **Cold FPL:** first request after process/model initialization;
- **Warm FPL:** request start to first delivered packet after warmup;
- **Producer/model service RTF:** current mean generation time per steady frame divided by 80 ms;
- **Wall RTF:** wall request time divided by generated audio duration;
- **Delivered RTF:** client-observed receipt/playback time divided by audio duration;
- **Queue delay and concurrency:** especially for the serialized server;
- **tail latency:** p95/p99/max frame interval and deadline misses;
- **quality:** objective/subjective quality must accompany aggressive compilation/quantization comparisons;
- **thermal endurance:** sustained behavior, power mode, throttling, and underruns.

The existing infrastructure supports several of these building blocks, but claims should state exactly which tier they represent.

## Recommended CI matrix

| Lane | Environment | Required | Commands/intent |
|---|---|---:|---|
| Style/type | Linux, minimum Python | Yes | Black check, Ruff, progressively strict mypy |
| Unit | Linux, min + newest Python | Yes | Offline/model-free tests, server fakes, dataset boundaries |
| Packaging | Linux | Yes | build sdist/wheel, `twine check`, inspect licenses/resources |
| Clean install | Linux/macOS | Yes | install wheel, run imports/help from empty CWD |
| Dependency | Linux | Yes | lock consistency, vulnerability/license audit |
| CUDA smoke | pinned runner | Optional/nightly | tiny inference/training/benchmark smoke |
| Apple MPS | Apple Silicon | Optional/nightly | MLX/MPS tests and qualified evidence |
| ANE/private | authorized runner | Manual/nightly | never required for portable PR CI; signed evidence only |

## Tests/evidence to add

1. Assert declared minimum Python can parse/import all modules.
2. Build and inspect both archives for configs, assets, licenses, notice, attribution, and `VERSION`.
3. Install the wheel into a clean virtual environment and invoke `--help`/model-free paths outside the repository.
4. Test dependency extras and prevent requirements/metadata drift.
5. Add benchmark tests proving the distinction between producer, wall, and delivered RTF under a sleeping/backpressured consumer.
6. Validate every README performance row points to a present, valid manifest/result pair.
7. Add training dataset boundary/security tests identified in report 08.
8. Add server size-limit/timeout/error-schema tests identified in report 07.
9. Enforce provenance validation for committed benchmark JSON in CI.
10. Produce a release artifact bill of materials and checksums.

## Prioritized recommendations

1. **P1:** Correct the Python support declaration and enforce it in CI.
2. **P1:** Add tracked required CI, clean-wheel tests, and release gates.
3. **P1:** Clarify RTF semantics; add wall/delivered tiers and link claims to evidence.
4. **P1:** Unify dependencies/extras and introduce reproducible locks.
5. **P1:** Fix package-resource and license/MANIFEST behavior, then test archive contents.
6. **P2:** Tighten mypy incrementally and formalize test capability markers.
7. **P2:** Version benchmark corpus, aggregation, thermal, and claim policies.

## Limitations

This review did not build/install the package, query package indexes, run tests, execute benchmarks, or validate remote paper/Hugging Face claims. “No tracked CI” is based on the inspected worktree and conventional CI locations; an external CI system may exist, but it is not discoverable or enforceable from the repository itself.
