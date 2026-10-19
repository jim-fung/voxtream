# Orion ANE Contract and Artifact Review

## Scope and evidence status

This review covers the cross-repository contract between the current VoXtream worktree and the sibling Orion checkout. It is a static review only: no live ANE compile, model execution, network access, or budget-consuming command was run.

Evidence status at review time:

- VoXtream HEAD: `d6fab6450cf4450d466373dc1cb58cd5ea09feb0` (2026-08-03); the worktree is **dirty** in [`export.py`](../../voxtream/backends/orion/export.py#L39) and [`packed_export.py`](../../voxtream/backends/orion/packed_export.py#L1).
- Orion HEAD: `4be8b241c0f15eb6ca2c1209ade65ffb66a98c1a` (2026-08-03); the worktree is **dirty** in `compiler/kernel_adapter.m`.
- Findings about schema 1.6 and raw runtime artifacts are therefore **dirty-worktree findings**, not committed release behavior.
- Historical benchmark JSON is evidence about the recorded revision and method inside each artifact, not automatically evidence about either current dirty tree.

## Executive findings

| Severity | Finding | Status |
|---|---|---|
| **P0** | The dirty exporter emits depth-export schema 1.6, while the capability gate and Orion canonical loader require exactly 1.5. A newly exported artifact can validate in Python yet be rejected before native execution. | Confirmed in current dirty source |
| **P1** | Schema 1.6 makes `audio_embeddings.weight` and `audio_head` mandatory in the NPZ and also emits raw copies. This breaks older manifests/archives under the current validator and duplicates roughly 260 MB decimal of payload. | Confirmed in current dirty source; size is shape-derived |
| **P1** | `create_packed_export()` defaults to rebuilding only layer 0, but the native seqpack worker loops over four per-layer seqpack blobs/manifests. The producer and consumer inventories are mismatched. | Confirmed in current source |
| **P1** | The reviewed Orion tree contains plan-aware seqpack helpers, but the startup loop shown in the same file calls them inconsistently. This is dirty-tree/integration risk and must be resolved before treating seqpack as production-qualified. | Confirmed static inconsistency; build not run |
| **P2** | The canonical aggregate contract is otherwise unusually strong: path containment, exact layer coverage, chunk count, hashes, offset monotonicity, chunk-header validation, finalized binding plans, and plan-aware compilation are all explicit. | Strength |

## Contract map

```mermaid
flowchart LR
    C[Checkpoint: fp32 tensors] --> E[VoXtream exporter]
    E --> N[depth_weights.npz]
    E --> R[raw audio_embeddings/audio_head]
    E --> A[4 canonical aggregate blobs]
    E --> M[depth_export.manifest.json]
    M --> V[Python archive validator]
    M --> P[Capability probe]
    M --> O[Orion canonical loader]
    A --> O
    O --> B[Finalized binding plan]
    B --> X[orion_compile_mil_with_plan]

    E -. dirty emits 1.6 .-> M
    P -. exact 1.5 only .-> F1[Reject]
    O -. exact 1.5 only .-> F2[Reject]
```

The split is concrete: the exporter defines 1.6 at [`export.py:39-54`](../../voxtream/backends/orion/export.py#L39), whereas the selection-time capability probe accepts only 1.5 at [`capability.py:252-265`](../../voxtream/backends/orion/capability.py#L252), and Orion's canonical artifact loader likewise compares exactly against 1.5 at [`depth_canonical.m:101-109`](../../../Orion/apps/cli/commands/depth_canonical.m#L101).

## Strengths

1. **Transactional export.** The exporter refuses to overwrite an existing directory, writes into a staging directory, validates the result, and atomically renames it only after success. Failure removes staging output ([`export.py:260-267`](../../voxtream/backends/orion/export.py#L260), [`export.py:446-455`](../../voxtream/backends/orion/export.py#L446)).
2. **Source provenance and content identity.** The manifest records source artifact hashes plus both repository revisions and dirty flags ([`export.py:336-348`](../../voxtream/backends/orion/export.py#L336)); the manifest has a canonical identity hash ([`export.py:109-115`](../../voxtream/backends/orion/export.py#L109)).
3. **Four-layer canonical aggregate inventory.** The exporter emits and records all depth layers, preserving the legacy layer-0 record while adding an exact `layers[]` inventory ([`export.py:329-335`](../../voxtream/backends/orion/export.py#L329), [`export.py:414-443`](../../voxtream/backends/orion/export.py#L414)).
4. **Fail-closed aggregate validation.** Python checks exact layer coverage, path containment, sidecars, file hashes, payload sizes, and chunk counts ([`export.py:637-697`](../../voxtream/backends/orion/export.py#L637)). Orion independently checks export-root containment, schema, four-layer coverage, file/sidecar hashes, 16 chunks, monotonic non-overlap, and each BLOBFILE chunk header ([`depth_canonical.m:45-57`](../../../Orion/apps/cli/commands/depth_canonical.m#L45), [`depth_canonical.m:101-163`](../../../Orion/apps/cli/commands/depth_canonical.m#L101), [`depth_canonical.m:164-210`](../../../Orion/apps/cli/commands/depth_canonical.m#L164)).
5. **Logical versus physical ABI is documented and validated.** The Python plan distinguishes logical bucket 16 from physical sequence 32 and validates packed-prefix layout and allocation shape ([`plan.py:47-74`](../../voxtream/backends/orion/plan.py#L47), [`plan.py:77-107`](../../voxtream/backends/orion/plan.py#L77)).
6. **References chain all four layers.** The exporter records logical and packed layer inputs/outputs and verifies that every next layer input exactly equals the prior output ([`export.py:161-205`](../../voxtream/backends/orion/export.py#L161), [`export.py:955-976`](../../voxtream/backends/orion/export.py#L955)).

## Detailed findings

### P0 — Schema 1.6 producer is incompatible with active consumers

The dirty exporter declares:

- current `voxtream.orion.depth-export/1.6`;
- previous `1.5`;
- runtime artifacts and expanded ANE references as current-schema behavior.

See [`export.py:39-64`](../../voxtream/backends/orion/export.py#L39).

However:

- the capability gate returns failure unless the manifest is exactly 1.5 ([`capability.py:252-265`](../../voxtream/backends/orion/capability.py#L252));
- Orion canonical loading fails `root-manifest-contract` unless exactly 1.5 ([`depth_canonical.m:101-109`](../../../Orion/apps/cli/commands/depth_canonical.m#L101));
- backend selection invokes that capability manifest gate before constructing the adapter ([`selection.py:159-177`](../../voxtream/backends/orion/selection.py#L159)).

Therefore, a new dirty-tree export can pass `validate_depth_export_manifest()` and still be impossible to select or consume. This is a release-blocking compatibility split, not a documentation-only mismatch.

**Recommendation:** define one compatibility function or generated schema table shared by exporter, capability probe, and native loader. If 1.6 is additive, explicitly accept `{1.5, 1.6}` in both consumers and test both. If it is breaking, introduce a negotiated native capability/version and reject at export creation with a precise consumer requirement rather than producing unusable artifacts.

### P1 — Runtime artifacts break backward validation and duplicate storage

The dirty exporter now includes `audio_embeddings.weight` and `audio_head` in `depth_weights.npz` ([`export.py:281-296`](../../voxtream/backends/orion/export.py#L281)), then emits byte-identical raw fp32 files and records them under `runtime_artifacts` ([`export.py:298-318`](../../voxtream/backends/orion/export.py#L298), [`export.py:408-410`](../../voxtream/backends/orion/export.py#L408)). Validation requires both archive keys and the exact two-file runtime inventory for every accepted current/previous manifest ([`export.py:515-570`](../../voxtream/backends/orion/export.py#L515)).

Shape-derived payload model:

- embeddings: `32800 × 1024 × 4 = 134,348,800` bytes;
- audio head: `15 × 1024 × 2050 × 4 = 125,952,000` bytes;
- raw total: `260,300,800` bytes, about **260.3 MB decimal / 248.2 MiB**;
- because the same arrays also reside in the NPZ, the export carries approximately another copy (subject to ZIP compression; model weights usually compress poorly).

The compatibility issue is broader than disk use. `PREVIOUS_SCHEMA_VERSION` is 1.5, but validation still unconditionally requires the new embedding key and `runtime_artifacts`. A genuine older 1.5 export that lacks them is accepted by schema dispatch and then rejected by the new inventory rules. Existing tests shown for older schemas focus on ANE-reference inventory, not a full legacy 1.5 archive with the old weight set ([`test_orion_export.py:165-215`](../../tests/test_orion_export.py#L165)).

**Recommendation:** make requirements schema-indexed. For example, validate old 1.5 according to its frozen contract, require runtime artifacts only for 1.6, and provide an explicit upgrade tool. Consider excluding runtime-only tensors from the NPZ or using hard links/reflinks/content-addressed blobs where supported. At minimum, record whether duplication is intentional and enforce total-size expectations.

### P1 — Packed exporter produces one layer while native seqpack expects four

`create_packed_export()` has `layer: int = 0`, builds one `layer{layer}_seqpack.blob`, one sidecar, and one manifest record ([`packed_export.py:87-102`](../../voxtream/backends/orion/packed_export.py#L87), [`packed_export.py:130-185`](../../voxtream/backends/orion/packed_export.py#L130), [`packed_export.py:204-232`](../../voxtream/backends/orion/packed_export.py#L204)). Its CLI also defaults to layer 0 ([`packed_export.py:241-255`](../../voxtream/backends/orion/packed_export.py#L241)).

By contrast, native `depth-serve --seqpack` loops over all four layers and loads `weights/layer%d_seqpack.blob` ([`depth_serve.m:360-385`](../../../Orion/apps/cli/commands/depth_serve.m#L360)). This aligns with protocol-v2 readiness, which promises four startup compiles and 15 invocations per each of four layer programs ([`persistent_worker.py:757-771`](../../voxtream/backends/orion/persistent_worker.py#L757), [`persistent_worker.py:936-940`](../../voxtream/backends/orion/persistent_worker.py#L936)).

A default packed export is thus structurally incomplete for the native persistent seqpack worker.

```mermaid
flowchart TD
    S[Source canonical export: layers 0..3] --> P[create_packed_export default]
    P --> L0[layer0_seqpack.blob + sidecar]
    P -. no loop .-> M1[No layer1 seqpack artifact]
    P -. no loop .-> M2[No layer2 seqpack artifact]
    P -. no loop .-> M3[No layer3 seqpack artifact]
    W[Native seqpack startup] --> Q0[Load layer0]
    W --> Q1[Load layer1]
    W --> Q2[Load layer2]
    W --> Q3[Load layer3]
    L0 --> Q0
    M1 --> X[Startup failure]
    M2 --> X
    M3 --> X
```

**Recommendation:** make the normal API generate all layers atomically and record an exact `layers[]` seqpack inventory. If single-layer generation is needed for diagnostics, name it explicitly (for example `create_packed_layer_probe`) and mark the result non-runnable by `depth-serve`.

### P1 — Seqpack plan verification is inconsistent in the reviewed Orion tree

The reviewed native file contains strong helpers that generate a finalized plan from the same rewritten graph and compile via `orion_compile_mil_with_plan` ([`depth_serve.m:130-166`](../../../Orion/apps/cli/commands/depth_serve.m#L130), [`depth_serve.m:169-204`](../../../Orion/apps/cli/commands/depth_serve.m#L169)). This is the desired production contract.

Yet the startup block shown at [`depth_serve.m:360-375`](../../../Orion/apps/cli/commands/depth_serve.m#L360) calls `generate_seqpack_mil(...)` and invokes `compile_seqpack_layer(...)` without the plan parameter required by the helper signature. Because Orion is dirty and no build was run, this report does not claim which edit is intended or whether another macro/version masks it. It does show the current read-only snapshot is internally inconsistent and cannot be used as evidence that seqpack always takes the finalized-plan path.

Historical ORX-005 test evidence also used plan verification for layer 0 but aliased that single program to layers 1–3 and compiled final norm through raw `orion_compile_mil` ([`test_voxtream_seqpack_depth_loop_ane.m:201-238`](../../../Orion/tests/test_voxtream_seqpack_depth_loop_ane.m#L201)). That test must not be generalized into a four-layer canonical-plan qualification.

**Recommendation:** resolve the helper/call-site mismatch; add a compiler-only/static integration test asserting every seqpack layer has a finalized plan, a validated weight dictionary, and only `orion_compile_mil_with_plan` is reachable. Record plan identities per layer in evidence.

## Correctness risks and required tests

1. **Schema matrix test:** full artifact fixtures for 1.5 and 1.6 through Python validation, capability selection, and Orion canonical parsing. Expected accept/reject behavior must be identical across repositories.
2. **Legacy fixture test:** a real pre-1.6 1.5 export without embeddings/raw runtime files must either remain valid or fail with an explicit migration-required error—not a generic inventory error.
3. **Packed inventory test:** default packed export must produce exactly layers 0–3, each with 9 weights + 7 constants, unique layer weights, hashes, and path-safe sidecars.
4. **Consumer completeness test:** native seqpack startup against a synthetic file tree should fail before compilation when any layer artifact is missing.
5. **Plan-path test:** compiler-only instrumentation should prove every seqpack compile is finalized-plan verified; raw compile should be forbidden outside named diagnostics.
6. **Duplication/size test:** assert expected raw byte counts and report archive/raw totals to prevent accidental multi-hundred-MB regressions.

## Limitations

- No live ANE, native build, model, network, or budget command was run.
- The Orion source was reviewed read-only and was dirty; the internal seqpack call mismatch is a static finding, not a reproduced compiler error.
- The ~260 MB figure is computed from enforced tensor shapes and fp32 element width, not from a newly generated export.
- Clickable references to Orion use a sibling-relative path from this document and assume the stated checkout layout.
