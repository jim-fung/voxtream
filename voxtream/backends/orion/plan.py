"""Generate and validate direct-ANE layer-spike binding plans.

The plan is a checked hand-off to Orion's private runtime, not an execution
adapter. It makes surface shape/order/packing requirements reviewable before
any MIL compilation consumes the finite ANE compiler budget.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from voxtream.backends.orion import ANE_EXECUTION_SEQ, DECODE_BUCKET, OrionLayerSpike


@dataclass(frozen=True)
class OrionBinding:
    name: str
    declared_shape: tuple[int, int, int, int]
    allocation_shape: tuple[int, int, int, int]
    dtype: str = "float16"
    layout: str = "packed-NCHW-prefix"
    packed_prefix: bool = True
    packed_prefix_elements: int = 0
    # G009: aggregate-BLOBFILE chunk binding. None for single-tensor files
    # (the legacy path). When "aggregate", this binding's tensor lives at
    # chunk_offset within the physical file at blob_path.
    blob_source: str | None = None       # "aggregate", "single", or None
    blob_path: str | None = None         # path to the physical BLOBFILE
    chunk_offset: int | None = None      # absolute byte offset of this tensor's payload
    chunk_payload_bytes: int | None = None


@dataclass(frozen=True)
class OrionLayerPlan:
    layer: int
    channels: int
    bucket: int
    inputs: tuple[OrionBinding, ...]
    outputs: tuple[OrionBinding, ...]
    prohibited_ops: tuple[str, ...] = ("concat", "gelu", "masked_sdpa", "conv_bias")
    attention: str = "manual_qk_softmax_v"

    def to_dict(self) -> dict:
        return asdict(self)


def create_depth_layer_plan(layer: int, *, bucket: int = DECODE_BUCKET) -> OrionLayerPlan:
    """Return a single-input/single-output fp16 layer plan for depth decoding.

    The plan models both the *logical* token count (``bucket=16``, matching
    ``DEPTH_SPEC.max_seq_len``) and the *physical* ANE execution surface
    (``ANE_EXECUTION_SEQ=32``).  Tokens ``[bucket, execution_seq)`` are
    zero-padding whose outputs are discarded at readback.
    """
    if layer < 0 or layer >= 4:
        raise ValueError("VoXtream depth layer must be in [0, 3]")
    if bucket != DECODE_BUCKET:
        raise ValueError(f"ANE depth layer requires the fixed bucket {DECODE_BUCKET}")
    spike = OrionLayerSpike(sequence_bucket=bucket)
    logical = spike.input_shape          # (1, 1024, 1, 16)
    physical = spike.allocation_shape    # (1, 1024, 1, 32)
    # One input/output avoids multi-surface ordering at this initial spike;
    # names are nevertheless kept alphabetical for the future multi-I/O ABI.
    return OrionLayerPlan(
        layer=layer,
        channels=spike.channels,
        bucket=bucket,
        inputs=(OrionBinding(
            "hidden", logical, physical, packed_prefix_elements=bucket,
        ),),
        outputs=(OrionBinding(
            "hidden_out", logical, physical, packed_prefix_elements=bucket,
        ),),
    )


def validate_plan(plan: OrionLayerPlan) -> None:
    """Reject any plan that violates documented Orion ABI invariants."""
    if plan.bucket != DECODE_BUCKET:
        raise ValueError("depth layer plan must use Orion's fixed decode bucket")
    for bindings in (plan.inputs, plan.outputs):
        names = [binding.name for binding in bindings]
        if names != sorted(names):
            raise ValueError("ANE bindings must be alphabetical by MIL name")
        allocation_shapes = {binding.allocation_shape for binding in bindings}
        if len(allocation_shapes) != 1:
            raise ValueError("multi-surface ANE allocations must have equal sizes")
        for binding in bindings:
            if binding.declared_shape[0] != 1 or binding.declared_shape[2] != 1:
                raise ValueError("ANE tensors must be [1, C, 1, S]")
            if binding.declared_shape[3] != DECODE_BUCKET:
                raise ValueError("ANE depth tensors must use the fixed logical sequence bucket")
            if binding.allocation_shape[3] != ANE_EXECUTION_SEQ:
                raise ValueError(
                    "ANE allocation must use the physical execution sequence "
                    f"({ANE_EXECUTION_SEQ}), not the logical bucket"
                )
            if binding.allocation_shape[3] < binding.declared_shape[3]:
                raise ValueError("ANE allocation must be at least as large as the declared shape")
            if binding.packed_prefix_elements != DECODE_BUCKET:
                raise ValueError("packed_prefix_elements must equal the logical bucket")
            if binding.dtype != "float16" or binding.layout != "packed-NCHW-prefix":
                raise ValueError("ANE depth tensors must use packed NCHW float16")
            if not binding.packed_prefix:
                raise ValueError("ANE data must be packed at the IOSurface prefix")
    if plan.attention != "manual_qk_softmax_v":
        raise ValueError("ANE masked SDPA is forbidden; use manual causal attention")

    # G009: validate aggregate-BLOBFILE chunk bindings if present.
    all_bindings = list(plan.inputs) + list(plan.outputs)
    blob_sources = {b.blob_source for b in all_bindings}
    # If any binding uses a blob_source, all must (no mixing).
    if blob_sources and len(blob_sources) > 1:
        raise ValueError(
            "plan mixes blob_source types; all bindings must use the same source"
        )
    if blob_sources:
        source = blob_sources.pop()
        if source == "aggregate":
            # Every binding must have blob_path, chunk_offset, chunk_payload_bytes.
            for b in all_bindings:
                if not b.blob_path:
                    raise ValueError(f"aggregate binding {b.name!r} lacks blob_path")
                if b.chunk_offset is None or b.chunk_offset < 128:
                    raise ValueError(
                        f"aggregate binding {b.name!r} chunk_offset must be >= 128 "
                        "(past the BLOBFILE header)"
                    )
                if b.chunk_payload_bytes is None or b.chunk_payload_bytes <= 0:
                    raise ValueError(
                        f"aggregate binding {b.name!r} chunk_payload_bytes must be positive"
                    )
            # Check non-overlapping offsets across all bindings sharing a blob_path.
            _check_chunk_offsets_non_overlapping(all_bindings)
        elif source == "single":
            for b in all_bindings:
                if not b.blob_path:
                    raise ValueError(f"single-tensor binding {b.name!r} lacks blob_path")
        elif source is not None:
            raise ValueError(f"unknown blob_source: {source!r}")


def _check_chunk_offsets_non_overlapping(bindings: list[OrionBinding]) -> None:
    """Ensure aggregate chunk offsets within the same blob_path don't overlap.

    Each chunk occupies [offset, offset + CHUNK_HEADER_SIZE + payload_bytes)
    in the physical file: a 64-byte per-chunk header followed by the payload.
    """
    from voxtream.backends.orion.blobs import _CHUNK_HEADER_SIZE

    by_blob: dict[str, list[OrionBinding]] = {}
    for b in bindings:
        by_blob.setdefault(b.blob_path, []).append(b)
    for blob_path, group in by_blob.items():
        intervals = sorted(
            ((b.chunk_offset, b.chunk_offset + _CHUNK_HEADER_SIZE + b.chunk_payload_bytes, b.name) for b in group),
            key=lambda x: x[0],
        )
        for i in range(1, len(intervals)):
            if intervals[i][0] < intervals[i - 1][1]:
                raise ValueError(
                    f"aggregate chunk {intervals[i][2]!r} overlaps "
                    f"{intervals[i - 1][2]!r} in {blob_path}"
                )


def save_plan(plan: OrionLayerPlan, path: Path | str) -> None:
    import json

    validate_plan(plan)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n")
