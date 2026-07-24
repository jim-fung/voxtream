"""Generate and validate direct-ANE layer-spike binding plans.

The plan is a checked hand-off to Orion's private runtime, not an execution
adapter. It makes surface shape/order/packing requirements reviewable before
any MIL compilation consumes the finite ANE compiler budget.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from voxtream.backends.orion import DECODE_BUCKET, OrionLayerSpike


@dataclass(frozen=True)
class OrionBinding:
    name: str
    declared_shape: tuple[int, int, int, int]
    allocation_shape: tuple[int, int, int, int]
    dtype: str = "float16"
    layout: str = "packed-NCHW-prefix"
    packed_prefix: bool = True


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
    """Return a single-input/single-output fp16 layer plan for depth decoding."""
    if layer < 0 or layer >= 4:
        raise ValueError("VoXtream depth layer must be in [0, 3]")
    if bucket != DECODE_BUCKET:
        raise ValueError(f"ANE depth layer requires the fixed bucket {DECODE_BUCKET}")
    spike = OrionLayerSpike(sequence_bucket=bucket, input_shape=(1, 1024, 1, bucket))
    shape = spike.input_shape
    # One input/output avoids multi-surface ordering at this initial spike;
    # names are nevertheless kept alphabetical for the future multi-I/O ABI.
    return OrionLayerPlan(
        layer=layer,
        channels=spike.channels,
        bucket=bucket,
        inputs=(OrionBinding("hidden", shape, shape),),
        outputs=(OrionBinding("hidden_out", shape, shape),),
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
                raise ValueError("ANE depth tensors must use the fixed sequence bucket")
            if binding.dtype != "float16" or binding.layout != "packed-NCHW-prefix":
                raise ValueError("ANE depth tensors must use packed NCHW float16")
            if not binding.packed_prefix:
                raise ValueError("ANE data must be packed at the IOSurface prefix")
    if plan.attention != "manual_qk_softmax_v":
        raise ValueError("ANE masked SDPA is forbidden; use manual causal attention")


def save_plan(plan: OrionLayerPlan, path: Path | str) -> None:
    import json

    validate_plan(plan)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n")
