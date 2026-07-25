#!/usr/bin/env python3
"""Three-way Torch vs MLX(MPS) vs ANE numerical parity for depth layer 0.

Produces ``benchmarks/orion-g009-three-way-parity.json`` from the plan-verified
export at ``benchmarks/orion-depth-export-v16/``.

The three sides are:
  * **Torch**   - the CPU float32 layer-0 reference retained in the export.
  * **MLX(MPS)** - the same Torch depth layer re-run on Apple's Metal backend
    (``device='mps'``), standing in for the MLX production numerics path.
  * **ANE**     - the layer-0 output tensors actually produced by the
    plan-verified Orion private-ANE compile on M5 Pro hardware.

For each of the two fixture batches we compute pairwise max_abs and rel_l2 on the
contract-valid logical tokens ``[0, 16)`` (padding slots ``[16, 32)`` are
contract-discarded by the Orion execution sequence).
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from voxtream.model import Model, ModelConfig
from voxtream.utils.provenance import git_is_dirty, git_revision

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = REPO_ROOT / "benchmarks" / "orion-depth-export-v16"
MANIFEST_PATH = EXPORT_DIR / "depth_export.manifest.json"
LAYER_REFERENCE_PATH = EXPORT_DIR / "depth_layer_reference.npz"
OUTPUT_PATH = REPO_ROOT / "benchmarks" / "orion-g009-three-way-parity.json"

LOGICAL_TOKENS = 16          # contract-valid output tokens per batch entry
ANE_EXECUTION_SEQ = 32       # physical sequence axis (zero-padded on the ANE)
GATE_MAX_ABS = 0.03
GATE_REL_L2 = 0.005


def load_model():
    """Load the VoXtream model exactly as the exporter does (export.py:250-260)."""
    import torch
    from safetensors.torch import load_file

    manifest = json.loads(MANIFEST_PATH.read_text())
    source = manifest["source"]
    checkpoint_path = Path(source["checkpoint"]["path"])
    model_config_path = Path(source["model_config"]["path"])

    raw_config = json.loads(model_config_path.read_text())
    config_fields = {field.name for field in fields(ModelConfig)}
    config = ModelConfig(
        **{key: value for key, value in raw_config.items() if key in config_fields}
    )
    model = Model(config).eval()
    state_dict = load_file(checkpoint_path)
    model.load_state_dict(state_dict, strict=True)
    return model, source["checkpoint"]["sha256"]


def pick_device() -> tuple[str, str]:
    """Prefer MPS (Metal) for the MLX-proxy comparison; fall back to CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps", "mps"
    return "cpu", "mps-unavailable-fallback-cpu"


def run_depth_layer_mps(model, device: str, batch: int, reference: dict) -> np.ndarray:
    """Run depth layer 0 on the Metal path for one fixture batch."""
    import torch

    layer = model.dep_former.layers[0].to(device)
    hidden = torch.from_numpy(reference["layer_0_input"][batch : batch + 1].copy()).to(device)
    positions = torch.from_numpy(reference["positions"][batch : batch + 1].copy()).to(device)
    causal_mask = torch.from_numpy(reference["causal_mask"][batch : batch + 1].copy()).to(device)

    with torch.inference_mode():
        out = layer(hidden, mask=causal_mask, input_pos=positions)
    out = out.float().cpu().numpy()  # [1, 16, 1024]
    return out


def unpack_ane_output(path: Path) -> np.ndarray:
    """Unpack one [1,1024,1,32] fp16 ANE tensor to logical [1,16,1024] float32.

    Packing is NCHW ``[1, channels=1024, 1, seq=32]``; logical token ``t`` lives
    at index ``[:, :, 0, t]``. Tokens ``[0, 16)`` are contract-valid; ``[16, 32)``
    are zero-padded execution padding and are discarded.
    """
    raw = path.read_bytes()
    packed = np.frombuffer(raw, dtype="<f2").reshape(1, 1024, 1, ANE_EXECUTION_SEQ)
    logical = packed[:, :, 0, :LOGICAL_TOKENS]            # [1, 1024, 16]
    return np.ascontiguousarray(logical).astype(np.float32).transpose(0, 2, 1)  # [1, 16, 1024]


def pairwise(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    """max_abs and rel_l2 of (cand - ref), with ref as the rel_l2 denominator."""
    ref = ref.astype(np.float32)
    cand = cand.astype(np.float32)
    diff = cand - ref
    max_abs = float(np.max(np.abs(diff)))
    denom = float(np.sum(ref ** 2))
    rel_l2 = float(np.sqrt(np.sum(diff ** 2) / denom)) if denom > 0 else 0.0
    return {"max_abs": max_abs, "rel_l2": rel_l2}


def passes_gate(metrics: dict[str, float]) -> bool:
    return metrics["max_abs"] <= GATE_MAX_ABS and metrics["rel_l2"] <= GATE_REL_L2


def main() -> None:
    import torch

    model, checkpoint_sha = load_model()
    reference = np.load(LAYER_REFERENCE_PATH)

    # Torch CPU reference outputs, already [1, 16, 1024] per batch.
    torch_out = {
        b: reference["layer_0_output"][b : b + 1].astype(np.float32).copy() for b in (0, 1)
    }

    # ANE plan-verified outputs retained from the Orion run.
    ane_out = {
        b: unpack_ane_output(
            EXPORT_DIR / "ane_references" / f"ane_plan_verified_layer0_output.batch{b}.fp16.bin"
        )
        for b in (0, 1)
    }

    device, device_note = pick_device()
    mlx_out = {b: run_depth_layer_mps(model, device, b, reference) for b in (0, 1)}

    results: dict[str, dict] = {}
    all_pass = True
    for b in (0, 1):
        # Convention: ANE is always the candidate; between Torch and MLX the
        # Torch training golden is the reference. max_abs is symmetric; rel_l2's
        # denominator is the reference tensor noted first below.
        block = {
            "torch_vs_ane": pairwise(torch_out[b], ane_out[b]),     # ref=Torch
            "mlx_vs_ane": pairwise(mlx_out[b], ane_out[b]),          # ref=MLX(MPS)
            "mlx_vs_torch": pairwise(torch_out[b], mlx_out[b]),      # ref=Torch golden
        }
        results[f"batch{b}"] = block
        # Gates apply to the two ANE comparisons; mlx_vs_torch is informational.
        for key in ("torch_vs_ane", "mlx_vs_ane"):
            if not passes_gate(block[key]):
                all_pass = False

    export_rev = (git_revision(REPO_ROOT) or "unknown")[:12]
    export_dirty = bool(git_is_dirty(REPO_ROOT))

    evidence = {
        "schema": "voxtream.orion.three-way-parity/1.0",
        "export_revision": export_rev,
        "export_dirty": export_dirty,
        "checkpoint_sha256": checkpoint_sha,
        "comparison_device": device_note,
        "gates": {"max_abs": GATE_MAX_ABS, "rel_l2": GATE_REL_L2},
        "results": results,
        "all_pass": all_pass,
    }

    OUTPUT_PATH.write_text(json.dumps(evidence, indent=2) + "\n")

    # Stdout summary table.
    print("=" * 72)
    print("Three-way parity: Torch vs MLX(MPS) vs ANE - depth layer 0")
    print(f"  device={device_note}  export_rev={export_rev}  gates: "
          f"max_abs<={GATE_MAX_ABS} rel_l2<={GATE_REL_L2}")
    print("=" * 72)
    header = f"{'batch':<7}{'comparison':<14}{'max_abs':>12}{'rel_l2':>14}{'gate':>8}"
    print(header)
    print("-" * len(header))
    for b in (0, 1):
        for key in ("torch_vs_ane", "mlx_vs_ane", "mlx_vs_torch"):
            m = results[f"batch{b}"][key]
            gated = passes_gate(m) if key != "mlx_vs_torch" else None
            tag = ("PASS" if gated else "FAIL") if gated is not None else "info"
            print(f"b{b}     {key:<14}{m['max_abs']:>12.6f}{m['rel_l2']:>14.6f}{tag:>8}")
        print("-" * len(header))
    verdict = "ALL PASS" if all_pass else "GATE FAILURE"
    print(f"verdict: {verdict}")
    print(f"wrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
