"""Golden tensor capture for cross-device regression detection.

A ``GoldenCapture`` records intermediate tensors produced during generation
at well-defined probe points inside ``Model.generate_frame``. The captured
trace can be serialized to disk and compared against a reference trace
produced on another device or backend.

The probe contract is intentionally minimal — the Model calls
``capture(name, tensor)`` at fixed points; this class handles hashing,
storage and serialization. Tensors are moved to CPU and converted to
``float32`` (for floats) or kept as-is (for ints) before hashing so the
trace is device-agnostic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class CapturedTensor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    tensor_hash: str
    frame_index: int | None = None
    array: np.ndarray | None = None  # only populated when store_arrays=True


@dataclass
class GoldenCapture:
    """Collects intermediate tensors during one generation request.

    Parameters
    ----------
    store_arrays
        When ``True``, the raw tensor data is retained in memory and written
        to a ``.npz`` file on ``save()``. When ``False``, only shape/dtype/hash
        metadata is kept (useful for large traces or memory-constrained runs).
    """

    store_arrays: bool = True
    probes: list[CapturedTensor] = field(default_factory=list)
    _frame_index: int | None = None

    def set_frame_index(self, idx: int | None) -> None:
        self._frame_index = idx

    def __call__(self, name: str, tensor) -> None:
        """Allow a capture instance to be passed directly as a probe callback."""
        self.capture(name, tensor)

    def capture(self, name: str, tensor) -> None:
        """Record a tensor-like object with the PyTorch detach/CPU protocol."""
        cpu_tensor = tensor.detach().cpu()
        if cpu_tensor.is_floating_point():
            try:
                import torch

                if hasattr(cpu_tensor, "to"):
                    cpu_tensor = cpu_tensor.to(torch.float32)
            except ImportError:
                pass
        arr = cpu_tensor.numpy()
        h = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
        self.probes.append(
            CapturedTensor(
                name=name,
                shape=tuple(tensor.shape),
                dtype=str(tensor.dtype),
                tensor_hash=h,
                frame_index=self._frame_index,
                array=arr.copy() if self.store_arrays else None,
            )
        )

    def metadata(self) -> list[dict]:
        return [
            {
                "name": p.name,
                "shape": list(p.shape),
                "dtype": p.dtype,
                "hash": p.tensor_hash,
                "frame": p.frame_index,
            }
            for p in self.probes
        ]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "num_probes": len(self.probes),
            "probes": self.metadata(),
        }
        meta_path = path.with_suffix(".manifest.json")
        with open(meta_path, "w") as f:
            json.dump(manifest, f, indent=2)
        if self.store_arrays:
            arrays = {
                f"{i}_{p.name}": p.array
                for i, p in enumerate(self.probes)
                if p.array is not None
            }
            if arrays:
                np.savez(path, **arrays)

    def reset(self) -> None:
        self.probes.clear()
        self._frame_index = None


def compare_golden(
    reference: Path | str,
    candidate: GoldenCapture,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> dict[str, object]:
    """Compare a candidate capture against a reference manifest on disk.

    Returns a dict with ``match``, ``num_compared``, ``mismatches`` and
    ``per_probe`` details.
    """
    ref_path = Path(reference)
    meta_path = ref_path.with_suffix(".manifest.json")
    with open(meta_path) as f:
        ref_manifest = json.load(f)

    ref_probes = ref_manifest["probes"]
    cand_probes = candidate.metadata()
    array_path = ref_path if ref_path.suffix == ".npz" else ref_path.with_suffix(".npz")
    reference_arrays = np.load(array_path) if array_path.exists() else None

    mismatches: list[dict] = []
    compared = 0
    for index, (ref, cand) in enumerate(zip(ref_probes, cand_probes)):
        compared += 1
        identity_matches = all(
            ref[key] == cand[key] for key in ("name", "shape", "dtype", "frame")
        )
        values_match = ref["hash"] == cand["hash"]
        if not values_match and reference_arrays is not None:
            reference_array = reference_arrays[f"{index}_{ref['name']}"]
            candidate_array = candidate.probes[index].array
            if candidate_array is not None:
                if np.issubdtype(reference_array.dtype, np.floating):
                    values_match = bool(
                        np.allclose(reference_array, candidate_array, rtol=rtol, atol=atol)
                    )
                else:
                    values_match = bool(np.array_equal(reference_array, candidate_array))
        if not identity_matches or not values_match:
            mismatches.append(
                {
                    "name": ref["name"],
                    "frame": ref["frame"],
                    "identity_matches": identity_matches,
                    "ref_hash": ref["hash"],
                    "cand_hash": cand["hash"],
                }
            )

    return {
        "match": len(mismatches) == 0
        and len(ref_probes) == len(cand_probes),
        "num_compared": compared,
        "num_reference": len(ref_probes),
        "num_candidate": len(cand_probes),
        "mismatches": mismatches,
    }
