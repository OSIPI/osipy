"""Read, write and compare the baseline of the golden-output regression test.

A baseline is a directory with one ``<case id>.npz`` file for each case and
a ``manifest.json`` file. The default location is
``tests/regression/baseline/<backend>/``, which git ignores.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

BASELINE_ROOT = Path(__file__).parent / "baseline"
BACKENDS = ("cpu", "gpu")


def baseline_dir(backend: str, root: Path | None = None) -> Path:
    """Return the baseline directory of a backend."""
    return (root or BASELINE_ROOT) / backend


def set_backend(backend: str) -> None:
    """Select the CPU or the GPU for the osipy array backend."""
    from osipy.common.backend.config import GPUConfig, is_gpu_available
    from osipy.common.backend.config import set_backend as osipy_set_backend

    if backend == "gpu":
        if not is_gpu_available():
            msg = "The GPU backend is not available"
            raise RuntimeError(msg)
        osipy_set_backend(GPUConfig(force_cpu=False))
    elif backend == "cpu":
        osipy_set_backend(GPUConfig(force_cpu=True))
    else:
        msg = f"Unknown backend '{backend}'. Valid: {', '.join(BACKENDS)}"
        raise ValueError(msg)


def write_case(directory: Path, case_id: str, arrays: dict[str, np.ndarray]) -> None:
    """Write the arrays of one case."""
    np.savez_compressed(directory / f"{case_id}.npz", **arrays)


def read_case(directory: Path, case_id: str) -> dict[str, np.ndarray]:
    """Read the arrays of one case."""
    with np.load(directory / f"{case_id}.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_manifest(directory: Path, manifest: dict[str, Any]) -> None:
    """Write the manifest of a baseline."""
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def read_manifest(directory: Path) -> dict[str, Any] | None:
    """Read the manifest of a baseline, or None if there is no baseline."""
    path = directory / "manifest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def compare(
    expected: dict[str, np.ndarray], actual: dict[str, np.ndarray]
) -> list[str]:
    """Return the differences between two results, one line for each.

    The comparison is bitwise on the CPU and on the GPU. Two NaN values at
    the same position are equal.
    """
    problems: list[str] = []
    for key in sorted(set(expected) - set(actual)):
        problems.append(f"{key}: in the baseline, not in the result")
    for key in sorted(set(actual) - set(expected)):
        problems.append(f"{key}: in the result, not in the baseline")
    for key in sorted(set(expected) & set(actual)):
        want, got = expected[key], actual[key]
        if want.shape != got.shape:
            problems.append(f"{key}: shape {got.shape}, baseline {want.shape}")
            continue
        if want.dtype != got.dtype:
            problems.append(f"{key}: dtype {got.dtype}, baseline {want.dtype}")
            continue
        if not np.array_equal(want, got, equal_nan=want.dtype.kind in "fc"):
            problems.append(f"{key}: {_difference(want, got)}")
    return problems


def _difference(want: np.ndarray, got: np.ndarray) -> str:
    """Describe the size of the difference between two arrays."""
    if want.dtype.kind not in "fc":
        return f"{int(np.sum(want != got))} of {want.size} values differ"
    nan_changed = int(np.sum(np.isnan(want) != np.isnan(got)))
    finite = np.isfinite(want) & np.isfinite(got)
    if not finite.any():
        return f"values differ ({nan_changed} NaN positions changed)"
    absolute = np.abs(want[finite] - got[finite])
    scale = np.maximum(np.abs(want[finite]), np.finfo(float).tiny)
    return (
        f"max abs difference {absolute.max():.3g}, "
        f"max rel difference {(absolute / scale).max():.3g}, "
        f"{int(np.sum(absolute > 0))} of {want.size} values differ, "
        f"{nan_changed} NaN positions changed"
    )
