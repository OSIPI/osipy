"""JSON sidecar helpers shared by the NIfTI and BIDS loaders."""

import json
from pathlib import Path
from typing import Any


def sidecar_path_for(nifti_path: Path) -> Path:
    """Return the path of the JSON sidecar that belongs to a NIfTI file.

    Parameters
    ----------
    nifti_path : Path
        Path of a ``.nii`` or ``.nii.gz`` file.

    Returns
    -------
    Path
        The same path with the ``.nii`` or ``.nii.gz`` extension replaced
        by ``.json``. The file does not need to exist.
    """
    if nifti_path.name.endswith(".nii.gz"):
        return nifti_path.with_name(nifti_path.name[:-7] + ".json")
    return nifti_path.with_suffix(".json")


def read_sidecar(path: Path) -> dict[str, Any]:
    """Read a JSON sidecar.

    Parameters
    ----------
    path : Path
        Path of the JSON file.

    Returns
    -------
    dict[str, Any]
        Content of the sidecar.
    """
    with path.open(encoding="utf-8") as f:
        return json.load(f)


__all__ = ["read_sidecar", "sidecar_path_for"]
