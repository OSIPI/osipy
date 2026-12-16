"""NIfTI file loading and saving for osipy.

This module provides functions for loading and saving NIfTI files,
including PerfusionDataset containers and ParameterMap objects.

References
----------
NIfTI-1 Data Format: https://nifti.nimh.nih.gov/
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import nibabel as nib
import numpy as np

from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.exceptions import IOError as OsipyIOError
from osipy.common.io._sidecar import read_sidecar, sidecar_path_for
from osipy.common.types import AcquisitionParams, Modality

if TYPE_CHECKING:
    from nibabel.spatialimages import SpatialImage
    from numpy.typing import DTypeLike, NDArray

    from osipy.common.parameter_map import ParameterMap

logger = logging.getLogger(__name__)

# BIDS stores RepetitionTime in seconds. A sidecar that does not obey BIDS can
# hold milliseconds. Thus load_nifti takes a TR at or above this value to be
# in milliseconds and converts it to seconds.
_TR_MILLISECONDS_FROM = 100


def load_nifti(
    path: str | Path,
    modality: Modality | None = None,
    acquisition_params: AcquisitionParams | None = None,
    sidecar_json: str | Path | None = None,
    interactive: bool = False,
) -> PerfusionDataset:
    """Load NIfTI file as PerfusionDataset.

    Parameters
    ----------
    path : str | Path
        Path to NIfTI file (.nii or .nii.gz).
    modality : Modality | None
        Perfusion modality. Defaults to :class:`Modality.DCE` when unset.
    acquisition_params : AcquisitionParams | None
        Acquisition parameters. When provided, takes precedence over any
        values derived from the sidecar JSON. When None and a sidecar is
        available, parameters are mapped via ``MetadataMapper``.
    sidecar_json : str | Path | None
        Optional BIDS-style sidecar JSON. If None, a file sharing the
        NIfTI's stem with a ``.json`` extension is loaded automatically
        when present.
    interactive : bool, default False
        Forwarded to ``MetadataMapper``: when True, prompts for any
        modality-required fields missing from the sidecar.

    Returns
    -------
    PerfusionDataset
        Loaded imaging data with metadata. ``time_points`` is derived
        from ``RepetitionTimePreparation`` / ``RepetitionTime`` in the
        sidecar when present, otherwise from the NIfTI header's temporal
        zoom, otherwise defaults to integer frame indices.

    Raises
    ------
    FileNotFoundError
        If the NIfTI file does not exist.
    IOError
        If the file is not a valid NIfTI.
    DataValidationError
        If the data is not 3D or 4D.

    Examples
    --------
    This example needs the file ``dce_data.nii.gz`` in the working
    directory. The shape is that of the file.

    >>> from osipy.common.io.nifti import load_nifti
    >>> from osipy.common.types import Modality
    >>> dataset = load_nifti("dce_data.nii.gz", modality=Modality.DCE)
    >>> print(dataset.shape)
    (64, 64, 20, 30)

    Load with an explicit sidecar:

    >>> dataset = load_nifti(
    ...     "asl.nii.gz",
    ...     modality=Modality.ASL,
    ...     sidecar_json="asl.json",
    ... )
    """
    path = Path(path)

    if not path.exists():
        msg = f"File not found: {path}"
        raise FileNotFoundError(msg)
    if not str(path).endswith((".nii", ".nii.gz")):
        msg = f"Invalid NIfTI file extension: {path.suffix}"
        raise OsipyIOError(msg)

    try:
        img = cast("SpatialImage", nib.load(path))
    except Exception as e:
        msg = f"Failed to load NIfTI file: {e}"
        raise OsipyIOError(msg) from e

    data = np.asarray(img.dataobj, dtype=np.float64)
    affine = np.asarray(img.affine, dtype=np.float64)

    if data.ndim not in (3, 4):
        msg = f"NIfTI data must be 3D or 4D, got {data.ndim}D"
        raise DataValidationError(msg)

    if np.any(~np.isfinite(data)):
        logger.warning(
            "NIfTI data contains NaN or infinite values. "
            "Consider preprocessing data before analysis."
        )

    # Resolve sidecar: explicit > auto-adjacent.
    sidecar: dict[str, Any] = {}
    sidecar_path: Path | None = None
    if sidecar_json is not None:
        candidate = Path(sidecar_json)
        if candidate.exists():
            sidecar_path = candidate
    else:
        auto = sidecar_path_for(path)
        if auto.exists():
            sidecar_path = auto
    if sidecar_path is not None:
        sidecar = read_sidecar(sidecar_path)
        logger.info("Loaded NIfTI sidecar: %s", sidecar_path)

    time_points = None
    if data.ndim == 4:
        time_points = _time_points(data.shape[3], sidecar, img.header.get_zooms())

    if modality is None:
        modality = Modality.DCE

    # Build acquisition params: explicit user override wins over sidecar.
    if acquisition_params is None:
        if sidecar:
            from osipy.common.io.metadata.mapper import MetadataMapper

            mapper = MetadataMapper(modality, interactive=interactive)
            acquisition_params = mapper.map_to_acquisition_params(bids_sidecar=sidecar)
        else:
            acquisition_params = AcquisitionParams()

    return PerfusionDataset(
        data=data,
        affine=affine,
        modality=modality,
        time_points=time_points,
        acquisition_params=acquisition_params,
        source_path=path,
        source_format="nifti",
    )


def save_nifti(
    data: "NDArray[Any] | ParameterMap | PerfusionDataset",
    path: str | Path,
    affine: "NDArray[Any] | None" = None,
    dtype: "DTypeLike | None" = None,
) -> Path:
    """Save data as a NIfTI file with proper orientation preservation.

    This function writes the affine matrix with the data, to
    preserve spatial orientation when saving parameter maps or datasets.

    Parameters
    ----------
    data : NDArray | ParameterMap | PerfusionDataset
        Data to save. Can be:

        - A numpy array (requires affine parameter)
        - A ParameterMap (uses embedded affine)
        - A PerfusionDataset (uses embedded affine)
    path : str | Path
        Output path. Will add .nii.gz extension if not present.
    affine : NDArray | None
        4x4 affine transformation matrix. Required if data is a numpy array.
        Ignored if data is a ParameterMap or PerfusionDataset.
    dtype : DTypeLike | None
        Output data type. Defaults to float32 for every input type.

    Returns
    -------
    Path
        Path to the saved file.

    Raises
    ------
    IOError
        If data is a numpy array and affine is not provided, if the affine
        is not 4x4, or if saving fails.
    TypeError
        If data is not a numpy array, ParameterMap or PerfusionDataset.

    Examples
    --------
    >>> from osipy.common.io import save_nifti
    >>> import numpy as np
    >>> data = np.random.rand(8, 8, 4)
    >>> affine = np.eye(4)
    >>> path = save_nifti(data, "output.nii.gz", affine=affine)
    >>> path.name
    'output.nii.gz'

    A ``ParameterMap`` has its own affine:

    >>> from osipy.common.parameter_map import ParameterMap
    >>> ktrans = ParameterMap(
    ...     name="Ktrans", symbol="Ktrans", units="1/min", values=data, affine=affine
    ... )
    >>> path = save_nifti(ktrans, "Ktrans.nii.gz")

    """
    from osipy.common.parameter_map import ParameterMap

    path = Path(path)

    if not str(path).endswith((".nii", ".nii.gz")):
        path = Path(str(path) + ".nii.gz")

    if isinstance(data, ParameterMap):
        array_data = data.values
        output_affine = data.affine
    elif isinstance(data, PerfusionDataset):
        array_data = data.data
        output_affine = data.affine
    elif isinstance(data, np.ndarray):
        array_data = data
        if affine is None:
            msg = "affine parameter is required when saving numpy array"
            raise OsipyIOError(msg)
        output_affine = affine
    else:
        msg = f"Unsupported data type: {type(data)}"
        raise TypeError(msg)

    output_affine = np.asarray(output_affine, dtype=np.float64)
    if output_affine.shape != (4, 4):
        msg = f"Affine must be 4x4, got shape {output_affine.shape}"
        raise OsipyIOError(msg)

    # Check for degenerate affine (zero determinant)
    det = np.linalg.det(output_affine[:3, :3])
    if np.abs(det) < 1e-10:
        logger.warning(
            f"Affine matrix has near-zero determinant ({det:.2e}). "
            "Output orientation may be incorrect."
        )

    out_dtype = np.float32 if dtype is None else dtype
    array_data = np.asarray(array_data, dtype=out_dtype)

    nifti_img = nib.Nifti1Image(array_data, output_affine)

    # Set header fields for better compatibility
    nifti_img.header.set_xyzt_units("mm", "sec")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nifti_img, path)
        logger.debug(f"Saved NIfTI: {path}")
    except Exception as e:
        msg = f"Failed to save NIfTI file: {e}"
        raise OsipyIOError(msg) from e

    return path


def _time_points(
    n_volumes: int, sidecar: dict[str, Any], zooms: tuple[float, ...]
) -> "NDArray[np.float64]":
    """Build the time vector of a 4D NIfTI file, in seconds.

    The volume spacing is the sidecar TR (``RepetitionTimePreparation``,
    else ``RepetitionTime``), else the temporal header zoom, else 1.
    """
    tr = sidecar.get("RepetitionTimePreparation") or sidecar.get("RepetitionTime")
    if tr is not None:
        tr_sec = float(tr) if float(tr) < _TR_MILLISECONDS_FROM else float(tr) / 1000.0
        return np.arange(n_volumes, dtype=np.float64) * tr_sec
    if len(zooms) > 3 and zooms[3] > 0:
        return np.arange(n_volumes, dtype=np.float64) * float(zooms[3])
    return np.arange(n_volumes, dtype=np.float64)
