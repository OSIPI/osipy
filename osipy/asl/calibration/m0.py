"""M0 calibration for ASL quantification.

This module implements M0 calibration methods for absolute CBF quantification
in ASL imaging. The equilibrium magnetization (M0) is reported in arbitrary
units (a.u.) per the OSIPI ASL Lexicon.

Each method is a ``BaseM0Calibration`` subclass in the ``M0_CALIBRATIONS``
registry, with a ``MethodConfig`` that declares its options.

GPU/CPU agnostic using the xp array module pattern.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Alsop DC et al. (2015). Recommended implementation of arterial
   spin-labeled perfusion MRI for clinical applications: A consensus of
   the ISMRM Perfusion Study Group and the European Consortium for ASL
   in Dementia. Magn Reson Med 73(1):102-116. doi:10.1002/mrm.25197
.. [3] Chappell MA et al. (2010). Separation of macrovascular signal in
   multi-inversion time arterial spin labelling MRI.
   Magn Reson Med 63(5):1357-1365.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, override

import numpy as np
from pydantic import Field

from osipy.asl.calibration.base import BaseM0Calibration
from osipy.asl.calibration.registry import M0_CALIBRATIONS
from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


class _M0CorrectionConfig(MethodConfig):
    """Options of the M0 corrections that each M0 calibration method shares.

    ``BaseM0Calibration.correct_m0`` reads these options.
    """

    t1_tissue: float = Field(
        default=1330.0, gt=0.0, description="ms, T1 of calibration tissue (M0 recovery)"
    )
    tr_m0: float = Field(
        default=6000.0, gt=0.0, description="ms, TR of the M0 acquisition"
    )
    te_m0: float = Field(
        default=13.0,
        ge=0.0,
        description="ms, TE of the M0 acquisition (used only with t2_star_tissue)",
    )
    t2_star_tissue: float | None = Field(
        default=None,
        gt=0.0,
        description="ms, T2* of calibration tissue (omit for no T2* correction)",
    )


class SingleM0Config(_M0CorrectionConfig):
    """Configuration of the single (mean) M0 calibration (``"single"``)."""

    method: Literal["single"] = "single"


class VoxelwiseM0Config(_M0CorrectionConfig):
    """Configuration of the voxel-by-voxel M0 calibration (``"voxelwise"``)."""

    method: Literal["voxelwise"] = "voxelwise"


class ReferenceRegionM0Config(_M0CorrectionConfig):
    """Configuration of the reference-region M0 calibration.

    The registry name is ``"reference_region"``.
    """

    method: Literal["reference_region"] = "reference_region"
    reference_region: Literal["csf", "white_matter", "custom"] = Field(
        default="csf", description="reference tissue for the single M0 value"
    )


# ---------------------------------------------------------------------------
# Reference region selection
# ---------------------------------------------------------------------------


def _csf_region(
    m0: NDArray[np.floating[Any]], mask: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    """Select the voxels above the 95th percentile (CSF has a high M0)."""
    # Percentile requires numpy (reduction op, convert if on GPU)
    threshold = float(np.percentile(to_numpy(m0)[to_numpy(mask)], 95))
    region: NDArray[np.bool_] = mask & (m0 > threshold)
    return region


def _white_matter_region(
    m0: NDArray[np.floating[Any]], mask: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    """Select the voxels between the 25th and the 50th percentile."""
    values = to_numpy(m0)[to_numpy(mask)]
    p25 = float(np.percentile(values, 25))
    p50 = float(np.percentile(values, 50))
    region: NDArray[np.bool_] = mask & (m0 > p25) & (m0 < p50)
    return region


def _whole_mask_region(
    m0: NDArray[np.floating[Any]], mask: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    """Select all voxels of the mask."""
    return mask


# The region ``custom`` has no mask input of its own, thus it uses the whole
# brain mask.
_REFERENCE_REGIONS: dict[
    str,
    Callable[[NDArray[np.floating[Any]], NDArray[np.bool_]], NDArray[np.bool_]],
] = {
    "csf": _csf_region,
    "white_matter": _white_matter_region,
    "custom": _whole_mask_region,
}


# ---------------------------------------------------------------------------
# Registered M0 calibration methods
# ---------------------------------------------------------------------------


@M0_CALIBRATIONS.register("voxelwise", config=VoxelwiseM0Config)
class VoxelwiseM0Calibration(BaseM0Calibration):
    """Voxel-by-voxel M0 calibration.

    Parameters
    ----------
    t1_tissue : float
        T1 of the calibration tissue in milliseconds.
    tr_m0 : float
        Repetition time of the M0 acquisition in milliseconds.
    te_m0 : float
        Echo time of the M0 acquisition in milliseconds.
    t2_star_tissue : float | None
        T2* of the calibration tissue in milliseconds. If None, the method
        does not apply the T2* decay correction.
    """

    name = "voxelwise"
    reference = "Alsop DC et al. MRM 2015;73(1):102-116."

    @override
    def calibrate(
        self,
        asl_data: NDArray[np.floating[Any]],
        m0_image: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
        xp = get_array_module(asl_data, m0_image)
        if mask is None:
            mask = xp.ones(asl_data.shape, dtype=bool)
        m0_corrected = self.correct_m0(m0_image)
        m0_safe = xp.where(m0_corrected > 0, m0_corrected, 1.0)
        calibrated = asl_data / m0_safe
        calibrated = xp.where(mask & (m0_corrected > 0), calibrated, 0.0)
        calibrated = xp.nan_to_num(calibrated, nan=0.0, posinf=0.0, neginf=0.0)
        return calibrated, m0_corrected


@M0_CALIBRATIONS.register("reference_region", config=ReferenceRegionM0Config)
class ReferenceRegionM0Calibration(BaseM0Calibration):
    """Reference region M0 calibration.

    Chappell et al. (MRM 2010;63(5):1357-1365) calculate the M0 of blood
    from the M0 of the CSF in a calibration image. This method divides
    by the mean M0 of the region and makes no conversion to a blood
    M0. The white matter option and the percentile rules that select
    the region are heuristics of osipy with no literature source.

    Parameters
    ----------
    reference_region : str
        Reference tissue for the single M0 value: ``"csf"`` (voxels above
        the 95th percentile of M0 in the mask), ``"white_matter"`` (voxels
        between the 25th and the 50th percentile), or ``"custom"`` (all
        voxels of the mask).
    t1_tissue : float
        T1 of the calibration tissue in milliseconds.
    tr_m0 : float
        Repetition time of the M0 acquisition in milliseconds.
    te_m0 : float
        Echo time of the M0 acquisition in milliseconds.
    t2_star_tissue : float | None
        T2* of the calibration tissue in milliseconds. If None, the method
        does not apply the T2* decay correction.

    Raises
    ------
    DataValidationError
        If ``reference_region`` is not one of the values above.
    """

    name = "reference_region"
    reference = "No literature reference"

    def __init__(
        self,
        reference_region: str = "csf",
        t1_tissue: float = 1330.0,
        tr_m0: float = 6000.0,
        te_m0: float = 13.0,
        t2_star_tissue: float | None = None,
    ) -> None:
        super().__init__(
            t1_tissue=t1_tissue,
            tr_m0=tr_m0,
            te_m0=te_m0,
            t2_star_tissue=t2_star_tissue,
        )
        if reference_region not in _REFERENCE_REGIONS:
            valid = ", ".join(sorted(_REFERENCE_REGIONS))
            msg = f"Unknown reference region '{reference_region}'. Valid: {valid}"
            raise DataValidationError(msg)
        self.reference_region = reference_region

    @override
    def calibrate(
        self,
        asl_data: NDArray[np.floating[Any]],
        m0_image: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
        xp = get_array_module(asl_data, m0_image)
        if mask is None:
            mask = xp.ones(asl_data.shape, dtype=bool)
        m0_corrected = self.correct_m0(m0_image)

        ref_mask = _REFERENCE_REGIONS[self.reference_region](m0_corrected, mask)
        if xp.sum(ref_mask) == 0:
            ref_mask = mask
        m0_ref = float(to_numpy(xp.mean(m0_corrected[ref_mask])))

        calibrated = asl_data / m0_ref
        calibrated = xp.nan_to_num(calibrated, nan=0.0, posinf=0.0, neginf=0.0)
        return calibrated, m0_corrected


@M0_CALIBRATIONS.register("single", config=SingleM0Config)
class SingleM0Calibration(BaseM0Calibration):
    """Single (mean) M0 calibration.

    Parameters
    ----------
    t1_tissue : float
        T1 of the calibration tissue in milliseconds.
    tr_m0 : float
        Repetition time of the M0 acquisition in milliseconds.
    te_m0 : float
        Echo time of the M0 acquisition in milliseconds.
    t2_star_tissue : float | None
        T2* of the calibration tissue in milliseconds. If None, the method
        does not apply the T2* decay correction.
    """

    name = "single"
    reference = "No literature reference"

    @override
    def calibrate(
        self,
        asl_data: NDArray[np.floating[Any]],
        m0_image: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
        xp = get_array_module(asl_data, m0_image)
        if mask is None:
            mask = xp.ones(asl_data.shape, dtype=bool)
        m0_corrected = self.correct_m0(m0_image)
        m0_mean = xp.mean(m0_corrected[mask])
        calibrated = asl_data / m0_mean
        calibrated = xp.nan_to_num(calibrated, nan=0.0, posinf=0.0, neginf=0.0)
        return calibrated, m0_corrected


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def apply_m0_calibration(
    asl_data: NDArray[np.floating[Any]],
    m0_image: NDArray[np.floating[Any]],
    method: str | MethodConfig = "single",
    mask: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
    """Apply M0 calibration to ASL data.

    Parameters
    ----------
    asl_data : NDArray[np.floating]
        ASL difference images (ΔM), shape (...).
    m0_image : NDArray[np.floating]
        M0 calibration image, shape (...).
    method : str | MethodConfig
        M0 calibration method: a name in the ``M0_CALIBRATIONS`` registry
        (``"single"``, ``"voxelwise"``, ``"reference_region"``), or the
        config of a method with its options. A name selects the default options.
    mask : NDArray[np.bool_] | None
        Brain mask.

    Returns
    -------
    calibrated_data : NDArray[np.floating]
        Calibrated ASL data (ΔM/M0 ratio scaled appropriately).
    m0_corrected : NDArray[np.floating]
        M0 values after T1/T2* corrections.

    Raises
    ------
    DataValidationError
        If the shapes of ``asl_data`` and ``m0_image`` differ, or if
        ``method`` does not select a registered M0 calibration.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.asl import VoxelwiseM0Config, apply_m0_calibration
    >>> asl_data = np.random.rand(8, 8, 4) * 100
    >>> m0_image = np.random.rand(8, 8, 4) * 1000 + 500
    >>> calibrated, m0 = apply_m0_calibration(asl_data, m0_image)
    >>> calibrated, m0 = apply_m0_calibration(
    ...     asl_data, m0_image, VoxelwiseM0Config(tr_m0=4000.0)
    ... )
    """
    if asl_data.shape != m0_image.shape:
        msg = f"Shape mismatch: ASL {asl_data.shape} vs M0 {m0_image.shape}"
        raise DataValidationError(msg)

    calibration = M0_CALIBRATIONS.create(method)
    return calibration.calibrate(asl_data, m0_image, mask)
