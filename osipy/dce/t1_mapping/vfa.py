"""Variable Flip Angle (VFA) T1 mapping (OSIPI: P.NR2.002).

This module implements T1 mapping from spoiled gradient echo (SPGR)
acquisitions at multiple flip angles.

Estimates native longitudinal relaxation rate R1 (OSIPI: Q.EL1.001)
and pre-contrast R1 (OSIPI: Q.EL1.002) via the VFA method
(OSIPI: P.NR1.001 / P.NR2.002).

GPU/CPU agnostic using the xp array module pattern.
The nonlinear fit uses a fitter from the ``FITTERS`` registry.

When input data is on GPU (CuPy array), computations are GPU-accelerated.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Deoni SCL et al. MRM 2003;49(3):515-526.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from pydantic import Field

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import DEFAULT_FITTER, FITTERS
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import DCEAcquisitionParams
from osipy.dce.t1_mapping.base import BaseT1Method, T1MappingResult
from osipy.dce.t1_mapping.binding import BoundSPGRModel
from osipy.dce.t1_mapping.models import T1_RANGE_MS, SPGRSignalModel
from osipy.dce.t1_mapping.registry import T1_METHODS

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.common.dataset import PerfusionDataset

logger = logging.getLogger(__name__)

_FIT_METHODS = ("linear", "nonlinear")


class VFAConfig(MethodConfig):
    """Configuration of variable flip angle T1 mapping (``"vfa"``)."""

    method: Literal["vfa"] = "vfa"
    fit_method: Literal["linear", "nonlinear"] = Field(
        default="linear",
        description="VFA fit: linear (fast) or nonlinear (fitter refinement)",
    )
    fitter: MethodConfig = FITTERS.choice(
        default=DEFAULT_FITTER,
        description="fitter for the nonlinear fit + parameters",
    )


@T1_METHODS.register("vfa", config=VFAConfig)
class VFAT1Mapping(BaseT1Method):
    """Variable flip angle T1 mapping (OSIPI: P.NR2.002).

    Estimates native R1 (OSIPI: Q.EL1.001) and equilibrium signal S0
    (OSIPI: Q.MS1.010) from spoiled gradient echo images at multiple flip
    angles.

    The computation runs on the device of the input data (NumPy or CuPy).

    Parameters
    ----------
    fit_method : str
        ``"linear"`` (fast) or ``"nonlinear"``. The nonlinear fit starts
        from the voxels with a valid linear estimate and refines them with
        ``fitter``.
    fitter : str | MethodConfig
        Fitter for the nonlinear fit: a name in the ``FITTERS`` registry, or
        the config of a fitter with its options. The default is ``"lm"`` with
        its default options. The linear fit does not use the fitter.

    Raises
    ------
    DataValidationError
        If ``fit_method`` is not ``"linear"`` or ``"nonlinear"``, or if
        ``fitter`` does not select a registered fitter.
    TypeError
        If ``fitter`` is not a name or a ``MethodConfig``.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Deoni SCL et al. MRM 2003;49(3):515-526.
    """

    needs_flip_angles: ClassVar[bool] = True
    name = "vfa"
    reference = "Deoni SCL et al. MRM 2003;49(3):515-526."

    def __init__(
        self,
        fit_method: str = "linear",
        fitter: str | MethodConfig = DEFAULT_FITTER,
    ) -> None:
        if fit_method not in _FIT_METHODS:
            msg = f"Unknown VFA method: {fit_method!r}. Use 'linear' or 'nonlinear'."
            raise DataValidationError(msg)
        self.fit_method = fit_method
        self.fitter = FITTERS.to_config(fitter, default=DEFAULT_FITTER)

    def compute(self, dataset: PerfusionDataset) -> T1MappingResult:
        """Compute the T1 map from variable flip angle data.

        Parameters
        ----------
        dataset : PerfusionDataset
            Dataset with images acquired at multiple flip angles on the
            last axis. ``acquisition_params`` must be a
            ``DCEAcquisitionParams`` with the flip angles (OSIPI: Q.MS1.007,
            degrees) and the TR (OSIPI: Q.MS1.006, ms).

        Returns
        -------
        T1MappingResult
            T1 map (ms), M0 map (a.u.), and quality mask.

        Raises
        ------
        DataValidationError
            If the acquisition parameters are not valid for this method or
            the number of volumes differs from the number of flip angles.
        """
        # Validate input
        if not isinstance(dataset.acquisition_params, DCEAcquisitionParams):
            msg = "VFA T1 mapping requires DCEAcquisitionParams"
            raise DataValidationError(msg)

        params = dataset.acquisition_params

        if len(params.flip_angles) == 0:
            msg = "VFA T1 mapping requires at least one flip angle"
            raise DataValidationError(msg)

        if params.tr is None:
            msg = "VFA T1 mapping requires TR in acquisition_params"
            raise DataValidationError(msg)

        xp = get_array_module(dataset.data)
        flip_angles = xp.asarray(params.flip_angles)
        tr = params.tr

        # Check data dimensions match flip angles
        n_volumes = dataset.data.shape[3] if dataset.data.ndim == 4 else 1

        if n_volumes != len(flip_angles):
            msg = (
                f"Number of volumes ({n_volumes}) must match "
                f"number of flip angles ({len(flip_angles)})"
            )
            raise DataValidationError(msg)

        flip_angles_rad = xp.deg2rad(flip_angles)

        # Get spatial dimensions
        if dataset.data.ndim == 4:
            nx, ny, nz, _ = dataset.data.shape
        else:
            nx, ny, nz = dataset.data.shape

        data = dataset.data if dataset.data.ndim == 4 else dataset.data[..., xp.newaxis]

        logger.info(
            f"Computing VFA T1 map ({self.fit_method} method) for {nx}x{ny}x{nz} volume"
        )

        if self.fit_method == "linear":
            t1_values, m0_values = _fit_t1_linear_vectorized(data, flip_angles_rad, tr)

            # Convert to numpy for ParameterMap if on GPU
            t1_values = to_numpy(t1_values)
            m0_values = to_numpy(m0_values)

            # The linear fit sets T1 outside the valid range to NaN.
            quality_mask = np.isfinite(t1_values)
            n_processed = np.sum(quality_mask)

        else:
            # Nonlinear fit with the configured fitter, through the signal model
            # and its binding adapter. The linear fit selects the voxels to
            # fit; the start values come from BoundSPGRModel.
            logger.info("  Running linear fit to select the voxels...")
            t1_init, _ = _fit_t1_linear_vectorized(data, flip_angles_rad, tr)

            # Create signal model and binding adapter
            signal_model = SPGRSignalModel()
            bound_model = BoundSPGRModel(signal_model, flip_angles_rad, tr)

            # Build mask from linear fit: only fit voxels with valid linear estimates
            t1_init_np = to_numpy(t1_init)
            t1_min, t1_max = T1_RANGE_MS
            fit_mask = (
                np.isfinite(t1_init_np) & (t1_init_np > t1_min) & (t1_init_np < t1_max)
            )

            logger.info("  Running nonlinear refinement via shared fitter...")
            fitter = FITTERS.create(self.fitter)
            param_maps = fitter.fit_image(
                model=bound_model,
                data=data,
                mask=fit_mask,
            )

            # Extract T1 and M0 from returned ParameterMaps
            t1_values = param_maps["T1"].values
            m0_values = param_maps["M0"].values
            quality_mask = param_maps["T1"].quality_mask

            n_processed = np.sum(quality_mask)
        n_voxels = nx * ny * nz
        logger.info(
            f"T1 mapping complete: {n_processed}/{n_voxels} voxels "
            f"({100 * n_processed / n_voxels:.1f}%)",
        )

        t1_param_map = ParameterMap(
            name="T1",
            symbol="T1",
            units="ms",
            values=t1_values,
            affine=dataset.affine,
            quality_mask=quality_mask,
            model_name="VFA",
            fitting_method=self.fit_method,
            literature_reference="Deoni SCL et al. MRM 2003;49(3):515-526.",
        )

        m0_param_map = ParameterMap(
            name="M0",
            symbol="M0",
            units="a.u.",
            values=m0_values,
            affine=dataset.affine,
            quality_mask=quality_mask,
            model_name="VFA",
            fitting_method=self.fit_method,
        )

        return T1MappingResult(
            t1_map=t1_param_map,
            m0_map=m0_param_map,
            quality_mask=quality_mask,
        )


def _fit_t1_linear_vectorized(
    data: NDArray[np.floating[Any]],
    flip_angles_rad: NDArray[np.floating[Any]],
    tr: float,
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
    """Fit T1 for all voxels simultaneously with the linearized SPGR equation.

    ``data`` has the shape (nx, ny, nz, n_flip_angles) and ``tr`` is in
    milliseconds. Returns (T1 map, M0 map), with T1 in milliseconds. T1
    outside the valid range is NaN.
    """
    xp = get_array_module(data)

    # Ensure data is on correct device
    data = xp.asarray(data)
    flip_angles_rad = xp.asarray(flip_angles_rad)

    nx, ny, nz, n_fa = data.shape

    # Precompute trigonometric values
    sin_fa = xp.sin(flip_angles_rad)  # Shape: (n_fa,)
    tan_fa = xp.tan(flip_angles_rad)  # Shape: (n_fa,)

    # Reshape data for vectorized operations: (n_voxels, n_fa)
    flat_data = data.reshape(-1, n_fa)

    # Compute x = S/tan(a), y = S/sin(a)
    # Broadcasting: (n_voxels, n_fa) / (n_fa,) -> (n_voxels, n_fa)
    x = flat_data / tan_fa
    y = flat_data / sin_fa

    # Linear regression coefficients (vectorized)
    n = float(n_fa)
    sum_x = xp.sum(x, axis=1)  # (n_voxels,)
    sum_y = xp.sum(y, axis=1)  # (n_voxels,)
    sum_xy = xp.sum(x * y, axis=1)  # (n_voxels,)
    sum_xx = xp.sum(x * x, axis=1)  # (n_voxels,)

    denom = n * sum_xx - sum_x * sum_x

    # Avoid division by zero
    valid = xp.abs(denom) > 1e-10
    denom = xp.where(valid, denom, 1.0)  # Placeholder for invalid

    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n

    # Extract T1 and M0
    e1 = slope

    # T1 = -TR / log(E1), valid only if 0 < E1 < 1
    valid_e1 = valid & (e1 > 0) & (e1 < 1)
    e1_safe = xp.where(valid_e1, e1, 0.5)  # Placeholder for invalid

    t1 = xp.where(valid_e1, -tr / xp.log(e1_safe), xp.nan)
    valid_m0 = valid_e1 & (xp.abs(1 - e1) > 1e-10)
    m0 = xp.where(valid_m0, intercept / (1 - e1_safe), xp.nan)

    # Apply physiological bounds
    t1_min, t1_max = T1_RANGE_MS
    valid_t1 = (t1 > t1_min) & (t1 < t1_max)
    t1 = xp.where(valid_t1, t1, xp.nan)
    m0 = xp.where(valid_t1, m0, xp.nan)

    # Reshape back to 3D
    t1_map = t1.reshape(nx, ny, nz)
    m0_map = m0.reshape(nx, ny, nz)

    return t1_map, m0_map
