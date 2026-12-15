"""Look-Locker T1 mapping (OSIPI: P.NR2.004).

This module implements T1 mapping from Look-Locker inversion recovery
acquisitions.

Estimates native longitudinal relaxation rate R1 (OSIPI: Q.EL1.001)
via multi-delay inversion recovery (OSIPI: P.NR2.004).

GPU/CPU agnostic using the xp array module pattern.
The nonlinear fit uses a fitter from the ``FITTERS`` registry.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Look DC, Locker DR. Rev Sci Instrum 1970;41:250-251.
.. [3] Deichmann R, Haase A. J Magn Reson 1992;96:608-612.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import FITTERS, LMFitterConfig
from osipy.common.parameter_map import ParameterMap
from osipy.dce.t1_mapping.base import BaseT1Method, T1MappingResult
from osipy.dce.t1_mapping.binding import BoundLookLockerModel
from osipy.dce.t1_mapping.models import T1_RANGE_MS, LookLockerSignalModel
from osipy.dce.t1_mapping.registry import T1_METHODS

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.common.dataset import PerfusionDataset

logger = logging.getLogger(__name__)


# Default fitter of this module: ``lm`` with tolerance 1e-8.
_DEFAULT_FITTER: MethodConfig = LMFitterConfig(tolerance=1e-8)


class LookLockerConfig(MethodConfig):
    """Configuration of Look-Locker T1 mapping (``"look_locker"``)."""

    method: Literal["look_locker"] = "look_locker"
    fitter: MethodConfig = FITTERS.choice(
        default=_DEFAULT_FITTER,
        description="fitter for the inversion recovery fit + parameters",
    )


@T1_METHODS.register("look_locker", config=LookLockerConfig)
class LookLockerT1Mapping(BaseT1Method):
    """Look-Locker T1 mapping (OSIPI: P.NR2.004).

    Estimates native R1 (OSIPI: Q.EL1.001) from a multi-delay inversion
    recovery acquisition (OSIPI: P.NR2.004).

    The computation runs on the device of the input data (NumPy or CuPy).

    Parameters
    ----------
    fitter : str | MethodConfig
        Fitter for the inversion recovery fit: a name in the ``FITTERS``
        registry, or the config of a fitter with its options. The default is
        ``"lm"`` with ``tolerance=1e-8``.

    Raises
    ------
    DataValidationError
        If ``fitter`` does not select a registered fitter.
    TypeError
        If ``fitter`` is not a name or a ``MethodConfig``.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Look DC, Locker DR. Rev Sci Instrum 1970;41:250-251.
    """

    accepts_inversion_times: ClassVar[bool] = True
    name = "look_locker"
    reference = "Look DC, Locker DR. Rev Sci Instrum 1970;41:250-251."

    def __init__(self, fitter: str | MethodConfig = _DEFAULT_FITTER) -> None:
        self.fitter = FITTERS.to_config(fitter, default=_DEFAULT_FITTER)

    def compute(
        self,
        dataset: PerfusionDataset,
        ti_times: NDArray[np.floating[Any]] | None = None,
    ) -> T1MappingResult:
        """Compute the T1 map from Look-Locker data.

        Parameters
        ----------
        dataset : PerfusionDataset
            Dataset with images acquired at multiple inversion times on the
            last axis.
        ti_times : NDArray[np.floating] | None
            Inversion times in milliseconds. If None, the method uses
            ``dataset.time_points`` (seconds) multiplied by 1000.

        Returns
        -------
        T1MappingResult
            T1 map (ms) and quality mask. ``m0_map`` is None.

        Raises
        ------
        DataValidationError
            If the dataset is not suitable for Look-Locker T1 mapping.
        """
        xp = get_array_module(dataset.data)

        # Validate input
        if dataset.data.ndim != 4:
            msg = "Look-Locker T1 mapping requires 4D data"
            raise DataValidationError(msg)

        # Get TI times
        if ti_times is None:
            if dataset.time_points is not None:
                ti_times = xp.asarray(dataset.time_points) * 1000  # Convert s to ms
            else:
                msg = "Look-Locker requires TI times (ti_times or time_points)"
                raise DataValidationError(msg)
        else:
            ti_times = xp.asarray(ti_times)

        n_ti = dataset.data.shape[3]
        if len(ti_times) != n_ti:
            msg = f"TI times ({len(ti_times)}) must match data volumes ({n_ti})"
            raise DataValidationError(msg)

        nx, ny, nz, _ = dataset.data.shape

        logger.info(f"Computing Look-Locker T1 map for {nx}x{ny}x{nz} volume")

        # Fit with the configured fitter, through the signal model and its
        # binding adapter.
        signal_model = LookLockerSignalModel()
        bound_model = BoundLookLockerModel(signal_model, ti_times)

        fitter = FITTERS.create(self.fitter)

        param_maps = fitter.fit_image(
            model=bound_model,
            data=dataset.data,
        )

        # Extract fitted parameters
        t1_star_values = param_maps["T1_star"].values
        a_values = param_maps["A"].values
        b_values = param_maps["B"].values
        fit_quality_mask = param_maps["T1_star"].quality_mask

        # Convert T1* to true T1 (vectorized)
        t1_values = _t1_star_to_t1(
            np.asarray(t1_star_values),
            np.asarray(a_values),
            np.asarray(b_values),
        )

        # Build quality mask: valid T1 values within physiological range
        t1_min, t1_max = T1_RANGE_MS
        quality_mask = (
            fit_quality_mask
            & np.isfinite(t1_values)
            & (t1_values > t1_min)
            & (t1_values < t1_max)
        )

        # Zero out invalid voxels
        t1_values = np.where(quality_mask, t1_values, np.nan)

        n_voxels = nx * ny * nz
        n_processed = int(np.sum(quality_mask))
        logger.info(
            f"Look-Locker T1 mapping complete: {n_processed}/{n_voxels} voxels "
            f"({100 * n_processed / n_voxels:.1f}%)",
        )

        t1_param_map = ParameterMap(
            name="T1",
            symbol="T1",
            units="ms",
            values=t1_values,
            affine=dataset.affine,
            quality_mask=quality_mask,
            model_name="Look-Locker",
            fitting_method="nonlinear",
            literature_reference="Look DC, Locker DR. Rev Sci Instrum 1970;41:250-251.",
        )

        return T1MappingResult(
            t1_map=t1_param_map,
            m0_map=None,
            quality_mask=quality_mask,
        )


def _t1_star_to_t1(
    t1_star: NDArray[np.floating[Any]],
    a: NDArray[np.floating[Any]],
    b: NDArray[np.floating[Any]],
) -> NDArray[np.floating[Any]]:
    """Convert apparent T1* to true T1 (vectorized).

    T1 = T1* * (B/A - 1), with T1* and T1 in milliseconds, A the steady-state
    signal and B the signal amplitude. Invalid voxels contain NaN.
    """
    xp = get_array_module(t1_star)

    # Avoid division by zero
    a_safe = xp.where(xp.abs(a) > 1e-10, a, 1e-10)
    ratio = b / a_safe

    # T1 = T1* * (B/A - 1), valid only when B/A > 1
    valid = (xp.abs(a) > 1e-10) & (ratio > 1)
    t1: NDArray[np.floating[Any]] = xp.where(valid, t1_star * (ratio - 1), xp.nan)
    return t1
