"""Signal-to-concentration conversion for DCE-MRI (OSIPI: P.SC1.001).

This module implements conversion of DCE-MRI signal intensity to
indicator concentration (OSIPI: Q.IC1.001) using T1 mapping and
relaxivity (OSIPI: Q.EL1.015).

Estimates baseline signal S0 (OSIPI: P.SC1.001, Q.MS1.010) and converts
signal changes to concentration via R1 (OSIPI: Q.EL1.001).

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Deoni SCL et al. MRM 2003;49(3):515-526. SPGR signal equation
   (Eq. 1).
.. [3] Tofts PS. J Magn Reson Imaging 1997;7(1):91-101. Relation of R1 to
   the concentration, and the linear approximation (Eq. 25).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, override

import numpy as np

from osipy.common.backend.array_module import get_array_module
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap, create_uniform_t1_map
from osipy.dce.concentration.base import BaseConcentrationModel
from osipy.dce.concentration.registry import (
    CONCENTRATION_MODELS,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig
    from osipy.common.types import DCEAcquisitionParams

logger = logging.getLogger(__name__)


@CONCENTRATION_MODELS.register("spgr")
class SPGRConcentrationModel(BaseConcentrationModel):
    """Spoiled gradient echo signal-to-concentration model (OSIPI: P.SC1.001).

    The model solves the SPGR signal equation for T1 at each time point,
    then converts the change of R1 (OSIPI: Q.EL1.001) to concentration with
    the relaxivity (OSIPI: Q.EL1.015).

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Deoni SCL et al. MRM 2003;49(3):515-526. SPGR signal equation
       (Eq. 1). The model solves it for T1.
    .. [3] Tofts PS. J Magn Reson Imaging 1997;7(1):91-101. Relation of
       R1 to the concentration.
    """

    name = "spgr"
    reference = "Deoni SCL et al. MRM 2003;49(3):515-526."

    @override
    def convert(
        self,
        signal: NDArray[np.floating[Any]],
        s0: NDArray[np.floating[Any]],
        t1_pre: NDArray[np.floating[Any]],
        tr: float,
        cos_a: float,
        relaxivity: float,
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        # SPGR signal equation:
        # S = M0 * sin(a) * (1 - E1) / (1 - E1 * cos(a))
        # where E1 = exp(-TR/T1)
        #
        # Solving for T1(t) from signal ratio S(t)/S0:
        # Fully vectorized over the time dimension using broadcasting.

        e1_pre = xp.exp(-tr / t1_pre)  # (nx, ny, nz)

        a_factor = (1 - e1_pre * cos_a) / (1 - e1_pre + 1e-10)  # (nx, ny, nz)

        # signal: (nx, ny, nz, nt), s0: (nx, ny, nz)
        ratio = signal / (s0[..., xp.newaxis] + 1e-10)  # (nx, ny, nz, nt)

        # E1_t = (ratio - A) / (ratio * cos_a - A)
        numerator = ratio - a_factor[..., xp.newaxis]
        denominator = ratio * cos_a - a_factor[..., xp.newaxis]
        e1_t = numerator / (denominator + 1e-10)

        e1_t = xp.clip(e1_t, 1e-10, 1 - 1e-10)

        t1_t = -tr / xp.log(e1_t)  # (nx, ny, nz, nt)

        # Convert T1 to R1
        r1_pre = 1000 / (t1_pre + 1e-10)  # (nx, ny, nz)
        r1_t = 1000 / (t1_t + 1e-10)  # (nx, ny, nz, nt)

        delta_r1 = r1_t - r1_pre[..., xp.newaxis]
        concentration: NDArray[np.floating[Any]] = delta_r1 / relaxivity

        return concentration


@CONCENTRATION_MODELS.register("linear")
class LinearConcentrationModel(BaseConcentrationModel):
    """Linear signal-to-concentration approximation.

    The model takes the concentration as proportional to the relative
    signal enhancement. The approximation is valid for a low concentration.
    The model does not use ``tr`` and ``cos_a``.

    The relation is Eq. 25 of [1]_: the enhancement is the relaxivity
    times the pre-contrast T1 times the concentration. The paper derives
    it for a T1-weighted spin echo with TR much shorter than the
    pre-contrast T1 and a low concentration.

    References
    ----------
    .. [1] Tofts PS. J Magn Reson Imaging 1997;7(1):91-101.
    """

    name = "linear"
    reference = "Tofts PS. J Magn Reson Imaging 1997;7(1):91-101."

    @override
    def convert(
        self,
        signal: NDArray[np.floating[Any]],
        s0: NDArray[np.floating[Any]],
        t1_pre: NDArray[np.floating[Any]],
        tr: float,
        cos_a: float,
        relaxivity: float,
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Convert the signal to indicator concentration, linear approximation.

        The concentration is ``(S - S0) / S0 * R1_pre / r1``, where
        ``R1_pre = 1000 / t1_pre`` is the pre-contrast R1 in 1/s.

        Parameters
        ----------
        signal : NDArray[np.floating]
            Signal intensity, shape (nx, ny, nz, nt).
        s0 : NDArray[np.floating]
            Baseline (pre-contrast) signal (OSIPI: Q.MS1.010), shape
            (nx, ny, nz).
        t1_pre : NDArray[np.floating]
            Pre-contrast T1 in milliseconds, shape (nx, ny, nz). Voxels
            without a valid T1 hold NaN.
        tr : float
            Not used by this model.
        cos_a : float
            Not used by this model.
        relaxivity : float
            Contrast agent relaxivity (OSIPI: Q.EL1.015) in 1/(mM s).
        xp : module
            Array module of ``signal`` (numpy or cupy).

        Returns
        -------
        NDArray[np.floating]
            Indicator concentration (OSIPI: Q.IC1.001) in mM, same shape as
            ``signal``.
        """
        # Simplified linear approximation for small concentration changes
        # Valid when concentration is low
        # Fully vectorized over the time dimension using broadcasting.

        delta_s = (signal - s0[..., xp.newaxis]) / (s0[..., xp.newaxis] + 1e-10)

        r1_pre = 1000 / (t1_pre + 1e-10)
        scale = r1_pre / relaxivity  # (nx, ny, nz)

        concentration: NDArray[np.floating[Any]] = delta_s * scale[..., xp.newaxis]

        return concentration


def signal_to_concentration(
    signal: NDArray[np.floating[Any]],
    t1_map: ParameterMap | None,
    acquisition_params: DCEAcquisitionParams,
    method: str | MethodConfig = "spgr",
) -> NDArray[np.floating[Any]]:
    """Convert DCE signal intensity to indicator concentration (OSIPI: P.SC1.001).

    The selected concentration model converts the signal to indicator
    concentration (OSIPI: Q.IC1.001). The default model, ``"spgr"``, uses
    the SPGR signal equation to convert signal changes to changes in R1
    (OSIPI: Q.EL1.001), then to concentration with the relaxivity
    (OSIPI: Q.EL1.015).

    Parameters
    ----------
    signal : NDArray[np.floating]
        4D signal intensity data with shape (x, y, z, t).
    t1_map : ParameterMap | None
        Pre-contrast T1 map in milliseconds. If None, will use
        `acquisition_params.t1_assumed` to create a uniform T1 map.
    acquisition_params : DCEAcquisitionParams
        Acquisition parameters including TR (OSIPI: Q.MS1.006),
        flip_angle (OSIPI: Q.MS1.007), and relaxivity (OSIPI: Q.EL1.015).
        If `t1_map` is None, must include `t1_assumed` field.
    method : str | MethodConfig
        Concentration model: a name in the ``CONCENTRATION_MODELS`` registry
        (``"spgr"``, ``"linear"``), or the config of a model.

    Returns
    -------
    NDArray[np.floating]
        4D concentration data (OSIPI: Q.IC1.001) in mM with same
        shape as input signal.

    Raises
    ------
    DataValidationError
        If input dimensions or parameters are invalid, or if t1_map
        is None and t1_assumed is not specified in acquisition_params.
        Also if ``method`` does not select a registered concentration
        model.
    TypeError
        If ``method`` is not a name or a ``MethodConfig``.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Deoni SCL et al. MRM 2003;49(3):515-526. SPGR signal equation
       (Eq. 1).
    .. [3] Tofts PS. J Magn Reson Imaging 1997;7(1):91-101. Relation of
       R1 to the concentration, and the linear approximation (Eq. 25).

    Examples
    --------
    Here ``dce_data`` is the signal ``(x, y, z, t)``, ``t1_map`` is a
    ``ParameterMap`` ``(x, y, z)`` in ms and ``params`` is a
    ``DCEAcquisitionParams``.

    With measured T1 map:

    >>> from osipy.dce import DCEAcquisitionParams
    >>> from osipy.dce.concentration import signal_to_concentration
    >>> concentration = signal_to_concentration(
    ...     signal=dce_data,
    ...     t1_map=t1_map,
    ...     acquisition_params=params,
    ... )

    With assumed T1 value (when T1 mapping data unavailable):

    >>> params = DCEAcquisitionParams(
    ...     tr=6.13,
    ...     flip_angles=[10.0],
    ...     relaxivity=4.5,
    ...     t1_assumed=1400.0,  # example T1
    ... )
    >>> concentration = signal_to_concentration(
    ...     signal=dce_data,
    ...     t1_map=None,  # Will use t1_assumed
    ...     acquisition_params=params,
    ... )
    """
    if t1_map is None:
        if acquisition_params.t1_assumed is None:
            msg = (
                "t1_map is None but acquisition_params.t1_assumed is not set. "
                "Either provide a measured T1 map or set t1_assumed in "
                "DCEAcquisitionParams (an example T1 is 1400.0 ms)."
            )
            raise DataValidationError(msg)

        logger.info(
            f"Using assumed uniform T1 = {acquisition_params.t1_assumed:.0f} ms "
            "(no measured T1 map provided)",
        )
        t1_map = create_uniform_t1_map(
            t1_ms=acquisition_params.t1_assumed,
            shape=signal.shape[:3],
            affine=np.eye(4),  # Only the values of this map are used.
        )
    xp = get_array_module(signal)

    if signal.ndim != 4:
        msg = f"Signal must be 4D, got {signal.ndim}D"
        raise DataValidationError(msg)

    if t1_map.values.shape != signal.shape[:3]:
        msg = (
            f"T1 map shape {t1_map.values.shape} must match "
            f"signal spatial dimensions {signal.shape[:3]}"
        )
        raise DataValidationError(msg)

    if acquisition_params.tr is None:
        msg = "TR is required in acquisition_params"
        raise DataValidationError(msg)

    tr = acquisition_params.tr  # in ms
    relaxivity = acquisition_params.relaxivity  # in mM^-1 s^-1

    # Use the first flip angle
    if acquisition_params.flip_angles:
        flip_angle_deg = acquisition_params.flip_angles[0]
    else:
        msg = "flip_angles required in acquisition_params"
        raise DataValidationError(msg)

    flip_angle = float(xp.deg2rad(flip_angle_deg))

    nx, ny, nz, _nt = signal.shape
    baseline_frames = acquisition_params.baseline_frames

    logger.info(
        f"Converting signal to concentration: "
        f"TR={tr}ms, FA={flip_angle_deg}°, r1={relaxivity}mM⁻¹s⁻¹",
    )

    s0 = xp.mean(signal[..., :baseline_frames], axis=-1)

    # Pre-contrast T1, same array type as signal
    t1_pre = xp.asarray(t1_map.values)

    t1_pre = xp.where((t1_pre <= 0) | ~xp.isfinite(t1_pre), xp.nan, t1_pre)

    cos_a = float(xp.cos(flip_angle))

    model = CONCENTRATION_MODELS.create(method)
    concentration: NDArray[np.floating[Any]] = model.convert(
        signal,
        s0,
        t1_pre,
        tr,
        cos_a,
        relaxivity,
        xp,
    )

    concentration = xp.where(~xp.isfinite(concentration), 0.0, concentration)
    concentration = xp.where(concentration < 0, 0.0, concentration)

    n_valid = int(xp.sum(xp.any(concentration > 0, axis=-1)))
    n_total = nx * ny * nz
    logger.info(
        f"Signal-to-concentration complete: "
        f"{n_valid}/{n_total} voxels with valid concentration",
    )

    return concentration
