"""DESPOT1-HIFI T1 mapping.

Estimates native R1 (OSIPI: Q.EL1.001) together with the flip angle scale
``k_fa`` (actual / nominal flip angle, i.e. relative B1+) from spoiled
gradient echo (SPGR) volumes at several flip angles combined with one or more
inversion-recovery-prepared SPGR (IR-SPGR) volumes.

OSIPI CAPLEX has no code for this method yet (OSIPI: P.NR2.999, method not
listed), and no entry for ``k_fa``. The SPGR volumes follow the CAPLEX SPGR
model (OSIPI: M.SM2.002). The IR-SPGR expression is not one of the listed
models (OSIPI: M.SM2.999, model not listed): CAPLEX lists a single-shot
centric model (M.SM2.005) and a linear-encoding model (M.SM2.006), both
different expressions from the one used here. Times are in milliseconds, as
in the other T1 mapping methods and in CAPLEX (OSIPI: Q.MS1.006).

GPU/CPU agnostic using the xp array module pattern.
Nonlinear fitting uses the shared LevenbergMarquardtFitter.

The signal model and fitting strategy are adapted from SEPAL 1.3.2
(M. Thrippleton, Apache-2.0); see ``BoundHIFIModel`` and ``NOTICE``.

References
----------
.. [1] Deoni SCL. J Magn Reson Imaging 2007;26(4):1106-1111.
   doi:10.1002/jmri.21130
.. [2] Deichmann R et al. NeuroImage 2000;12(1):112-127.
   doi:10.1006/nimg.2000.0601
.. [3] SEPAL 1.3.2, https://github.com/mjt320/SEPAL
.. [4] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
"""

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.dce.t1_mapping.registry import register_t1_method
from osipy.dce.t1_mapping.vfa import T1MappingResult

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

_REFERENCE = (
    "Deoni SCL. J Magn Reson Imaging 2007;26(4):1106-1111. doi:10.1002/jmri.21130"
)
_T1_RANGE_MS = (1.0, 10000.0)


@register_t1_method("hifi")
def compute_t1_hifi(
    dataset: PerfusionDataset | None = None,
    *,
    signal: "NDArray[np.floating[Any]] | None" = None,
    flip_angles: "NDArray[np.floating[Any]] | list[float] | None" = None,
    tr: "NDArray[np.floating[Any]] | list[float] | float | None" = None,
    ti: "NDArray[np.floating[Any]] | list[float] | None" = None,
    n_readout: "NDArray[np.floating[Any]] | list[float] | None" = None,
    recovery_delay: "NDArray[np.floating[Any]] | list[float] | None" = None,
    kspace_centre: "NDArray[np.floating[Any]] | list[float] | None" = None,
    mask: "NDArray[np.bool_] | None" = None,
    fixed_k_fa: float | None = None,
) -> T1MappingResult:
    """Compute T1, M0 and flip angle scale maps with DESPOT1-HIFI.

    All SPGR and IR-SPGR volumes are stacked along the 4th dimension and
    fitted jointly for T1, M0 and ``k_fa``. The per-volume arguments have one
    entry per volume, in the order of the 4th dimension. The volumes must be
    co-registered and share one intensity scale.

    This function supports two calling conventions:
    1. With a PerfusionDataset: ``compute_t1_hifi(dataset, ti=..., ...)``;
       flip angles and TR default to the dataset's acquisition parameters.
    2. With individual arrays: ``compute_t1_hifi(signal=..., flip_angles=...,
       tr=..., ti=..., ...)``.

    Parameters
    ----------
    dataset : PerfusionDataset, optional
        Dataset whose 4th dimension holds the SPGR and IR-SPGR volumes.
    signal : NDArray, optional
        Signal data, shape (nx, ny, nz, n_volumes). Required if dataset is
        not provided.
    flip_angles : NDArray or list, optional
        Nominal excitation flip angle (OSIPI: Q.MS1.007) of each volume in
        degrees.
    tr : NDArray, list or float, optional
        Per volume (or one value for all), in milliseconds: the SPGR
        repetition time (OSIPI: Q.MS1.006), or for IR-SPGR the spacing
        between readout excitations (echo spacing).
    ti : NDArray or list
        Per volume, in milliseconds: delay between the inversion pulse and
        the first readout excitation. ``NaN`` marks an SPGR volume. This is
        not the CAPLEX prepulse delay time (OSIPI: Q.MS1.008), which runs to
        the pulse that reads the centre of k-space; the two are equal only
        for centric ordering.
    n_readout : NDArray or list
        Per volume: number of readout excitations per inversion (``NaN`` for
        SPGR volumes).
    recovery_delay : NDArray or list
        Per volume, in milliseconds: recovery delay between the end of the
        readout train and the next inversion pulse (``NaN`` for SPGR
        volumes). Unrelated to the arterial delay (OSIPI: Q.PH1.007).
    kspace_centre : NDArray or list
        Per volume: position in the readout train at which the centre of
        k-space is sampled, as a fraction of the train (0 centric, 0.5
        linear; ``NaN`` for SPGR volumes). CAPLEX describes this position by
        line counts instead (OSIPI: Q.MS1.011, Q.MS1.012); the fraction
        follows SEPAL.
    mask : NDArray, optional
        Voxels to fit. If None, all voxels are fitted. Voxels with a
        non-finite value in any volume are never fitted.
    fixed_k_fa : float, optional
        Fix ``k_fa`` at this value instead of estimating it. Must lie
        within the ``k_fa`` bounds of the model.

    Returns
    -------
    T1MappingResult
        T1 map (ms), M0 map, ``b1_map`` holding ``k_fa`` and a quality mask.
        M0 is the CAPLEX signal scaling factor S0 (OSIPI: Q.MS1.010), named
        M0 as in the other T1 mapping results. ``k_fa`` has no CAPLEX entry.
        ``r2_map`` holds the coefficient of determination of every fitted
        voxel, including voxels the quality mask rejects.
        The quality mask marks fitted voxels with finite values, T1 within
        1-10000 ms, and M0 and ``k_fa`` strictly inside their bounds. It
        applies no R-squared or convergence cutoff: typical protocols have
        3-5 volumes for 3 parameters, and the shared fitter leaves that
        judgement to the caller. Use ``r2_map`` to inspect the fit.

    Raises
    ------
    DataValidationError
        If the input is invalid or incomplete.

    Notes
    -----
    The IR-SPGR model assumes ideal inversion and ideal spoiling, and
    describes the readout train explicitly (see ``BoundHIFIModel``).

    The model is fitted to magnitude data from a single starting point (the
    linear VFA estimate of T1 and M0 with ``k_fa = 1``), as in SEPAL. When
    the longitudinal magnetization of an IR-SPGR volume is still negative at
    the centre of k-space, the magnitude makes the cost function multimodal
    and the fit can converge to a wrong local minimum that passes the
    quality mask; SEPAL 1.3.2 behaves the same way on the same data. Such a
    fit often, but not always, has a visibly lower ``r2_map`` value.
    Protocols with few volumes (for example one IR-SPGR and two SPGR
    volumes for three parameters) can have several exact solutions.

    References
    ----------
    .. [1] Deoni SCL. J Magn Reson Imaging 2007;26(4):1106-1111.
       doi:10.1002/jmri.21130
    .. [2] Deichmann R et al. NeuroImage 2000;12(1):112-127.
       doi:10.1006/nimg.2000.0601
    .. [3] SEPAL 1.3.2, https://github.com/mjt320/SEPAL

    Examples
    --------
    One voxel with T1 = 1000 ms and ``k_fa`` = 0.9, acquired as two IR-SPGR
    volumes followed by three SPGR volumes:

    >>> import numpy as np
    >>> from osipy.dce.t1_mapping.hifi import compute_t1_hifi
    >>> nan = np.nan
    >>> stack = np.array([83.09, 213.43, 143.94, 249.98, 219.35]).reshape(1, 1, 1, 5)
    >>> result = compute_t1_hifi(
    ...     signal=stack,
    ...     flip_angles=[5, 5, 2, 5, 12],
    ...     tr=5.4,
    ...     ti=[168, 1068, nan, nan, nan],
    ...     n_readout=[160, 160, nan, nan, nan],
    ...     recovery_delay=[0, 0, nan, nan, nan],
    ...     kspace_centre=[0.5, 0.5, nan, nan, nan],
    ... )
    >>> round(float(result.t1_map.values[0, 0, 0]))
    1000
    >>> round(float(result.b1_map.values[0, 0, 0]), 2)
    0.9
    """
    from osipy.common.fitting.least_squares import LevenbergMarquardtFitter
    from osipy.dce.t1_mapping.binding import BoundHIFIModel
    from osipy.dce.t1_mapping.models import HIFISignalModel

    if dataset is not None and signal is not None:
        msg = "Provide either dataset or signal, not both"
        raise DataValidationError(msg)
    if dataset is not None:
        data = dataset.data
        affine = dataset.affine
        params = dataset.acquisition_params
        if flip_angles is None:
            # May be a list or an array; an empty one means "not set".
            dataset_flip_angles = getattr(params, "flip_angles", None)
            if dataset_flip_angles is not None and len(dataset_flip_angles) > 0:
                flip_angles = dataset_flip_angles
        if tr is None:
            tr = getattr(params, "tr", None)
    else:
        if signal is None:
            msg = "Either dataset or signal must be provided"
            raise DataValidationError(msg)
        data = signal
        affine = np.eye(4)

    if flip_angles is None or tr is None:
        msg = "DESPOT1-HIFI requires flip_angles and tr"
        raise DataValidationError(msg)
    if data.ndim != 4:
        msg = "DESPOT1-HIFI requires 4D data (nx, ny, nz, n_volumes)"
        raise DataValidationError(msg)

    xp = get_array_module(data)
    if xp.iscomplexobj(data):
        msg = "DESPOT1-HIFI requires real-valued magnitude data, got complex"
        raise DataValidationError(msg)

    nx, ny, nz, n_volumes = data.shape
    flip_angles_deg = np.atleast_1d(np.asarray(to_numpy(flip_angles), dtype=float))
    if flip_angles_deg.ndim != 1:
        msg = f"flip_angles must be 1D, got shape {flip_angles_deg.shape}"
        raise DataValidationError(msg)
    if flip_angles_deg.shape != (n_volumes,):
        msg = (
            f"Number of volumes ({n_volumes}) must match "
            f"number of flip angles ({flip_angles_deg.size})"
        )
        raise DataValidationError(msg)

    # Voxels with a non-finite value in any volume cannot be fitted: every
    # optimizer step would be rejected and the starting values returned.
    fit_mask = to_numpy(xp.all(xp.isfinite(data), axis=-1)).astype(bool)
    if mask is not None:
        mask_np = to_numpy(mask)
        if mask_np.shape != (nx, ny, nz):
            msg = f"mask shape {mask_np.shape} must match {(nx, ny, nz)}"
            raise DataValidationError(msg)
        fit_mask &= mask_np.astype(bool)

    fixed = {"k_fa": float(fixed_k_fa)} if fixed_k_fa is not None else None
    bound_model = BoundHIFIModel(
        HIFISignalModel(),
        np.deg2rad(flip_angles_deg),
        tr,
        ti=ti,
        n_readout=n_readout,
        recovery_delay=recovery_delay,
        kspace_centre=kspace_centre,
        fixed=fixed,
    )

    free_params = bound_model.parameters
    if "k_fa" in free_params and bound_model.n_ir_volumes == 0:
        msg = (
            "k_fa cannot be estimated from SPGR volumes alone: provide at "
            "least one IR-SPGR volume or set fixed_k_fa"
        )
        raise DataValidationError(msg)
    if n_volumes < len(free_params):
        msg = (
            f"{n_volumes} volumes cannot determine {len(free_params)} free "
            f"parameters ({', '.join(free_params)})"
        )
        raise DataValidationError(msg)

    logger.info(
        "Computing DESPOT1-HIFI T1 map for %dx%dx%d volume (%d volumes)",
        nx,
        ny,
        nz,
        n_volumes,
    )

    # The fitter returns host-side maps; hx is their array module.
    fitted = fit_mask
    hx = get_array_module(fitted)
    nan_map = hx.full((nx, ny, nz), hx.nan)
    if fitted.any():
        fitter = LevenbergMarquardtFitter(max_iterations=200, tolerance=1e-8)
        param_maps = fitter.fit_image(model=bound_model, data=data, mask=fit_mask)
        t1_values = hx.asarray(param_maps["T1"].values, dtype=hx.float64)
        m0_values = hx.asarray(param_maps["M0"].values, dtype=hx.float64)
        r2_values = hx.where(
            fitted,
            hx.asarray(param_maps["r_squared"].values, dtype=hx.float64),
            hx.nan,
        )
    else:
        param_maps = {}
        t1_values = nan_map
        m0_values = nan_map
        r2_values = nan_map

    # A fit that ends on a bound is not a solution of the model.
    m0_upper = bound_model.get_bounds()["M0"][1]
    quality_mask = (
        fitted
        & hx.isfinite(t1_values)
        & (t1_values > _T1_RANGE_MS[0])
        & (t1_values < _T1_RANGE_MS[1])
        & hx.isfinite(m0_values)
        & (m0_values > 0)
        & (m0_values < m0_upper)
    )

    if not param_maps:
        k_fa_values = nan_map
    elif fixed_k_fa is None:
        k_fa_values = hx.asarray(param_maps["k_fa"].values, dtype=hx.float64)
        k_lower, k_upper = bound_model.get_bounds()["k_fa"]
        margin = 1e-6 * (k_upper - k_lower)
        quality_mask &= (
            hx.isfinite(k_fa_values)
            & (k_fa_values > k_lower + margin)
            & (k_fa_values < k_upper - margin)
        )
    else:
        k_fa_values = hx.where(fitted, float(fixed_k_fa), hx.nan)

    t1_values = hx.where(quality_mask, t1_values, hx.nan)
    m0_values = hx.where(quality_mask, m0_values, hx.nan)
    k_fa_values = hx.where(quality_mask, k_fa_values, hx.nan)

    n_voxels = int(hx.sum(fitted))
    n_valid = int(hx.sum(quality_mask))
    logger.info(
        "DESPOT1-HIFI T1 mapping complete: %d/%d fitted voxels valid",
        n_valid,
        n_voxels,
    )

    def as_map(
        name: str, units: str, values: "NDArray[np.floating[Any]]"
    ) -> ParameterMap:
        return ParameterMap(
            name=name,
            symbol=name,
            units=units,
            values=values,
            affine=affine,
            quality_mask=quality_mask,
            model_name="DESPOT1-HIFI",
            fitting_method="nonlinear",
            literature_reference=_REFERENCE,
        )

    r2_map = ParameterMap(
        name="r_squared",
        symbol="R2",
        units="",
        values=r2_values,
        affine=affine,
        quality_mask=fitted,
        model_name="DESPOT1-HIFI",
        fitting_method="nonlinear",
        literature_reference=_REFERENCE,
    )

    return T1MappingResult(
        t1_map=as_map("T1", "ms", t1_values),
        m0_map=as_map("M0", "a.u.", m0_values),
        quality_mask=quality_mask,
        b1_map=as_map("k_fa", "1", k_fa_values),
        r2_map=r2_map,
    )
