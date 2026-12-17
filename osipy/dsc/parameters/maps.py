"""DSC perfusion parameter maps.

This module computes cerebral blood volume (CBV), cerebral blood flow (CBF),
mean transit time (MTT), and related perfusion parameters from DSC-MRI data.

Parameters follow OSIPI CAPLEX naming conventions:

- CBV: cerebral blood volume (mL/100g)
- CBF (Q.PH1.003): cerebral blood flow (mL/100g/min)
- MTT (Q.PH1.006): mean transit time (s)
- TTP (Q.CD1.010): time to peak (s)
- Tmax: time to maximum of the residue function (s)
- Delay / Ta (Q.PH1.007): arterial delay (s)

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Ostergaard L et al. (1996). High resolution measurement of cerebral blood
   flow using intravascular tracer bolus passages. Part I: Mathematical
   approach and statistical analysis. Magn Reson Med 36(5):715-725.
.. [3] Calamante F et al. (1999). Measuring cerebral blood flow using magnetic
   resonance imaging techniques. J Cereb Blood Flow Metab 19(7):701-735.
   doi:10.1097/00004647-199907000-00001
.. [4] Dickie BR et al. (2024). A community-endorsed open-source lexicon for
   contrast agent-based perfusion MRI: A consensus guidelines report from the
   ISMRM Open Science Initiative for Perfusion Imaging (OSIPI). Magn Reson Med
   91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.backend.array_module import (
    get_array_module,
    ignore_fp_errors,
    to_numpy,
)
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.dsc.deconvolution.registry import DECONVOLUTION_METHODS

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig
    from osipy.dsc.deconvolution.base import BaseDeconvolver


@dataclass
class DSCPerfusionMaps:
    """Container for DSC perfusion parameter maps.

    Attributes
    ----------
    cbv : ParameterMap
        Cerebral blood volume map (mL/100g).
    cbf : ParameterMap
        Cerebral blood flow map (mL/100g/min) (OSIPI: Q.PH1.003).
    mtt : ParameterMap
        Mean transit time map (s) (OSIPI: Q.PH1.006).
    ttp : ParameterMap | None
        Time to peak map (s) (OSIPI: Q.CD1.010), optional.
    tmax : ParameterMap | None
        Time to maximum of residue function (s), optional.
    delay : ParameterMap | None
        Arterial delay map (s), symbol Ta (OSIPI: Q.PH1.007), optional.
    quality_mask : NDArray[np.bool_]
        Mask voxels with CBF, CBV and MTT above 0 and a finite MTT. A voxel
        with a negative area under the residue function has MTT < 0 and is
        not in the mask.
    """

    cbv: ParameterMap
    cbf: ParameterMap
    mtt: ParameterMap
    ttp: ParameterMap | None = None
    tmax: ParameterMap | None = None
    delay: ParameterMap | None = None
    quality_mask: NDArray[np.bool_] | None = None


def compute_perfusion_maps(
    delta_r2: NDArray[np.floating[Any]],
    aif: NDArray[np.floating[Any]],
    time: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_] | None = None,
    deconvolve: bool = True,
    deconvolution: str | MethodConfig = "oSVD",
    density: float = 1.04,
    hematocrit_ratio: float = 0.73,
) -> DSCPerfusionMaps:
    """Compute perfusion parameter maps.

    Computes CBV, CBF (OSIPI: Q.PH1.003), MTT (OSIPI: Q.PH1.006),
    TTP (OSIPI: Q.CD1.010), Tmax, and arterial delay Ta (OSIPI: Q.PH1.007)
    from DSC-MRI delta-R2* data.

    Parameters
    ----------
    delta_r2 : NDArray[np.floating]
        Delta-R2* data (OSIPI: Q.EL1.009), shape (..., n_timepoints).
    aif : NDArray[np.floating]
        Arterial input function (delta-R2*), shape (n_timepoints,).
    time : NDArray[np.floating]
        Time points in seconds.
    mask : NDArray[np.bool_] | None
        Brain mask.
    deconvolve : bool
        If True, use deconvolution for CBF estimation.
        If False, estimate CBF from peak height.
    deconvolution : str | MethodConfig
        Deconvolution method from the ``DECONVOLUTION_METHODS`` registry
        (``"sSVD"``, ``"cSVD"``, ``"oSVD"``, ``"tikhonov"``): a name
        (default settings) or the config of a method, for example
        ``SSVDConfig(threshold=0.1)``. It has an effect only when
        ``deconvolve`` is True.
    density : float
        Brain tissue density in g/ml (default 1.04).
    hematocrit_ratio : float
        Large vessel to small vessel hematocrit ratio (default 0.73).

    Returns
    -------
    DSCPerfusionMaps
        Perfusion parameter maps.

    Raises
    ------
    DataValidationError
        If ``deconvolution`` does not select a registered method.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Dickie BR et al. (2024). A community-endorsed open-source lexicon for
       contrast agent-based perfusion MRI: A consensus guidelines report from the
       ISMRM Open Science Initiative for Perfusion Imaging (OSIPI). Magn Reson Med
       91(5):1761-1773. doi:10.1002/mrm.29840

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.dsc.parameters import compute_perfusion_maps
    >>> delta_r2 = np.random.rand(8, 8, 4, 60) * 10
    >>> aif = np.random.rand(60) * 20
    >>> time = np.linspace(0, 90, 60)
    >>> maps = compute_perfusion_maps(delta_r2, aif, time)
    """
    xp = get_array_module(delta_r2, aif, time)
    spatial_shape = delta_r2.shape[:-1]

    if mask is None:
        mask = xp.ones(spatial_shape, dtype=bool)

    cbv_data = compute_cbv(delta_r2, aif, time, hematocrit_ratio)

    if deconvolve:
        cbf_data, mtt_data, delay_data = _deconvolved_maps(
            DECONVOLUTION_METHODS.create(deconvolution), delta_r2, aif, time, mask
        )
    else:
        # Simple estimation without deconvolution
        cbf_data = _estimate_cbf_simple(delta_r2, aif, mask)
        mtt_data = compute_mtt(cbv_data, cbf_data)
        delay_data = None

    # Time to peak (from raw signal)
    ttp_data = _compute_time_to_peak(delta_r2, time, mask)

    # Identity affine: the input has no geometry.
    affine = np.eye(4)
    # One host copy of the mask for all maps
    mask_host = to_numpy(mask)

    def _map(
        values: NDArray[np.floating[Any]], name: str, symbol: str, units: str
    ) -> ParameterMap:
        return ParameterMap(
            values=to_numpy(values),
            name=name,
            symbol=symbol,
            units=units,
            affine=affine,
            quality_mask=mask_host,
        )

    # CBV in ml/100g; CBF in ml/100g/min (the scale holds density and the
    # conversion from 1/s to 1/min).
    cbf_scale = 60.0 / density * 100
    tmax_map = None
    delay_map = None
    if delay_data is not None:
        # Tmax is the time of the residue maximum. With the residue that the
        # deconvolution gives, this is the arterial delay.
        tmax_map = _map(delay_data, "Tmax", "Tmax", "s")
        delay_map = _map(delay_data, "Delay", "Ta", "s")

    # Quality mask: valid CBF, CBV and MTT. A negative MTT (a negative area
    # under the residue function) marks a voxel that is not valid.
    quality = (
        mask & (cbf_data > 0) & (cbv_data > 0) & (mtt_data > 0) & xp.isfinite(mtt_data)
    )

    return DSCPerfusionMaps(
        cbv=_map(cbv_data * 100 / density, "CBV", "CBV", "ml/100g"),
        cbf=_map(cbf_data * cbf_scale, "CBF", "CBF", "ml/100g/min"),
        mtt=_map(mtt_data, "MTT", "MTT", "s"),
        ttp=_map(ttp_data, "TTP", "TTP", "s"),
        tmax=tmax_map,
        delay=delay_map,
        quality_mask=to_numpy(quality),
    )


def compute_cbv(
    delta_r2: NDArray[np.floating[Any]],
    aif: NDArray[np.floating[Any]],
    time: NDArray[np.floating[Any]],
    hematocrit_ratio: float = 0.73,
) -> NDArray[np.floating[Any]]:
    """Compute cerebral blood volume from delta-R2* curves.

    CBV is proportional to the ratio of the integrals of tissue
    and arterial delta-R2* (OSIPI: Q.EL1.009) curves:

        CBV = (kH / rho) * integral(dR2*_tissue) / integral(dR2*_AIF)

    where kH is the hematocrit correction factor.

    Parameters
    ----------
    delta_r2 : NDArray[np.floating]
        Tissue delta-R2* data, shape (..., n_timepoints).
    aif : NDArray[np.floating]
        Arterial delta-R2*, shape (n_timepoints,).
    time : NDArray[np.floating]
        Time points in seconds.
    hematocrit_ratio : float
        Large to small vessel hematocrit ratio (default 0.73).

    Returns
    -------
    NDArray[np.floating]
        CBV map (fractional blood volume). A tissue curve with a negative
        area gives a negative CBV.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """
    xp = get_array_module(delta_r2, aif, time)

    aif_integral = xp.trapezoid(aif, time)

    if aif_integral <= 0:
        msg = "AIF integral is non-positive; cannot compute CBV"
        raise DataValidationError(msg)

    tissue_integral = xp.trapezoid(delta_r2, time, axis=-1)

    # CBV = kH × tissue_integral / aif_integral
    # A negative CBV (a tissue curve below its baseline) is kept;
    # compute_perfusion_maps excludes the voxel from the quality mask.
    return hematocrit_ratio * tissue_integral / aif_integral


def compute_mtt(
    cbv: NDArray[np.floating[Any]],
    cbf: NDArray[np.floating[Any]],
) -> NDArray[np.floating[Any]]:
    """Compute mean transit time from CBV and CBF.

    Uses the central volume principle (OSIPI: Q.PH1.006):

        MTT = CBV / CBF

    Parameters
    ----------
    cbv : NDArray[np.floating]
        Cerebral blood volume map.
    cbf : NDArray[np.floating]
        Cerebral blood flow map (OSIPI: Q.PH1.003).

    Returns
    -------
    NDArray[np.floating]
        MTT map in same time units as CBV/CBF ratio.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """
    xp = get_array_module(cbv, cbf)

    with ignore_fp_errors(xp):
        mtt = cbv / cbf

    mtt = xp.nan_to_num(mtt, nan=0.0, posinf=0.0, neginf=0.0)

    return mtt


def _deconvolved_maps(
    deconvolver: BaseDeconvolver,
    delta_r2: NDArray[np.floating[Any]],
    aif: NDArray[np.floating[Any]],
    time: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_],
) -> tuple[
    NDArray[np.floating[Any]],
    NDArray[np.floating[Any]],
    NDArray[np.floating[Any]],
]:
    """Return the CBF, MTT and delay arrays of ``deconvolver``.

    ``delta_r2`` has shape (..., n_timepoints), ``aif`` (arterial delta-R2*) has
    shape (n_timepoints,), ``time`` is in seconds and ``mask`` has shape (...).
    Each result has the spatial shape of ``delta_r2``. CBF is not scaled.
    """
    xp = get_array_module(delta_r2, aif, time)
    bound = deconvolver.bind(aif, time)

    # fit_image needs 3 spatial dimensions.
    spatial_shape = delta_r2.shape[:-1]
    needs_padding = len(spatial_shape) < 3
    if needs_padding:
        padded = list(spatial_shape) + [1] * (3 - len(spatial_shape))
        data_4d = delta_r2.reshape(*padded, delta_r2.shape[-1])
        mask_3d = mask.reshape(*padded)
    else:
        data_4d = delta_r2
        mask_3d = mask

    result_maps = deconvolver.fit_image(bound, data_4d, mask=mask_3d)
    cbf = xp.asarray(result_maps["CBF"].values)
    mtt = xp.asarray(result_maps["MTT"].values)
    delay = xp.asarray(result_maps["delay"].values)

    if needs_padding:
        cbf = cbf.reshape(spatial_shape)
        mtt = mtt.reshape(spatial_shape)
        delay = delay.reshape(spatial_shape)
    return cbf, mtt, delay


def _estimate_cbf_simple(
    delta_r2: NDArray[np.floating[Any]],
    aif: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_],
) -> NDArray[np.floating[Any]]:
    """Estimate CBF (arbitrary units) from the peak height ratio of ΔR2*.

    ``delta_r2`` is the tissue ΔR2* and ``aif`` is the arterial ΔR2*.
    """
    xp = get_array_module(delta_r2, aif, mask)
    spatial_shape = delta_r2.shape[:-1]

    aif_peak = xp.max(aif)
    if aif_peak <= 0:
        return xp.zeros(spatial_shape)

    tissue_peak = xp.max(delta_r2, axis=-1)

    cbf = tissue_peak / aif_peak

    cbf = xp.where(mask, cbf, 0)

    return cbf


def _compute_time_to_peak(
    delta_r2: NDArray[np.floating[Any]],
    time: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_],
) -> NDArray[np.floating[Any]]:
    """Compute time to peak of delta-R2* curve (OSIPI: Q.CD1.010).

    ``delta_r2`` has shape (..., n_timepoints). The result is the time to peak
    map in seconds.
    """
    xp = get_array_module(delta_r2, time, mask)

    peak_indices = xp.argmax(delta_r2, axis=-1)

    ttp = time[peak_indices]

    ttp = xp.where(mask, ttp, 0)

    return ttp


__all__ = [
    "DSCPerfusionMaps",
    "compute_cbv",
    "compute_mtt",
    "compute_perfusion_maps",
]
