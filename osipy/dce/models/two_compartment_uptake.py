"""Two-Compartment Uptake Model (2CUM) (OSIPI: M.IC1.007).

This module implements the Two-Compartment Uptake Model for DCE-MRI,
a simplification of 2CXM with unidirectional uptake (no backflux from EES).
3 parameters: Fp, PS, vp (no ve).

GPU/CPU agnostic using the xp array module pattern.
NO scipy dependency - uses xp.linalg operations.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for
       contrast agent-based perfusion MRI: A consensus guidelines report
       from the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI).
       MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
.. [3] Sourbron SP, Buckley DL. NMR Biomed 2013;26(8):1004-1027.
       doi:10.1002/nbm.2940. Eq. 71 and 73.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, override

from osipy.common.convolution.expconv import expconv
from osipy.dce.models.base import (
    BasePerfusionModel,
    ModelParameters,
    _cumulative_aif_integral,
    _vp_at_aif_peak,
)
from osipy.dce.models.registry import DCE_MODELS

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass
class TwoCompartmentUptakeParams(ModelParameters):
    """Parameters for Two-Compartment Uptake Model (2CUM).

    Attributes
    ----------
    Fp : float
        Plasma flow (OSIPI: Q.PH1.002) in mL/min/100mL.
    PS : float
        Permeability-surface area product (OSIPI: Q.PH1.004) in mL/min/100mL.
    vp : float
        Plasma volume fraction (OSIPI: Q.PH1.001), unitless fraction [0, 1].
    """

    Fp: float = 15.0  # ml/100ml/min
    PS: float = 2.0  # ml/100ml/min
    vp: float = 0.02


@DCE_MODELS.register("2cum")
class TwoCompartmentUptakeModel(BasePerfusionModel[TwoCompartmentUptakeParams]):
    """Two-Compartment Uptake Model (2CUM) (OSIPI: M.IC1.007).

    Implements the 2CUM with unidirectional uptake from plasma to EES
    (no backflux). This is a simplification of the 2CXM with 3 parameters
    instead of 4.

    The model parameters are the fields of ``TwoCompartmentUptakeParams``:
    ``Fp`` (OSIPI: Q.PH1.002), ``PS`` (OSIPI: Q.PH1.004) and ``vp``
    (OSIPI: Q.PH1.001).

    Notes
    -----
    The tissue concentration is:

        E  = PS / (Fp + PS)           (extraction fraction)
        T  = vp / (Fp + PS)           (time constant)
        Ct(t) = Fp * [(1-E) * exp(-t/T) ⊛ Ca(t) + E * ∫₀ᵗ Ca(τ)dτ]

    where:

    - Ca is arterial concentration (AIF)
    - Fp is plasma flow (OSIPI: Q.PH1.002)
    - PS is permeability-surface area product (OSIPI: Q.PH1.004)
    - vp is plasma volume fraction (OSIPI: Q.PH1.001)
    - ⊛ denotes convolution

    GPU/CPU agnostic - operates on same device as input arrays.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Dickie BR et al. A community-endorsed open-source lexicon for
           contrast agent-based perfusion MRI: A consensus guidelines report
           from the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI).
           MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
    .. [3] Sourbron SP, Buckley DL. NMR Biomed 2013;26(8):1004-1027.
           doi:10.1002/nbm.2940. Eq. 71 and 73, where Ktrans is E * Fp
           and Tp is T.
    """

    params_class = TwoCompartmentUptakeParams
    name = "Two-Compartment Uptake (2CUM)"
    reference = "Sourbron SP, Buckley DL (2013). NMR Biomed 26(8):1004-1027."
    time_unit = "minutes"
    parameters: ClassVar[list[str]] = ["Fp", "PS", "vp"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {
        "Fp": "mL/min/100mL",
        "PS": "mL/min/100mL",
        "vp": "fraction",
    }
    """Unit of each parameter."""

    def get_initial_guess_batch(
        self,
        ct_batch: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        t: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Compute vectorized initial guesses for a batch of voxels.

        Parameters
        ----------
        ct_batch : NDArray[np.floating]
            Tissue concentration curves, shape (n_timepoints, n_voxels).
        aif : NDArray[np.floating]
            Arterial input function, shape (n_timepoints,).
        t : NDArray[np.floating]
            Time points in seconds, shape (n_timepoints,).
        xp : module
            Array module (numpy or cupy).

        Returns
        -------
        NDArray[np.floating]
            Initial parameter guesses, shape (3, n_voxels).
        """
        n_voxels = ct_batch.shape[1]
        vp_batch = _vp_at_aif_peak(ct_batch, aif, 0.01, 0.1, xp)
        fp_batch = xp.full(n_voxels, 15.0, dtype=ct_batch.dtype)
        ps_batch = xp.full(n_voxels, 2.0, dtype=ct_batch.dtype)

        return xp.stack([fp_batch, ps_batch, vp_batch])

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "Fp": (0.1, 200.0),  # ml/100ml/min
            "PS": (0.0, 50.0),  # ml/100ml/min
            "vp": (0.001, 0.3),
        }

    def _predict(
        self,
        t: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict tissue concentration from ``[Fp, PS, vp]``.

        ``params`` has the shape ``(3,)`` or ``(3, n_voxels)``. ``t`` (seconds)
        and ``aif`` have the shape ``(n_time,)`` or ``(n_time, 1)``.
        """
        fp = params[0]
        ps = params[1]
        vp = params[2]

        # Convert time to model units (minutes)
        t_min = self._convert_time(t, xp)

        # Convert from ml/100ml/min to ml/ml/min
        fp_frac = fp / 100.0
        ps_frac = ps / 100.0

        # Extraction fraction and time constant
        sum_fp_ps = fp_frac + ps_frac
        E = xp.where(xp.abs(sum_fp_ps) > 1e-15, ps_frac / sum_fp_ps, xp.asarray(0.0))
        T = xp.where(xp.abs(sum_fp_ps) > 1e-15, vp / sum_fp_ps, xp.asarray(1e15))

        # Exponential convolution (handles scalar and array T)
        conv_term = expconv(aif, T, t_min)

        # Cumulative integral of AIF (handles 1-D and 2-D)
        cum_aif = _cumulative_aif_integral(aif, t_min, xp)

        # Ct = Fp * [(1-E) * T * expconv(Ca,T,t) + E * ∫Ca dτ]
        return fp_frac * ((1.0 - E) * T * conv_term + E * cum_aif)
