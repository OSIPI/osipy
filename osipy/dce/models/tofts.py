"""Standard Tofts pharmacokinetic model (OSIPI: M.IC1.004).

This module implements the Standard Tofts model for DCE-MRI analysis.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for
       contrast agent-based perfusion MRI: A consensus guidelines report
       from the ISMRM Open Science Initiative for Perfusion Imaging
       (OSIPI). MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
.. [3] Tofts PS, Kermode AG. MRM 1991;17(2):357-367.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, override

from osipy.common.convolution import expconv
from osipy.dce.models.base import (
    BasePerfusionModel,
    ModelParameters,
    _ktrans_from_peak_ratio,
)
from osipy.dce.models.registry import DCE_MODELS

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass
class ToftsParams(ModelParameters):
    """Parameters for Standard Tofts model (OSIPI: M.IC1.004).

    Attributes
    ----------
    Ktrans : float
        Volume transfer constant (OSIPI: Q.PH1.008) in 1/min.
        Represents transfer from plasma to EES.
    ve : float
        Extravascular extracellular volume fraction (OSIPI: Q.PH1.001),
        unitless fraction [0, 1] (CAPLEX lists mL/100mL; osipy uses the
        equivalent fraction convention).
    """

    Ktrans: float = 0.1
    ve: float = 0.2

    @property
    def kep(self) -> float:
        """Rate constant kep = Ktrans/ve (OSIPI: Q.PH1.009) in 1/min."""
        if self.ve > 0:
            return self.Ktrans / self.ve
        return 0.0


@DCE_MODELS.register("tofts")
class ToftsModel(BasePerfusionModel[ToftsParams]):
    """Standard Tofts pharmacokinetic model (OSIPI: M.IC1.004).

    Implements the standard Tofts model for indicator concentration
    in tissue as a function of arterial input.

    The model parameters are the fields of ``ToftsParams``: ``Ktrans``
    (OSIPI: Q.PH1.008) and ``ve`` (OSIPI: Q.PH1.001).

    Notes
    -----
    Model equation:

        Ct(t) = Ktrans * integral_0^t Cp(tau) * exp(-kep*(t-tau)) dtau

    where:

    - Ct(t) is tissue concentration (OSIPI: Q.IC1.001) at time t
    - Cp(t) is plasma concentration (AIF)
    - Ktrans is volume transfer constant (OSIPI: Q.PH1.008)
    - kep = Ktrans/ve is the rate constant (OSIPI: Q.PH1.009)

    The integral is computed with ``expconv``: the exponential is integrated
    exactly, and Cp is interpolated linearly between the time points
    (Flouri et al. 2016, Appendix). The time points can have a non-uniform
    spacing.

    Assumptions:

    - Negligible vascular contribution (vp ~ 0)
    - Well-mixed compartments
    - First-order kinetics

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Dickie BR et al. A community-endorsed open-source lexicon for
           contrast agent-based perfusion MRI: A consensus guidelines report
           from the ISMRM Open Science Initiative for Perfusion Imaging
           (OSIPI). MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
    .. [3] Tofts PS, Kermode AG. MRM 1991;17(2):357-367.
    .. [4] Flouri D, Lesnic D, Sourbron SP. Fitting the two-compartment model
           in DCE-MRI by linear inversion. Magn Reson Med
           2016;76(3):998-1006. doi:10.1002/mrm.25991
    """

    params_class = ToftsParams
    name = "Standard Tofts"
    reference = "Tofts PS, Kermode AG (1991). Magn Reson Med 17(2):357-367."
    time_unit = "minutes"
    parameters: ClassVar[list[str]] = ["Ktrans", "ve"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {"Ktrans": "1/min", "ve": "fraction"}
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
            Initial parameter guesses, shape (2, n_voxels).
        """
        n_voxels = ct_batch.shape[1]
        ktrans_batch = _ktrans_from_peak_ratio(ct_batch, aif, xp)
        ve_batch = xp.full(n_voxels, 0.2, dtype=ct_batch.dtype)

        return xp.stack([ktrans_batch, ve_batch])

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "Ktrans": (0.0, 5.0),  # min⁻¹
            "ve": (0.001, 1.0),  # fraction
        }

    def _predict(
        self,
        t: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict tissue concentration from ``[Ktrans, ve]``.

        ``params`` has the shape ``(2,)`` or ``(2, n_voxels)``. ``t`` (seconds)
        and ``aif`` have the shape ``(n_time,)`` or ``(n_time, 1)``.
        """
        ktrans = params[0]
        ve = params[1]

        # Convert time to model units (minutes)
        t_min = self._convert_time(t, xp)

        # T = ve/Ktrans = 1/kep. Ktrans = 0 gives an infinite T, and expconv
        # then returns zeros.
        is_zero = ktrans == 0
        ktrans_safe = xp.where(is_zero, xp.asarray(1.0), ktrans)
        T = xp.where(is_zero, xp.asarray(float("inf")), ve / ktrans_safe)

        # Ktrans * exp(-kep*t) = ve * exp(-t/T) / T
        return ve * expconv(aif, T, t_min)
