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
from typing import TYPE_CHECKING, Any

from osipy.dce.models.base import BasePerfusionModel, ModelParameters
from osipy.dce.models.registry import register_model

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass
class ToftsParams(ModelParameters):
    """Parameters for Standard Tofts model (OSIPI: M.IC1.004).

    Attributes
    ----------
    ktrans : float
        Volume transfer constant (OSIPI: Q.PH1.008) in 1/min.
        Represents transfer from plasma to EES.
    ve : float
        Extravascular extracellular volume fraction (OSIPI: Q.PH1.001),
        unitless fraction [0, 1] (CAPLEX lists mL/100mL; osipy uses the
        equivalent fraction convention).
    """

    ktrans: float = 0.1
    ve: float = 0.2

    @property
    def kep(self) -> float:
        """Rate constant kep = Ktrans/ve (OSIPI: Q.PH1.009) in 1/min."""
        raise NotImplementedError


@register_model("tofts")
class ToftsModel(BasePerfusionModel[ToftsParams]):
    """Standard Tofts pharmacokinetic model (OSIPI: M.IC1.004).

    Implements the standard Tofts model for indicator concentration
    in tissue as a function of arterial input.

    Attributes
    ----------
    Ktrans : float
        Volume transfer constant (OSIPI: Q.PH1.008), 1/min.
    ve : float
        Extravascular extracellular volume fraction (OSIPI: Q.PH1.001),
        unitless fraction [0, 1].

    Notes
    -----
    Model equation:
        Ct(t) = Ktrans * integral_0^t Cp(tau) * exp(-kep*(t-tau)) dtau

    where:
        - Ct(t) is tissue concentration (OSIPI: Q.IC1.001) at time t
        - Cp(t) is plasma concentration (AIF)
        - Ktrans is volume transfer constant (OSIPI: Q.PH1.008)
        - kep = Ktrans/ve is the rate constant (OSIPI: Q.PH1.009)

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
    """

    @property
    def time_unit(self) -> str:
        """Return time unit (minutes for Tofts)."""
        return "minutes"

    @property
    def name(self) -> str:
        """Return model name."""
        return "Standard Tofts"

    @property
    def parameters(self) -> list[str]:
        """Return parameter names."""
        return ["Ktrans", "ve"]

    @property
    def parameter_units(self) -> dict[str, str]:
        """Return parameter units."""
        return {"Ktrans": "1/min", "ve": "fraction"}

    @property
    def reference(self) -> str:
        """Return literature citation."""
        return "Tofts PS, Kermode AG (1991). Magn Reson Med 17(2):357-367."

    def _predict(
        self,
        t: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict tissue concentration.

        Works for both single-voxel and batch via broadcasting
        (base class ``predict_batch`` reshapes *t* and *aif* to columns).

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds, ``(n_time,)`` or ``(n_time, 1)``.
        aif : NDArray[np.floating]
            Arterial input function, ``(n_time,)`` or ``(n_time, 1)``.
        params : NDArray[np.floating]
            ``[Ktrans, ve]`` — shape ``(2,)`` or ``(2, n_voxels)``.
        xp : module
            Array module (numpy or cupy).

        Returns
        -------
        NDArray[np.floating]
            Predicted tissue concentration.
        """
        raise NotImplementedError

    def get_bounds(self) -> dict[str, tuple[float, float]]:
        """Return physiological parameter bounds.

        Returns
        -------
        dict[str, tuple[float, float]]
            Parameter bounds.
        """
        raise NotImplementedError

    def get_initial_guess(
        self,
        ct: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        t: "NDArray[np.floating[Any]]",
    ) -> ToftsParams:
        """Compute initial parameter guess.

        Uses simple heuristics based on signal characteristics.

        Parameters
        ----------
        ct : NDArray[np.floating]
            Tissue concentration curve.
        aif : NDArray[np.floating]
            Arterial input function.
        t : NDArray[np.floating]
            Time points in seconds.

        Returns
        -------
        ToftsParams
            Initial parameter estimates.
        """
        raise NotImplementedError
