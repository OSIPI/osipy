"""Extended Tofts-Kety pharmacokinetic model (OSIPI: M.IC1.005).

This module implements the Extended Tofts model for DCE-MRI analysis,
which includes both the extravascular extracellular space (EES) and
a vascular plasma compartment.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for contrast
       agent-based perfusion MRI: A consensus guidelines report from the ISMRM
       Open Science Initiative for Perfusion Imaging (OSIPI). MRM
       2024;91(5):1761-1773. doi:10.1002/mrm.29840
.. [3] Tofts PS et al. J Magn Reson Imaging 1999;10(3):223-232.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from osipy.dce.models.base import BasePerfusionModel, ModelParameters
from osipy.dce.models.registry import register_model

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass
class ExtendedToftsParams(ModelParameters):
    """Parameters for Extended Tofts model (OSIPI: M.IC1.005).

    Attributes
    ----------
    ktrans : float
        Volume transfer constant (OSIPI: Q.PH1.008) in 1/min.
    ve : float
        Extravascular extracellular volume fraction (OSIPI: Q.PH1.001),
        unitless fraction [0, 1].
    vp : float
        Plasma volume fraction (OSIPI: Q.PH1.001), unitless fraction [0, 1].
    """

    ktrans: float = 0.1
    ve: float = 0.2
    vp: float = 0.02

    @property
    def kep(self) -> float:
        """Rate constant kep = Ktrans/ve (OSIPI: Q.PH1.009) in 1/min."""
        raise NotImplementedError


@register_model("extended_tofts")
class ExtendedToftsModel(BasePerfusionModel[ExtendedToftsParams]):
    """Extended Tofts-Kety pharmacokinetic model (OSIPI: M.IC1.005).

    Implements the Extended Tofts model for indicator concentration
    in tissue as a function of arterial input, including a vascular
    plasma compartment.

    Attributes
    ----------
    Ktrans : float
        Volume transfer constant (OSIPI: Q.PH1.008), 1/min.
    ve : float
        Extravascular extracellular volume fraction (OSIPI: Q.PH1.001),
        unitless fraction [0, 1].
    vp : float
        Plasma volume fraction (OSIPI: Q.PH1.001), unitless fraction [0, 1].

    Notes
    -----
    Model equation:
        Ct(t) = vp*Cp(t) + Ktrans * integral_0^t Cp(tau) * exp(-kep*(t-tau)) dtau

    where:
        - Ct(t) is tissue concentration (OSIPI: Q.IC1.001) at time t
        - Cp(t) is plasma concentration (AIF)
        - vp is plasma volume fraction (OSIPI: Q.PH1.001)
        - Ktrans is volume transfer constant (OSIPI: Q.PH1.008)
        - kep = Ktrans/ve is the rate constant (OSIPI: Q.PH1.009)

    Assumptions:
        - Fast exchange between plasma and EES
        - Well-mixed compartments
        - First-order kinetics

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Dickie BR et al. A community-endorsed open-source lexicon for contrast
           agent-based perfusion MRI: A consensus guidelines report from the ISMRM
           Open Science Initiative for Perfusion Imaging (OSIPI). MRM
           2024;91(5):1761-1773. doi:10.1002/mrm.29840
    .. [3] Tofts PS et al. J Magn Reson Imaging 1999;10(3):223-232.
    """

    @property
    def time_unit(self) -> str:
        """Return time unit (minutes for Extended Tofts)."""
        return "minutes"

    @property
    def name(self) -> str:
        """Return model name."""
        return "Extended Tofts"

    @property
    def parameters(self) -> list[str]:
        """Return parameter names following OSIPI terminology."""
        return ["Ktrans", "ve", "vp"]

    @property
    def parameter_units(self) -> dict[str, str]:
        """Return parameter units."""
        return {"Ktrans": "1/min", "ve": "fraction", "vp": "fraction"}

    @property
    def reference(self) -> str:
        """Return literature citation."""
        return "Tofts PS et al. (1999). J Magn Reson Imaging 10(3):223-232."

    def _predict(
        self,
        t: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict tissue concentration.

        Works for both single-voxel and batch via broadcasting.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds, ``(n_time,)`` or ``(n_time, 1)``.
        aif : NDArray[np.floating]
            Arterial input function, ``(n_time,)`` or ``(n_time, 1)``.
        params : NDArray[np.floating]
            ``[Ktrans, ve, vp]`` — shape ``(3,)`` or ``(3, n_voxels)``.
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
            Parameter bounds based on QIBA DCE Profile.
        """
        raise NotImplementedError

    def get_initial_guess(
        self,
        ct: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        t: "NDArray[np.floating[Any]]",
    ) -> ExtendedToftsParams:
        """Compute initial parameter guess.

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
        ExtendedToftsParams
            Initial parameter estimates.
        """
        raise NotImplementedError
