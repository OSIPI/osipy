"""IVIM bi-exponential signal model.

This module implements the IVIM bi-exponential model for separating
diffusion and perfusion contributions in DWI data, following the
OSIPI CAPLEX definitions for IVIM quantities.

IVIM parameters:

- **D** (diffusion coefficient): True tissue diffusion coefficient,
  units mm^2/s.
- **D*** (pseudo-diffusion coefficient): Perfusion-related
  incoherent motion coefficient, units mm^2/s.
- **f** (perfusion fraction): Fraction of signal arising from the
  perfusion (microvascular) compartment, dimensionless [0, 1].

References
----------
.. [1] Le Bihan D et al. (1988). Separation of diffusion and perfusion
   in intravoxel incoherent motion MR imaging. Radiology 168(2):497-505.
   doi:10.1148/radiology.168.2.3393671. PMID 3393671.
.. [2] Lemke A et al. (2010). An in vivo verification of the intravoxel
   incoherent motion effect in diffusion-weighted imaging of the abdomen.
   Magn Reson Med 64(6):1580-1585.
.. [3] Federau C et al. (2014). Perfusion measurement in brain gliomas
   with intravoxel incoherent motion MRI. AJNR 35:256-262.
   doi:10.3174/ajnr.A3686. PMID 23928134. Source for typical f, D, D*
   ranges in brain tissue.
.. [4] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [5] Dickie BR et al. A community-endorsed open-source lexicon for
   contrast agent-based perfusion MRI: A consensus guidelines report from
   the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI).
   MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from typing import TYPE_CHECKING, Any, ClassVar, Literal, override

import numpy as np
from pydantic import Field

from osipy.common.config import MethodConfig
from osipy.ivim.models.base import IVIMModel, check_b_threshold
from osipy.ivim.models.registry import IVIM_MODELS

if TYPE_CHECKING:
    from numpy.typing import NDArray


class SimplifiedModelConfig(MethodConfig):
    """Configuration of the simplified model (``"simplified"``)."""

    method: Literal["simplified"] = "simplified"
    b_threshold: float = Field(
        default=200.0,
        gt=0.0,
        description="s/mm^2, b-value above which the perfusion term is negligible",
    )


@IVIM_MODELS.register("biexponential")
class IVIMBiexponentialModel(IVIMModel):
    """IVIM bi-exponential model.

    The bi-exponential model describes the DWI signal as:

        S(b) = S0 * [(1-f) * exp(-b*D) + f * exp(-b*D*)]

    where:
        - S0 is the signal at b=0
        - f is the perfusion fraction
        - D is the tissue diffusion coefficient
        - D* is the pseudo-diffusion coefficient

    This model assumes that D* >> D, so the perfusion component
    decays rapidly at low b-values.

    Note on formulation: Le Bihan's 1988 original formulation had the
    fast term as ``exp(-b*(D+D*))``. The simplified ``exp(-b*D*)`` form
    used here collapses when ``D* >> D`` (typical in vivo:
    D ≈ 10⁻³ mm²/s, D* ≈ 10⁻² mm²/s). The Le Bihan 1988 abstract
    (PMID 3393671) does not print the equation; the simplified form
    matches consensus usage in modern IVIM literature.

    References
    ----------
    .. [1] Le Bihan D et al. (1988). Radiology 168(2):497-505.
    .. [2] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """

    # Map OSIPI parameter names to IVIMParams dataclass field names.
    _PARAM_FIELD_MAP: ClassVar[dict[str, str]] = {
        "S0": "s0",
        "D": "d",
        "D*": "d_star",
        "f": "f",
    }
    name = "IVIM Bi-exponential"
    reference = "Le Bihan D et al. Radiology 1988;168(2):497-505."
    parameters: ClassVar[list[str]] = ["S0", "D", "D*", "f"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {
        "S0": "a.u.",
        "D": "mm^2/s",
        "D*": "mm^2/s",
        "f": "",
    }
    """Unit of each parameter."""

    def params_to_array(self, params: Any) -> "NDArray[np.floating[Any]]":
        """Convert IVIMParams or dict to array.

        Handles the ``D*`` → ``d_star`` field mapping.
        """
        if isinstance(params, dict):
            return np.array([params[p] for p in self.parameters])
        return np.array(
            [getattr(params, self._PARAM_FIELD_MAP[p]) for p in self.parameters]
        )

    def get_bounds(self) -> dict[str, tuple[float, float]]:
        """Return physiological parameter bounds.

        Bounds follow OSIPI TF2.4 recommendations for IVIM parameters.
        f upper bound of 0.7 accommodates tissues with high perfusion
        fraction such as liver and intestine.
        """
        return {
            "S0": (0.0, np.inf),
            "D": (0.1e-3, 5.0e-3),  # mm²/s
            "D*": (2.0e-3, 100.0e-3),  # mm²/s (much higher than D)
            "f": (0.0, 0.7),  # Perfusion fraction (OSIPI allows up to 0.7)
        }

    def _predict(
        self,
        b_values: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict signal using bi-exponential model.

        ``params`` is ``[S0, D, D*, f]``, shape ``(4,)`` or ``(4, n_voxels)``.
        ``b_values`` has the shape ``(n_b,)`` or ``(n_b, 1)``.
        """
        s0 = params[0]
        d = params[1]
        d_star = params[2]
        f = params[3]

        # S(b) = S0 × [(1-f) × exp(-b×D) + f × exp(-b×D*)]
        diffusion_term = (1 - f) * xp.exp(-b_values * d)
        perfusion_term = f * xp.exp(-b_values * d_star)

        signal: NDArray[np.floating[Any]] = s0 * (diffusion_term + perfusion_term)
        return signal


@IVIM_MODELS.register("simplified", config=SimplifiedModelConfig)
class IVIMSimplifiedModel(IVIMModel):
    """Simplified IVIM model.

    Assumes D* >> D, so exp(-b*D*) is approximately 0 for b > b_threshold:

        S(b) = S0 * (1-f) * exp(-b*D)    for b > b_threshold
        S(0) = S0

    This allows two-step fitting:
    1. Fit mono-exponential at high b-values to get D
    2. Fit f from low b-values

    References
    ----------
    .. [1] Le Bihan D et al. (1988). Radiology 168(2):497-505.
    .. [2] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """

    name = "IVIM Simplified"
    reference = "Le Bihan D et al. Radiology 1988;168(2):497-505."
    parameters: ClassVar[list[str]] = ["S0", "D", "f"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {"S0": "a.u.", "D": "mm^2/s", "f": ""}
    """Unit of each parameter."""

    def __init__(self, b_threshold: float = 200.0) -> None:
        """Initialize simplified model.

        Parameters
        ----------
        b_threshold : float
            b-value threshold above which perfusion contribution
            is negligible (s/mm²).

        Raises
        ------
        DataValidationError
            If ``b_threshold`` is not a finite number above 0.
        """
        check_b_threshold(b_threshold)
        self.b_threshold: float = b_threshold

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "S0": (0.0, np.inf),
            "D": (0.1e-3, 5.0e-3),
            "f": (0.0, 0.5),
        }

    def _predict(
        self,
        b_values: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict signal using simplified model.

        ``params`` is ``[S0, D, f]``, shape ``(3,)`` or ``(3, n_voxels)``.
        """
        s0 = params[0]
        d = params[1]
        f = params[2]

        # For high b-values: S(b) = S0 × (1-f) × exp(-b×D)
        # For b=0: S(0) = S0
        signal: NDArray[np.floating[Any]] = xp.where(
            b_values > self.b_threshold,
            s0 * (1 - f) * xp.exp(-b_values * d),
            s0 * ((1 - f) * xp.exp(-b_values * d) + f),
        )

        return signal


__all__ = ["IVIMBiexponentialModel", "IVIMSimplifiedModel", "SimplifiedModelConfig"]
