"""Two-Compartment Exchange Model (2CXM) (OSIPI: M.IC1.009).

This module implements the Two-Compartment Exchange Model for DCE-MRI,
which provides a more complete description of tracer kinetics with
separate plasma and EES compartments.

GPU/CPU agnostic using the xp array module pattern.
NO scipy dependency - uses xp.linalg operations.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for
       contrast agent-based perfusion MRI: A consensus guidelines report
       from the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI).
       MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
.. [3] Sourbron SP, Buckley DL. MRM 2011;66(3):735-745.
.. [4] Brix G et al. MRM 2004;52(2):420-429.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, override

from osipy.common.convolution.expconv import expconv
from osipy.dce.models.base import (
    BasePerfusionModel,
    ModelParameters,
    _vp_at_aif_peak,
)
from osipy.dce.models.registry import DCE_MODELS

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass
class TwoCompartmentParams(ModelParameters):
    """Parameters for Two-Compartment Exchange Model (OSIPI: M.IC1.009).

    Attributes
    ----------
    Fp : float
        Plasma flow (OSIPI: Q.PH1.002) in mL/min/100mL.
    PS : float
        Permeability-surface area product (OSIPI: Q.PH1.004) in mL/min/100mL.
    ve : float
        Extravascular extracellular volume fraction (OSIPI: Q.PH1.001),
        unitless fraction [0, 1].
    vp : float
        Plasma volume fraction (OSIPI: Q.PH1.001), unitless fraction [0, 1].
    """

    Fp: float = 15.0  # ml/100ml/min
    PS: float = 8.0  # ml/100ml/min
    ve: float = 0.2
    vp: float = 0.02


@DCE_MODELS.register("2cxm")
class TwoCompartmentModel(BasePerfusionModel[TwoCompartmentParams]):
    """Two-Compartment Exchange Model (OSIPI: M.IC1.009).

    Implements the 2CXM with explicit plasma and EES compartments
    connected by bidirectional exchange.

    The model parameters are the fields of ``TwoCompartmentParams``: ``Fp``
    (OSIPI: Q.PH1.002), ``PS`` (OSIPI: Q.PH1.004), ``ve`` (OSIPI: Q.PH1.001)
    and ``vp`` (OSIPI: Q.PH1.001).

    Notes
    -----
    The tissue concentration is the bi-exponential convolution:

        Ct(t) = Fp * [A1*exp(λ1*t) + A2*exp(λ2*t)] ⊛ Ca(t)

    where λ1, λ2 are eigenvalues of the rate matrix and the
    amplitudes A_i = Fp*(λ_i + β)/(λ_i - λ_j) with β = PS/ve + PS/vp
    account for tracer in both plasma (vp*Cp) and EES (ve*Ce).

    Derived from the coupled ODEs:

        vp*dCp/dt = Fp*(Ca - Cp) - PS*(Cp - Ce)
        ve*dCe/dt = PS*(Cp - Ce)

    where:

    - Cp, Ce are plasma and EES concentrations
    - Ca is arterial concentration (AIF)
    - Fp is plasma flow (OSIPI: Q.PH1.002)
    - PS is permeability-surface area product (OSIPI: Q.PH1.004)
    - vp, ve are volume fractions (OSIPI: Q.PH1.001)

    GPU/CPU agnostic - operates on same device as input arrays.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Dickie BR et al. A community-endorsed open-source lexicon for
           contrast agent-based perfusion MRI: A consensus guidelines report
           from the ISMRM Open Science Initiative for Perfusion Imaging
           (OSIPI). MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
    .. [3] Sourbron SP, Buckley DL. MRM 2011;66(3):735-745.
    """

    params_class = TwoCompartmentParams
    name = "Two-Compartment Exchange (2CXM)"
    reference = "Sourbron SP, Buckley DL (2011). Magn Reson Med 66(3):735-745."
    time_unit = "minutes"
    parameters: ClassVar[list[str]] = ["Fp", "PS", "ve", "vp"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {
        "Fp": "mL/min/100mL",
        "PS": "mL/min/100mL",
        "ve": "fraction",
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
            Initial parameter guesses, shape (4, n_voxels).
        """
        n_voxels = ct_batch.shape[1]
        vp_batch = _vp_at_aif_peak(ct_batch, aif, 0.01, 0.2, xp)
        fp_batch = xp.full(n_voxels, 20.0, dtype=ct_batch.dtype)
        ps_batch = xp.full(n_voxels, 8.0, dtype=ct_batch.dtype)
        ve_batch = xp.full(n_voxels, 0.2, dtype=ct_batch.dtype)

        return xp.stack([fp_batch, ps_batch, ve_batch, vp_batch])

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "Fp": (0.1, 200.0),  # ml/100ml/min
            "PS": (0.0, 50.0),  # ml/100ml/min
            "ve": (0.001, 1.0),
            "vp": (0.001, 0.3),
        }

    def _predict(
        self,
        t: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict tissue concentration from ``[Fp, PS, ve, vp]``.

        ``params`` has the shape ``(4,)`` or ``(4, n_voxels)``. ``t`` (seconds)
        and ``aif`` have the shape ``(n_time,)`` or ``(n_time, 1)``.
        """
        fp = params[0]
        ps = params[1]
        ve = params[2]
        vp = params[3]

        # Convert time to model units (minutes)
        t_min = self._convert_time(t, xp)

        # Convert from ml/100ml/min to ml/ml/min
        fp_frac = fp / 100.0
        ps_frac = ps / 100.0

        # Rate constants
        k_pe = ps_frac / vp
        k_ep = ps_frac / ve
        k_in = fp_frac / vp

        # Eigenvalues of the rate matrix [[-(k_in + k_pe), k_pe], [k_ep, -k_ep]]
        a = k_in + k_pe

        trace = -(a + k_ep)
        det = a * k_ep - k_ep * k_pe

        discriminant = trace**2 - 4 * det
        sqrt_disc = xp.sqrt(xp.maximum(discriminant, xp.asarray(0.0)))

        lambda1 = (trace - sqrt_disc) / 2
        lambda2 = (trace + sqrt_disc) / 2

        # Amplitudes
        beta = k_ep + k_pe
        denom = lambda1 - lambda2
        denom = xp.where(xp.abs(denom) < 1e-10, xp.asarray(1e-10), denom)
        amp1 = fp_frac * (lambda1 + beta) / denom
        amp2 = fp_frac * (lambda2 + beta) / (-denom)

        # Time constants of the two exponentials (expconv takes scalar or
        # array time constants). An eigenvalue of 0 (for example PS = 0) is
        # not divided, so that no warning is given.
        is_decay1 = lambda1 < -1e-15
        is_decay2 = lambda2 < -1e-15
        tau1 = xp.where(
            is_decay1, -1.0 / xp.where(is_decay1, lambda1, -1.0), xp.asarray(1e15)
        )
        tau2 = xp.where(
            is_decay2, -1.0 / xp.where(is_decay2, lambda2, -1.0), xp.asarray(1e15)
        )

        conv1 = expconv(aif, tau1, t_min)
        conv2 = expconv(aif, tau2, t_min)

        return amp1 * tau1 * conv1 + amp2 * tau2 * conv2
