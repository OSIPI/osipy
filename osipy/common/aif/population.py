"""Population-based arterial input functions.

This module implements standard population AIFs for DCE-MRI analysis,
for use when individual AIF measurement is not possible.

OSIPI CAPLEX model codes:

- Parker AIF: M.IC2.001
- Georgiou AIF: M.IC2.002

GPU/CPU agnostic using the xp array module pattern.

References
----------
.. [1] Parker GJM et al. (2006). Experimentally-derived functional form for a
   population-averaged high-temporal-resolution arterial input function for
   dynamic contrast-enhanced MRI. Magn Reson Med 56(5):993-1000.
.. [2] Georgiou L et al. (2019). A functional form for a representative
   individual arterial input function measured from a population using high
   temporal resolution DCE MRI. Magn Reson Med 81(3):1955-1963.
.. [3] Tofts PS, Kermode AG (1991). Measurement of the blood-brain barrier
   permeability and leakage space using dynamic MR imaging. 1. Fundamental
   concepts. Magn Reson Med 17(2):357-367. doi:10.1002/mrm.1910170208
.. [4] Tofts PS (1997). Modeling tracer kinetics in dynamic Gd-DTPA MR
   imaging. J Magn Reson Imaging 7(1):91-101. doi:10.1002/jmri.1880070113
.. [5] Weinmann HJ et al. (1984). Pharmacokinetics of GdDTPA/dimeglumine after
   intravenous injection into healthy volunteers. Physiological Chemistry
   and Physics and Medical NMR 16(2):167-172. Source of the plasma data
   that [3] fitted.
.. [6] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [7] Dickie BR et al. A community-endorsed open-source lexicon for contrast
   agent-based perfusion MRI: A consensus guidelines report from the ISMRM Open
   Science Initiative for Perfusion Imaging (OSIPI). MRM 2024;91(5):1761-1773.
   doi:10.1002/mrm.29840
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.aif.base import ArterialInputFunction, BaseAIF
from osipy.common.aif.registry import POPULATION_AIFS
from osipy.common.backend.array_module import get_array_module
from osipy.common.types import AIFType

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class ParkerAIFParams:
    """Parameters for the Parker population AIF.

    The Parker AIF is described by:

        Cb(t) = A1/(σ1√(2π)) * exp(-(t-T1)²/(2σ1²))
              + A2/(σ2√(2π)) * exp(-(t-T2)²/(2σ2²))
              + α * exp(-β*t) / (1 + exp(-s(t-τ)))

    The field names follow Eq. 1 of Parker et al. (2006): ``a1``, ``a2``
    are A1, A2; ``t1``, ``t2`` are T1, T2, the centers of the Gaussians
    (not relaxation times); ``sigma1``, ``sigma2``, ``alpha``, ``beta``,
    ``s`` and ``tau`` are σ1, σ2, α, β, s and τ.

    Default values are from Parker et al. (2006).
    """

    # First Gaussian (bolus peak)
    a1: float = 0.809  # mmol·min
    t1: float = 0.17046  # min
    sigma1: float = 0.0563  # min

    # Second Gaussian (recirculation)
    a2: float = 0.330  # mmol·min
    t2: float = 0.365  # min
    sigma2: float = 0.132  # min

    # Exponential tail (clearance)
    alpha: float = 1.050  # mmol
    beta: float = 0.1685  # min⁻¹
    s: float = 38.078  # min⁻¹
    tau: float = 0.483  # min


@POPULATION_AIFS.register("parker")
class ParkerAIF(BaseAIF):
    """Parker population AIF (OSIPI M.IC2.001).

    The Parker AIF is a population-averaged arterial input
    function derived from measurements in a cohort of cancer patients.
    It consists of two Gaussian components (bolus arrival and recirculation)
    and a modified exponential tail.

    Derivation context (Parker 2006, PMID 17036301): the canonical
    parameters were fit from 23 abdominal cancer patients at 1.5T
    receiving gadodiamide, across 113 visits. Use with caution outside
    that regime. 3T, brain / head-and-neck studies, or different
    contrast agents (e.g. gadobutrol, protein-binding agents) may
    require a different population AIF (consider ``GeorgiouAIF``,
    OSIPI M.IC2.002) or a subject-specific measured AIF.

    GPU/CPU agnostic: operates on same device as input time array.

    Parameters
    ----------
    params : ParkerAIFParams | None
        Model parameters. If None, the model uses the published defaults.

    References
    ----------
    .. [1] Parker GJM et al. (2006). Magn Reson Med 56(5):993-1000.
           doi:10.1002/mrm.21066, PMID 17036301.
    .. [2] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """

    params_class = ParkerAIFParams
    params: ParkerAIFParams
    name = "Parker Population AIF"
    reference = "Parker GJM et al. (2006). Magn Reson Med 56(5):993-1000."

    def __call__(self, t: "NDArray[np.floating[Any]]") -> ArterialInputFunction:
        """Generate AIF at specified time points.

        GPU/CPU agnostic: operates on same device as input.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds.

        Returns
        -------
        ArterialInputFunction
            Generated AIF with concentration values.
        """
        xp = get_array_module(t)

        # Convert time to minutes (Parker AIF uses minutes)
        t_min = t / 60.0

        p = self.params

        gaussian1 = (
            p.a1
            / (p.sigma1 * xp.sqrt(2 * np.pi))
            * xp.exp(-((t_min - p.t1) ** 2) / (2 * p.sigma1**2))
        )

        gaussian2 = (
            p.a2
            / (p.sigma2 * xp.sqrt(2 * np.pi))
            * xp.exp(-((t_min - p.t2) ** 2) / (2 * p.sigma2**2))
        )

        # Modified exponential (sigmoid modulated clearance)
        sigmoid = 1.0 / (1.0 + xp.exp(-p.s * (t_min - p.tau)))
        exponential = p.alpha * xp.exp(-p.beta * t_min) * sigmoid

        # Total blood plasma concentration
        cb = gaussian1 + gaussian2 + exponential

        return ArterialInputFunction(
            time=t,
            concentration=cb,
            aif_type=AIFType.POPULATION,
            population_model="Parker",
        )


@dataclass
class GeorgiouAIFParams:
    """Parameters for the Georgiou population AIF.

    The Georgiou AIF extends the Parker model with improved individual
    variability handling.

    ``m1`` and ``m2`` are the centers of the two Gaussians. Georgiou et al.
    (2019), Eq. 1, uses the symbols m1 and m2 for the rate constants of
    exponential terms; the functional form of this class is not the form
    of the paper.

    Default values are from Georgiou et al. (2019).
    """

    # First Gaussian
    a1: float = 0.37  # mmol·min
    m1: float = 0.11  # min
    sigma1: float = 0.055  # min

    # Second Gaussian
    a2: float = 0.33  # mmol·min
    m2: float = 0.28  # min
    sigma2: float = 0.095  # min

    # Exponential decay
    alpha: float = 5.0  # mmol
    beta: float = 0.05  # min⁻¹


@POPULATION_AIFS.register("georgiou")
class GeorgiouAIF(BaseAIF):
    """Georgiou population AIF (OSIPI M.IC2.002).

    The Georgiou AIF provides a simplified functional form for
    individual AIF representation, useful for population-based
    corrections.

    GPU/CPU agnostic: operates on same device as input time array.

    Parameters
    ----------
    params : GeorgiouAIFParams | None
        Model parameters. If None, the model uses the published defaults.

    References
    ----------
    .. [1] Georgiou L et al. (2019). Magn Reson Med 81(3):1955-1963.
    .. [2] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """

    params_class = GeorgiouAIFParams
    params: GeorgiouAIFParams
    name = "Georgiou Population AIF"
    reference = "Georgiou L et al. (2019). Magn Reson Med 81(3):1955-1963."

    def __call__(self, t: "NDArray[np.floating[Any]]") -> ArterialInputFunction:
        """Generate AIF at specified time points.

        GPU/CPU agnostic: operates on same device as input.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds.

        Returns
        -------
        ArterialInputFunction
            Generated AIF with concentration values.
        """
        xp = get_array_module(t)

        t_min = t / 60.0

        p = self.params

        gaussian1 = (
            p.a1
            / (p.sigma1 * xp.sqrt(2 * np.pi))
            * xp.exp(-((t_min - p.m1) ** 2) / (2 * p.sigma1**2))
        )

        gaussian2 = (
            p.a2
            / (p.sigma2 * xp.sqrt(2 * np.pi))
            * xp.exp(-((t_min - p.m2) ** 2) / (2 * p.sigma2**2))
        )

        # Exponential decay (only for t > 0)
        exponential = xp.where(t_min > 0, p.alpha * xp.exp(-p.beta * t_min), 0.0)

        cb = gaussian1 + gaussian2 + exponential

        return ArterialInputFunction(
            time=t,
            concentration=cb,
            aif_type=AIFType.POPULATION,
            population_model="Georgiou",
        )


@dataclass
class FritzHansenAIFParams:
    """Parameters for the Fritz-Hansen population AIF.

    The Fritz-Hansen AIF uses a bi-exponential model
    for cardiac perfusion studies.

    Default values are from Fritz-Hansen et al. (1996).
    """

    # First exponential (fast component)
    a1: float = 3.99  # mmol
    m1: float = 0.144  # min⁻¹

    # Second exponential (slow component)
    a2: float = 4.78  # mmol
    m2: float = 0.0111  # min⁻¹


@POPULATION_AIFS.register("fritz_hansen")
class FritzHansenAIF(BaseAIF):
    """Fritz-Hansen population AIF.

    The Fritz-Hansen AIF is a bi-exponential model originally developed
    for cardiac MRI studies. It provides a simpler representation
    suitable for myocardial perfusion analysis.

    GPU/CPU agnostic: operates on same device as input time array.

    Parameters
    ----------
    params : FritzHansenAIFParams | None
        Model parameters. If None, the model uses the published defaults.

    References
    ----------
    Fritz-Hansen T, Rostrup E, Larsson HB, Søndergaard L, Ring P, Henriksen O
    (1996). Measurement of the arterial concentration of Gd-DTPA using MRI: a
    step toward quantitative perfusion imaging. Magn Reson Med 36(2):225-231.
    doi:10.1002/mrm.1910360209
    """

    params_class = FritzHansenAIFParams
    params: FritzHansenAIFParams
    name = "Fritz-Hansen Population AIF"
    reference = "Fritz-Hansen T et al. (1996). Magn Reson Med 36(2):225-231."

    def __call__(self, t: "NDArray[np.floating[Any]]") -> ArterialInputFunction:
        """Generate AIF at specified time points.

        GPU/CPU agnostic: operates on same device as input.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds.

        Returns
        -------
        ArterialInputFunction
            Generated AIF with concentration values.
        """
        xp = get_array_module(t)

        t_min = t / 60.0

        p = self.params

        cb = p.a1 * xp.exp(-p.m1 * t_min) + p.a2 * xp.exp(-p.m2 * t_min)

        cb = xp.maximum(cb, 0.0)

        return ArterialInputFunction(
            time=t,
            concentration=cb,
            aif_type=AIFType.POPULATION,
            population_model="Fritz-Hansen",
        )


@dataclass
class WeinmannAIFParams:
    """Parameters for the Weinmann population AIF.

    The model is the bi-exponential plasma curve of Tofts and Kermode
    (1991), Eq. [1]: ``dose * (a1 * exp(-m1 * t) + a2 * exp(-m2 * t))``.

    The defaults of ``a1``, ``m1``, ``a2`` and ``m2`` are the values that
    Tofts and Kermode fitted to the plasma data of Weinmann et al. (1984),
    which were measured at a dose of 0.25 mmol/kg. The default of ``dose``,
    0.1 mmol/kg, is the dose that Tofts and Kermode (1991) used.
    """

    # First exponential (fast component - distribution phase)
    a1: float = 3.99  # kg/L
    m1: float = 0.144  # min⁻¹

    # Second exponential (slow component - elimination phase)
    a2: float = 4.78  # kg/L
    m2: float = 0.0111  # min⁻¹

    # Dose factor (mmol/kg)
    dose: float = 0.1  # dose of Tofts and Kermode (1991)


@POPULATION_AIFS.register("weinmann")
class WeinmannAIF(BaseAIF):
    """Weinmann population AIF.

    The Weinmann AIF is the bi-exponential plasma concentration curve
    that Tofts and Kermode (1991) fitted to the Gd-DTPA plasma data of
    Weinmann et al. (1984). The concentration is in mM for a dose in
    mmol/kg.

    GPU/CPU agnostic: operates on same device as input time array.

    Parameters
    ----------
    params : WeinmannAIFParams | None
        Model parameters. If None, the model uses the published defaults.

    References
    ----------
    .. [1] Tofts PS, Kermode AG. Magn Reson Med 1991;17(2):357-367.
           doi:10.1002/mrm.1910170208. Eq. [1] and the fitted values.
    .. [2] Tofts PS. J Magn Reson Imaging 1997;7(1):91-101.
           doi:10.1002/jmri.1880070113. Eq. 11 has the same values.
    .. [3] Weinmann HJ et al. (1984). Physiological Chemistry and Physics
           and Medical NMR 16(2):167-172. Source of the plasma data
           that [1] fitted.
    """

    params_class = WeinmannAIFParams
    params: WeinmannAIFParams
    name = "Weinmann Population AIF"
    reference = "Tofts PS, Kermode AG. Magn Reson Med 1991;17(2):357-367."

    def __call__(self, t: "NDArray[np.floating[Any]]") -> ArterialInputFunction:
        """Generate AIF at specified time points.

        GPU/CPU agnostic: operates on same device as input.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds.

        Returns
        -------
        ArterialInputFunction
            Generated AIF with concentration values.
        """
        xp = get_array_module(t)

        t_min = t / 60.0

        p = self.params

        cb = p.dose * (p.a1 * xp.exp(-p.m1 * t_min) + p.a2 * xp.exp(-p.m2 * t_min))

        cb = xp.maximum(cb, 0.0)

        return ArterialInputFunction(
            time=t,
            concentration=cb,
            aif_type=AIFType.POPULATION,
            population_model="Weinmann",
        )


@dataclass
class McGrathAIFParams:
    """Parameters for the McGrath preclinical population AIF.

    The McGrath AIF is modeled as a gamma-variate plus exponential washout:

        Cp(t) = A * (t/tau)^alpha * exp(-(t - tau)/tau) * H(t)
              + B * exp(-beta * t) * H(t)

    Default values are from McGrath DM et al. (2009), Table 1, Model B.
    Designed for small animal (rodent) DCE-MRI studies.
    """

    # Gamma-variate component
    a_gv: float = 4.0  # amplitude (mM)
    alpha: float = 2.0  # shape parameter (dimensionless)
    tau: float = 0.15  # peak time (min)

    # Exponential washout component
    a_exp: float = 0.5  # exponential amplitude (mM)
    beta: float = 0.1  # washout rate (min^-1)


@POPULATION_AIFS.register("mcgrath")
class McGrathAIF(BaseAIF):
    """McGrath preclinical population AIF.

    A population AIF for small animal (rodent) DCE-MRI studies,
    modeled as a gamma-variate plus exponential washout.

    GPU/CPU agnostic: operates on same device as input time array.

    Parameters
    ----------
    params : McGrathAIFParams | None
        Model parameters. If None, the model uses the published defaults.

    References
    ----------
    .. [1] McGrath DM et al. (2009). Magn Reson Med 61(5):1173-1184.
    """

    params_class = McGrathAIFParams
    params: McGrathAIFParams
    name = "McGrath Preclinical AIF"
    reference = "McGrath DM et al. (2009). Magn Reson Med 61(5):1173-1184."

    def __call__(self, t: "NDArray[np.floating[Any]]") -> ArterialInputFunction:
        """Generate AIF at specified time points.

        GPU/CPU agnostic: operates on same device as input.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds.

        Returns
        -------
        ArterialInputFunction
            Generated AIF with concentration values.
        """
        xp = get_array_module(t)

        # Convert to minutes (McGrath AIF uses minutes internally)
        t_min = t / 60.0

        p = self.params

        # Gamma-variate: A * (t/tau)^alpha * exp(-(t - tau)/tau) for t > 0
        # Avoid division by zero and negative values
        safe_t = xp.maximum(t_min, 0.0)

        gamma_variate = xp.where(
            t_min > 0,
            p.a_gv * (safe_t / p.tau) ** p.alpha * xp.exp(-(safe_t - p.tau) / p.tau),
            0.0,
        )

        exponential = xp.where(
            t_min > 0,
            p.a_exp * xp.exp(-p.beta * safe_t),
            0.0,
        )

        cb = gamma_variate + exponential
        cb = xp.maximum(cb, 0.0)

        return ArterialInputFunction(
            time=t,
            concentration=cb,
            aif_type=AIFType.POPULATION,
            population_model="McGrath",
        )
