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
   doi:10.1002/mrm.27524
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

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.aif.base import ArterialInputFunction, BaseAIF
from osipy.common.aif.registry import POPULATION_AIFS
from osipy.common.backend.array_module import get_array_module
from osipy.common.checks import check_positive, is_finite_number
from osipy.common.exceptions import DataValidationError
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
    require a different population AIF or a subject-specific measured AIF.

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
    """Parameters of the Georgiou AIF.

    The model is Eq. 1 of Georgiou et al. (2019), with the time ``t`` in
    minutes from the arrival of the contrast agent:

        C(t) = [A1 exp(-m1 t) + A2 exp(-m2 t) + A3 exp(-m3 t)]
               * sum_{j >= 0} g((j + 1) alpha + j, beta, t - j tau)

        g(a, b, x) = x^a exp(-x / b) / (b^(a + 1) Gamma(a + 1)) for x >= 0,
        and 0 for x < 0

    The field names follow the paper: ``a1``, ``a2``, ``a3`` are A1, A2, A3;
    ``m1``, ``m2``, ``m3`` are the rate constants of the exponential terms;
    ``alpha`` and ``beta`` are the exponent and the time scale of the gamma
    variate functions; ``tau`` is the recirculation time.

    The default values are Table 3 of Georgiou et al. (2019).
    """

    # Exponential terms
    a1: float = 0.37  # mM
    m1: float = 0.11  # 1/min
    a2: float = 0.33  # mM
    m2: float = 1.17  # 1/min
    a3: float = 10.06  # mM
    m3: float = 16.02  # 1/min

    # Gamma variate functions
    alpha: float = 5.26  # dimensionless
    beta: float = 0.032  # min

    # Recirculation time
    tau: float = 0.129  # min


@POPULATION_AIFS.register("georgiou")
class GeorgiouAIF(BaseAIF):
    """Georgiou AIF (OSIPI M.IC2.002).

    The functional form of Georgiou et al. (2019), Eq. 1: a sum of 3
    exponential terms, multiplied by a sum of gamma variate functions that
    repeat with the recirculation time (the model of Horsfield). The paper
    measured the AIF of 39 patients. The default parameters are those of
    one individual AIF, the AIF with the first pass nearest to the average
    AIF of the group.

    The paper measured the curve in the descending aorta at 1.5 T, with one
    volume each 2 s, after 0.1 mmol/kg of Gd-DOTA at 3 mL/s.

    The result is the concentration in whole blood. The paper writes the
    form as ``Cp(t)``, but Fig. 5 shows the curve of Table 3 as "whole blood
    concentration", and its caption gives the hematocrit of the patient,
    0.35. For the plasma concentration, divide the result by (1 - 0.35).

    The time 0 is the arrival of the contrast agent. The concentration is 0
    before that time.

    GPU/CPU agnostic: operates on same device as input time array.

    Parameters
    ----------
    params : GeorgiouAIFParams | None
        Model parameters. If None, the model uses the published defaults.

    Raises
    ------
    DataValidationError
        If ``alpha``, ``beta`` or ``tau`` is not a finite number above 0, or
        a time point is not finite.

    References
    ----------
    .. [1] Georgiou L et al. (2019). A functional form for a representative
       individual arterial input function measured from a population using
       high temporal resolution DCE MRI. Magn Reson Med 81(3):1955-1963.
       doi:10.1002/mrm.27524
    .. [2] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """

    params_class = GeorgiouAIFParams
    params: GeorgiouAIFParams
    name = "Georgiou Population AIF"
    reference = "Georgiou L et al. (2019). Magn Reson Med 81(3):1955-1963."

    def __init__(self, params: GeorgiouAIFParams | None = None) -> None:
        super().__init__(params)
        self._check_params()

    def __call__(self, t: "NDArray[np.floating[Any]]") -> ArterialInputFunction:
        """Generate AIF at specified time points.

        GPU/CPU agnostic: operates on same device as input.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds from the arrival of the contrast agent.

        Returns
        -------
        ArterialInputFunction
            Generated AIF with concentration values in mM.
        """
        xp = get_array_module(t)
        # The parameters can change after the constructor
        self._check_params()
        p = self.params
        if not bool(xp.all(xp.isfinite(t))):
            msg = "The time points of the Georgiou AIF must be finite"
            raise DataValidationError(msg)

        t_min = t / 60.0
        t_pos = xp.maximum(t_min, 0.0)
        decay = (
            p.a1 * xp.exp(-p.m1 * t_pos)
            + p.a2 * xp.exp(-p.m2 * t_pos)
            + p.a3 * xp.exp(-p.m3 * t_pos)
        )

        # Term j is 0 before j * tau, thus the last time point gives the
        # number of terms. Each term is calculated from its logarithm,
        # because x^a and Gamma(a + 1) overflow for a large j.
        t_last = float(xp.max(t_min)) if t_min.size else 0.0
        n_terms = math.floor(t_last / p.tau) + 1 if t_last > 0 else 0
        log_beta = math.log(p.beta)
        recirculation = xp.zeros_like(t_min)
        for j in range(n_terms):
            exponent = (j + 1) * p.alpha + j
            x = t_min - j * p.tau
            started = x > 0
            x_safe = xp.where(started, x, 1.0)
            log_term = (
                exponent * xp.log(x_safe)
                - x_safe / p.beta
                - (exponent + 1.0) * log_beta
                - math.lgamma(exponent + 1.0)
            )
            recirculation = recirculation + xp.where(started, xp.exp(log_term), 0.0)

        return ArterialInputFunction(
            time=t,
            concentration=decay * recirculation,
            aif_type=AIFType.POPULATION,
            population_model="Georgiou",
        )

    def _check_params(self) -> None:
        """Raise ``DataValidationError`` for a parameter without a valid curve."""
        for field in ("alpha", "beta", "tau"):
            check_positive(f"{field} of the Georgiou AIF", getattr(self.params, field))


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
    """Parameters of the McGrath preclinical population AIF.

    The model is Model B of McGrath et al. (2009), Eq. 5, with the time
    ``t`` in seconds from the arrival of the contrast agent:

        Cp(t) = (A1 + A2) t / t0                                for t <= t0
        Cp(t) = A1 exp(-K1 (t - t0)) + A2 exp(-K2 (t - t0))     for t >= t0

    ``a1``, ``a2`` are A1, A2; ``k1``, ``k2`` are K1, K2; ``t0`` is the
    rise time. With ``t0 = 0`` the model is Model A of the paper (Eq. 4),
    which has its maximum at t = 0.

    The default values are Table 1 of McGrath et al. (2009), Model B, the
    fit to the average AIF of the group of rats. The table gives the unit
    of A1 and A2 as "mmol".
    """

    a1: float = 3.4  # mM
    k1: float = 0.045  # 1/s
    a2: float = 1.81  # mM
    k2: float = 0.0015  # 1/s
    t0: float = 7.0  # s


@POPULATION_AIFS.register("mcgrath")
class McGrathAIF(BaseAIF):
    """McGrath preclinical population AIF.

    Model B of McGrath et al. (2009), Eq. 5, for DCE-MRI of rats: a linear
    increase during the rise time ``t0``, then a decrease that is the sum
    of 2 exponential terms. The paper measured the AIF in the left
    ventricle of the heart at 4.7 T, after 0.045 mmol Gd/kg of Magnevist,
    and gives the model for the plasma concentration ``Cp`` (hematocrit
    0.44).

    The time 0 is the arrival of the contrast agent. The concentration is 0
    before that time. The paper also fits a delay from the injection to
    the arrival for each data set. This class has no delay parameter.

    GPU/CPU agnostic: operates on same device as input time array.

    Parameters
    ----------
    params : McGrathAIFParams | None
        Model parameters. If None, the model uses the published defaults.

    Raises
    ------
    DataValidationError
        If ``t0`` is negative or not finite.

    References
    ----------
    .. [1] McGrath DM, Bradley DP, Tessier JL, Lacey T, Taylor CJ, Parker
       GJM (2009). Comparison of model-based arterial input functions for
       dynamic contrast-enhanced MRI in tumor bearing rats. Magn Reson Med
       61(5):1173-1184. doi:10.1002/mrm.21959
    """

    params_class = McGrathAIFParams
    params: McGrathAIFParams
    name = "McGrath Preclinical AIF"
    reference = "McGrath DM et al. (2009). Magn Reson Med 61(5):1173-1184."

    def __init__(self, params: McGrathAIFParams | None = None) -> None:
        super().__init__(params)
        self._check_params()

    def __call__(self, t: "NDArray[np.floating[Any]]") -> ArterialInputFunction:
        """Generate AIF at specified time points.

        GPU/CPU agnostic: operates on same device as input.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds from the arrival of the contrast agent.

        Returns
        -------
        ArterialInputFunction
            Generated AIF with concentration values in mM.
        """
        xp = get_array_module(t)
        # The parameters can change after the constructor
        self._check_params()
        p = self.params

        after = xp.maximum(t - p.t0, 0.0)
        decay = p.a1 * xp.exp(-p.k1 * after) + p.a2 * xp.exp(-p.k2 * after)
        if p.t0 > 0:
            rise = (p.a1 + p.a2) * xp.clip(t / p.t0, 0.0, 1.0)
            cp = xp.where(t < p.t0, rise, decay)
        else:
            cp = xp.where(t < 0, 0.0, decay)

        return ArterialInputFunction(
            time=t,
            concentration=cp,
            aif_type=AIFType.POPULATION,
            population_model="McGrath",
        )

    def _check_params(self) -> None:
        """Raise ``DataValidationError`` if ``t0`` is negative or not finite."""
        t0 = self.params.t0
        if not (is_finite_number(t0) and t0 >= 0):
            msg = f"t0 of the McGrath AIF must be a finite number, 0 or above: {t0!r}"
            raise DataValidationError(msg)
