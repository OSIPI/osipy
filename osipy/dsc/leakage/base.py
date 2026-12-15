"""Base class for DSC leakage correction methods (OSIPI: P.LC1.001).

Leakage correction addresses contrast agent extravasation across the
blood-brain barrier, which contaminates the delta-R2* signal used to
compute perfusion parameters.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for contrast
       agent-based perfusion MRI: A consensus guidelines report from the ISMRM
       Open Science Initiative for Perfusion Imaging (OSIPI). MRM
       2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass
class LeakageCorrectionResult:
    """Result of leakage correction (OSIPI: P.LC1.001).

    Attributes
    ----------
    corrected_delta_r2 : NDArray
        Leakage-corrected delta-R2* curves.
    k1 : NDArray
        T1 leakage coefficient K1 (OSIPI: Q.LC1.001) map.
    k2 : NDArray
        T2* leakage coefficient K2 (OSIPI: Q.LC1.002) map.
    reference_curve : NDArray | None
        Reference tissue delta-R2* curve used for correction. None if the
        method does not use a reference curve.
    residual : NDArray | None
        Fitting residuals.
    """

    corrected_delta_r2: NDArray[np.floating[Any]]
    k1: NDArray[np.floating[Any]]
    k2: NDArray[np.floating[Any]]
    reference_curve: NDArray[np.floating[Any]] | None
    residual: NDArray[np.floating[Any]] | None = None


class BaseLeakageCorrector(BaseComponent):
    """Abstract base class for leakage correction methods (OSIPI: P.LC1.001).

    Subclasses implement specific correction algorithms to separate
    intravascular delta-R2* signal from extravascular leakage contributions,
    estimating leakage coefficients K1 (OSIPI: Q.LC1.001) and K2
    (OSIPI: Q.LC1.002).

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """

    @abstractmethod
    def correct(
        self,
        delta_r2: NDArray[np.floating[Any]],
        aif: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
        reference_mask: NDArray[np.bool_] | None = None,
    ) -> LeakageCorrectionResult:
        """Perform leakage correction (OSIPI: P.LC1.001).

        Parameters
        ----------
        delta_r2 : NDArray[np.floating]
            Uncorrected delta-R2* data, shape (..., n_timepoints).
        aif : NDArray[np.floating]
            Arterial input function.
        time : NDArray[np.floating]
            Time points in seconds.
        mask : NDArray[np.bool_] | None
            Brain mask, shape (...). If None, all voxels are used.
        reference_mask : NDArray[np.bool_] | None
            Mask of the reference tissue (non-enhancing normal brain),
            shape (...). If None, the method selects the reference tissue.

        Returns
        -------
        LeakageCorrectionResult
            Corrected data and leakage coefficients.
        """
        ...


__all__ = ["BaseLeakageCorrector", "LeakageCorrectionResult"]
