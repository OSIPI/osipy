"""Base class for signal-to-concentration models.

A concentration model converts the DCE signal to indicator concentration
(OSIPI: Q.IC1.001). ``signal_to_concentration`` prepares the baseline signal
and the pre-contrast T1 from the acquisition parameters, then calls the
model.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class BaseConcentrationModel(BaseComponent):
    """Abstract base class for signal-to-concentration models.

    A subclass implements ``convert()``.
    """

    @abstractmethod
    def convert(
        self,
        signal: NDArray[np.floating[Any]],
        s0: NDArray[np.floating[Any]],
        t1_pre: NDArray[np.floating[Any]],
        tr: float,
        cos_a: float,
        relaxivity: float,
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Convert the signal to indicator concentration.

        Parameters
        ----------
        signal : NDArray[np.floating]
            Signal intensity, shape (nx, ny, nz, nt).
        s0 : NDArray[np.floating]
            Baseline (pre-contrast) signal (OSIPI: Q.MS1.010), shape
            (nx, ny, nz).
        t1_pre : NDArray[np.floating]
            Pre-contrast T1 in milliseconds, shape (nx, ny, nz). Voxels
            without a valid T1 hold NaN.
        tr : float
            Repetition time (OSIPI: Q.MS1.006) in milliseconds.
        cos_a : float
            Cosine of the flip angle (OSIPI: Q.MS1.007).
        relaxivity : float
            Contrast agent relaxivity (OSIPI: Q.EL1.015) in 1/(mM s).
        xp : module
            Array module of ``signal`` (numpy or cupy).

        Returns
        -------
        NDArray[np.floating]
            Indicator concentration (OSIPI: Q.IC1.001) in mM, same shape as
            ``signal``.
        """
        ...
