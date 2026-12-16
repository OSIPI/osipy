"""Base class for M0 calibration methods.

M0 (equilibrium magnetization) is in arbitrary units (a.u.) per the OSIPI
ASL Lexicon.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Suzuki Y et al. MRM 2024;91(5):1743-1760. doi:10.1002/mrm.29815
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from osipy.common.backend.array_module import get_array_module
from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class BaseM0Calibration(BaseComponent):
    """Abstract base class for M0 calibration methods.

    The constructor holds the options that all methods share. A subclass
    implements ``calibrate()``.

    Parameters
    ----------
    t1_tissue : float
        T1 of the calibration tissue in milliseconds. It is used for the
        correction of incomplete T1 recovery in the M0 image. The default
        is near the gray matter T1 at 3 T, 1331 ms (Wansapura et al.,
        J Magn Reson Imaging 1999;9(4):531-538).
    tr_m0 : float
        Repetition time of the M0 acquisition in milliseconds.
    te_m0 : float
        Echo time of the M0 acquisition in milliseconds. It has an effect
        only when ``t2_star_tissue`` is set.
    t2_star_tissue : float | None
        T2* of the calibration tissue in milliseconds. If None, the method
        does not apply the T2* decay correction.
    """

    def __init__(
        self,
        t1_tissue: float = 1330.0,
        tr_m0: float = 6000.0,
        te_m0: float = 13.0,
        t2_star_tissue: float | None = None,
    ) -> None:
        self.t1_tissue = t1_tissue
        self.tr_m0 = tr_m0
        self.te_m0 = te_m0
        self.t2_star_tissue = t2_star_tissue

    @abstractmethod
    def calibrate(
        self,
        asl_data: NDArray[np.floating[Any]],
        m0_image: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
        """Apply the M0 calibration.

        Parameters
        ----------
        asl_data : NDArray[np.floating]
            ASL difference image (delta-M).
        m0_image : NDArray[np.floating]
            M0 calibration image (a.u.), same shape as ``asl_data``.
        mask : NDArray[np.bool_] | None
            Brain mask. If None, all voxels are used.

        Returns
        -------
        calibrated : NDArray[np.floating]
            Calibrated ASL data (delta-M divided by M0).
        m0_corrected : NDArray[np.floating]
            M0 image after the T1 recovery and T2* corrections.
        """
        ...

    def correct_m0(
        self, m0_image: NDArray[np.floating[Any]]
    ) -> NDArray[np.floating[Any]]:
        """Correct the M0 image for T1 recovery and T2* decay.

        Parameters
        ----------
        m0_image : NDArray[np.floating]
            Raw M0 image (a.u.).

        Returns
        -------
        NDArray[np.floating]
            Corrected M0 image. The T2* correction is applied only when
            ``t2_star_tissue`` is set and ``te_m0`` is larger than 0.
        """
        xp = get_array_module(m0_image)

        tr_s = self.tr_m0 / 1000.0
        t1_s = self.t1_tissue / 1000.0
        recovery_factor = 1.0 / (1.0 - xp.exp(-tr_s / t1_s))
        m0_corrected: NDArray[np.floating[Any]] = m0_image * recovery_factor

        if self.t2_star_tissue is not None and self.te_m0 > 0:
            te_s = self.te_m0 / 1000.0
            t2_star_s = self.t2_star_tissue / 1000.0
            t2_factor = xp.exp(te_s / t2_star_s)
            m0_corrected = m0_corrected * t2_factor

        return m0_corrected
