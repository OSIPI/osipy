"""Base class for ASL control-label difference methods.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Suzuki Y et al. MRM 2024;91(5):1743-1760. doi:10.1002/mrm.29815
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class BaseDifferenceMethod(BaseComponent):
    """Abstract base class for control-label difference methods.

    A difference method computes one difference image (control minus label)
    from the control and label volumes of an ASL time series. A subclass
    implements ``compute_difference()``.
    """

    @abstractmethod
    def compute_difference(
        self,
        asl_data: NDArray[np.floating[Any]],
        control_indices: list[int],
        label_indices: list[int],
    ) -> NDArray[np.floating[Any]]:
        """Compute the difference image.

        Parameters
        ----------
        asl_data : NDArray[np.floating]
            Full ASL time series, shape (..., n_volumes).
        control_indices : list[int]
            Position of each control volume on the last axis of ``asl_data``,
            in ascending order.
        label_indices : list[int]
            Position of each label volume on the last axis of ``asl_data``,
            in ascending order.

        Returns
        -------
        NDArray[np.floating]
            Difference image (control minus label), shape (...).

        Raises
        ------
        DataValidationError
            If the method cannot compute a difference from the volumes.
        """
        ...
