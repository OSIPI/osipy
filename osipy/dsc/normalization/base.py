"""Base class for DSC normalization methods.

A normalization method reduces the values of a reference region (for example
normal-appearing white matter) to one reference value. A parameter map is
divided by that value to give a relative map (rCBV, rCBF).

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class BaseNormalizer(BaseComponent):
    """Abstract base class for normalization methods.

    A subclass implements ``reference_value()``.
    """

    @abstractmethod
    def reference_value(self, values: NDArray[np.floating[Any]]) -> float:
        """Reduce the values of the reference region to one value.

        Parameters
        ----------
        values : NDArray[np.floating]
            Values of the parameter map in the reference region, shape
            ``(n_voxels,)``. The caller removes the values that are not
            finite or not above 0.

        Returns
        -------
        float
            Reference value. The parameter map is divided by this value.
        """
        ...


__all__ = ["BaseNormalizer"]
