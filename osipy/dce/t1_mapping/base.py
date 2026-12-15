"""Base class and result container for T1 mapping methods.

A T1 mapping method computes a T1 map from a dataset. The values that the
acquisition fixes (flip angles, TR, inversion times) come from the dataset.
A method holds only its tunable options.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.dataset import PerfusionDataset
    from osipy.common.parameter_map import ParameterMap


@dataclass
class T1MappingResult:
    """Result of T1 mapping computation.

    Attributes
    ----------
    t1_map : ParameterMap
        T1 relaxation time map in milliseconds.
    m0_map : ParameterMap | None
        Equilibrium magnetization map (optional).
    quality_mask : NDArray[np.bool_]
        Mask of successfully fitted voxels.
    """

    t1_map: ParameterMap
    m0_map: ParameterMap | None = None
    quality_mask: NDArray[np.bool_] | None = None


class BaseT1Method(BaseComponent):
    """Abstract base class for T1 mapping methods.

    A method holds its options as constructor parameters. A subclass
    implements ``compute()``.

    Attributes
    ----------
    needs_flip_angles : bool
        Declared capability of the method class. If True, ``compute()``
        needs a variable flip angle stack: a dataset whose
        ``acquisition_params`` is a ``DCEAcquisitionParams`` with the flip
        angles and the TR. If False, ``compute()`` reads the acquisition
        values that it needs from other fields of the dataset. The DCE
        pipeline and the DICOM runner read this attribute to prepare the
        T1 data.
    accepts_inversion_times : bool
        Declared capability of the method class. If True, ``compute()`` has
        an optional ``ti_times`` keyword argument (inversion times in
        milliseconds). ``compute_t1_map`` reads this attribute before it
        passes its ``ti_times`` argument to the method.
    """

    needs_flip_angles: ClassVar[bool] = False
    accepts_inversion_times: ClassVar[bool] = False

    @abstractmethod
    def compute(self, dataset: PerfusionDataset) -> T1MappingResult:
        """Compute the T1 map of a dataset.

        Parameters
        ----------
        dataset : PerfusionDataset
            T1 mapping data. The last axis holds one volume for each flip
            angle or inversion time.

        Returns
        -------
        T1MappingResult
            T1 map in milliseconds, optional M0 map, and quality mask.
        """
        ...
