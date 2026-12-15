"""Base class for AIF detection algorithms."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.aif.detection import AIFDetectionResult
    from osipy.common.dataset import PerfusionDataset


class BaseAIFDetector(BaseComponent):
    """Abstract base class for AIF detection algorithms.

    A detector holds its options as constructor parameters. A subclass
    implements ``detect()``.
    """

    @abstractmethod
    def detect(
        self,
        dataset: PerfusionDataset,
        roi_mask: NDArray[np.bool_] | None = None,
    ) -> AIFDetectionResult:
        """Detect the AIF in a dataset.

        Parameters
        ----------
        dataset : PerfusionDataset
            Input dataset.
        roi_mask : NDArray[np.bool_] | None
            ROI mask to restrict the search.

        Returns
        -------
        AIFDetectionResult
            Detection result.
        """
        ...
