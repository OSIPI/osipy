"""Base class for AIF sources.

An AIF source is the way a pipeline gets its arterial input function: from a
population model, from automatic detection in the data, or from the caller.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.aif.base import ArterialInputFunction


class BaseAIFSource(BaseComponent):
    """Abstract base class for AIF sources.

    A pipeline calls ``get_aif()``. A subclass implements ``compute()``.

    Attributes
    ----------
    needs_provided_aif : bool
        True for a source that returns the AIF that the caller passes. The
        CLI reads ``data.aif_file`` only for such a source.
    """

    needs_provided_aif: ClassVar[bool] = False

    def get_aif(
        self,
        concentration: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
        provided: ArterialInputFunction | NDArray[np.floating[Any]] | None = None,
    ) -> ArterialInputFunction | NDArray[np.floating[Any]]:
        """Return the AIF for a pipeline run.

        An AIF that the caller passes to the pipeline has precedence over
        each source: when ``provided`` is not None, this method returns it
        unchanged. Otherwise this method returns the result of ``compute()``.

        Parameters
        ----------
        concentration : NDArray[np.floating]
            Tissue concentration data, shape (..., n_timepoints).
        time : NDArray[np.floating]
            Time points in seconds.
        mask : NDArray[np.bool_] | None
            Tissue mask of the pipeline run.
        provided : ArterialInputFunction | NDArray[np.floating] | None
            AIF that the caller passed to the pipeline, or None.

        Returns
        -------
        ArterialInputFunction | NDArray[np.floating]
            The AIF. An array is possible only when ``provided`` is an
            array.
        """
        if provided is not None:
            return provided
        return self.compute(concentration, time, mask)

    @abstractmethod
    def compute(
        self,
        concentration: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> ArterialInputFunction:
        """Compute the AIF when the caller passed none.

        Parameters
        ----------
        concentration : NDArray[np.floating]
            Tissue concentration data, shape (..., n_timepoints).
        time : NDArray[np.floating]
            Time points in seconds.
        mask : NDArray[np.bool_] | None
            Tissue mask of the pipeline run.

        Returns
        -------
        ArterialInputFunction
            The AIF on the time points ``time``.
        """
        ...
