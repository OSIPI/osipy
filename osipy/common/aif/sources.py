"""AIF sources for pipelines.

An AIF source gives a pipeline its arterial input function. The registry
``AIF_SOURCES`` has three sources:

- ``population``: a population AIF model, evaluated on the time points of the
  data. The nested ``model`` config selects the model.
- ``detected``: automatic detection in the data. The nested ``detector``
  config selects the detector and its options.
- ``provided``: the AIF that the caller passes to the pipeline.

An AIF that the caller passes to the pipeline has precedence over each
source (see ``BaseAIFSource.get_aif``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

# The import registers the population AIF models. The default below needs
# ``"parker"``.
import osipy.common.aif.population  # noqa: F401
from osipy.common.aif.base_source import BaseAIFSource
from osipy.common.aif.detection import detect_aif
from osipy.common.aif.registry import (
    AIF_DETECTORS,
    AIF_SOURCES,
    POPULATION_AIFS,
)
from osipy.common.config import MethodConfig
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.types import Modality

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.common.aif.base import ArterialInputFunction


_DEFAULT_POPULATION_AIF = POPULATION_AIFS.to_config("parker")
_DEFAULT_DETECTOR = AIF_DETECTORS.to_config("multi_criteria")


class PopulationAIFSourceConfig(MethodConfig):
    """Configuration of the population AIF source (``"population"``)."""

    method: Literal["population"] = "population"
    model: MethodConfig = POPULATION_AIFS.choice(
        default=_DEFAULT_POPULATION_AIF,
        description="population AIF model",
    )


class DetectedAIFSourceConfig(MethodConfig):
    """Configuration of the detected AIF source (``"detected"``)."""

    method: Literal["detected"] = "detected"
    detector: MethodConfig = AIF_DETECTORS.choice(
        default=_DEFAULT_DETECTOR,
        description="AIF detector + parameters",
    )


@AIF_SOURCES.register("population", config=PopulationAIFSourceConfig)
class PopulationAIFSource(BaseAIFSource):
    """AIF from a population model.

    Parameters
    ----------
    model : str | MethodConfig
        Population AIF model: a name in the ``POPULATION_AIFS`` registry, or
        the config of a model. The default is ``"parker"`` (OSIPI:
        M.IC2.001).

    Raises
    ------
    DataValidationError
        If ``model`` does not select a registered population AIF model.
    TypeError
        If ``model`` is not a name or a ``MethodConfig``.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Dickie BR et al. MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
    """

    name = "population"
    reference = "No literature reference"

    def __init__(self, model: str | MethodConfig = _DEFAULT_POPULATION_AIF) -> None:
        self.model = POPULATION_AIFS.to_config(model, default=_DEFAULT_POPULATION_AIF)

    def compute(
        self,
        concentration: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> ArterialInputFunction:
        """Evaluate the population AIF model on the time points.

        Parameters
        ----------
        concentration : NDArray[np.floating]
            Tissue concentration data. This source does not read it.
        time : NDArray[np.floating]
            Time points in seconds.
        mask : NDArray[np.bool_] | None
            Tissue mask. This source does not read it.

        Returns
        -------
        ArterialInputFunction
            Population AIF on the time points ``time``.
        """
        aif_model = POPULATION_AIFS.create(self.model)
        return aif_model(time)


@AIF_SOURCES.register("detected", config=DetectedAIFSourceConfig)
class DetectedAIFSource(BaseAIFSource):
    """AIF from automatic detection in the data.

    Parameters
    ----------
    detector : str | MethodConfig
        AIF detector: a name in the ``AIF_DETECTORS`` registry, or the
        config of a detector with its options. The default is
        ``"multi_criteria"``.

    Raises
    ------
    DataValidationError
        If ``detector`` does not select a registered AIF detector.
    TypeError
        If ``detector`` is not a name or a ``MethodConfig``.
    """

    name = "detected"
    reference = "No literature reference"

    def __init__(self, detector: str | MethodConfig = _DEFAULT_DETECTOR) -> None:
        self.detector = AIF_DETECTORS.to_config(detector, default=_DEFAULT_DETECTOR)

    def compute(
        self,
        concentration: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> ArterialInputFunction:
        """Detect the AIF in the concentration data.

        Parameters
        ----------
        concentration : NDArray[np.floating]
            Tissue concentration data, shape (..., n_timepoints).
        time : NDArray[np.floating]
            Time points in seconds.
        mask : NDArray[np.bool_] | None
            Tissue mask. The detector searches only in this mask.

        Returns
        -------
        ArterialInputFunction
            Detected AIF.

        Raises
        ------
        AIFError
            If the detector finds too few voxels that pass its criteria.
        """
        # The detector reads only the data and the time points. The affine
        # has no effect on the detection.
        dataset = PerfusionDataset(
            data=concentration,
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=time,
        )
        result = detect_aif(dataset, detector=self.detector, roi_mask=mask)
        return result.aif


@AIF_SOURCES.register("provided")
class ProvidedAIFSource(BaseAIFSource):
    """AIF that the caller passes to the pipeline.

    ``get_aif()`` returns the AIF that the caller passed. This source
    computes nothing: when the caller passed no AIF, it raises
    ``DataValidationError``.
    """

    needs_provided_aif: ClassVar[bool] = True
    name = "provided"
    reference = "No literature reference"

    def compute(
        self,
        concentration: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> ArterialInputFunction:
        """Raise an error, because the caller passed no AIF.

        Parameters
        ----------
        concentration : NDArray[np.floating]
            Tissue concentration data. This source does not read it.
        time : NDArray[np.floating]
            Time points in seconds. This source does not read them.
        mask : NDArray[np.bool_] | None
            Tissue mask. This source does not read it.

        Raises
        ------
        DataValidationError
            Always.
        """
        msg = (
            "AIF source 'provided' needs an AIF, but none was passed. "
            "Pass the AIF to the pipeline run method (aif=...)."
        )
        raise DataValidationError(msg)


__all__ = [
    "DetectedAIFSource",
    "DetectedAIFSourceConfig",
    "PopulationAIFSource",
    "PopulationAIFSourceConfig",
    "ProvidedAIFSource",
]
