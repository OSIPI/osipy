"""IVIM analysis pipeline.

This module provides an end-to-end IVIM-DWI analysis pipeline,
integrating preprocessing and bi-exponential model fitting.

The pipeline produces parameter maps: D, D*, and f.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Le Bihan D et al. (1988). Radiology 168(2):497-505.
.. [3] Dickie BR et al. A community-endorsed open-source lexicon for contrast
       agent-based perfusion MRI: A consensus guidelines report from the ISMRM
       Open Science Initiative for Perfusion Imaging (OSIPI). MRM
       2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.dataset import PerfusionDataset
from osipy.ivim import (
    IVIM_FITTING_METHODS,
    IVIM_MODELS,
    IVIMFitResult,
    fit_ivim,
)
from osipy.pipeline._progress import progress_step

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig
    from osipy.common.parameter_map import ParameterMap


@dataclass
class IVIMPipelineConfig:
    """Configuration for IVIM pipeline.

    Each selection field accepts a registry name or the config of a
    component. A name selects the component with its default options.
    ``__post_init__`` replaces each selection with the validated config
    instance. The b-values come from the data and are an argument of
    ``IVIMPipeline.run``.

    Attributes
    ----------
    model : str | MethodConfig
        Signal model from the ``IVIM_MODELS`` registry
        (``biexponential``/``simplified``), with its options (``b_threshold``
        for ``simplified``).
    fitting : str | MethodConfig
        Fitting method from the ``IVIM_FITTING_METHODS`` registry
        (``segmented``/``full``/``bayesian``), with its options
        (``b_threshold``, ``bounds``, ``initial_guess``, the nested
        ``fitter``, and for ``bayesian`` also ``prior_scale``,
        ``noise_std`` and ``compute_uncertainty``).
    normalize_signal : bool
        Whether to normalize signal by b=0.

    Raises
    ------
    DataValidationError
        If a selection does not name a registered component, if a config
        does not belong to the registry of its field, or if ``bounds`` or
        ``initial_guess`` of the fitting method names a parameter that the
        selected model does not have.
    TypeError
        If a selection is not a name or a ``MethodConfig`` (for example
        ``fitting=None`` or a dict).
    """

    model: str | MethodConfig = "biexponential"
    fitting: str | MethodConfig = "segmented"
    normalize_signal: bool = True

    def __post_init__(self) -> None:
        """Validate the selections and change them into config instances."""
        self.model = IVIM_MODELS.to_config(self.model)
        self.fitting = IVIM_FITTING_METHODS.to_config(self.fitting)

        # A wrong parameter name in ``bounds`` or ``initial_guess`` fails
        # here, before the pipeline runs.
        IVIM_FITTING_METHODS.create(self.fitting).check_model(
            IVIM_MODELS.create(self.model)
        )


@dataclass
class IVIMPipelineResult:
    """Result of IVIM pipeline.

    Attributes
    ----------
    fit_result : IVIMFitResult
        IVIM fitting results.
    config : IVIMPipelineConfig
        Pipeline configuration used.
    """

    fit_result: IVIMFitResult
    config: IVIMPipelineConfig

    @property
    def parameter_maps(self) -> dict[str, ParameterMap]:
        """Return the parameter maps of the result by OSIPI symbol.

        Returns
        -------
        dict[str, ParameterMap]
            ``D`` and ``D*`` (mm^2/s), ``f`` (dimensionless) and ``S0``
            (a.u.).
        """
        fit = self.fit_result
        return {"D": fit.d_map, "D*": fit.d_star_map, "f": fit.f_map, "S0": fit.s0_map}


class IVIMPipeline:
    """End-to-end IVIM-DWI analysis pipeline.

    This pipeline performs:

    1. Signal normalization (optional)
    2. IVIM signal model fitting
    3. Parameter map generation (D, D*, f)

    Examples
    --------
    Here ``dwi_data`` is the signal ``(x, y, z, n_b)`` and ``b_values`` is
    ``(n_b,)`` in s/mm^2.

    >>> from osipy.ivim import SegmentedFittingConfig
    >>> from osipy.pipeline import IVIMPipeline, IVIMPipelineConfig
    >>> config = IVIMPipelineConfig(
    ...     model="biexponential",
    ...     fitting=SegmentedFittingConfig(b_threshold=150.0),
    ... )
    >>> pipeline = IVIMPipeline(config)
    >>> result = pipeline.run(dwi_data, b_values)
    """

    def __init__(self, config: IVIMPipelineConfig | None = None) -> None:
        """Initialize IVIM pipeline.

        Parameters
        ----------
        config : IVIMPipelineConfig | None
            Pipeline configuration.
        """
        self.config = config or IVIMPipelineConfig()

    def run(
        self,
        dwi_data: PerfusionDataset | NDArray[np.floating[Any]],
        b_values: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> IVIMPipelineResult:
        """Run IVIM analysis pipeline.

        Parameters
        ----------
        dwi_data : PerfusionDataset or NDArray
            DWI signal data, shape (..., n_b_values).
        b_values : NDArray
            b-values in s/mm².
        mask : NDArray, optional
            Brain/tissue mask.
        progress_callback : Callable, optional
            Callback for progress updates.

        Returns
        -------
        IVIMPipelineResult
            Pipeline results.
        """
        signal = dwi_data.data if isinstance(dwi_data, PerfusionDataset) else dwi_data

        with progress_step(progress_callback, "Preprocessing"):
            if self.config.normalize_signal:
                # Normalize by b=0 signal
                b0_idx = np.argmin(b_values)
                s0 = signal[..., b0_idx : b0_idx + 1]
                s0 = np.maximum(s0, 1e-10)
                signal_normalized = signal / s0
            else:
                signal_normalized = signal

        with progress_step(progress_callback, "IVIM Fitting") as report:
            fit_result = fit_ivim(
                signal=signal_normalized,
                b_values=b_values,
                mask=mask,
                model=self.config.model,
                fitting=self.config.fitting,
                progress_callback=report,
            )

        return IVIMPipelineResult(
            fit_result=fit_result,
            config=self.config,
        )
