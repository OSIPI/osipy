"""DCE-MRI analysis pipeline.

This module provides an end-to-end DCE-MRI analysis pipeline,
integrating T1 mapping, signal-to-concentration conversion,
AIF handling, and pharmacokinetic model fitting.

The pipeline produces OSIPI CAPLEX-compliant parameter maps
(Ktrans, ve, vp, kep) and supports population AIFs from the
CAPLEX model registry (M.IC2.001 Parker, M.IC2.002 Georgiou).

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for contrast
       agent-based perfusion MRI: A consensus guidelines report from the ISMRM
       Open Science Initiative for Perfusion Imaging (OSIPI). MRM
       2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from osipy.common.aif import AIF_SOURCES, ArterialInputFunction
from osipy.common.backend.array_module import get_array_module
from osipy.common.checks import check_instance, check_parameter_names
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import FITTERS
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import AIFType
from osipy.dce import (
    CONCENTRATION_MODELS,
    DCE_MODELS,
    T1_METHODS,
    DCEAcquisitionParams,
    DCEFitResult,
    compute_t1_map,
    signal_to_concentration,
)
from osipy.dce.fitting import DELAY_PARAMETER, fit_model
from osipy.pipeline._progress import progress_step

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig


@dataclass
class DCEPipelineConfig:
    """Configuration for DCE-MRI pipeline.

    ``acquisition_params`` holds the values that the acquisition fixes. Each
    selection field accepts a registry name or the config of a component. A
    name selects the component with its default options. ``__post_init__``
    replaces each selection with the validated config instance.

    Attributes
    ----------
    acquisition_params : DCEAcquisitionParams | None
        Acquisition parameters for the signal conversion: TR, flip angle,
        baseline frames, relaxivity and the optional assumed T1. If None,
        the defaults of ``DCEAcquisitionParams`` apply.
    t1_mapping : str | MethodConfig
        T1 mapping method from the ``T1_METHODS`` registry
        (``vfa``/``look_locker``), with its options (``fit_method`` for
        ``vfa``, and ``fitter``).
    concentration : str | MethodConfig
        Signal-to-concentration model from the ``CONCENTRATION_MODELS``
        registry (``spgr``/``linear``).
    aif : str | MethodConfig
        AIF source from the ``AIF_SOURCES`` registry
        (``population``/``detected``/``provided``). The ``population``
        source has a nested ``model`` (population AIF, default ``parker``).
        The ``detected`` source has a nested ``detector``. An AIF that is
        passed to ``DCEPipeline.run`` has precedence over each source.
    model : str | MethodConfig
        Pharmacokinetic model from the ``DCE_MODELS`` registry
        (``tofts``/``extended_tofts``/``patlak``/``2cxm``/``2cum``).
    fitter : str | MethodConfig
        Fitter from the ``FITTERS`` registry (``lm``/``bayesian``), with
        its options (``max_iterations``, ``tolerance``, ``r2_threshold``).
    fit_delay : bool
        If True, jointly fit an arterial delay parameter (OSIPI: Q.PH1.007,
        seconds) with the DCE model (adds one parameter per voxel).
        Defaults to False.
    bounds_override : dict[str, tuple[float, float]] | None
        Per-parameter bound overrides for fitting.
    initial_guess : dict[str, float] | None
        Per-parameter start values for the fit. A parameter that is not
        named keeps its data-driven estimate. A name is valid if it is a
        parameter of the selected model, or ``"delay"`` when ``fit_delay``
        is True.

    Raises
    ------
    DataValidationError
        If a selection does not name a registered component, if a config
        does not belong to the registry of its field, if
        ``acquisition_params`` is not a ``DCEAcquisitionParams``, or if
        ``initial_guess`` names a parameter that the selected model does
        not have.
    TypeError
        If a selection is not a name or a ``MethodConfig`` (for example
        ``fitter=None`` or a dict).

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Dickie BR et al. MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
    """

    acquisition_params: DCEAcquisitionParams | None = None
    t1_mapping: str | MethodConfig = "vfa"
    concentration: str | MethodConfig = "spgr"
    aif: str | MethodConfig = "population"
    model: str | MethodConfig = "extended_tofts"
    fitter: str | MethodConfig = "lm"
    fit_delay: bool = False
    bounds_override: dict[str, tuple[float, float]] | None = None
    initial_guess: dict[str, float] | None = None

    def __post_init__(self) -> None:
        """Validate the selections and change them into config instances."""
        if self.acquisition_params is None:
            self.acquisition_params = DCEAcquisitionParams()
        else:
            check_instance(
                self.acquisition_params, DCEAcquisitionParams, "acquisition_params"
            )
        self.t1_mapping = T1_METHODS.to_config(self.t1_mapping)
        self.concentration = CONCENTRATION_MODELS.to_config(self.concentration)
        self.aif = AIF_SOURCES.to_config(self.aif)
        self.model = DCE_MODELS.to_config(self.model)
        self.fitter = FITTERS.to_config(self.fitter)

        # A wrong parameter name in ``initial_guess`` fails here, before the
        # T1 mapping and the signal conversion run.
        parameters = list(DCE_MODELS.create(self.model).parameters)
        if self.fit_delay:
            parameters.append(DELAY_PARAMETER)
        check_parameter_names("initial_guess", self.initial_guess, parameters)


@dataclass
class DCEPipelineResult:
    """Result of DCE pipeline.

    Attributes
    ----------
    fit_result : DCEFitResult
        Model fitting results.
    t1_map : ParameterMap | None
        T1 map (if computed).
    aif : ArterialInputFunction
        AIF used for analysis.
    concentration : NDArray | None
        Concentration data.
    config : DCEPipelineConfig
        Pipeline configuration used.
    """

    fit_result: DCEFitResult
    t1_map: ParameterMap | None
    aif: ArterialInputFunction
    concentration: NDArray[np.floating[Any]] | None
    config: DCEPipelineConfig

    @property
    def parameter_maps(self) -> dict[str, ParameterMap]:
        """Return the parameter maps of the fit by OSIPI symbol.

        Returns
        -------
        dict[str, ParameterMap]
            The maps of ``fit_result.parameter_maps``: one map for each
            parameter of the model, and the other maps of the fit.
        """
        return self.fit_result.parameter_maps


class DCEPipeline:
    """End-to-end DCE-MRI analysis pipeline.

    This pipeline performs:

    1. T1 mapping (if VFA/LL data provided)
    2. Signal-to-concentration conversion
    3. AIF extraction or population AIF generation
    4. Pharmacokinetic model fitting
    5. Parameter map generation

    Examples
    --------
    Here ``dce_data`` is the signal ``(x, y, z, t)``, ``time`` is ``(t,)`` in
    seconds and ``vfa_data`` is ``(x, y, z, n_flip)``. ``flip_angles`` holds
    the flip angles of ``vfa_data`` in degrees. The TR is in ms. The config
    holds the TR and the flip angle of the dynamic series.

    >>> from osipy.common.fitting import LMFitterConfig
    >>> from osipy.dce import DCEAcquisitionParams
    >>> from osipy.pipeline import DCEPipeline, DCEPipelineConfig
    >>> config = DCEPipelineConfig(
    ...     model="extended_tofts",
    ...     acquisition_params=DCEAcquisitionParams(tr=5.0, flip_angles=[15.0]),
    ...     fitter=LMFitterConfig(max_iterations=200),
    ... )
    >>> pipeline = DCEPipeline(config)
    >>> result = pipeline.run(
    ...     dce_data, time, t1_data=vfa_data, flip_angles=flip_angles, tr=5.0
    ... )
    """

    def __init__(self, config: DCEPipelineConfig | None = None) -> None:
        """Initialize DCE pipeline.

        Parameters
        ----------
        config : DCEPipelineConfig | None
            Pipeline configuration.
        """
        self.config = config or DCEPipelineConfig()

    def run(
        self,
        dce_data: PerfusionDataset | NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        t1_data: PerfusionDataset | NDArray[np.floating[Any]] | None = None,
        t1_map: ParameterMap | None = None,
        aif: ArterialInputFunction | NDArray[np.floating[Any]] | None = None,
        mask: NDArray[np.bool_] | None = None,
        flip_angles: NDArray[np.floating[Any]] | None = None,
        tr: float | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> DCEPipelineResult:
        """Run DCE-MRI analysis pipeline.

        Parameters
        ----------
        dce_data : PerfusionDataset or NDArray
            DCE-MRI signal data, shape (..., n_timepoints).
        time : NDArray
            Time points in seconds.
        t1_data : PerfusionDataset or NDArray, optional
            T1 mapping data (VFA or Look-Locker).
        t1_map : ParameterMap, optional
            Pre-computed T1 map. If provided, skips T1 mapping.
        aif : ArterialInputFunction or NDArray, optional
            Custom AIF. It has precedence over the AIF source of the
            config. If None, the AIF source of the config gives the AIF.
        mask : NDArray, optional
            Brain/tissue mask.
        flip_angles : NDArray, optional
            Flip angles for VFA T1 mapping (degrees).
        tr : float, optional
            TR for T1 mapping (ms).
        progress_callback : Callable, optional
            Callback for progress updates (step_name, progress).

        Returns
        -------
        DCEPipelineResult
            Pipeline results.
        """
        signal = dce_data.data if isinstance(dce_data, PerfusionDataset) else dce_data

        with progress_step(progress_callback, "T1 Mapping"):
            if t1_map is None and t1_data is not None:
                t1_map = self._compute_t1_map(t1_data, flip_angles, tr)

        with progress_step(progress_callback, "Signal Conversion"):
            # DCEPipelineConfig.__post_init__ sets the acquisition.
            acq_params = cast("DCEAcquisitionParams", self.config.acquisition_params)
            if t1_map is not None or acq_params.t1_assumed is not None:
                concentration = signal_to_concentration(
                    signal=signal,
                    t1_map=t1_map,
                    acquisition_params=acq_params,
                    method=self.config.concentration,
                )
            else:
                # Assume input is already concentration or use direct signal
                concentration = signal

        # An AIF from the caller has precedence over the configured source.
        with progress_step(progress_callback, "AIF Processing"):
            aif_source = AIF_SOURCES.create(self.config.aif)
            aif = aif_source.get_aif(concentration, time, mask=mask, provided=aif)

        with progress_step(progress_callback, "Model Fitting") as report:
            fit_mask = self._build_fit_mask(concentration, mask)
            fit_result = fit_model(
                model=self.config.model,
                concentration=concentration,
                aif=aif,
                time=time,
                mask=fit_mask,
                fitter=self.config.fitter,
                bounds_override=self.config.bounds_override,
                fit_delay=self.config.fit_delay,
                initial_guess=self.config.initial_guess,
                progress_callback=report,
            )

        # An AIF that the caller passed as an array is a measured AIF.
        return DCEPipelineResult(
            fit_result=fit_result,
            t1_map=t1_map,
            aif=aif
            if isinstance(aif, ArterialInputFunction)
            else ArterialInputFunction(
                time=time, concentration=aif, aif_type=AIFType.MEASURED
            ),
            concentration=concentration,
            config=self.config,
        )

    def _build_fit_mask(
        self,
        concentration: NDArray[np.floating[Any]],
        user_mask: NDArray[np.bool_] | None,
    ) -> NDArray[np.bool_] | None:
        """Return the mask of the caller with the spatial shape of the data.

        The mask is broadcast to the spatial shape of ``concentration`` and
        copied. The pipeline adds no R² or T1-quality filter: a caller
        filters on R² or on parameter values after the fit.
        """
        if user_mask is None:
            return None
        spatial_shape = concentration.shape[:-1]
        xp = get_array_module(concentration)
        fit_mask: NDArray[np.bool_] = xp.broadcast_to(
            xp.asarray(user_mask), spatial_shape
        ).copy()
        return fit_mask

    def _compute_t1_map(
        self,
        t1_data: PerfusionDataset | NDArray[np.floating[Any]],
        flip_angles: NDArray[np.floating[Any]] | None,
        tr: float | None,
    ) -> ParameterMap:
        """Compute T1 map from input data.

        Returns a ``ParameterMap`` whose ``quality_mask`` holds the quality
        mask of the T1 fit.
        """
        signal = t1_data.data if isinstance(t1_data, PerfusionDataset) else t1_data
        affine = t1_data.affine if isinstance(t1_data, PerfusionDataset) else np.eye(4)

        t1_cfg = T1_METHODS.to_config(self.config.t1_mapping)
        if T1_METHODS.component_class(t1_cfg).needs_flip_angles:
            # The method needs a variable flip angle stack: the signal with
            # the flip angles and the TR of the T1 acquisition.
            if flip_angles is None or tr is None:
                msg = "flip_angles and tr required for VFA T1 mapping"
                raise DataValidationError(msg)
            t1_result = compute_t1_map(
                signal=signal,
                flip_angles=flip_angles,
                tr=tr,
                method=t1_cfg,
            )
        else:
            # The method reads its acquisition values (for example the
            # inversion times) from the dataset. An array does not have them.
            if not isinstance(t1_data, PerfusionDataset):
                msg = (
                    f"T1 mapping method '{t1_cfg.method}' reads "
                    "its acquisition values "
                    "from the dataset. Pass t1_data as a PerfusionDataset with "
                    "time_points, not as an array."
                )
                raise DataValidationError(msg)
            t1_result = compute_t1_map(t1_data, method=t1_cfg)

        return ParameterMap(
            name="T1",
            symbol="T1",
            units="ms",
            values=t1_result.t1_map.values,
            affine=affine,
            # The registered T1 methods always set the quality mask.
            quality_mask=t1_result.quality_mask,  # ty: ignore[invalid-argument-type]
        )
