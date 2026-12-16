"""Pipeline runner module.

This module provides a unified interface for running perfusion analysis
pipelines with automatic modality detection.
"""

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import Modality

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class PipelineResult:
    """Generic pipeline result container.

    Attributes
    ----------
    modality : Modality
        Analyzed modality.
    parameter_maps : dict[str, ParameterMap]
        Output parameter maps by OSIPI symbol: the ``parameter_maps`` of
        the result of the modality pipeline.
    quality_mask : NDArray[np.bool_]
        Quality mask for valid results.
    metadata : dict[str, Any]
        Additional metadata and statistics.
    """

    modality: Modality
    parameter_maps: dict[str, ParameterMap]
    quality_mask: "NDArray[np.bool_]"
    metadata: dict[str, Any] = field(default_factory=dict)


def _pop_config_kwargs(
    config_cls: type[Any], kwargs: dict[str, Any], skip: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Move the fields of a pipeline config from ``kwargs`` to a new dict.

    A key in ``skip`` stays in ``kwargs``.
    """
    return {
        f.name: kwargs.pop(f.name)
        for f in fields(config_cls)
        if f.name in kwargs and f.name not in skip
    }


def run_analysis(
    data: "NDArray[np.floating[Any]]",
    modality: Modality | str,
    **kwargs: Any,
) -> PipelineResult:
    """Run perfusion analysis with specified modality.

    This is a unified entry point that dispatches to the appropriate
    pipeline based on the modality.

    Parameters
    ----------
    data : NDArray
        Input data appropriate for the modality.
    modality : Modality or str
        Analysis modality: 'dce', 'dsc', 'asl', or 'ivim'.
    **kwargs
        Additional arguments passed to the specific pipeline.
        See individual pipeline documentation for details.

    Returns
    -------
    PipelineResult
        Analysis results.

    Examples
    --------
    Here ``dce_data`` is the concentration ``(x, y, z, t)`` and
    ``time_vector`` is ``(t,)`` in seconds. ``dwi_data`` is the signal
    ``(x, y, z, n_b)`` and ``b_values`` is ``(n_b,)`` in s/mm^2.

    >>> import numpy as np
    >>> from osipy.pipeline import run_analysis
    >>> from osipy.common.types import Modality
    >>>
    >>> # Run DCE analysis
    >>> result = run_analysis(
    ...     dce_data,
    ...     modality=Modality.DCE,
    ...     time=time_vector,
    ...     model='extended_tofts',
    ...     fitter='lm',
    ... )
    >>>
    >>> # Run IVIM analysis
    >>> result = run_analysis(
    ...     dwi_data,
    ...     modality='ivim',
    ...     b_values=b_values,
    ...     model='biexponential',
    ...     fitting='segmented',
    ... )
    """
    if isinstance(modality, str):
        modality_map = {
            "dce": Modality.DCE,
            "dsc": Modality.DSC,
            "asl": Modality.ASL,
            "ivim": Modality.IVIM,
        }
        if modality.lower() not in modality_map:
            msg = f"Unsupported modality: {modality!r}. Valid: {sorted(modality_map)}"
            raise DataValidationError(msg)
        modality = modality_map[modality.lower()]

    if modality == Modality.DCE:
        return _run_dce_analysis(data, **kwargs)
    elif modality == Modality.DSC:
        return _run_dsc_analysis(data, **kwargs)
    elif modality == Modality.ASL:
        return _run_asl_analysis(data, **kwargs)
    elif modality == Modality.IVIM:
        return _run_ivim_analysis(data, **kwargs)
    else:
        msg = f"Unsupported modality: {modality}"
        raise DataValidationError(msg)


def _run_dce_analysis(
    data: "NDArray[np.floating[Any]]", **kwargs: Any
) -> PipelineResult:
    """Run DCE-MRI analysis.

    The keyword arguments that are fields of ``DCEPipelineConfig``
    (``acquisition_params``, ``t1_mapping``, ``concentration``, ``model``,
    ``fitter``, ``fit_delay``, ``bounds_override``, ``initial_guess``) go to
    the pipeline config. Each selection accepts a registry name or a config
    instance. The keyword ``aif`` is the AIF source of the config when it is
    a registry name or a config instance. An AIF object or array in ``aif``
    goes to the pipeline run method, as do the other keyword arguments.
    """
    from osipy.common.config import MethodConfig
    from osipy.pipeline.dce_pipeline import DCEPipeline, DCEPipelineConfig

    # ``aif`` is a config field (the AIF source) and a run argument (the AIF
    # data). A name or a config selects the source.
    aif_is_data = "aif" in kwargs and not isinstance(kwargs["aif"], (str, MethodConfig))
    config = DCEPipelineConfig(
        **_pop_config_kwargs(
            DCEPipelineConfig, kwargs, skip=("aif",) if aif_is_data else ()
        )
    )

    pipeline = DCEPipeline(config)
    result = pipeline.run(data, **kwargs)

    return PipelineResult(
        modality=Modality.DCE,
        parameter_maps=result.parameter_maps,
        quality_mask=result.fit_result.quality_mask,
        metadata={
            "model": result.fit_result.model_name,
            "fitting_stats": result.fit_result.fitting_stats,
        },
    )


def _run_dsc_analysis(
    data: "NDArray[np.floating[Any]]", **kwargs: Any
) -> PipelineResult:
    """Run DSC-MRI analysis.

    The keyword arguments ``acquisition_params``, ``leakage``,
    ``deconvolution`` and ``hematocrit_ratio`` are the fields of
    ``DSCPipelineConfig``. Each selection accepts a registry name or a
    config instance. The other keyword arguments (``time``, ``aif_signal``,
    ``aif_voxels``, ``mask``, ``progress_callback``) go to the pipeline run
    method.
    """
    from osipy.pipeline.dsc_pipeline import DSCPipeline, DSCPipelineConfig

    config = DSCPipelineConfig(**_pop_config_kwargs(DSCPipelineConfig, kwargs))

    pipeline = DSCPipeline(config)
    result = pipeline.run(data, **kwargs)

    return PipelineResult(
        modality=Modality.DSC,
        parameter_maps=result.parameter_maps,
        quality_mask=result.perfusion_maps.quality_mask
        if result.perfusion_maps.quality_mask is not None
        else np.ones(result.perfusion_maps.cbv.values.shape, dtype=bool),
        metadata={},
    )


def _run_asl_analysis(
    data: "NDArray[np.floating[Any]]", **kwargs: Any
) -> PipelineResult:
    """Run ASL analysis.

    The keyword arguments ``acquisition_params``, ``m0``, ``difference``
    and ``quantification`` are the fields of ``ASLPipelineConfig``. Each
    selection accepts a registry name or a config instance. The other
    keyword arguments go to the pipeline run method.
    """
    from osipy.pipeline.asl_pipeline import ASLPipeline, ASLPipelineConfig

    config = ASLPipelineConfig(**_pop_config_kwargs(ASLPipelineConfig, kwargs))

    pipeline = ASLPipeline(config)

    if "control_data" in kwargs:
        result = pipeline.run(data, **kwargs)
    else:
        # Assume interleaved data
        m0_data = kwargs.pop("m0_data", 1.0)
        result = pipeline.run_from_alternating(data, m0_data, **kwargs)

    return PipelineResult(
        modality=Modality.ASL,
        parameter_maps=result.parameter_maps,
        quality_mask=result.cbf_result.quality_mask,
        metadata={},
    )


def _run_ivim_analysis(
    data: "NDArray[np.floating[Any]]", **kwargs: Any
) -> PipelineResult:
    """Run IVIM analysis.

    The keyword arguments ``model``, ``fitting`` and ``normalize_signal``
    are the fields of ``IVIMPipelineConfig``. Each selection accepts a
    registry name or a config instance. The other keyword arguments
    (``b_values``, ``mask``, ``progress_callback``) go to the pipeline run
    method.
    """
    from osipy.pipeline.ivim_pipeline import IVIMPipeline, IVIMPipelineConfig

    config = IVIMPipelineConfig(**_pop_config_kwargs(IVIMPipelineConfig, kwargs))
    pipeline = IVIMPipeline(config)
    result = pipeline.run(data, **kwargs)

    return PipelineResult(
        modality=Modality.IVIM,
        parameter_maps=result.parameter_maps,
        quality_mask=result.fit_result.quality_mask,
        metadata=result.fit_result.fitting_stats,
    )
