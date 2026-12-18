"""DSC-MRI analysis pipeline.

This module provides an end-to-end DSC-MRI analysis pipeline,
integrating signal conversion, leakage correction, deconvolution,
and perfusion parameter estimation.

The pipeline produces OSIPI CAPLEX-compliant perfusion maps
(CBF, CBV, MTT) via SVD-based deconvolution.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for contrast
       agent-based perfusion MRI: A consensus guidelines report from the ISMRM
       Open Science Initiative for Perfusion Imaging (OSIPI).
       MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from osipy.common.checks import check_instance, is_finite_number
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.types import DSCAcquisitionParams
from osipy.dsc import (
    DECONVOLUTION_METHODS,
    LEAKAGE_METHODS,
    DSCPerfusionMaps,
    compute_perfusion_maps,
    signal_to_delta_r2,
)
from osipy.pipeline._progress import progress_step

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig
    from osipy.common.parameter_map import ParameterMap

#: Echo time in milliseconds that applies when no acquisition parameters
#: are given.
DEFAULT_TE_MS = 30.0


def _is_positive_number(value: object) -> bool:
    """Return True if ``value`` is a finite real number above 0."""
    return is_finite_number(value) and float(value) > 0.0


@dataclass
class DSCPipelineConfig:
    """Configuration for DSC-MRI pipeline.

    ``acquisition_params`` holds the values that the acquisition fixes. Each
    selection field accepts a registry name or the config of a component. A
    name selects the component with its default options. ``__post_init__``
    replaces each selection with the validated config instance.

    Attributes
    ----------
    acquisition_params : DSCAcquisitionParams | None
        Acquisition parameters for the signal conversion: echo time ``te``
        in milliseconds and the number of pre-bolus ``baseline_frames``. If
        None, ``te`` is 30 ms and ``baseline_frames`` is 10.
    leakage : str | MethodConfig
        Leakage correction method from the ``LEAKAGE_METHODS`` registry
        (``bsw``/``none``), with its options (``use_t1_correction``,
        ``use_t2_correction`` and ``fitting_range`` for ``bsw``). Select
        ``none`` to run without leakage correction.
    deconvolution : str | MethodConfig
        Deconvolution method from the ``DECONVOLUTION_METHODS`` registry
        (``sSVD``/``cSVD``/``oSVD``/``tikhonov``), with its options
        (``threshold``, or ``oscillation_index`` and ``default_threshold``;
        ``tikhonov`` has none, it chooses lambda by the L-curve).
    hematocrit_ratio : float
        Large-to-small-vessel hematocrit ratio for CBV correction.

    Raises
    ------
    DataValidationError
        If a selection does not name a registered component, if a config
        does not belong to the registry of its field, if
        ``acquisition_params`` is not a ``DSCAcquisitionParams``, if its
        ``te`` is not a finite number above 0, if its ``baseline_frames`` is
        not an integer of 1 or more, or if ``hematocrit_ratio`` is not a
        finite number above 0.
    TypeError
        If a selection is not a name or a ``MethodConfig`` (for example
        ``deconvolution=None`` or a dict).
    """

    acquisition_params: DSCAcquisitionParams | None = None
    leakage: str | MethodConfig = "bsw"
    deconvolution: str | MethodConfig = "oSVD"
    hematocrit_ratio: float = 0.73

    def __post_init__(self) -> None:
        """Validate the selections and change them into config instances."""
        if self.acquisition_params is None:
            self.acquisition_params = DSCAcquisitionParams(te=DEFAULT_TE_MS)
        else:
            acquisition = check_instance(
                self.acquisition_params, DSCAcquisitionParams, "acquisition_params"
            )
            te: object = acquisition.te
            if not _is_positive_number(te):
                msg = (
                    "acquisition_params.te (echo time in ms) must be a finite "
                    f"number above 0, got {te!r}"
                )
                raise DataValidationError(msg)
            frames: object = acquisition.baseline_frames
            if (
                isinstance(frames, bool)
                or not isinstance(frames, Integral)
                or frames < 1
            ):
                msg = (
                    "acquisition_params.baseline_frames must be an integer of "
                    f"1 or more, got {frames!r}"
                )
                raise DataValidationError(msg)
        ratio: object = self.hematocrit_ratio
        if not _is_positive_number(ratio):
            msg = f"hematocrit_ratio must be a finite number above 0, got {ratio!r}"
            raise DataValidationError(msg)
        self.leakage = LEAKAGE_METHODS.to_config(self.leakage)
        self.deconvolution = DECONVOLUTION_METHODS.to_config(self.deconvolution)


@dataclass
class DSCPipelineResult:
    """Result of DSC pipeline.

    Attributes
    ----------
    perfusion_maps : DSCPerfusionMaps
        Computed perfusion parameter maps.
    delta_r2 : NDArray
        ΔR2* data (original or leakage-corrected).
    aif : NDArray
        AIF used for analysis.
    config : DSCPipelineConfig
        Pipeline configuration used.
    """

    perfusion_maps: DSCPerfusionMaps
    delta_r2: NDArray[np.floating[Any]]
    aif: NDArray[np.floating[Any]]
    config: DSCPipelineConfig

    @property
    def parameter_maps(self) -> dict[str, ParameterMap]:
        """Return the perfusion maps of the result by OSIPI symbol.

        Returns
        -------
        dict[str, ParameterMap]
            ``CBV``, ``CBF`` and ``MTT``, and each of ``TTP``, ``Tmax`` and
            ``delay`` that the deconvolution computed.
        """
        maps = self.perfusion_maps
        result = {"CBV": maps.cbv, "CBF": maps.cbf, "MTT": maps.mtt}
        optional = {"TTP": maps.ttp, "Tmax": maps.tmax, "delay": maps.delay}
        result.update({key: pmap for key, pmap in optional.items() if pmap is not None})
        return result


class DSCPipeline:
    """End-to-end DSC-MRI analysis pipeline.

    This pipeline performs:

    1. Signal to delta-R2* conversion
    2. AIF extraction
    3. Leakage correction (the method ``none`` gives no correction)
    4. Deconvolution
    5. Perfusion parameter estimation (CBF, CBV, MTT)

    Examples
    --------
    Here ``dsc_signal`` is the signal ``(x, y, z, t)``, ``time`` is ``(t,)``
    in seconds and ``aif_signal`` is the arterial signal ``(t,)``.

    >>> from osipy.common.types import DSCAcquisitionParams
    >>> from osipy.dsc import SSVDConfig
    >>> from osipy.pipeline import DSCPipeline, DSCPipelineConfig
    >>> config = DSCPipelineConfig(
    ...     acquisition_params=DSCAcquisitionParams(te=25.0, baseline_frames=10),
    ...     leakage="bsw",
    ...     deconvolution=SSVDConfig(threshold=0.1),
    ... )
    >>> pipeline = DSCPipeline(config)
    >>> result = pipeline.run(dsc_signal, time, aif_signal)
    """

    def __init__(self, config: DSCPipelineConfig | None = None) -> None:
        """Initialize DSC pipeline.

        Parameters
        ----------
        config : DSCPipelineConfig | None
            Pipeline configuration.
        """
        self.config = config or DSCPipelineConfig()

    def run(
        self,
        dsc_signal: PerfusionDataset | NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        aif_signal: NDArray[np.floating[Any]] | None = None,
        aif_voxels: NDArray[np.bool_] | None = None,
        mask: NDArray[np.bool_] | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> DSCPipelineResult:
        """Run DSC-MRI analysis pipeline.

        Parameters
        ----------
        dsc_signal : PerfusionDataset or NDArray
            DSC-MRI signal data, shape (..., n_timepoints).
        time : NDArray
            Time points in seconds.
        aif_signal : NDArray, optional
            Pre-extracted AIF signal. If None, extracts from data.
        aif_voxels : NDArray, optional
            Mask of AIF voxels for extraction.
        mask : NDArray, optional
            Brain mask.
        progress_callback : Callable, optional
            Callback for progress updates.

        Returns
        -------
        DSCPipelineResult
            Pipeline results.
        """
        # DSCPipelineConfig.__post_init__ sets the acquisition and checks
        # that te is a number.
        acquisition = cast("DSCAcquisitionParams", self.config.acquisition_params)
        te = cast("float", acquisition.te)
        baseline_frames = acquisition.baseline_frames

        if isinstance(dsc_signal, PerfusionDataset):
            signal = dsc_signal.data
        else:
            signal = dsc_signal

        with progress_step(progress_callback, "Signal Conversion"):
            delta_r2 = signal_to_delta_r2(signal, te, baseline_frames=baseline_frames)

        with progress_step(progress_callback, "AIF Processing"):
            if aif_signal is not None:
                aif = signal_to_delta_r2(
                    aif_signal, te, baseline_frames=baseline_frames
                )
            elif aif_voxels is not None:
                aif = np.mean(delta_r2[aif_voxels], axis=0)
            else:
                # AIF detection: use high enhancement voxels
                peak_enhancement = np.max(delta_r2, axis=-1)
                threshold = np.percentile(
                    peak_enhancement[mask] if mask is not None else peak_enhancement,
                    95,
                )
                aif_mask = peak_enhancement > threshold
                if mask is not None:
                    aif_mask &= mask
                aif = np.mean(delta_r2[aif_mask], axis=0)

        with progress_step(progress_callback, "Leakage Correction"):
            corrector = LEAKAGE_METHODS.create(self.config.leakage)
            leakage_result = corrector.correct(delta_r2, aif, time, mask)
            delta_r2_corrected = leakage_result.corrected_delta_r2

        with progress_step(progress_callback, "Perfusion Computation"):
            perfusion_maps = compute_perfusion_maps(
                delta_r2=delta_r2_corrected,
                aif=aif,
                time=time,
                mask=mask,
                deconvolve=True,
                deconvolution=self.config.deconvolution,
                hematocrit_ratio=self.config.hematocrit_ratio,
            )

        return DSCPipelineResult(
            perfusion_maps=perfusion_maps,
            delta_r2=delta_r2_corrected,
            aif=aif,
            config=self.config,
        )
