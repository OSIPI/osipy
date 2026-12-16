"""ASL analysis pipeline.

This module provides an end-to-end ASL analysis pipeline,
integrating M0 calibration and CBF quantification following
the OSIPI ASL Lexicon conventions.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Suzuki Y et al. MRM 2024;91(5):1743-1760.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from osipy.asl import (
    DIFFERENCE_METHODS,
    M0_CALIBRATIONS,
    QUANTIFICATION_METHODS,
    ASLQuantificationResult,
    compute_control_label_difference,
)
from osipy.asl.acquisition import check_acquisition
from osipy.common.exceptions import DataValidationError
from osipy.common.types import ASLAcquisitionParams
from osipy.pipeline._progress import progress_step

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig
    from osipy.common.parameter_map import ParameterMap


@dataclass
class ASLPipelineConfig:
    """Configuration for ASL pipeline.

    ``acquisition_params`` holds the values that the acquisition fixes. Each
    selection field accepts a registry name or the config of a component. A
    name selects the component with its default options. ``__post_init__``
    replaces each selection with the validated config instance.

    The defaults match the ISMRM ASL consensus paper (Alsop et al.,
    MRM 2015;73(1):102-116, PMC4190138) for **healthy adults under 70 years**.
    For older adults or clinical-population studies, Alsop Table 1
    recommends PLD=2000 ms; set ``pld`` in the acquisition parameters
    accordingly.

    Attributes
    ----------
    acquisition_params : ASLAcquisitionParams | None
        Acquisition parameters: labeling type, PLD (one value, or a
        sequence for multi-PLD data), labeling duration, bolus duration and
        the order of the label and control volumes. If None, the defaults
        of ``ASLAcquisitionParams`` apply (pCASL, PLD 1800 ms, labeling
        duration 1800 ms, label first).
    m0 : str | MethodConfig
        M0 calibration method from the ``M0_CALIBRATIONS`` registry
        (``single``/``voxelwise``/``reference_region``), with its options
        (``t1_tissue``, ``tr_m0``, ``te_m0``, ``t2_star_tissue``,
        ``reference_region``).
    difference : str | MethodConfig
        Label/control difference method from the ``DIFFERENCE_METHODS``
        registry (``pairwise``/``surround``/``mean``).
    quantification : str | MethodConfig
        Quantification method from the ``QUANTIFICATION_METHODS`` registry
        (``single_pld``/``multi_pld``), with its assumed constants
        (``t1_blood``, ``partition_coefficient``, ``labeling_efficiency``,
        and for ``multi_pld`` also ``t1_tissue`` and ``fitter``).

    Raises
    ------
    DataValidationError
        If a selection does not name a registered component, if a config
        does not belong to the registry of its field, if the quantification
        method and the PLD do not agree (a multi-PLD method needs a sequence
        of PLDs, a single-PLD method needs one PLD), or if
        ``acquisition_params`` is not an ``ASLAcquisitionParams``.
    """

    acquisition_params: ASLAcquisitionParams | None = None
    m0: str | MethodConfig = "single"
    difference: str | MethodConfig = "pairwise"
    quantification: str | MethodConfig = "single_pld"

    def __post_init__(self) -> None:
        """Validate the selections and change them into config instances."""
        if self.acquisition_params is None:
            self.acquisition_params = ASLAcquisitionParams()
        acquisition = check_acquisition(self.acquisition_params)
        self.m0 = M0_CALIBRATIONS.to_config(self.m0)
        self.difference = DIFFERENCE_METHODS.to_config(self.difference)
        self.quantification = QUANTIFICATION_METHODS.to_config(self.quantification)

        # The declared capability of the method class and the kind of PLD
        # must agree.
        name = self.quantification.method
        method_cls = QUANTIFICATION_METHODS.component_class(self.quantification)
        method_cls.check_labeling_type(acquisition.labeling_type, name)
        if method_cls.multi_pld != acquisition.is_multi_pld:
            needs = "a sequence of PLDs" if method_cls.multi_pld else "one PLD"
            msg = (
                f"Quantification method '{name}' needs {needs}, but the "
                f"acquisition has pld={acquisition.pld!r}"
            )
            raise DataValidationError(msg)


@dataclass
class ASLPipelineResult:
    """Result of ASL pipeline.

    Attributes
    ----------
    cbf_result : ASLQuantificationResult
        Quantification result with the CBF map.
    m0_map : NDArray | None
        M0 values used.
    config : ASLPipelineConfig
        Pipeline configuration used.
    att_map : ParameterMap | None
        Arterial transit time (ATT) map in ms. It is set only when the
        quantification method estimates ATT (``multi_pld``).
    """

    cbf_result: ASLQuantificationResult
    m0_map: NDArray[np.floating[Any]] | None
    config: ASLPipelineConfig
    att_map: ParameterMap | None = None

    @property
    def parameter_maps(self) -> dict[str, ParameterMap]:
        """Return the parameter maps of the result by OSIPI symbol.

        Returns
        -------
        dict[str, ParameterMap]
            ``CBF`` (mL/100g/min), and ``ATT`` (ms) when the quantification
            method estimates ATT.
        """
        maps = {"CBF": self.cbf_result.cbf_map}
        if self.att_map is not None:
            maps["ATT"] = self.att_map
        return maps


class ASLPipeline:
    """End-to-end ASL analysis pipeline.

    This pipeline performs:

    1. ASL difference computation (control - label)
    2. M0 calibration
    3. CBF quantification

    Examples
    --------
    Here ``label_images`` and ``control_images`` are arrays
    ``(x, y, z, n_pairs)``, and ``m0_image`` is an array ``(x, y, z)`` or a
    number.

    >>> from osipy.asl import ASLAcquisitionParams, SinglePLDConfig
    >>> from osipy.pipeline import ASLPipeline, ASLPipelineConfig
    >>> config = ASLPipelineConfig(
    ...     acquisition_params=ASLAcquisitionParams(
    ...         labeling_type="pcasl", pld=1800.0, labeling_duration=1800.0
    ...     ),
    ...     quantification=SinglePLDConfig(t1_blood=1650.0),
    ... )
    >>> pipeline = ASLPipeline(config)
    >>> result = pipeline.run(label_images, control_images, m0_image)
    """

    def __init__(self, config: ASLPipelineConfig | None = None) -> None:
        """Initialize ASL pipeline.

        Parameters
        ----------
        config : ASLPipelineConfig | None
            Pipeline configuration.
        """
        self.config = config or ASLPipelineConfig()

    def run(
        self,
        label_data: NDArray[np.floating[Any]],
        control_data: NDArray[np.floating[Any]],
        m0_data: NDArray[np.floating[Any]] | float,
        mask: NDArray[np.bool_] | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> ASLPipelineResult:
        """Run ASL analysis pipeline.

        Parameters
        ----------
        label_data : NDArray
            Label images, shape (...) or (..., n_averages). For a
            quantification method with ``multi_pld = True``, the last axis
            holds one volume for each PLD.
        control_data : NDArray
            Control images, same shape as ``label_data``.
        m0_data : NDArray or float
            M0 calibration image with the spatial shape of the data, or
            single value.
        mask : NDArray, optional
            Brain mask.
        progress_callback : Callable, optional
            Callback for progress updates.

        Returns
        -------
        ASLPipelineResult
            Pipeline results.

        Raises
        ------
        DataValidationError
            If the shape of the M0 image is not the spatial shape of the
            data, or if the quantification method rejects the data.
        """
        # ASLPipelineConfig.__post_init__ sets and checks the acquisition.
        acquisition = cast("ASLAcquisitionParams", self.config.acquisition_params)
        method = QUANTIFICATION_METHODS.create(self.config.quantification)

        with progress_step(progress_callback, "Computing Difference"):
            delta_m: NDArray[np.floating[Any]]
            if method.multi_pld:
                # Keep the PLD axis: one control-label difference per PLD volume.
                delta_m = control_data - label_data
                if mask is not None:
                    delta_m = np.where(mask[..., np.newaxis], delta_m, 0)
            else:
                # Collapse to 3D via the configured difference method.
                delta_m = self._compute_difference(label_data, control_data, mask)

        with progress_step(progress_callback, "M0 Calibration"):
            m0_value: NDArray[np.floating[Any]] | float
            m0_corrected: NDArray[np.floating[Any]] | None
            if isinstance(m0_data, np.ndarray):
                # With a PLD axis, the M0 image matches one PLD volume.
                spatial_shape = (
                    delta_m.shape[:-1] if method.multi_pld else delta_m.shape
                )
                if m0_data.shape != spatial_shape:
                    msg = f"Shape mismatch: ASL {spatial_shape} vs M0 {m0_data.shape}"
                    raise DataValidationError(msg)
                # Known limitation (T-02): the pipeline uses only the M0 image
                # after the T1 recovery and T2* corrections. The corrections
                # are the same for each M0 calibration method, thus the
                # selected method has no effect on CBF.
                m0_corrected = M0_CALIBRATIONS.create(self.config.m0).correct_m0(
                    m0_data
                )
                m0_value = m0_corrected
            else:
                m0_value = m0_data
                m0_corrected = None

        with progress_step(progress_callback, "CBF Quantification"):
            cbf_result = method.quantify(delta_m, m0_value, acquisition, mask)

        return ASLPipelineResult(
            cbf_result=cbf_result,
            m0_map=m0_corrected,
            config=self.config,
            att_map=cbf_result.att_map,
        )

    def _compute_difference(
        self,
        label_data: NDArray[np.floating[Any]],
        control_data: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None,
    ) -> NDArray[np.floating[Any]]:
        """Compute delta-M from separated label/control volumes.

        Re-interleaves the label and control volumes into a single 4D stack with
        a matching aslcontext list, then calls
        :func:`compute_control_label_difference` with the configured difference
        method. For 3D (single-pair) inputs there is nothing to combine, thus
        the result is the direct ``control - label`` subtraction.
        """
        delta_m: NDArray[np.floating[Any]]

        # Single pair (no averaging dimension): direct subtraction.
        if label_data.ndim <= 3:
            delta_m = control_data - label_data
            if mask is not None:
                delta_m = np.where(mask, delta_m, 0)
            return delta_m

        # Interleave control/label into a 4D timeseries with aslcontext so the
        # registered difference method can operate on the raw volumes.
        n_pairs = min(label_data.shape[-1], control_data.shape[-1])
        spatial = label_data.shape[:-1]
        interleaved = np.empty((*spatial, 2 * n_pairs), dtype=float)
        interleaved[..., 0::2] = control_data[..., :n_pairs]
        interleaved[..., 1::2] = label_data[..., :n_pairs]
        context = ["control", "label"] * n_pairs
        return compute_control_label_difference(
            interleaved, context, method=self.config.difference, mask=mask
        )

    def run_from_alternating(
        self,
        asl_data: NDArray[np.floating[Any]],
        m0_data: NDArray[np.floating[Any]] | float,
        mask: NDArray[np.bool_] | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> ASLPipelineResult:
        """Run ASL pipeline from interleaved label/control data.

        The field ``label_control_order`` of the acquisition parameters
        gives the order of the volumes.

        Parameters
        ----------
        asl_data : NDArray
            Interleaved ASL data, shape (..., n_pairs*2).
        m0_data : NDArray or float
            M0 calibration data.
        mask : NDArray, optional
            Brain mask.
        progress_callback : Callable, optional
            Progress callback.

        Returns
        -------
        ASLPipelineResult
            Pipeline results.
        """
        # Separate label and control
        first = asl_data[..., 0::2]  # Even indices
        second = asl_data[..., 1::2]  # Odd indices
        volumes = {
            "label_first": (first, second),
            "control_first": (second, first),
        }
        acquisition = cast("ASLAcquisitionParams", self.config.acquisition_params)
        label_data, control_data = volumes[acquisition.label_control_order]

        return self.run(
            label_data=label_data,
            control_data=control_data,
            m0_data=m0_data,
            mask=mask,
            progress_callback=progress_callback,
        )
