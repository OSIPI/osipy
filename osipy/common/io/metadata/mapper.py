"""Metadata mapping to acquisition parameters.

This module maps a BIDS sidecar to osipy AcquisitionParams.

"""

import logging
from typing import Any

import numpy as np

from osipy.common.io.metadata.defaults import DICOM_TO_PARAM
from osipy.common.io.metadata.prompter import ParameterPrompter
from osipy.common.io.metadata.validator import ParameterValidator
from osipy.common.types import (
    AcquisitionParams,
    AnyAcquisitionParams,
    ASLAcquisitionParams,
    DCEAcquisitionParams,
    DSCAcquisitionParams,
    IVIMAcquisitionParams,
    LabelingType,
    Modality,
)

logger = logging.getLogger(__name__)

# BIDS uses the DICOM keywords for the common fields. RepetitionTimePreparation
# comes first, thus RepetitionTime replaces it when a sidecar has both.
_BIDS_TO_PARAM: dict[str, str] = {"RepetitionTimePreparation": "tr", **DICOM_TO_PARAM}

_ASL_BIDS_TO_PARAM: dict[str, str] = {
    "ArterialSpinLabelingType": "labeling_type",
    "PostLabelingDelay": "post_labeling_delay",
    "LabelingDuration": "labeling_duration",
    "BackgroundSuppression": "background_suppression",
    "BackgroundSuppressionPulseTime": "bs_pulse_times",
    "BolusCutOffFlag": "bolus_cutoff_flag",
    "BolusCutOffDelayTime": "bolus_cutoff_delay",
    "M0Type": "m0_type",
    "VascularCrushing": "vascular_crushing",
    "LabelingEfficiency": "labeling_efficiency",
}

# BIDS stores times in seconds, and osipy stores these parameters in
# milliseconds. A sidecar that does not obey BIDS can already hold
# milliseconds. Thus a value below the threshold is taken to be in seconds
# and is converted; a value at or above it is kept as milliseconds.
_TR_TE_TI_SECONDS_BELOW = 100
_PLD_SECONDS_BELOW = 10


class MetadataMapper:
    """Maps a BIDS sidecar to AcquisitionParams.

    The value of a parameter comes from, in order of priority:

    1. The BIDS sidecar JSON
    2. A user prompt (if interactive)
    3. A default value

    Examples
    --------
    Here ``sidecar_json`` is the dict of a BIDS sidecar of a pCASL series.

    >>> from osipy.common.io.metadata import MetadataMapper
    >>> from osipy.common.types import Modality
    >>> mapper = MetadataMapper(Modality.ASL)
    >>> params = mapper.map_to_acquisition_params(bids_sidecar=sidecar_json)
    >>> print(params.labeling_type)
    LabelingType.PCASL
    """

    def __init__(
        self,
        modality: Modality,
        interactive: bool = True,
        use_defaults: bool = True,
    ) -> None:
        """Initialize the mapper.

        Parameters
        ----------
        modality : Modality
            Perfusion imaging modality.
        interactive : bool, default=True
            Whether to prompt for missing required parameters.
        use_defaults : bool, default=True
            Whether to use default values for missing parameters.
        """
        self.modality = modality
        self.interactive = interactive
        self.use_defaults = use_defaults
        self.validator = ParameterValidator(modality)
        self.prompter = ParameterPrompter(modality, interactive, use_defaults)

    def map_to_acquisition_params(
        self,
        bids_sidecar: dict[str, Any] | None = None,
    ) -> AnyAcquisitionParams:
        """Map metadata to modality-specific AcquisitionParams.

        Parameters
        ----------
        bids_sidecar : dict[str, Any] | None
            BIDS sidecar JSON content.

        Returns
        -------
        AnyAcquisitionParams
            Modality-specific acquisition parameters.
        """
        merged = self._map_bids_fields(bids_sidecar) if bids_sidecar else {}

        # The prompter asks the user when interactive, and otherwise
        # returns the default value of each missing required parameter.
        validation = self.validator.validate(merged)
        if not validation.is_valid and (self.interactive or self.use_defaults):
            merged = self.prompter.prompt_for_missing(
                merged, validation.missing_required
            )

        for warning in validation.warnings:
            logger.warning(warning)

        return self._create_params(merged)

    def _map_bids_fields(self, bids: dict[str, Any]) -> dict[str, Any]:
        """Map BIDS sidecar fields to parameter names.

        BIDS ASL fields reference:
        https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#arterial-spin-labeling-perfusion-data
        """
        result: dict[str, Any] = {}

        for bids_key, param_key in _BIDS_TO_PARAM.items():
            if bids_key in bids and bids[bids_key] is not None:
                value = bids[bids_key]
                if param_key in ["tr", "te", "ti"] and isinstance(value, (int, float)):
                    value = _seconds_to_ms(value, _TR_TE_TI_SECONDS_BELOW)
                result[param_key] = value

        for bids_key, param_key in _ASL_BIDS_TO_PARAM.items():
            if bids_key in bids and bids[bids_key] is not None:
                value = bids[bids_key]
                if param_key in ["post_labeling_delay", "labeling_duration"]:
                    if isinstance(value, (int, float)):
                        value = _seconds_to_ms(value, _PLD_SECONDS_BELOW)
                    elif isinstance(value, list):
                        value = [_seconds_to_ms(v, _PLD_SECONDS_BELOW) for v in value]
                result[param_key] = value

        # IVIM b-values (from DWI BIDS extension)
        if "bValues" in bids:
            result["b_values"] = np.array(bids["bValues"])
        elif "DiffusionBValue" in bids:
            result["b_values"] = np.array([bids["DiffusionBValue"]])

        return result

    def _create_params(self, params: dict[str, Any]) -> AnyAcquisitionParams:
        """Create modality-specific AcquisitionParams from the merged parameters."""
        base_kwargs = {
            "tr": params.get("tr"),
            "te": params.get("te"),
            "field_strength": params.get("field_strength"),
        }

        if self.modality == Modality.DCE:
            flip_angle = params.get("flip_angle")
            return DCEAcquisitionParams(
                **base_kwargs,
                flip_angles=[flip_angle] if flip_angle else [],
                baseline_frames=params.get("baseline_frames", 5),
                temporal_resolution=params.get("temporal_resolution", 1.0),
                relaxivity=params.get("relaxivity", 4.5),
            )

        elif self.modality == Modality.DSC:
            return DSCAcquisitionParams(
                **base_kwargs,
                baseline_frames=params.get("baseline_frames", 10),
            )

        elif self.modality == Modality.ASL:
            labeling_type = self._parse_labeling_type(params.get("labeling_type"))

            return ASLAcquisitionParams(
                tr=base_kwargs["tr"],
                te=base_kwargs["te"],
                field_strength=base_kwargs["field_strength"],
                labeling_type=labeling_type,
                pld=params.get("post_labeling_delay", 1800.0),
                labeling_duration=params.get("labeling_duration", 1800.0),
                background_suppression=params.get("background_suppression", False),
                bs_efficiency=params.get("bs_efficiency", 1.0),
                m0_scale=params.get("m0_scale"),
            )

        elif self.modality == Modality.IVIM:
            b_values = params.get("b_values")
            if b_values is None:
                # No b-values in the metadata: the caller must supply them.
                return AcquisitionParams(**base_kwargs)
            if not isinstance(b_values, np.ndarray):
                b_values = np.array(b_values)

            return IVIMAcquisitionParams(
                **base_kwargs,
                b_values=b_values,
            )

        else:
            return AcquisitionParams(**base_kwargs)

    def _parse_labeling_type(self, value: Any) -> LabelingType:
        """Parse a labeling type value from metadata to the enum."""
        if value is None:
            return LabelingType.PCASL

        if isinstance(value, LabelingType):
            return value

        value_str = str(value).upper()

        mapping = {
            "PCASL": LabelingType.PCASL,
            "PSEUDO-CONTINUOUS": LabelingType.PCASL,
            "PSEUDOCONTINUOUS": LabelingType.PCASL,
            "PASL": LabelingType.PASL_FAIR,
            "PULSED": LabelingType.PASL_FAIR,
            "FAIR": LabelingType.PASL_FAIR,
            "EPISTAR": LabelingType.PASL_EPISTAR,
            "PICORE": LabelingType.PASL_PICORE,
            "VSASL": LabelingType.VSASL,
            "VELOCITY-SELECTIVE": LabelingType.VSASL,
        }

        return mapping.get(value_str, LabelingType.PCASL)


def _seconds_to_ms(value: Any, seconds_below: float) -> Any:
    """Return a sidecar time in milliseconds.

    A value below ``seconds_below`` is taken to be in seconds and is converted.
    """
    return value * 1000 if value < seconds_below else value
