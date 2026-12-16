"""Pydantic v2 models for YAML pipeline configuration.

Provides validation models for each modality (DCE, DSC, ASL, IVIM),
a top-level ``PipelineConfig`` model, ``load_config()`` for parsing
YAML files, and ``dump_defaults()`` for generating commented templates.
"""

from __future__ import annotations

import logging
import math
import typing
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Literal, override

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from osipy.asl import DIFFERENCE_METHODS, M0_CALIBRATIONS, QUANTIFICATION_METHODS
from osipy.cli import runner
from osipy.common.aif import AIF_SOURCES
from osipy.common.checks import check_in_validator, check_lower_upper
from osipy.common.config import METHOD_KEY, MethodConfig
from osipy.common.fitting import FITTERS
from osipy.common.registry_choice import registry_choice_of
from osipy.common.types import (
    ASLAcquisitionParams,
    DCEAcquisitionParams,
    DSCAcquisitionParams,
    LabelingType,
)
from osipy.dce import CONCENTRATION_MODELS, DCE_MODELS, T1_METHODS
from osipy.dsc import DECONVOLUTION_METHODS, LEAKAGE_METHODS
from osipy.ivim import IVIM_FITTING_METHODS, IVIM_MODELS
from osipy.pipeline import (
    ASLPipelineConfig,
    DCEPipelineConfig,
    DSCPipelineConfig,
    IVIMPipelineConfig,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared configuration sections
# ---------------------------------------------------------------------------


class DataConfig(BaseModel):
    """Data loading configuration."""

    model_config = {"extra": "forbid"}

    format: Literal["auto", "nifti", "dicom", "bids"] = Field(
        default="auto",
        description="format of the input data (auto: detected from the data path)",
    )
    content: Literal["signal", "concentration"] = Field(
        default="signal",
        description=(
            "what a DCE NIfTI file holds (signal: the run needs a T1 value; "
            "concentration in mM: the run does no conversion)"
        ),
    )
    mask: str | None = Field(
        default=None,
        description="tissue mask, relative to data_path or absolute",
        examples=["brain_mask.nii.gz"],
    )
    t1_map: str | None = Field(
        default=None,
        description="pre-computed T1 map (skips T1 mapping step)",
        examples=["t1_map.nii.gz"],
    )
    aif_file: str | None = Field(
        default=None,
        description="custom AIF, 1-D .npy or text file in mM (for aif method: provided)",
        examples=["aif.txt"],
    )
    m0_data: str | None = Field(
        default=None,
        description="M0 calibration image (M0=1.0 if omitted)",
        examples=["m0.nii.gz"],
    )
    b_values: list[float] | None = Field(
        default=None,
        description="s/mm^2 (if omitted: read from the JSON sidecar keys bValues or DiffusionBValue)",
        examples=[[0, 10, 20, 50, 100, 200, 400, 800]],
    )
    b_values_file: str | None = Field(
        default=None,
        description="alternative: load b-values from text file",
        examples=["bvals.txt"],
    )
    subject: str | None = Field(
        default=None,
        description="BIDS subject ID (required when format: bids)",
        examples=["01"],
    )
    session: str | None = Field(
        default=None,
        description="BIDS session ID",
        examples=["01"],
    )


class OutputConfig(BaseModel):
    """Output configuration."""

    model_config = {"extra": "forbid"}

    format: Literal["nifti"] = Field(
        default="nifti",
        description="format of the output maps (NIfTI, .nii.gz)",
    )


class BackendConfig(BaseModel):
    """GPU/CPU backend configuration."""

    model_config = {"extra": "forbid"}

    force_cpu: bool = Field(
        default=False,
        description="force CPU execution even if GPU is available",
    )


class LoggingConfig(BaseModel):
    """Logging configuration."""

    model_config = {"extra": "forbid"}

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="log level (--verbose selects DEBUG)",
    )


class _PipelineYAML(BaseModel):
    """Base of the ``pipeline`` block of a modality. Unknown keys are rejected.

    The cross-field rules of a modality are in its pipeline config. The
    validator builds that config, thus a config that the pipeline rejects
    fails when it is loaded.
    """

    model_config = {"extra": "forbid"}
    #: Text of the modality in the wizard menu.
    description: ClassVar[str]
    #: Runner of the modality: ``run(config, data_path, output_dir)``.
    run: ClassVar[Callable[[PipelineConfig, Path, Path], None]]

    def to_pipeline_config(self) -> Any:
        """Return the pipeline config of this block."""
        raise NotImplementedError

    @model_validator(mode="after")
    def validate_pipeline_config(self) -> _PipelineYAML:
        """Validate the block with the rules of the pipeline config."""
        check_in_validator(self.to_pipeline_config)
        return self


# ---------------------------------------------------------------------------
# DCE modality
# ---------------------------------------------------------------------------


class DCEAcquisitionYAML(BaseModel):
    """DCE acquisition parameters from YAML.

    These values describe how the data were acquired. The keys are fields of
    ``osipy.common.types.DCEAcquisitionParams``. Unknown keys are rejected.
    """

    model_config = {"extra": "forbid"}

    baseline_frames: int = Field(
        default=5,
        description="number of pre-contrast frames (their mean is the baseline signal)",
    )
    relaxivity: float = Field(
        default=4.5,
        description="mM^-1 s^-1, contrast agent r1 relaxivity",
    )
    # Overrides: auto-detected from DICOM when available.
    tr: float | None = Field(
        default=None,
        description="ms, repetition time of the dynamic acquisition",
        examples=[5.0],
    )
    flip_angles: list[float] | None = Field(
        default=None,
        description="degrees, VFA flip angles for T1 mapping",
        examples=[[2, 5, 10, 15]],
    )
    t1_assumed: float | None = Field(
        default=None,
        description="ms, assumed T1 when no T1 map data exists",
        examples=[1400.0],
    )


class DCEFittingYAML(BaseModel):
    """DCE model fitting settings from YAML.

    ``fitter`` selects the fitter and its options. The other keys are fit
    options that are not a selection. Unknown keys are rejected.
    """

    model_config = {"extra": "forbid"}

    fitter: MethodConfig = FITTERS.choice(
        default="lm",
        description="fitter + parameters",
    )
    fit_delay: bool = Field(
        default=False,
        description=(
            "jointly fit an arterial delay parameter with the DCE model "
            "(adds one parameter per voxel)"
        ),
    )
    bounds: dict[str, list[float]] | None = Field(
        default=None,
        description="override model defaults (omit to use model defaults)",
        json_schema_extra={
            "yaml_example": (
                "Ktrans: [0.0, 5.0]        # [lower, upper], 1/min\n"
                "ve: [0.001, 1.0]          # [lower, upper], fraction [0, 1]\n"
                "vp: [0.0, 0.2]            # [lower, upper], fraction [0, 1]"
            )
        },
    )
    initial_guess: dict[str, float] | None = Field(
        default=None,
        description="override data-driven initial estimates",
        json_schema_extra={
            "yaml_example": (
                "Ktrans: 0.1               # 1/min\n"
                "ve: 0.2                   # fraction [0, 1]\n"
                "vp: 0.02                  # fraction [0, 1]"
            )
        },
    )

    @field_validator("bounds")
    @classmethod
    def validate_bounds(
        cls, v: dict[str, list[float]] | None
    ) -> dict[str, list[float]] | None:
        """Validate bounds are [lower, upper] pairs."""
        if v is None:
            return v
        for name, pair in v.items():
            check_in_validator(check_lower_upper, name, pair, finite=False)
        return v


class DCEPipelineYAML(_PipelineYAML):
    """DCE pipeline settings from YAML.

    ``acquisition`` holds the values that the acquisition fixes. The other
    blocks select a method and its options. Unknown keys are rejected.
    """

    description = "DCE-MRI  - Dynamic Contrast-Enhanced (pharmacokinetic modeling)"
    run = staticmethod(runner._run_dce)

    acquisition: DCEAcquisitionYAML = DCEAcquisitionYAML()
    t1_mapping: MethodConfig = T1_METHODS.choice(
        default="vfa",
        description="T1 mapping method + parameters",
    )
    concentration: MethodConfig = CONCENTRATION_MODELS.choice(
        default="spgr",
        description="signal-to-concentration model",
    )
    aif: MethodConfig = AIF_SOURCES.choice(
        default="population",
        description="AIF source + parameters",
    )
    model: MethodConfig = DCE_MODELS.choice(
        default="extended_tofts",
        description="pharmacokinetic model",
    )
    fitting: DCEFittingYAML = DCEFittingYAML()

    def to_pipeline_config(
        self,
        acquisition_params: DCEAcquisitionParams | None = None,
        t1_mapping: MethodConfig | None = None,
    ) -> DCEPipelineConfig:
        """Return the ``DCEPipelineConfig`` of this block.

        ``acquisition_params`` comes from the data and this block.
        ``t1_mapping`` replaces the T1 mapping selection of this block.
        """
        bounds = self.fitting.bounds
        return DCEPipelineConfig(
            acquisition_params=acquisition_params,
            t1_mapping=self.t1_mapping if t1_mapping is None else t1_mapping,
            concentration=self.concentration,
            aif=self.aif,
            model=self.model,
            fitter=self.fitting.fitter,
            fit_delay=self.fitting.fit_delay,
            bounds_override={k: (v[0], v[1]) for k, v in bounds.items()}
            if bounds
            else None,
            initial_guess=self.fitting.initial_guess,
        )


# ---------------------------------------------------------------------------
# DSC modality
# ---------------------------------------------------------------------------


class DSCAcquisitionYAML(BaseModel):
    """DSC acquisition parameters from YAML.

    These values describe how the data were acquired. The keys are fields of
    ``osipy.common.types.DSCAcquisitionParams``. Unknown keys are rejected.
    """

    model_config = {"extra": "forbid"}

    te: float = Field(default=30.0, gt=0.0, description="ms, echo time")
    baseline_frames: int = Field(
        default=10, ge=1, description="number of pre-bolus frames for baseline"
    )


class DSCPipelineYAML(_PipelineYAML):
    """DSC pipeline settings from YAML.

    ``acquisition`` holds the values that the acquisition fixes. The blocks
    ``leakage`` and ``deconvolution`` select a method and its options. Unknown
    keys are rejected.
    """

    description = (
        "DSC-MRI  - Dynamic Susceptibility Contrast (deconvolution-based perfusion)"
    )
    run = staticmethod(runner._run_dsc)

    acquisition: DSCAcquisitionYAML = DSCAcquisitionYAML()
    leakage: MethodConfig = LEAKAGE_METHODS.choice(
        default="bsw",
        description="leakage correction method + parameters (none = no correction)",
    )
    deconvolution: MethodConfig = DECONVOLUTION_METHODS.choice(
        default="oSVD",
        description="deconvolution method + parameters",
    )
    hematocrit_ratio: float = Field(
        default=0.73, gt=0.0, description="large-to-small vessel hematocrit ratio"
    )

    @override
    def to_pipeline_config(self) -> DSCPipelineConfig:
        return DSCPipelineConfig(
            acquisition_params=DSCAcquisitionParams(**self.acquisition.model_dump()),
            leakage=self.leakage,
            deconvolution=self.deconvolution,
            hematocrit_ratio=self.hematocrit_ratio,
        )


# ---------------------------------------------------------------------------
# ASL modality
# ---------------------------------------------------------------------------


class ASLAcquisitionYAML(BaseModel):
    """ASL acquisition parameters from YAML.

    These values describe how the data were acquired. The keys are fields of
    ``osipy.common.types.ASLAcquisitionParams``. Unknown keys are rejected.
    ``labeling_type`` holds the value of the ``LabelingType`` member (for
    example ``"pcasl"``).
    """

    model_config = {"extra": "forbid", "use_enum_values": True}

    labeling_type: LabelingType = Field(
        default=LabelingType.PCASL,
        validate_default=True,
        description="ASL labeling type",
    )
    pld: float | list[float] = Field(
        default=1800.0,
        description=(
            "ms, post-labeling delay: one value, or for multi_pld a list "
            "with one value per label-control pair"
        ),
    )
    labeling_duration: float = Field(
        default=1800.0, gt=0.0, description="ms, labeling duration (pCASL, CASL)"
    )
    bolus_duration: float | None = Field(
        default=None,
        gt=0.0,
        description="ms, bolus duration TI1 (pulsed labeling); 700 ms if omitted",
        examples=[700.0],
    )
    label_control_order: Literal["label_first", "control_first"] = Field(
        default="label_first",
        description="order of the volumes in the interleaved ASL data",
    )

    @field_validator("pld")
    @classmethod
    def validate_pld(cls, v: float | list[float]) -> float | list[float]:
        """Validate that each PLD is finite and above 0, and a list is not empty."""
        values = v if isinstance(v, list) else [v]
        if not values:
            msg = "pld must be one value or a list with one or more values"
            raise ValueError(msg)
        for value in values:
            if not math.isfinite(value) or value <= 0:
                msg = f"pld values must be finite and above 0, got {value}"
                raise ValueError(msg)
        return v


class ASLPipelineYAML(_PipelineYAML):
    """ASL pipeline settings from YAML.

    ``acquisition`` holds the values that the acquisition fixes. The other
    blocks select a method and its options. Unknown keys are rejected.
    """

    description = (
        "ASL      - Arterial Spin Labeling (CBF quantification, no contrast agent)"
    )
    run = staticmethod(runner._run_asl)

    acquisition: ASLAcquisitionYAML = ASLAcquisitionYAML()
    m0: MethodConfig = M0_CALIBRATIONS.choice(
        default="single",
        description="M0 calibration method + parameters",
    )
    difference: MethodConfig = DIFFERENCE_METHODS.choice(
        default="pairwise",
        description="label-control subtraction method",
    )
    quantification: MethodConfig = QUANTIFICATION_METHODS.choice(
        default="single_pld",
        description="CBF quantification method + assumed constants",
    )

    @override
    def to_pipeline_config(self) -> ASLPipelineConfig:
        return ASLPipelineConfig(
            acquisition_params=ASLAcquisitionParams(**self.acquisition.model_dump()),
            m0=self.m0,
            difference=self.difference,
            quantification=self.quantification,
        )


# ---------------------------------------------------------------------------
# IVIM modality
# ---------------------------------------------------------------------------


class IVIMPipelineYAML(_PipelineYAML):
    """IVIM pipeline settings from YAML.

    The blocks ``model`` and ``fitting`` select a method and its options. The
    b-values come from the data (see ``data.b_values``). Unknown keys are
    rejected.
    """

    description = "IVIM     - Intravoxel Incoherent Motion (bi-exponential DWI fitting)"
    run = staticmethod(runner._run_ivim)

    model: MethodConfig = IVIM_MODELS.choice(
        default="biexponential",
        description="IVIM signal model + parameters",
    )
    fitting: MethodConfig = IVIM_FITTING_METHODS.choice(
        default="segmented",
        description="fitting method + parameters",
    )
    normalize_signal: bool = Field(
        default=True, description="normalize to S(b=0) before fitting"
    )

    @override
    def to_pipeline_config(self) -> IVIMPipelineConfig:
        return IVIMPipelineConfig(
            model=self.model,
            fitting=self.fitting,
            normalize_signal=self.normalize_signal,
        )


# ---------------------------------------------------------------------------
# Top-level configuration
# ---------------------------------------------------------------------------


_MODALITY_PIPELINE_MODELS: dict[str, type[_PipelineYAML]] = {
    "dce": DCEPipelineYAML,
    "dsc": DSCPipelineYAML,
    "asl": ASLPipelineYAML,
    "ivim": IVIMPipelineYAML,
}


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration from YAML."""

    model_config = {"extra": "forbid"}

    modality: str
    pipeline: dict[str, Any] = {}
    data: DataConfig = DataConfig()
    output: OutputConfig = OutputConfig()
    backend: BackendConfig = BackendConfig()
    logging: LoggingConfig = LoggingConfig()

    @field_validator("modality")
    @classmethod
    def validate_modality(cls, v: str) -> str:
        """Validate modality name."""
        valid = list(_MODALITY_PIPELINE_MODELS.keys())
        if v not in valid:
            msg = f"Invalid modality '{v}'. Valid: {valid}"
            raise ValueError(msg)
        return v

    def get_modality_config(self) -> _PipelineYAML:
        """Get validated modality-specific pipeline config.

        Returns
        -------
        _PipelineYAML
            Validated modality-specific pipeline configuration.
        """
        model_cls = _MODALITY_PIPELINE_MODELS[self.modality]
        return model_cls(**self.pipeline)


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML pipeline configuration file.

    Parameters
    ----------
    path : str or Path
        Path to the YAML configuration file.

    Returns
    -------
    PipelineConfig
        Validated pipeline configuration.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    pydantic.ValidationError
        If the config fails validation.
    """
    config_path = Path(path)
    if not config_path.exists():
        msg = f"Config file not found: {config_path}"
        raise FileNotFoundError(msg)

    # Read bytes so we can detect/strip a UTF-16 BOM or embedded null bytes
    # from configs written on Windows with older osipy versions (those
    # wrote files using the platform default encoding rather than UTF-8).
    raw_bytes = config_path.read_bytes()
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw_bytes[:1024]:
        msg = (
            f"Config file {config_path} is not valid UTF-8 "
            "(detected UTF-16 BOM or embedded null bytes). This is a known "
            "Windows issue with configs generated by older osipy versions. "
            "Regenerate the file with `osipy --help-me-pls` or re-encode it: "
            "`python -c 'import pathlib, sys; p=pathlib.Path(sys.argv[1]); "
            'p.write_text(p.read_text(encoding="utf-16"), encoding="utf-8")\' '
            f"{config_path}`"
        )
        raise ValueError(msg)

    raw = yaml.safe_load(raw_bytes.decode("utf-8"))

    if not isinstance(raw, dict):
        msg = f"Config file must contain a YAML mapping, got {type(raw).__name__}"
        raise ValueError(msg)

    config = PipelineConfig(**raw)
    # Eagerly validate the modality-specific pipeline config
    config.get_modality_config()
    return config


# ---------------------------------------------------------------------------
# dump_defaults: generate commented templates from pydantic model metadata
# ---------------------------------------------------------------------------


#: Strings that YAML reads as a boolean or as null when they are not quoted.
_YAML_RESERVED_WORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off"})


def _yaml_scalar(value: Any) -> str:
    """Render a Python scalar as a YAML-compatible inline string.

    ``dump_defaults`` and the wizard use this function.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Enum):
        return _yaml_scalar(value.value)
    if isinstance(value, str):
        # Quote strings that could be ambiguous YAML (e.g. "01", "yes").
        if (
            not value
            or value.isdigit()
            or value.startswith("0")
            or value.lower() in _YAML_RESERVED_WORDS
        ):
            return f'"{value}"'
        return value
    if isinstance(value, float):
        # 6 significant digits, unless the value then changes.
        text = f"{value:.6g}"
        if float(text) != value:
            text = repr(value)
        # YAML requires a decimal or exponent marker for floats.
        if "." not in text and "e" not in text and "E" not in text:
            text += ".0"
        return text
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_yaml_scalar(x) for x in value) + "]"
    return str(value)


def _literal_choices(field: Any) -> list[str] | None:
    """Return the allowed values of a ``Literal`` or ``Enum`` field, else None."""
    annotation = field.annotation
    if typing.get_origin(annotation) is Literal:
        return [str(a) for a in typing.get_args(annotation)]
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return [str(member.value) for member in annotation]
    return None


def _comment(choices: list[str] | None, description: str) -> str:
    """Compose an inline ``# ...`` comment from derived choices + description."""
    parts: list[str] = []
    if choices:
        parts.append(" | ".join(choices))
    if description and description not in parts:
        parts.append(description)
    # ASCII-only separator: generated templates must round-trip on Windows
    # (cp1252) as well as UTF-8.
    return "  # " + " - ".join(parts) if parts else ""


def _render_model_yaml(
    model: BaseModel,
    indent: int = 0,
    choices_override: dict[str, list[str]] | None = None,
) -> list[str]:
    """Recursively render a pydantic model instance as commented YAML lines.

    For each field on ``model``:

    * If the value is a nested ``BaseModel``, emit ``name:`` and recurse. For a
      field that selects a component, the allowed ``method`` values are
      the registry names at the time of the call. They are rendered as the
      inline comment on the ``method`` line of the recursed member.
    * ``Literal[...]`` fields render their allowed values as the comment.
    * If the default value is not ``None``, emit ``name: value  # comment``.
    * If the default is ``None``, emit a commented-out example line using
      the field's ``examples=[...]`` metadata, or, for complex dict fields,
      use the multi-line block in ``json_schema_extra["yaml_example"]``.

    ``indent`` is the number of leading spaces. ``choices_override`` gives
    inline-comment choices for specific fields of ``model``: it carries the
    registry names of a selection down onto the ``method`` line of the
    selected config. The returned lines have no trailing newlines.
    """
    pad = " " * indent
    overrides = choices_override or {}
    lines: list[str] = []
    for name, field in type(model).model_fields.items():
        description = (field.description or "").strip()
        extra = field.json_schema_extra or {}
        value = getattr(model, name)

        # Nested pydantic model: recurse, carrying the registry names of a
        # selection onto its ``method`` line.
        if isinstance(value, BaseModel):
            lines.append(f"{pad}{name}:")
            # The allowed ``method`` values are the registry names at the time
            # of the call, thus the comment is not hand-maintained.
            field_choice = registry_choice_of(field)
            names = field_choice.registry.names() if field_choice else None
            sub_override = {METHOD_KEY: names} if names else None
            lines.extend(
                _render_model_yaml(
                    value, indent=indent + 2, choices_override=sub_override
                )
            )
            continue

        choices = overrides.get(name) or _literal_choices(field)

        # Commented-out optional field with a multi-line example block.
        if value is None and isinstance(extra, dict) and "yaml_example" in extra:
            header = f"{pad}# {name}:{_comment(choices, description)}"
            lines.append(header)
            for sub in str(extra["yaml_example"]).splitlines():
                lines.append(f"{pad}#   {sub}" if sub else f"{pad}#")
            continue

        # Commented-out optional field with a single example value.
        if value is None:
            example = None
            examples = getattr(field, "examples", None)
            if examples:
                example = examples[0]
            rendered_example = (
                _yaml_scalar(example) if example is not None else "<value>"
            )
            line = f"{pad}# {name}: {rendered_example}{_comment(choices, description)}"
            lines.append(line)
            continue

        # Normal field with a default value.
        line = f"{pad}{name}: {_yaml_scalar(value)}{_comment(choices, description)}"
        lines.append(line)

    return lines


def dump_defaults(modality: str) -> str:
    """Generate a commented YAML template for the given modality.

    The template is generated by introspecting the pydantic models used to
    validate each section. A field that is added to a model (with
    ``Field(description=..., examples=[...])``) shows
    in the rendered output with a matching inline comment.

    Parameters
    ----------
    modality : str
        Modality name: ``'dce'``, ``'dsc'``, ``'asl'``, or ``'ivim'``.

    Returns
    -------
    str
        Commented YAML template string (ends with a trailing newline).

    Raises
    ------
    ValueError
        If modality is not recognized.
    """
    modality = modality.lower()
    if modality not in _MODALITY_PIPELINE_MODELS:
        valid = sorted(_MODALITY_PIPELINE_MODELS.keys())
        msg = f"Unknown modality '{modality}'. Valid: {valid}"
        raise ValueError(msg)
    return _config_yaml(PipelineConfig(modality=modality))


def _config_yaml(config: PipelineConfig) -> str:
    """Render a config as commented YAML (``dump_defaults`` and the wizard).

    The ``pipeline`` block is validated first.
    """
    lines = [f"modality: {config.modality}", "pipeline:"]
    lines.extend(_render_model_yaml(config.get_modality_config(), indent=2))
    for name in ("data", "output", "backend", "logging"):
        lines.append(f"{name}:")
        lines.extend(_render_model_yaml(getattr(config, name), indent=2))
    return "\n".join(lines) + "\n"
