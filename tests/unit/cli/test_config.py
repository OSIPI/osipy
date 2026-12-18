"""Unit tests for osipy CLI configuration and parser."""

from __future__ import annotations

import logging
import textwrap
from typing import TYPE_CHECKING

import pytest
import yaml
from pydantic import ValidationError

if TYPE_CHECKING:
    from pathlib import Path

from osipy.cli.config import (
    ASLPipelineYAML,
    BackendConfig,
    DataConfig,
    DCEFittingYAML,
    DCEPipelineYAML,
    DSCPipelineYAML,
    IVIMPipelineYAML,
    LoggingConfig,
    OutputConfig,
    PipelineConfig,
    dump_defaults,
    load_config,
)
from osipy.cli.main import _get_version, create_parser
from osipy.ivim import BayesianFittingConfig, FullFittingConfig, SegmentedFittingConfig

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_config(tmp_path: Path):
    """Create a helper to write YAML configs to temp files."""

    def _write(content: str) -> Path:
        p = tmp_path / "config.yaml"
        p.write_text(textwrap.dedent(content))
        return p

    return _write


@pytest.fixture
def captured(monkeypatch) -> dict[str, object]:
    """Replace ``fit_model`` of the DCE pipeline. Return the kwargs of its call."""
    import numpy as np

    from osipy.pipeline import dce_pipeline

    kwargs_seen: dict[str, object] = {}

    def _fake_fit_model(**kwargs):
        kwargs_seen.update(kwargs)

        class _Result:
            def __init__(self) -> None:
                self.parameter_maps: dict = {}
                self.quality_mask = np.ones((2, 2, 2), dtype=bool)

        return _Result()

    monkeypatch.setattr(dce_pipeline, "fit_model", _fake_fit_model)
    return kwargs_seen


# ---------------------------------------------------------------------------
# TestLoadConfig
# ---------------------------------------------------------------------------


class TestLoadConfig:
    """Tests for load_config() YAML parsing and validation."""

    def test_load_minimal_dce_config(self, tmp_config) -> None:
        """Minimal valid DCE config requires only modality."""
        path = tmp_config("modality: dce\n")
        config = load_config(path)
        assert config.modality == "dce"

    def test_load_full_dce_config(self, tmp_config) -> None:
        """Full DCE config with all fields loads correctly."""
        path = tmp_config("""\
            modality: dce
            pipeline:
              model:
                method: extended_tofts
              t1_mapping:
                method: vfa
                fit_method: linear
              concentration:
                method: spgr
              aif:
                method: population
                model:
                  method: parker
              acquisition:
                tr: 5.0
                flip_angles: [2, 5, 10, 15]
                baseline_frames: 5
                relaxivity: 4.5
                t1_assumed: 1400.0
            data:
              format: nifti
              mask: mask.nii.gz
            output:
              format: nifti
            backend:
              force_cpu: true
            logging:
              level: DEBUG
        """)
        config = load_config(path)
        assert config.modality == "dce"
        assert config.data.mask == "mask.nii.gz"
        assert config.backend.force_cpu is True
        assert config.logging.level == "DEBUG"

    def test_load_dce_nested_method_configs_round_trip(self, tmp_config) -> None:
        """Nested DCE selection-point configs round-trip through load_config."""
        path = tmp_config("""\
            modality: dce
            pipeline:
              model:
                method: tofts
              t1_mapping:
                method: vfa
                fit_method: nonlinear
                fitter:
                  method: lm
                  max_iterations: 30
              concentration:
                method: linear
              aif:
                method: population
                model:
                  method: georgiou
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.model.method == "tofts"
        assert mc.t1_mapping.method == "vfa"
        assert mc.t1_mapping.fit_method == "nonlinear"
        assert mc.t1_mapping.fitter.max_iterations == 30
        assert mc.concentration.method == "linear"
        assert mc.aif.method == "population"
        assert mc.aif.model.method == "georgiou"

    def test_load_dsc_config(self, tmp_config) -> None:
        """Valid DSC config loads successfully."""
        path = tmp_config("""\
            modality: dsc
            pipeline:
              acquisition:
                te: 25.0
              leakage:
                method: none
              deconvolution:
                method: cSVD
                threshold: 0.1
        """)
        config = load_config(path)
        assert config.modality == "dsc"
        mc = config.get_modality_config()
        assert isinstance(mc, DSCPipelineYAML)
        assert mc.acquisition.te == 25.0
        assert mc.acquisition.baseline_frames == 10
        assert mc.leakage.method == "none"
        assert mc.deconvolution.method == "cSVD"
        assert mc.deconvolution.threshold == 0.1

    @pytest.mark.parametrize(
        "pipeline",
        [
            "te: 25.0",
            "deconvolution_method: oSVD",
            "apply_leakage_correction: false",
            "acquisition:\n                echo_time: 25.0",
        ],
    )
    def test_dsc_config_rejects_unknown_keys(self, tmp_config, pipeline) -> None:
        """A key of the old flat shape, or a typo, fails validation."""
        path = tmp_config(f"""\
            modality: dsc
            pipeline:
              {pipeline}
        """)
        with pytest.raises(ValidationError):
            load_config(path)

    def test_load_asl_nested_multi_pld_config(self, tmp_config) -> None:
        """Nested ASL config (acquisition, M0 options, multi-PLD) loads via load_config."""
        path = tmp_config("""\
            modality: asl
            pipeline:
              acquisition:
                labeling_type: pcasl
                pld: [500.0, 1000.0, 1500.0, 2000.0, 2500.0]
                labeling_duration: 1500.0
              m0:
                method: reference_region
                reference_region: white_matter
                tr_m0: 5000.0
              difference:
                method: mean
              quantification:
                method: multi_pld
                partition_coefficient: 0.95
                fitter:
                  method: lm
                  max_iterations: 200
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.acquisition.pld == [500.0, 1000.0, 1500.0, 2000.0, 2500.0]
        assert mc.acquisition.labeling_duration == 1500.0
        assert mc.m0.method == "reference_region"
        assert mc.m0.reference_region == "white_matter"
        assert mc.m0.tr_m0 == 5000.0
        assert mc.difference.method == "mean"
        assert mc.quantification.method == "multi_pld"
        assert mc.quantification.partition_coefficient == 0.95
        assert mc.quantification.fitter.method == "lm"
        assert mc.quantification.fitter.max_iterations == 200

    def test_load_ivim_nested_method_configs_round_trip(self, tmp_config) -> None:
        """Nested IVIM selection-point configs round-trip through load_config.

        Selecting bayesian surfaces its prior options, the simplified model is
        selectable with its own b_threshold, and per-method/shared options all
        round-trip.
        """
        path = tmp_config("""\
            modality: ivim
            pipeline:
              fitting:
                method: bayesian
                b_threshold: 150.0
                prior_scale: 2.0
                compute_uncertainty: false
                fitter:
                  max_iterations: 800
                initial_guess:
                  D: 0.9e-3
                  f: 0.12
              model:
                method: simplified
                b_threshold: 180.0
              normalize_signal: false
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.fitting.method == "bayesian"
        assert mc.fitting.b_threshold == 150.0
        assert mc.fitting.prior_scale == 2.0
        assert mc.fitting.compute_uncertainty is False
        assert mc.fitting.fitter.method == "lm"
        assert mc.fitting.fitter.max_iterations == 800
        assert mc.fitting.initial_guess == {"D": 0.9e-3, "f": 0.12}
        assert mc.model.method == "simplified"
        assert mc.model.b_threshold == 180.0
        assert mc.model.b_threshold == 180.0
        assert mc.normalize_signal is False

    def test_load_nonexistent_file(self) -> None:
        """Missing config file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_load_invalid_yaml(self, tmp_config) -> None:
        """Invalid YAML syntax raises an error."""
        path = tmp_config("modality: [invalid yaml\n")
        with pytest.raises(yaml.YAMLError):
            load_config(path)

    def test_load_empty_config(self, tmp_config) -> None:
        """Empty YAML file raises an error (not a mapping)."""
        path = tmp_config("")
        with pytest.raises((ValueError, ValidationError)):
            load_config(path)


# ---------------------------------------------------------------------------
# TestPipelineConfig
# ---------------------------------------------------------------------------


class TestPipelineConfig:
    """Tests for PipelineConfig validation."""

    def test_invalid_modality(self) -> None:
        """Unknown modality raises ValidationError."""
        with pytest.raises(ValidationError, match="Invalid modality"):
            PipelineConfig(modality="xxx")

    def test_default_sections(self) -> None:
        """Default sub-configs are created when not provided."""
        config = PipelineConfig(modality="dce")
        assert isinstance(config.data, DataConfig)
        assert isinstance(config.output, OutputConfig)
        assert isinstance(config.backend, BackendConfig)
        assert isinstance(config.logging, LoggingConfig)

    @pytest.mark.parametrize(
        "modality,cls",
        [
            ("dce", DCEPipelineYAML),
            ("dsc", DSCPipelineYAML),
            ("asl", ASLPipelineYAML),
            ("ivim", IVIMPipelineYAML),
        ],
    )
    def test_get_modality_config(self, modality: str, cls: type) -> None:
        """get_modality_config returns the correct class for each modality."""
        config = PipelineConfig(modality=modality)
        mc = config.get_modality_config()
        assert isinstance(mc, cls)


# ---------------------------------------------------------------------------
# TestDCEPipelineYAML
# ---------------------------------------------------------------------------


class TestDCEPipelineYAML:
    """Tests for DCE pipeline config validation."""

    def test_defaults(self) -> None:
        """Default DCE config values match expected (nested registry configs)."""
        cfg = DCEPipelineYAML()
        assert cfg.model.method == "extended_tofts"
        assert cfg.t1_mapping.method == "vfa"
        assert cfg.t1_mapping.fit_method == "linear"
        assert cfg.t1_mapping.fitter.method == "lm"
        assert cfg.concentration.method == "spgr"
        assert cfg.aif.method == "population"
        assert cfg.aif.model.method == "parker"

    def test_block_names(self) -> None:
        """The DCE blocks are the approved ones, in this order."""
        assert list(DCEPipelineYAML.model_fields) == [
            "acquisition",
            "t1_mapping",
            "concentration",
            "aif",
            "model",
            "fitting",
        ]

    def test_valid_models(self) -> None:
        """All registered DCE model names are accepted (nested config)."""
        from osipy.dce import DCE_MODELS

        for name in DCE_MODELS.names():
            cfg = DCEPipelineYAML(model={"method": name})
            assert cfg.model.method == name

    def test_vfa_fit_method_surfaces_and_validates(self) -> None:
        """Selecting VFA exposes its fit_method option; cross-method keys rejected."""
        cfg = DCEPipelineYAML(t1_mapping={"method": "vfa", "fit_method": "nonlinear"})
        assert cfg.t1_mapping.method == "vfa"
        assert cfg.t1_mapping.fit_method == "nonlinear"
        # Look-Locker has no fit_method option (extra=forbid).
        with pytest.raises(ValidationError):
            DCEPipelineYAML(
                t1_mapping={"method": "look_locker", "fit_method": "linear"}
            )

    def test_t1_mapping_nested_fitter(self) -> None:
        """Each T1 mapping method has a nested fitter block with its default."""
        vfa = DCEPipelineYAML(t1_mapping={"method": "vfa"})
        assert vfa.t1_mapping.fitter.tolerance == 1e-6
        look_locker = DCEPipelineYAML(t1_mapping={"method": "look_locker"})
        assert look_locker.t1_mapping.fitter.tolerance == 1e-8
        changed = DCEPipelineYAML(
            t1_mapping={
                "method": "look_locker",
                "fitter": {"method": "lm", "tolerance": 1e-4},
            }
        )
        assert changed.t1_mapping.fitter.tolerance == 1e-4

    def test_concentration_method_selectable(self) -> None:
        """Both spgr and linear concentration models are selectable."""
        for name in ("spgr", "linear"):
            cfg = DCEPipelineYAML(concentration={"method": name})
            assert cfg.concentration.method == name

    def test_population_aif_selectable(self) -> None:
        """All registered population AIFs are selectable via the nested config."""
        from osipy.common.aif import POPULATION_AIFS

        for name in POPULATION_AIFS.names():
            cfg = DCEPipelineYAML(
                aif={"method": "population", "model": {"method": name}}
            )
            assert cfg.aif.model.method == name

    def test_aif_sources_selectable(self) -> None:
        """Each AIF source is selectable. The detector options are nested."""
        from osipy.common.aif import AIF_SOURCES

        for name in AIF_SOURCES.names():
            assert DCEPipelineYAML(aif={"method": name}).aif.method == name
        cfg = DCEPipelineYAML(
            aif={
                "method": "detected",
                "detector": {"method": "multi_criteria", "cluster_size": 5},
            }
        )
        assert cfg.aif.detector.cluster_size == 5

    def test_acquisition_defaults(self) -> None:
        """Acquisition sub-model has correct defaults."""
        cfg = DCEPipelineYAML()
        assert cfg.acquisition.baseline_frames == 5
        assert cfg.acquisition.relaxivity == 4.5
        assert cfg.acquisition.tr is None
        assert cfg.acquisition.flip_angles is None
        assert cfg.acquisition.t1_assumed is None

    def test_pipeline_config_rules_apply(self) -> None:
        """A config that the pipeline config rejects fails when it is loaded."""
        with pytest.raises(ValidationError, match="initial_guess"):
            DCEPipelineYAML(fitting={"initial_guess": {"Kep": 0.1}})
        with pytest.raises(ValidationError, match="te"):
            DSCPipelineYAML(acquisition={"te": float("inf")})


# ---------------------------------------------------------------------------
# TestDSCPipelineYAML
# ---------------------------------------------------------------------------


class TestDSCPipelineYAML:
    """Tests for DSC pipeline config validation."""

    def test_defaults(self) -> None:
        """Default DSC config values match expected."""
        cfg = DSCPipelineYAML()
        assert cfg.acquisition.te == 30.0
        assert cfg.acquisition.baseline_frames == 10
        assert cfg.deconvolution.method == "oSVD"
        assert cfg.deconvolution.oscillation_index == 0.035
        assert cfg.deconvolution.default_threshold == 0.2
        assert cfg.leakage.method == "bsw"
        assert cfg.leakage.use_t1_correction is True
        assert cfg.leakage.use_t2_correction is True
        assert cfg.leakage.fitting_range is None
        assert cfg.hematocrit_ratio == 0.73

    def test_defaults_match_the_pipeline_config(self) -> None:
        """The YAML defaults are the defaults of ``DSCPipelineConfig``."""
        from osipy.pipeline import DSCPipelineConfig

        yaml_cfg = DSCPipelineYAML()
        pipeline_cfg = DSCPipelineConfig()
        assert pipeline_cfg.acquisition_params is not None
        assert yaml_cfg.acquisition.te == pipeline_cfg.acquisition_params.te
        assert (
            yaml_cfg.acquisition.baseline_frames
            == pipeline_cfg.acquisition_params.baseline_frames
        )
        assert yaml_cfg.leakage == pipeline_cfg.leakage
        assert yaml_cfg.deconvolution == pipeline_cfg.deconvolution
        assert yaml_cfg.hematocrit_ratio == pipeline_cfg.hematocrit_ratio

    def test_selection_accepts_a_bare_name(self) -> None:
        cfg = DSCPipelineYAML(leakage="none", deconvolution="tikhonov")
        assert cfg.leakage.method == "none"
        assert cfg.deconvolution.method == "tikhonov"
        assert list(type(cfg.deconvolution).model_fields) == ["method"]

    def test_leakage_options_surface_and_validate(self) -> None:
        cfg = DSCPipelineYAML(leakage={"method": "bsw", "fitting_range": [10, 50]})
        assert cfg.leakage.fitting_range == (10, 50)
        with pytest.raises(ValidationError):
            DSCPipelineYAML(leakage={"method": "none", "use_t1_correction": False})
        with pytest.raises(ValidationError):
            DSCPipelineYAML(leakage={"method": "bidirectional"})

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"baseline_frames": 10},
            {"acquisition": {"te": 0.0}},
            {"acquisition": {"baseline_frames": 0}},
            {"acquisition": {"tr": 1500.0}},
            {"hematocrit_ratio": 0.0},
        ],
        ids=str,
    )
    def test_invalid_keys_and_values_are_rejected(self, kwargs) -> None:
        with pytest.raises(ValidationError):
            DSCPipelineYAML(**kwargs)

    def test_valid_deconvolution_methods(self) -> None:
        """All registered deconvolution methods are accepted (nested config)."""
        from osipy.dsc import DECONVOLUTION_METHODS

        assert DECONVOLUTION_METHODS.names() == ["cSVD", "oSVD", "sSVD", "tikhonov"]
        for name in DECONVOLUTION_METHODS.names():
            cfg = DSCPipelineYAML(deconvolution={"method": name})
            assert cfg.deconvolution.method == name
            assert cfg.deconvolution == DECONVOLUTION_METHODS.to_config(name)

    def test_method_params_surface_and_validate(self) -> None:
        """Selecting a method exposes its params; unknown keys are rejected."""
        cfg = DSCPipelineYAML(deconvolution={"method": "cSVD", "threshold": 0.35})
        assert cfg.deconvolution.method == "cSVD"
        assert cfg.deconvolution.threshold == 0.35
        # An option from a different method must not be accepted (extra=forbid).
        with pytest.raises(ValidationError):
            DSCPipelineYAML(deconvolution={"method": "cSVD", "oscillation_index": 0.05})


# ---------------------------------------------------------------------------
# TestASLPipelineYAML
# ---------------------------------------------------------------------------


class TestASLPipelineYAML:
    """Tests for ASL pipeline config validation."""

    def test_defaults(self) -> None:
        """Default ASL config values match expected (nested registry configs)."""
        cfg = ASLPipelineYAML()
        assert cfg.acquisition.labeling_type == "pcasl"
        assert cfg.acquisition.pld == 1800.0
        assert cfg.acquisition.labeling_duration == 1800.0
        assert cfg.acquisition.bolus_duration is None
        assert cfg.acquisition.label_control_order == "label_first"
        assert cfg.m0.method == "single"
        assert cfg.m0.t1_tissue == 1330.0
        assert cfg.m0.tr_m0 == 6000.0
        assert cfg.difference.method == "pairwise"
        assert cfg.quantification.method == "single_pld"
        assert cfg.quantification.t1_blood == 1650.0
        assert cfg.quantification.labeling_efficiency == 0.85
        assert cfg.quantification.partition_coefficient == 0.9

    def test_acquisition_fields_are_the_acquisition_params_fields(self) -> None:
        """Each YAML acquisition key is a field of ASLAcquisitionParams."""
        from dataclasses import fields

        from osipy.asl import ASLAcquisitionParams
        from osipy.cli.config import ASLAcquisitionYAML

        params_fields = {f.name for f in fields(ASLAcquisitionParams)}
        assert set(ASLAcquisitionYAML.model_fields) <= params_fields
        defaults = ASLAcquisitionParams(**ASLAcquisitionYAML().model_dump())
        assert defaults == ASLAcquisitionParams()

    @pytest.mark.parametrize(
        "config",
        [
            # Invalid timing.
            {"acquisition": {"pld": [500.0, -1.0]}},
            {"acquisition": {"bolus_duration": 0.0}},
        ],
        ids=str,
    )
    def test_invalid_config_is_rejected(self, config) -> None:
        with pytest.raises(ValidationError):
            ASLPipelineYAML(**config)

    def test_valid_labeling_types(self) -> None:
        """Each labeling type that the method has an equation for is accepted."""
        from osipy.asl import QUANTIFICATION_METHODS

        supported = QUANTIFICATION_METHODS.component_class("single_pld").labeling_types
        assert supported
        for member in supported:
            cfg = ASLPipelineYAML(acquisition={"labeling_type": member.value})
            assert cfg.acquisition.labeling_type == member.value

    def test_pld_scalar_or_list(self) -> None:
        assert ASLPipelineYAML(acquisition={"pld": 2000}).acquisition.pld == 2000.0
        cfg = ASLPipelineYAML(
            acquisition={"pld": [500, 1000, 1500]},
            quantification={"method": "multi_pld"},
        )
        assert cfg.acquisition.pld == [500.0, 1000.0, 1500.0]

    def test_valid_m0_methods(self) -> None:
        """All registered M0 calibration methods are accepted (nested config)."""
        from osipy.asl import M0_CALIBRATIONS

        for name in M0_CALIBRATIONS.names():
            cfg = ASLPipelineYAML(m0={"method": name})
            assert cfg.m0.method == name
            assert type(cfg.m0) is M0_CALIBRATIONS.config_class(name)

    def test_m0_params_surface_and_validate(self) -> None:
        """Selecting an M0 method exposes its options; cross-method keys rejected."""
        cfg = ASLPipelineYAML(
            m0={
                "method": "reference_region",
                "reference_region": "white_matter",
                "tr_m0": 4000.0,
            }
        )
        assert cfg.m0.method == "reference_region"
        assert cfg.m0.reference_region == "white_matter"
        assert cfg.m0.tr_m0 == 4000.0
        # 'single' has no reference_region option (extra=forbid).
        with pytest.raises(ValidationError):
            ASLPipelineYAML(m0={"method": "single", "reference_region": "csf"})

    @pytest.mark.parametrize("method", ["single", "voxelwise", "reference_region"])
    @pytest.mark.parametrize(
        ("option", "value"), [("te_m0", 20.0), ("t2_star_tissue", 50.0)]
    )
    def test_removed_m0_t2_star_options_are_rejected(
        self, method: str, option: str, value: float
    ) -> None:
        """The options of the removed T2* correction of M0 are unknown keys."""
        with pytest.raises(ValidationError, match=option):
            ASLPipelineYAML(m0={"method": method, option: value})

    def test_valid_difference_methods(self) -> None:
        """All registered difference methods are selectable via the nested config."""
        from osipy.asl import DIFFERENCE_METHODS

        for name in DIFFERENCE_METHODS.names():
            cfg = ASLPipelineYAML(difference={"method": name})
            assert cfg.difference.method == name

    def test_quantification_methods_selectable(self) -> None:
        """Each registered quantification method is selectable by its name."""
        from osipy.asl import QUANTIFICATION_METHODS

        assert QUANTIFICATION_METHODS.names() == ["multi_pld", "single_pld"]
        for name in QUANTIFICATION_METHODS.names():
            multi = QUANTIFICATION_METHODS.component_class(name).multi_pld
            cfg = ASLPipelineYAML(
                acquisition={"pld": [500.0, 1500.0] if multi else 1800.0},
                quantification={"method": name},
            )
            assert cfg.quantification.method == name
            assert type(cfg.quantification) is QUANTIFICATION_METHODS.config_class(name)

        cfg_multi = ASLPipelineYAML(
            acquisition={"pld": [500.0, 1500.0]},
            quantification={
                "method": "multi_pld",
                "t1_tissue": 1200.0,
                "fitter": {"method": "lm", "tolerance": 1e-9},
            },
        )
        assert cfg_multi.quantification.t1_tissue == 1200.0
        assert cfg_multi.quantification.fitter.tolerance == 1e-9


# ---------------------------------------------------------------------------
# TestIVIMPipelineYAML
# ---------------------------------------------------------------------------


class TestIVIMPipelineYAML:
    """Tests for IVIM pipeline config validation (registry-driven unions)."""

    def test_defaults(self) -> None:
        """Default IVIM config uses segmented fitting + biexponential model."""
        cfg = IVIMPipelineYAML()
        assert cfg.fitting.method == "segmented"
        assert cfg.fitting.b_threshold == 200.0
        assert cfg.fitting.fitter.method == "lm"
        assert cfg.fitting.fitter.max_iterations == 500
        assert cfg.fitting.fitter.tolerance == 1e-6
        assert cfg.fitting.fitter.r2_threshold == 0.5
        assert cfg.model.method == "biexponential"
        assert cfg.normalize_signal is True

    @pytest.mark.parametrize("option", ["bounds", "initial_guess"])
    def test_unknown_parameter_name_rejected(self, option: str) -> None:
        """A key that is not a parameter of the model raises ValidationError."""
        value = [0.002, 0.1] if option == "bounds" else 0.01
        with pytest.raises(ValidationError, match=r"D_star.*Valid: S0, D, D\*, f"):
            IVIMPipelineYAML(fitting={option: {"D_star": value}})
        # ``D*`` is a parameter of the bi-exponential model only.
        IVIMPipelineYAML(fitting={option: {"D*": value}})
        with pytest.raises(ValidationError, match="Valid: S0, D, f"):
            IVIMPipelineYAML(
                model={"method": "simplified"}, fitting={option: {"D*": value}}
            )

    def test_valid_fitting_methods(self) -> None:
        """All registered fitting methods are accepted."""
        from osipy.ivim import IVIM_FITTING_METHODS

        for method in IVIM_FITTING_METHODS.names():
            cfg = IVIMPipelineYAML(fitting={"method": method})
            assert cfg.fitting.method == method

    def test_bayesian_surfaces_prior_scale(self) -> None:
        """Selecting bayesian surfaces prior_scale; segmented does not."""
        cfg = IVIMPipelineYAML(fitting={"method": "bayesian", "prior_scale": 2.5})
        assert cfg.fitting.method == "bayesian"
        assert cfg.fitting.prior_scale == 2.5
        # prior_scale is a bayesian-only option — segmented must reject it.
        with pytest.raises(ValidationError):
            IVIMPipelineYAML(fitting={"method": "segmented", "prior_scale": 2.5})

    def test_valid_signal_models(self) -> None:
        """Both registered signal models are selectable."""
        from osipy.ivim import IVIM_MODELS

        for name in IVIM_MODELS.names():
            cfg = IVIMPipelineYAML(model={"method": name})
            assert cfg.model.method == name

    def test_simplified_model_surfaces_b_threshold(self) -> None:
        """The simplified model exposes its own b_threshold; biexp rejects it."""
        cfg = IVIMPipelineYAML(model={"method": "simplified", "b_threshold": 175.0})
        assert cfg.model.method == "simplified"
        assert cfg.model.b_threshold == 175.0
        with pytest.raises(ValidationError):
            IVIMPipelineYAML(model={"method": "biexponential", "b_threshold": 175.0})


# ---------------------------------------------------------------------------
# TestDCEFittingYAML
# ---------------------------------------------------------------------------


class TestDCEFittingYAML:
    """Tests for the DCE fitting block."""

    def test_defaults(self) -> None:
        """Default DCE fitting values match expected."""
        cfg = DCEFittingYAML()
        assert cfg.fitter.method == "lm"
        assert cfg.fitter.max_iterations == 100
        assert cfg.fitter.tolerance == 1e-6
        assert cfg.fitter.r2_threshold == 0.5
        assert cfg.fit_delay is False
        assert cfg.bounds is None
        assert cfg.initial_guess is None

    def test_bare_fitter_name_gives_default_config(self) -> None:
        """A bare name selects the fitter with its default options."""
        assert DCEFittingYAML(fitter="lm") == DCEFittingYAML()
        assert DCEFittingYAML(fitter="bayesian").fitter.method == "bayesian"
        with pytest.raises(ValidationError, match="Valid: bayesian, lm"):
            DCEFittingYAML(fitter="nonexistent_fitter")

    def test_valid_fitters(self) -> None:
        """The DCE-supported fitters are accepted."""
        for name in ("lm", "bayesian"):
            cfg = DCEFittingYAML(fitter={"method": name})
            assert cfg.fitter.method == name

    @pytest.mark.parametrize("name", ["oSVD", "cSVD", "sSVD", "tikhonov"])
    def test_deconvolution_methods_are_not_dce_fitters(self, name: str) -> None:
        """A DSC deconvolution method is rejected as the DCE fitter."""
        with pytest.raises(ValidationError):
            DCEFittingYAML(fitter={"method": name})
        with pytest.raises(ValidationError):
            DCEPipelineYAML(fitting={"fitter": {"method": name}})
        with pytest.raises(ValidationError):
            DCEPipelineYAML(
                t1_mapping={"method": "look_locker", "fitter": {"method": name}}
            )

    def test_dump_defaults_lists_only_the_shared_fitters(self) -> None:
        """Each fitter line of the DCE template offers ``bayesian | lm`` only."""
        fitter_lines = [
            line
            for line in dump_defaults("dce").splitlines()
            if line.strip().startswith("method: lm")
        ]
        assert len(fitter_lines) == 2
        for line in fitter_lines:
            assert line.split("#")[1].strip() == "bayesian | lm"

    def test_fitter_options_are_per_fitter(self) -> None:
        """An option of one fitter is rejected for a different fitter."""
        cfg = DCEFittingYAML(fitter={"method": "bayesian", "n_samples": 50})
        assert cfg.fitter.n_samples == 50
        with pytest.raises(ValidationError):
            DCEFittingYAML(fitter={"method": "lm", "n_samples": 50})

    def test_bounds_validation_wrong_length(self) -> None:
        """Bounds with != 2 elements raises ValidationError."""
        with pytest.raises(ValidationError, match="must be"):
            DCEFittingYAML(bounds={"Ktrans": [0.0, 1.0, 2.0]})

    def test_bounds_validation_lower_gt_upper(self) -> None:
        """Lower bound > upper bound raises ValidationError."""
        with pytest.raises(ValidationError, match="Lower bound > upper bound"):
            DCEFittingYAML(bounds={"Ktrans": [5.0, 1.0]})

    def test_dce_yaml_with_fitting_section(self) -> None:
        """DCE YAML with explicit fitting section loads correctly."""
        cfg = DCEPipelineYAML(
            fitting={"fitter": {"method": "lm", "max_iterations": 200}}
        )
        assert cfg.fitting.fitter.method == "lm"
        assert cfg.fitting.fitter.max_iterations == 200
        assert cfg.fitting.fitter.tolerance == 1e-6  # default preserved

    def test_dce_config_from_yaml(self, tmp_config) -> None:
        """Full DCE config with fitting section loads from YAML."""
        path = tmp_config("""\
            modality: dce
            pipeline:
              model:
                method: tofts
              fitting:
                fitter:
                  method: lm
                  max_iterations: 200
                  tolerance: 1.0e-8
                  r2_threshold: 0.6
                bounds:
                  Ktrans: [0.0, 3.0]
                  ve: [0.01, 0.8]
                initial_guess:
                  Ktrans: 0.05
                  ve: 0.3
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.model.method == "tofts"
        assert mc.fitting.fitter.method == "lm"
        assert mc.fitting.fitter.max_iterations == 200
        assert mc.fitting.fitter.tolerance == 1e-8
        assert mc.fitting.fitter.r2_threshold == 0.6
        assert mc.fitting.bounds == {"Ktrans": [0.0, 3.0], "ve": [0.01, 0.8]}
        assert mc.fitting.initial_guess == {"Ktrans": 0.05, "ve": 0.3}


# ---------------------------------------------------------------------------
# TestIVIMFittingConfig
# ---------------------------------------------------------------------------


class TestIVIMFittingConfig:
    """Tests for the registry-driven IVIM fitting MethodConfig models."""

    def test_segmented_defaults(self) -> None:
        """Default segmented fitting config values match expected."""
        cfg = SegmentedFittingConfig()
        assert cfg.method == "segmented"
        assert cfg.fitter.max_iterations == 500
        assert cfg.fitter.tolerance == 1e-6
        assert cfg.b_threshold == 200.0
        assert cfg.bounds is None
        assert cfg.initial_guess is None

    def test_bounds_override(self) -> None:
        """IVIM bounds override parses correctly."""
        cfg = SegmentedFittingConfig(
            bounds={"D": [1e-4, 3e-3], "D*": [5e-3, 0.05], "f": [0.0, 0.5]}
        )
        assert cfg.bounds["D"] == (1e-4, 3e-3)
        assert cfg.bounds["f"] == (0.0, 0.5)

    def test_bounds_validation_wrong_length(self) -> None:
        """Bounds with != 2 elements raises ValidationError."""
        with pytest.raises(ValidationError, match="must be"):
            SegmentedFittingConfig(bounds={"D": [1e-4]})

    def test_bounds_validation_lower_gt_upper(self) -> None:
        """Lower bound > upper bound raises ValidationError."""
        with pytest.raises(ValidationError, match="Lower bound > upper bound"):
            SegmentedFittingConfig(bounds={"D": [3e-3, 1e-4]})

    def test_bayesian_defaults(self) -> None:
        """Bayesian fitting config has expected prior options."""
        cfg = BayesianFittingConfig()
        assert cfg.method == "bayesian"
        assert cfg.prior_scale == 1.5
        assert cfg.noise_std is None
        assert cfg.compute_uncertainty is True
        assert cfg.b_threshold == 200.0

    def test_bayesian_custom_priors(self) -> None:
        """Custom Bayesian parameters parse correctly."""
        cfg = BayesianFittingConfig(prior_scale=2.0, compute_uncertainty=False)
        assert cfg.prior_scale == 2.0
        assert cfg.compute_uncertainty is False
        assert cfg.noise_std is None  # default preserved

    def test_full_has_no_b_threshold(self) -> None:
        """The full strategy intentionally exposes no b_threshold option."""
        cfg = FullFittingConfig()
        assert cfg.method == "full"
        assert "b_threshold" not in cfg.model_fields

    def test_ivim_config_from_yaml(self, tmp_config) -> None:
        """Full IVIM config with bayesian fitting + simplified model loads."""
        path = tmp_config("""\
            modality: ivim
            pipeline:
              fitting:
                method: bayesian
                b_threshold: 150.0
                fitter:
                  method: lm
                  max_iterations: 1000
                  tolerance: 1.0e-8
                prior_scale: 2.0
                compute_uncertainty: false
                bounds:
                  D: [1.0e-4, 3.0e-3]
                  f: [0.0, 0.5]
                initial_guess:
                  D: 0.8e-3
                  f: 0.15
              model:
                method: simplified
                b_threshold: 180.0
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.fitting.method == "bayesian"
        assert mc.fitting.fitter.max_iterations == 1000
        assert mc.fitting.fitter.tolerance == 1e-8
        assert mc.fitting.bounds["D"] == (1e-4, 3e-3)
        assert mc.fitting.initial_guess["D"] == 0.8e-3
        assert mc.fitting.prior_scale == 2.0
        assert mc.fitting.compute_uncertainty is False
        assert mc.model.method == "simplified"
        assert mc.model.b_threshold == 180.0

    def test_fitting_section_optional(self, tmp_config) -> None:
        """IVIM config without explicit fitting section uses defaults."""
        path = tmp_config("""\
            modality: ivim
            pipeline:
              normalize_signal: true
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.fitting.method == "segmented"
        assert mc.fitting.fitter.max_iterations == 500
        assert mc.fitting.fitter.tolerance == 1e-6
        assert mc.fitting.bounds is None


# ---------------------------------------------------------------------------
# TestDumpDefaults
# ---------------------------------------------------------------------------


class TestDumpDefaults:
    """Tests for dump_defaults() template generation."""

    def test_dump_invalid(self) -> None:
        """Invalid modality raises ValueError."""
        with pytest.raises(ValueError, match="Unknown modality"):
            dump_defaults("invalid")

    def test_dump_defaults_are_valid(self, tmp_path: Path) -> None:
        """Round-trip: dump_defaults output can be loaded and validated."""
        for modality in ("dce", "dsc", "asl", "ivim"):
            template = dump_defaults(modality)
            # Templates must be ASCII so they round-trip on Windows (cp1252)
            # as well as UTF-8.
            template.encode("ascii")
            config_path = tmp_path / f"{modality}_config.yaml"
            config_path.write_text(template)
            config = load_config(config_path)
            assert config.modality == modality
            # Should not raise - validates pipeline section too
            config.get_modality_config()

    def test_dump_dce_includes_every_model_field(self) -> None:
        """Every pydantic field on DCEPipelineYAML (and nested) surfaces in the
        generated template. This guards against future fields silently missing
        from the template because the generator is introspection-driven.
        """
        template = dump_defaults("dce")
        for field in DCEPipelineYAML.model_fields:
            assert field in template, f"DCE template missing field '{field}'"
        for field in DCEFittingYAML.model_fields:
            assert field in template, f"DCE template missing fitting '{field}'"
        # The nested blocks and their options are in the template.
        for text in (
            "t1_mapping:",
            "fit_method: linear",
            "aif:",
            "method: population",
            "method: parker",
            "fitter:",
            "max_iterations: 100",
            "tolerance: 1e-06",
            "r2_threshold: 0.5",
        ):
            assert text in template, f"DCE template missing '{text}'"
        for removed in ("aif_source", "population_aif", "save_intermediate"):
            assert removed not in template

    def test_dump_default_bool_values_are_yaml_compatible(self) -> None:
        """Booleans must be rendered as YAML ``true``/``false``, not Python casing."""
        template = dump_defaults("dce")
        assert "fit_delay: false" in template
        assert "True" not in template and "False" not in template

    def test_dce_template_has_no_roi_block(self) -> None:
        """The ROI feature was removed in favor of `data.mask:` — guard
        against a regression that would reintroduce the redundant option."""
        template = dump_defaults("dce")
        assert "roi:" not in template
        assert "ROIConfig" not in template


# ---------------------------------------------------------------------------
# TestConfigEncoding (Windows / UTF-16 regression guard)
# ---------------------------------------------------------------------------


class TestConfigEncoding:
    """Guards against the Windows UTF-16 BOM bug that broke YAML parsing."""

    def test_load_config_rejects_utf16_with_helpful_message(
        self, tmp_path: Path
    ) -> None:
        """A UTF-16-encoded config (older Windows-generated file) raises
        a clear error — we do not silently parse it or crash deep in yaml."""
        content = "modality: dce\npipeline: {}\n"
        bad_path = tmp_path / "config_utf16.yaml"
        bad_path.write_bytes(content.encode("utf-16"))

        with pytest.raises(ValueError, match="not valid UTF-8"):
            load_config(bad_path)


# ---------------------------------------------------------------------------
# TestFitDelayWiring
# ---------------------------------------------------------------------------


class TestFitDelayWiring:
    """fit_delay goes from the pipeline config to fit_model."""

    def test_fit_delay_reaches_fit_model_via_pipeline(self, captured) -> None:
        """Setting fit_delay on DCEPipelineConfig passes through to fit_model."""
        import numpy as np

        from osipy.common.aif import ArterialInputFunction
        from osipy.common.dataset import PerfusionDataset
        from osipy.common.types import AIFType, Modality
        from osipy.pipeline.dce_pipeline import DCEPipeline, DCEPipelineConfig

        time = np.linspace(0, 60, 10)
        data = np.random.rand(2, 2, 2, 10)
        aif_vals = np.abs(np.random.rand(10))
        dataset = PerfusionDataset(
            data=data,
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=time,
        )

        cfg = DCEPipelineConfig(fit_delay=True)
        DCEPipeline(cfg).run(
            dce_data=dataset,
            time=time,
            t1_map=None,
            aif=ArterialInputFunction(
                time=time, concentration=aif_vals, aif_type=AIFType.POPULATION
            ),
        )

        assert captured.get("fit_delay") is True


# ---------------------------------------------------------------------------
# TestDCERegistryConfigWiring — non-default options reach the components
# ---------------------------------------------------------------------------


class TestDCERegistryConfigWiring:
    """A non-default selection-point option auto-constructs the right component."""

    def test_yaml_model_name_reaches_fit_model(self, tmp_config, captured) -> None:
        """A model selected in YAML reaches fit_model as the validated config."""
        import numpy as np

        from osipy.common.aif import ArterialInputFunction
        from osipy.common.dataset import PerfusionDataset
        from osipy.common.types import AIFType, Modality
        from osipy.pipeline.dce_pipeline import DCEPipeline, DCEPipelineConfig

        path = tmp_config("""\
            modality: dce
            pipeline:
              model:
                method: patlak
        """)
        mc = load_config(path).get_modality_config()

        time = np.linspace(0, 60, 10)
        dataset = PerfusionDataset(
            data=np.random.rand(2, 2, 2, 10),
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=time,
        )
        # Runner passes the validated nested config straight through.
        cfg = DCEPipelineConfig(model=mc.model)
        DCEPipeline(cfg).run(
            dce_data=dataset,
            time=time,
            t1_map=None,
            aif=ArterialInputFunction(
                time=time,
                concentration=np.abs(np.random.rand(10)),
                aif_type=AIFType.POPULATION,
            ),
        )
        assert captured.get("model") == mc.model
        assert captured["model"].method == "patlak"

    def test_yaml_fitter_options_reach_fit_model(self, tmp_config, captured) -> None:
        """The fitter block of the YAML reaches fit_model as the fitter config."""
        import numpy as np

        from osipy.common.aif import ArterialInputFunction
        from osipy.common.fitting import LMFitterConfig
        from osipy.common.types import AIFType
        from osipy.pipeline.dce_pipeline import DCEPipeline

        path = tmp_config("""\
            modality: dce
            pipeline:
              fitting:
                fitter:
                  method: lm
                  max_iterations: 7
                  tolerance: 1.0e-3
                  r2_threshold: 0.9
                fit_delay: true
                bounds:
                  Ktrans: [0.0, 2.0]
                initial_guess:
                  Ktrans: 0.05
        """)
        mc = load_config(path).get_modality_config()

        time = np.linspace(0, 60, 10)
        cfg = mc.to_pipeline_config()
        DCEPipeline(cfg).run(
            dce_data=np.random.rand(2, 2, 2, 10),
            time=time,
            aif=ArterialInputFunction(
                time=time,
                concentration=np.abs(np.random.rand(10)),
                aif_type=AIFType.POPULATION,
            ),
        )
        assert captured["fitter"] == LMFitterConfig(
            max_iterations=7, tolerance=1e-3, r2_threshold=0.9
        )
        assert captured["fit_delay"] is True
        assert captured["bounds_override"] == {"Ktrans": (0.0, 2.0)}
        assert captured["initial_guess"] == {"Ktrans": 0.05}

    def test_nonlinear_vfa_option_reaches_the_t1_method(self, monkeypatch) -> None:
        """A VFA config with fit_method=nonlinear reaches compute_t1_map."""
        import numpy as np

        from osipy.dce import VFAConfig
        from osipy.pipeline import dce_pipeline
        from osipy.pipeline.dce_pipeline import DCEPipeline, DCEPipelineConfig

        captured: dict[str, object] = {}

        class _T1Result:
            def __init__(self) -> None:
                from osipy.common.parameter_map import ParameterMap

                vals = np.full((2, 2, 1), 1200.0)
                self.t1_map = ParameterMap(
                    name="T1", symbol="T1", units="ms", values=vals, affine=np.eye(4)
                )
                self.quality_mask = np.ones((2, 2, 1), dtype=bool)

        def _fake_compute_t1_map(*args, **kwargs):
            captured.update(kwargs)
            return _T1Result()

        monkeypatch.setattr(dce_pipeline, "compute_t1_map", _fake_compute_t1_map)

        cfg = DCEPipelineConfig(t1_mapping=VFAConfig(fit_method="nonlinear"))
        pipeline = DCEPipeline(cfg)
        pipeline._compute_t1_map(
            np.random.rand(2, 2, 1, 4),
            flip_angles=np.array([2.0, 5.0, 10.0, 15.0]),
            tr=5.0,
        )
        assert captured.get("method") == VFAConfig(fit_method="nonlinear")

    def test_population_aif_option_constructs_selected_aif(self) -> None:
        """A non-default population AIF model builds that AIF in the pipeline."""
        import numpy as np

        from osipy.common.aif import (
            AIF_SOURCES,
            POPULATION_AIFS,
            PopulationAIFSourceConfig,
        )
        from osipy.pipeline.dce_pipeline import DCEPipelineConfig

        cfg = DCEPipelineConfig(
            aif=PopulationAIFSourceConfig(model=POPULATION_AIFS.to_config("georgiou"))
        )
        time = np.linspace(0, 60, 20)
        aif = AIF_SOURCES.create(cfg.aif).get_aif(np.zeros((2, 2, 1, 20)), time)
        assert aif.population_model == "Georgiou"


# ---------------------------------------------------------------------------
# TestCLIParser
# ---------------------------------------------------------------------------


class TestCLIParser:
    """Tests for the argparse CLI parser."""

    def test_dump_defaults_flag(self) -> None:
        """Parser handles --dump-defaults with valid modality."""
        parser = create_parser()
        args = parser.parse_args(["--dump-defaults", "dce"])
        assert args.dump_defaults == "dce"

    def test_validate_flag(self) -> None:
        """Parser handles --validate with a file path."""
        parser = create_parser()
        args = parser.parse_args(["--validate", "config.yaml"])
        assert args.validate == "config.yaml"

    def test_verbose_flag(self) -> None:
        """Parser handles -v / --verbose flag."""
        parser = create_parser()
        args = parser.parse_args(["-v", "config.yaml", "/data"])
        assert args.verbose is True

        args_long = parser.parse_args(["--verbose", "config.yaml", "/data"])
        assert args_long.verbose is True

    def test_run_args(self) -> None:
        """Parser handles config and data_path positional args."""
        parser = create_parser()
        args = parser.parse_args(["config.yaml", "/path/to/data"])
        assert args.config == "config.yaml"
        assert args.data_path == "/path/to/data"

    def test_output_override(self) -> None:
        """Parser handles --output / -o flag."""
        parser = create_parser()
        args = parser.parse_args(["--output", "/out", "config.yaml", "/data"])
        assert args.output == "/out"

        args_short = parser.parse_args(["-o", "/out", "config.yaml", "/data"])
        assert args_short.output == "/out"

    @pytest.mark.parametrize(
        "text",
        [
            "modality: dce\nmodalty: dsc\n",
            "modality: dce\ndata:\n  msk: mask.nii.gz\n",
            "modality: dce\noutput:\n  fmt: nifti\n",
            "modality: dce\nbackend:\n  cpu: true\n",
            "modality: dce\nlogging:\n  lvl: INFO\n",
        ],
    )
    def test_unknown_key_outside_the_pipeline_block_is_rejected(
        self, tmp_path, text
    ) -> None:
        config = tmp_path / "config.yaml"
        config.write_text(text)
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            load_config(config)

    def test_dump_defaults_unknown_modality(self, monkeypatch) -> None:
        """An unknown modality for --dump-defaults is a usage error."""
        from osipy.cli.main import main

        monkeypatch.setattr("sys.argv", ["osipy", "--dump-defaults", "pet"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2

    @pytest.mark.parametrize(
        ("flags", "level"),
        [([], "WARNING"), (["--verbose"], "ERROR")],
    )
    def test_log_level_comes_from_the_config(
        self, tmp_path, monkeypatch, flags, level
    ) -> None:
        """A run logs at ``logging.level``, but not with ``--verbose``.

        pytest has a log handler, thus ``basicConfig`` does not set the level
        here. The test sets ERROR and reads which level the run leaves.
        """
        from osipy.cli.main import main

        config = tmp_path / "config.yaml"
        config.write_text("modality: dce\nlogging:\n  level: WARNING\n")
        root = logging.getLogger()
        monkeypatch.setattr(root, "level", logging.ERROR)
        monkeypatch.setattr("osipy.cli.runner.run_pipeline", lambda *a, **kw: None)
        monkeypatch.setattr("sys.argv", ["osipy", *flags, str(config), "data"])
        main()
        assert logging.getLevelName(root.level) == level


# ---------------------------------------------------------------------------
# TestVersionLookup — GH-173
# ---------------------------------------------------------------------------


class TestVersionLookup:
    """create_parser() must never crash reading the version, since it runs
    on every CLI invocation, not just `--version`."""

    def test_get_version_matches_version_module(self) -> None:
        """_get_version() reads straight from osipy._version."""
        from osipy._version import __version__

        assert _get_version() == __version__

    def test_version_flag_exits_cleanly(self) -> None:
        """--version exits 0 without raising."""
        parser = create_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--version"])
        assert exc_info.value.code == 0
