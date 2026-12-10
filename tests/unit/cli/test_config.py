"""Unit tests for osipy CLI configuration and parser."""

from __future__ import annotations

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
    DCEFittingConfig,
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
              t1_mapping_method:
                method: vfa
                fit_method: linear
              concentration:
                method: spgr
              aif_source: population
              population_aif:
                name: parker
              save_intermediate: true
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
              t1_mapping_method:
                method: vfa
                fit_method: nonlinear
              concentration:
                method: linear
              aif_source: population
              population_aif:
                name: georgiou
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.model.method == "tofts"
        assert mc.t1_mapping_method.method == "vfa"
        assert mc.t1_mapping_method.fit_method == "nonlinear"
        assert mc.concentration.method == "linear"
        assert mc.population_aif.name == "georgiou"

    def test_load_dsc_config(self, tmp_config) -> None:
        """Valid DSC config loads successfully."""
        path = tmp_config("""\
            modality: dsc
            pipeline:
              te: 25.0
              deconvolution_method: oSVD
        """)
        config = load_config(path)
        assert config.modality == "dsc"

    def test_load_asl_config(self, tmp_config) -> None:
        """Valid ASL config loads successfully."""
        path = tmp_config("""\
            modality: asl
            pipeline:
              labeling_scheme: pcasl
              pld: 1800.0
        """)
        config = load_config(path)
        assert config.modality == "asl"

    def test_load_asl_nested_multi_pld_config(self, tmp_config) -> None:
        """Nested ASL config (M0 knobs + multi-PLD mode) round-trips via load_config."""
        path = tmp_config("""\
            modality: asl
            pipeline:
              labeling_scheme: pcasl
              partition_coefficient: 0.95
              m0:
                method: reference_region
                reference_region: white_matter
                tr_m0: 5000.0
              difference:
                method: mean
              quantification:
                mode: multi_pld
                plds: [500.0, 1000.0, 1500.0, 2000.0, 2500.0]
                att_model: buxton
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.partition_coefficient == 0.95
        assert mc.m0.method == "reference_region"
        assert mc.m0.reference_region == "white_matter"
        assert mc.m0.tr_m0 == 5000.0
        assert mc.difference.method == "mean"
        assert mc.quantification.mode == "multi_pld"
        assert mc.quantification.plds == [500.0, 1000.0, 1500.0, 2000.0, 2500.0]

    def test_load_ivim_config(self, tmp_config) -> None:
        """Valid IVIM config loads successfully."""
        path = tmp_config("""\
            modality: ivim
            pipeline:
              fitting:
                method: segmented
                b_threshold: 200.0
        """)
        config = load_config(path)
        assert config.modality == "ivim"

    def test_load_ivim_nested_method_configs_round_trip(self, tmp_config) -> None:
        """Nested IVIM selection-point configs round-trip through load_config.

        Selecting bayesian surfaces its prior knobs, the simplified model is
        selectable with its own b_threshold, and per-method/shared knobs all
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
                max_iterations: 800
                initial_guess:
                  D: 0.9e-3
                  f: 0.12
              model:
                model: simplified
                b_threshold: 180.0
              normalize_signal: false
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.fitting.method == "bayesian"
        assert mc.fitting.b_threshold == 150.0
        assert mc.fitting.prior_scale == 2.0
        assert mc.fitting.compute_uncertainty is False
        assert mc.fitting.max_iterations == 800
        assert mc.fitting.initial_guess == {"D": 0.9e-3, "f": 0.12}
        assert mc.model.model == "simplified"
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

    def test_valid_modalities(self) -> None:
        """All four modalities are accepted."""
        for mod in ("dce", "dsc", "asl", "ivim"):
            config = PipelineConfig(modality=mod)
            assert config.modality == mod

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
        assert cfg.t1_mapping_method.method == "vfa"
        assert cfg.t1_mapping_method.fit_method == "linear"
        assert cfg.concentration.method == "spgr"
        assert cfg.aif_source == "population"
        assert cfg.population_aif.name == "parker"
        assert cfg.save_intermediate is False

    def test_invalid_model(self) -> None:
        """Invalid model name raises ValidationError (no matching union member)."""
        with pytest.raises(ValidationError):
            DCEPipelineYAML(model={"method": "nonexistent_model"})

    def test_invalid_t1_method(self) -> None:
        """Invalid T1 mapping method raises ValidationError."""
        with pytest.raises(ValidationError):
            DCEPipelineYAML(t1_mapping_method={"method": "invalid_method"})

    def test_invalid_aif_source(self) -> None:
        """Invalid AIF source raises ValidationError."""
        with pytest.raises(ValidationError):
            DCEPipelineYAML(aif_source="invalid_source")

    def test_valid_models(self) -> None:
        """All registered DCE model names are accepted (nested config)."""
        from osipy.dce.config import DCE_MODEL_CONFIGS

        for name in DCE_MODEL_CONFIGS:
            cfg = DCEPipelineYAML(model={"method": name})
            assert cfg.model.method == name

    def test_vfa_fit_method_surfaces_and_validates(self) -> None:
        """Selecting VFA exposes its fit_method knob; cross-method keys rejected."""
        cfg = DCEPipelineYAML(
            t1_mapping_method={"method": "vfa", "fit_method": "nonlinear"}
        )
        assert cfg.t1_mapping_method.method == "vfa"
        assert cfg.t1_mapping_method.fit_method == "nonlinear"
        # Look-Locker has no fit_method knob (extra=forbid).
        with pytest.raises(ValidationError):
            DCEPipelineYAML(
                t1_mapping_method={"method": "look_locker", "fit_method": "linear"}
            )

    def test_concentration_method_selectable(self) -> None:
        """Both spgr and linear concentration models are selectable."""
        for name in ("spgr", "linear"):
            cfg = DCEPipelineYAML(concentration={"method": name})
            assert cfg.concentration.method == name

    def test_population_aif_selectable(self) -> None:
        """All registered population AIFs are selectable via the nested config."""
        from osipy.dce.config import POPULATION_AIF_CONFIGS

        for name in POPULATION_AIF_CONFIGS:
            cfg = DCEPipelineYAML(population_aif={"name": name})
            assert cfg.population_aif.name == name

    def test_acquisition_defaults(self) -> None:
        """Acquisition sub-model has correct defaults."""
        cfg = DCEPipelineYAML()
        assert cfg.acquisition.baseline_frames == 5
        assert cfg.acquisition.relaxivity == 4.5
        assert cfg.acquisition.tr is None
        assert cfg.acquisition.flip_angles is None
        assert cfg.acquisition.t1_assumed is None


# ---------------------------------------------------------------------------
# TestDSCPipelineYAML
# ---------------------------------------------------------------------------


class TestDSCPipelineYAML:
    """Tests for DSC pipeline config validation."""

    def test_defaults(self) -> None:
        """Default DSC config values match expected."""
        cfg = DSCPipelineYAML()
        assert cfg.te == 30.0
        assert cfg.deconvolution.method == "oSVD"
        assert cfg.deconvolution.oscillation_index == 0.035
        assert cfg.apply_leakage_correction is True
        assert cfg.baseline_frames == 10
        assert cfg.hematocrit_ratio == 0.73

    def test_invalid_deconvolution_method(self) -> None:
        """Invalid deconvolution method raises ValidationError."""
        with pytest.raises(ValidationError):
            DSCPipelineYAML(deconvolution={"method": "invalid_method"})

    def test_valid_deconvolution_methods(self) -> None:
        """All registered deconvolution methods are accepted (nested config)."""
        from osipy.dsc.deconvolution.config import DECONVOLVER_CONFIGS

        for name in DECONVOLVER_CONFIGS:
            cfg = DSCPipelineYAML(deconvolution={"method": name})
            assert cfg.deconvolution.method == name

    def test_method_params_surface_and_validate(self) -> None:
        """Selecting a method exposes its params; unknown keys are rejected."""
        cfg = DSCPipelineYAML(deconvolution={"method": "cSVD", "threshold": 0.35})
        assert cfg.deconvolution.method == "cSVD"
        assert cfg.deconvolution.threshold == 0.35
        # A knob from a different method must not be accepted (extra=forbid).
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
        assert cfg.labeling_scheme == "pcasl"
        assert cfg.pld == 1800.0
        assert cfg.label_duration == 1800.0
        assert cfg.t1_blood == 1650.0
        assert cfg.t1_tissue == 1330.0
        assert cfg.labeling_efficiency == 0.85
        assert cfg.partition_coefficient == 0.9
        assert cfg.m0.method == "single"
        assert cfg.m0.t1_tissue == 1330.0
        assert cfg.difference.method == "pairwise"
        assert cfg.quantification.mode == "single_pld"
        assert cfg.label_control_order == "label_first"

    def test_invalid_labeling_scheme(self) -> None:
        """Invalid labeling scheme raises ValidationError."""
        with pytest.raises(ValidationError):
            ASLPipelineYAML(labeling_scheme="invalid")

    def test_invalid_m0_method(self) -> None:
        """Invalid M0 method raises ValidationError (no matching union member)."""
        with pytest.raises(ValidationError):
            ASLPipelineYAML(m0={"method": "invalid"})

    def test_invalid_label_control_order(self) -> None:
        """Invalid label/control order raises ValidationError."""
        with pytest.raises(ValidationError):
            ASLPipelineYAML(label_control_order="invalid")

    def test_valid_labeling_schemes(self) -> None:
        """All valid labeling schemes are accepted."""
        for scheme in ("pasl", "casl", "pcasl"):
            cfg = ASLPipelineYAML(labeling_scheme=scheme)
            assert cfg.labeling_scheme == scheme

    def test_valid_m0_methods(self) -> None:
        """All registered M0 calibration methods are accepted (nested config)."""
        from osipy.asl.config import M0_CONFIGS

        for name in M0_CONFIGS:
            cfg = ASLPipelineYAML(m0={"method": name})
            assert cfg.m0.method == name

    def test_m0_params_surface_and_validate(self) -> None:
        """Selecting an M0 method exposes its knobs; cross-method keys rejected."""
        cfg = ASLPipelineYAML(
            m0={"method": "reference_region", "reference_region": "white_matter"}
        )
        assert cfg.m0.method == "reference_region"
        assert cfg.m0.reference_region == "white_matter"
        # 'single' has no reference_region knob (extra=forbid).
        with pytest.raises(ValidationError):
            ASLPipelineYAML(m0={"method": "single", "reference_region": "csf"})

    def test_valid_difference_methods(self) -> None:
        """All registered difference methods are selectable via the nested config."""
        from osipy.asl.config import DIFFERENCE_CONFIGS

        for name in DIFFERENCE_CONFIGS:
            cfg = ASLPipelineYAML(difference={"method": name})
            assert cfg.difference.method == name

    def test_difference_rejects_cross_method_keys(self) -> None:
        """Difference selection rejects unknown/cross-method keys (extra=forbid)."""
        with pytest.raises(ValidationError):
            ASLPipelineYAML(difference={"method": "pairwise", "threshold": 0.2})

    def test_quantification_modes_selectable(self) -> None:
        """Both single_pld and multi_pld modes are selectable."""
        cfg_single = ASLPipelineYAML(quantification={"mode": "single_pld"})
        assert cfg_single.quantification.mode == "single_pld"
        cfg_multi = ASLPipelineYAML(
            quantification={
                "mode": "multi_pld",
                "plds": [500.0, 1000.0, 1500.0],
                "att_model": "buxton",
            }
        )
        assert cfg_multi.quantification.mode == "multi_pld"
        assert cfg_multi.quantification.plds == [500.0, 1000.0, 1500.0]
        assert cfg_multi.quantification.att_model == "buxton"

    def test_single_pld_rejects_multi_pld_keys(self) -> None:
        """single_pld mode rejects multi-PLD-only keys (extra=forbid)."""
        with pytest.raises(ValidationError):
            ASLPipelineYAML(quantification={"mode": "single_pld", "plds": [500.0]})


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
        assert cfg.fitting.max_iterations == 500
        assert cfg.fitting.tolerance == 1e-6
        assert cfg.model.model == "biexponential"
        assert cfg.normalize_signal is True

    def test_invalid_fitting_method(self) -> None:
        """Invalid fitting method raises ValidationError."""
        with pytest.raises(ValidationError):
            IVIMPipelineYAML(fitting={"method": "invalid"})

    def test_valid_fitting_methods(self) -> None:
        """All registered fitting methods are accepted."""
        from osipy.ivim.config import IVIM_FITTING_CONFIGS

        for method in IVIM_FITTING_CONFIGS:
            cfg = IVIMPipelineYAML(fitting={"method": method})
            assert cfg.fitting.method == method

    def test_bayesian_surfaces_prior_scale(self) -> None:
        """Selecting bayesian surfaces prior_scale; segmented does not."""
        cfg = IVIMPipelineYAML(fitting={"method": "bayesian", "prior_scale": 2.5})
        assert cfg.fitting.method == "bayesian"
        assert cfg.fitting.prior_scale == 2.5
        # prior_scale is a bayesian-only knob — segmented must reject it.
        with pytest.raises(ValidationError):
            IVIMPipelineYAML(fitting={"method": "segmented", "prior_scale": 2.5})

    def test_full_rejects_b_threshold(self) -> None:
        """The full strategy has no b_threshold knob (cross-method key rejected)."""
        with pytest.raises(ValidationError):
            IVIMPipelineYAML(fitting={"method": "full", "b_threshold": 150.0})

    def test_fitting_rejects_unknown_keys(self) -> None:
        """Unknown keys on the fitting config are rejected (extra=forbid)."""
        with pytest.raises(ValidationError):
            IVIMPipelineYAML(fitting={"method": "segmented", "nonsense": 1})

    def test_valid_signal_models(self) -> None:
        """Both registered signal models are selectable."""
        from osipy.ivim.config import IVIM_MODEL_CONFIGS

        for name in IVIM_MODEL_CONFIGS:
            cfg = IVIMPipelineYAML(model={"model": name})
            assert cfg.model.model == name

    def test_simplified_model_surfaces_b_threshold(self) -> None:
        """The simplified model exposes its own b_threshold; biexp rejects it."""
        cfg = IVIMPipelineYAML(model={"model": "simplified", "b_threshold": 175.0})
        assert cfg.model.model == "simplified"
        assert cfg.model.b_threshold == 175.0
        with pytest.raises(ValidationError):
            IVIMPipelineYAML(model={"model": "biexponential", "b_threshold": 175.0})


# ---------------------------------------------------------------------------
# TestDCEFittingConfig
# ---------------------------------------------------------------------------


class TestDCEFittingConfig:
    """Tests for DCE fitting configuration."""

    def test_defaults(self) -> None:
        """Default DCE fitting config values match expected."""
        cfg = DCEFittingConfig()
        assert cfg.fitter == "lm"
        assert cfg.max_iterations == 100
        assert cfg.tolerance == 1e-6
        assert cfg.r2_threshold == 0.5
        assert cfg.bounds is None
        assert cfg.initial_guess is None

    def test_invalid_fitter(self) -> None:
        """Invalid fitter name raises ValidationError."""
        with pytest.raises(ValidationError):
            DCEFittingConfig(fitter="nonexistent_fitter")

    def test_valid_fitters(self) -> None:
        """The DCE-supported fitters are accepted."""
        for name in ("lm", "bayesian"):
            cfg = DCEFittingConfig(fitter=name)
            assert cfg.fitter == name

    def test_bounds_override(self) -> None:
        """Bounds override parses correctly."""
        cfg = DCEFittingConfig(bounds={"Ktrans": [0.0, 3.0], "ve": [0.01, 0.8]})
        assert cfg.bounds["Ktrans"] == [0.0, 3.0]
        assert cfg.bounds["ve"] == [0.01, 0.8]

    def test_bounds_validation_wrong_length(self) -> None:
        """Bounds with != 2 elements raises ValidationError."""
        with pytest.raises(ValidationError, match="must be"):
            DCEFittingConfig(bounds={"Ktrans": [0.0, 1.0, 2.0]})

    def test_bounds_validation_lower_gt_upper(self) -> None:
        """Lower bound > upper bound raises ValidationError."""
        with pytest.raises(ValidationError, match="Lower bound > upper bound"):
            DCEFittingConfig(bounds={"Ktrans": [5.0, 1.0]})

    def test_initial_guess_override(self) -> None:
        """Initial guess override parses correctly."""
        cfg = DCEFittingConfig(initial_guess={"Ktrans": 0.05, "ve": 0.3})
        assert cfg.initial_guess["Ktrans"] == 0.05
        assert cfg.initial_guess["ve"] == 0.3

    def test_dce_yaml_includes_fitting(self) -> None:
        """DCEPipelineYAML includes fitting sub-config with defaults."""
        cfg = DCEPipelineYAML()
        assert isinstance(cfg.fitting, DCEFittingConfig)
        assert cfg.fitting.fitter == "lm"

    def test_dce_yaml_with_fitting_section(self) -> None:
        """DCE YAML with explicit fitting section loads correctly."""
        cfg = DCEPipelineYAML(fitting={"fitter": "lm", "max_iterations": 200})
        assert cfg.fitting.fitter == "lm"
        assert cfg.fitting.max_iterations == 200
        assert cfg.fitting.tolerance == 1e-6  # default preserved

    def test_dce_config_from_yaml(self, tmp_config) -> None:
        """Full DCE config with fitting section loads from YAML."""
        path = tmp_config("""\
            modality: dce
            pipeline:
              model:
                method: tofts
              fitting:
                fitter: lm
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
        assert mc.fitting.fitter == "lm"
        assert mc.fitting.max_iterations == 200
        assert mc.fitting.tolerance == 1e-8
        assert mc.fitting.r2_threshold == 0.6
        assert mc.fitting.bounds == {"Ktrans": [0.0, 3.0], "ve": [0.01, 0.8]}
        assert mc.fitting.initial_guess == {"Ktrans": 0.05, "ve": 0.3}


# ---------------------------------------------------------------------------
# TestIVIMFittingConfig
# ---------------------------------------------------------------------------


class TestIVIMFittingConfig:
    """Tests for the registry-driven IVIM fitting MethodConfig models."""

    def test_segmented_defaults(self) -> None:
        """Default segmented fitting config values match expected."""
        from osipy.ivim.config import SegmentedFittingConfig

        cfg = SegmentedFittingConfig()
        assert cfg.method == "segmented"
        assert cfg.max_iterations == 500
        assert cfg.tolerance == 1e-6
        assert cfg.b_threshold == 200.0
        assert cfg.bounds is None
        assert cfg.initial_guess is None

    def test_bounds_override(self) -> None:
        """IVIM bounds override parses correctly."""
        from osipy.ivim.config import SegmentedFittingConfig

        cfg = SegmentedFittingConfig(
            bounds={"D": [1e-4, 3e-3], "D_star": [5e-3, 0.05], "f": [0.0, 0.5]}
        )
        assert cfg.bounds["D"] == [1e-4, 3e-3]
        assert cfg.bounds["f"] == [0.0, 0.5]

    def test_bounds_validation_wrong_length(self) -> None:
        """Bounds with != 2 elements raises ValidationError."""
        from osipy.ivim.config import SegmentedFittingConfig

        with pytest.raises(ValidationError, match="must be"):
            SegmentedFittingConfig(bounds={"D": [1e-4]})

    def test_bounds_validation_lower_gt_upper(self) -> None:
        """Lower bound > upper bound raises ValidationError."""
        from osipy.ivim.config import SegmentedFittingConfig

        with pytest.raises(ValidationError, match="Lower bound > upper bound"):
            SegmentedFittingConfig(bounds={"D": [3e-3, 1e-4]})

    def test_initial_guess_override(self) -> None:
        """IVIM initial guess override parses correctly."""
        from osipy.ivim.config import SegmentedFittingConfig

        cfg = SegmentedFittingConfig(initial_guess={"D": 0.8e-3, "f": 0.15})
        assert cfg.initial_guess["D"] == 0.8e-3

    def test_bayesian_defaults(self) -> None:
        """Bayesian fitting config has expected prior knobs."""
        from osipy.ivim.config import BayesianFittingConfig

        cfg = BayesianFittingConfig()
        assert cfg.method == "bayesian"
        assert cfg.prior_scale == 1.5
        assert cfg.noise_std is None
        assert cfg.compute_uncertainty is True
        assert cfg.b_threshold == 200.0

    def test_bayesian_custom_priors(self) -> None:
        """Custom Bayesian parameters parse correctly."""
        from osipy.ivim.config import BayesianFittingConfig

        cfg = BayesianFittingConfig(prior_scale=2.0, compute_uncertainty=False)
        assert cfg.prior_scale == 2.0
        assert cfg.compute_uncertainty is False
        assert cfg.noise_std is None  # default preserved

    def test_full_has_no_b_threshold(self) -> None:
        """The full strategy intentionally exposes no b_threshold knob."""
        from osipy.ivim.config import FullFittingConfig

        cfg = FullFittingConfig()
        assert cfg.method == "full"
        assert "b_threshold" not in cfg.model_fields

    def test_ivim_yaml_includes_fitting(self) -> None:
        """IVIMPipelineYAML includes a validated fitting MethodConfig."""
        from osipy.ivim.config import SegmentedFittingConfig

        cfg = IVIMPipelineYAML()
        assert isinstance(cfg.fitting, SegmentedFittingConfig)
        assert cfg.fitting.max_iterations == 500

    def test_ivim_config_from_yaml(self, tmp_config) -> None:
        """Full IVIM config with bayesian fitting + simplified model loads."""
        path = tmp_config("""\
            modality: ivim
            pipeline:
              fitting:
                method: bayesian
                b_threshold: 150.0
                max_iterations: 1000
                tolerance: 1.0e-8
                prior_scale: 2.0
                compute_uncertainty: false
                bounds:
                  D: [1.0e-4, 3.0e-3]
                  D_star: [5.0e-3, 0.05]
                  f: [0.0, 0.5]
                initial_guess:
                  D: 0.8e-3
                  f: 0.15
              model:
                model: simplified
                b_threshold: 180.0
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.fitting.method == "bayesian"
        assert mc.fitting.max_iterations == 1000
        assert mc.fitting.tolerance == 1e-8
        assert mc.fitting.bounds["D"] == [1e-4, 3e-3]
        assert mc.fitting.initial_guess["D"] == 0.8e-3
        assert mc.fitting.prior_scale == 2.0
        assert mc.fitting.compute_uncertainty is False
        assert mc.model.model == "simplified"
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
        assert mc.fitting.max_iterations == 500
        assert mc.fitting.tolerance == 1e-6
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
        for field in DCEFittingConfig.model_fields:
            assert field in template, f"DCE template missing fitting '{field}'"

    def test_dump_dce_exposes_fit_delay(self) -> None:
        """fit_delay must be present in the DCE template so users can toggle it."""
        template = dump_defaults("dce")
        assert "fit_delay:" in template

    def test_dump_default_bool_values_are_yaml_compatible(self) -> None:
        """Booleans must be rendered as YAML ``true``/``false``, not Python casing."""
        template = dump_defaults("dce")
        assert "save_intermediate: false" in template
        assert "True" not in template and "False" not in template

    def test_dce_template_has_no_roi_block(self) -> None:
        """The ROI feature was removed in favor of `data.mask:` — guard
        against a regression that would reintroduce the redundant knob."""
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

    def test_load_config_accepts_utf8_without_bom(self, tmp_path: Path) -> None:
        """Plain UTF-8 (the standard) loads successfully."""
        content = "modality: dce\npipeline: {}\n"
        good_path = tmp_path / "config_utf8.yaml"
        good_path.write_bytes(content.encode("utf-8"))

        cfg = load_config(good_path)
        assert cfg.modality == "dce"


# ---------------------------------------------------------------------------
# TestFitDelayWiring
# ---------------------------------------------------------------------------


class TestFitDelayWiring:
    """fit_delay round-trips from YAML → pydantic → pipeline → fit_model."""

    def test_fit_delay_defaults_false(self) -> None:
        cfg = DCEFittingConfig()
        assert cfg.fit_delay is False

    def test_fit_delay_parsed_from_yaml(self, tmp_config) -> None:
        path = tmp_config("""\
            modality: dce
            pipeline:
              fitting:
                fit_delay: true
        """)
        config = load_config(path)
        mc = config.get_modality_config()
        assert mc.fitting.fit_delay is True

    def test_fit_delay_reaches_fit_model_via_pipeline(self, monkeypatch) -> None:
        """Setting fit_delay on DCEPipelineConfig passes through to fit_model."""
        import numpy as np

        from osipy.common.aif import ArterialInputFunction
        from osipy.common.dataset import PerfusionDataset
        from osipy.common.types import AIFType, Modality
        from osipy.pipeline import dce_pipeline
        from osipy.pipeline.dce_pipeline import DCEPipeline, DCEPipelineConfig

        _ = AIFType  # keep import (used below)

        captured: dict[str, object] = {}

        def _fake_fit_model(**kwargs):
            captured.update(kwargs)

            class _Result:
                def __init__(self) -> None:
                    self.parameter_maps: dict = {}
                    self.quality_mask = np.ones((2, 2, 2), dtype=bool)

            return _Result()

        monkeypatch.setattr(dce_pipeline, "fit_model", _fake_fit_model)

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
# TestDCERegistryConfigWiring — non-default knobs reach the components
# ---------------------------------------------------------------------------


class TestDCERegistryConfigWiring:
    """A non-default selection-point knob auto-constructs the right component."""

    def test_yaml_model_name_reaches_fit_model(self, tmp_config, monkeypatch) -> None:
        """A model selected in YAML drives fit_model's model_name (auto-construct)."""
        import numpy as np

        from osipy.cli.config import load_config
        from osipy.common.aif import ArterialInputFunction
        from osipy.common.dataset import PerfusionDataset
        from osipy.common.types import AIFType, Modality
        from osipy.pipeline import dce_pipeline
        from osipy.pipeline.dce_pipeline import DCEPipeline, DCEPipelineConfig

        path = tmp_config("""\
            modality: dce
            pipeline:
              model:
                method: patlak
        """)
        mc = load_config(path).get_modality_config()

        captured: dict[str, object] = {}

        def _fake_fit_model(**kwargs):
            captured.update(kwargs)

            class _Result:
                def __init__(self) -> None:
                    self.parameter_maps: dict = {}
                    self.quality_mask = np.ones((2, 2, 2), dtype=bool)

            return _Result()

        monkeypatch.setattr(dce_pipeline, "fit_model", _fake_fit_model)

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
        assert captured.get("model_name") == "patlak"

    def test_nonlinear_vfa_knob_reaches_compute_t1_vfa(self, monkeypatch) -> None:
        """vfa_fit_method=nonlinear propagates to compute_t1_vfa(method=...)."""
        import numpy as np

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

        def _fake_compute_t1_vfa(**kwargs):
            captured.update(kwargs)
            return _T1Result()

        monkeypatch.setattr("osipy.dce.t1_mapping.compute_t1_vfa", _fake_compute_t1_vfa)

        cfg = DCEPipelineConfig(t1_mapping_method="vfa", vfa_fit_method="nonlinear")
        pipeline = DCEPipeline(cfg)
        pipeline._compute_t1_map(
            np.random.rand(2, 2, 1, 4),
            flip_angles=np.array([2.0, 5.0, 10.0, 15.0]),
            tr=5.0,
        )
        assert captured.get("method") == "nonlinear"

    def test_population_aif_knob_constructs_selected_aif(self) -> None:
        """A non-default population AIF name builds that AIF in the pipeline."""
        import numpy as np

        from osipy.pipeline.dce_pipeline import DCEPipeline, DCEPipelineConfig

        cfg = DCEPipelineConfig(aif_source="population", population_aif="georgiou")
        pipeline = DCEPipeline(cfg)
        time = np.linspace(0, 60, 20)
        aif = pipeline._get_aif(np.zeros((2, 2, 1, 20)), time, mask=None)
        assert aif.population_model == "Georgiou"


# ---------------------------------------------------------------------------
# TestCLIParser
# ---------------------------------------------------------------------------


class TestHIFIConfig:
    """DESPOT1-HIFI is a registry x schema T1 method like the others."""

    HIFI_YAML = """\
        modality: dce
        pipeline:
          t1_mapping_method:
            method: hifi
            flip_angles: [5, 5, 2, 5, 12]
            tr: 5.4
            ti: [168, 1068, null, null, null]
            n_readout: [160, 160, null, null, null]
            recovery_delay: [0, 0, null, null, null]
            kspace_center: [0.5, 0.5, null, null, null]
    """

    def test_every_registered_t1_method_has_a_config(self) -> None:
        from osipy.dce.config import T1_METHOD_CONFIGS
        from osipy.dce.t1_mapping import list_t1_methods

        assert set(T1_METHOD_CONFIGS) == set(list_t1_methods())

    def test_yaml_round_trip(self, tmp_config) -> None:
        from osipy.cli.config import load_config
        from osipy.dce.config import HIFIConfig

        cfg = load_config(tmp_config(self.HIFI_YAML)).get_modality_config()
        t1_cfg = cfg.t1_mapping_method
        assert isinstance(t1_cfg, HIFIConfig)
        assert t1_cfg.flip_angles == [5, 5, 2, 5, 12]
        assert t1_cfg.tr == 5.4
        assert t1_cfg.ti == [168, 1068, None, None, None]
        assert t1_cfg.fixed_k_fa is None

    def test_knobs_are_the_method_keyword_arguments(self) -> None:
        """Every knob is accepted by the registered method (none is ignored)."""
        import inspect

        from osipy.dce.config import HIFIConfig
        from osipy.dce.t1_mapping import get_t1_method

        accepted = set(inspect.signature(get_t1_method("hifi")).parameters)
        knobs = set(HIFIConfig.model_fields) - {"method"}
        assert knobs <= accepted

    def test_cross_method_key_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DCEPipelineYAML(
                t1_mapping_method={"method": "hifi", "fit_method": "linear"}
            )
        with pytest.raises(ValidationError):
            DCEPipelineYAML(t1_mapping_method={"method": "vfa", "ti": [168.0]})

    def test_per_volume_lists_must_have_equal_length(self) -> None:
        with pytest.raises(ValidationError, match="one entry per volume"):
            DCEPipelineYAML(
                t1_mapping_method={
                    "method": "hifi",
                    "flip_angles": [5, 5, 2, 5, 12],
                    "ti": [168, 1068, None],
                }
            )

    @pytest.mark.parametrize("fixed_k_fa", [0.0, -1.0])
    def test_fixed_k_fa_must_be_positive(self, fixed_k_fa: float) -> None:
        with pytest.raises(ValidationError):
            DCEPipelineYAML(
                t1_mapping_method={"method": "hifi", "fixed_k_fa": fixed_k_fa}
            )

    def test_dump_defaults_lists_hifi_knobs(self) -> None:
        text = dump_defaults("dce")
        assert "hifi" in text
        yaml.safe_load(text)


class TestCLIParser:
    """Tests for the argparse CLI parser."""

    def test_version_flag(self) -> None:
        """Parser handles --version without error."""
        parser = create_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--version"])
        assert exc_info.value.code == 0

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
