"""Tests that config validation reads the registries when it runs.

Each test registers a throwaway component after all osipy modules are
imported, including ``osipy.cli.config``. The config models, the YAML schema
and the YAML template must accept the component while it is registered.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
import yaml
from pydantic import Field, ValidationError

from osipy.asl import (
    DIFFERENCE_METHODS,
    M0_CALIBRATIONS,
    QUANTIFICATION_METHODS,
    MultiPLDConfig,
)
from osipy.cli.config import (
    ASLPipelineYAML,
    DCEFittingYAML,
    DCEPipelineYAML,
    DSCPipelineYAML,
    IVIMPipelineYAML,
    PipelineConfig,
    dump_defaults,
)
from osipy.common.aif import (
    AIF_DETECTORS,
    AIF_SOURCES,
    POPULATION_AIFS,
    DetectedAIFSourceConfig,
    PopulationAIFSourceConfig,
)
from osipy.common.config import MethodConfig
from osipy.common.fitting import FITTERS, LMFitterConfig
from osipy.common.registry import Registry, all_registries
from osipy.common.registry_choice import registry_choice_of
from osipy.dce import (
    CONCENTRATION_MODELS,
    DCE_MODELS,
    T1_METHODS,
    LookLockerConfig,
    VFAConfig,
)
from osipy.dsc import DECONVOLUTION_METHODS, LEAKAGE_METHODS
from osipy.ivim import (
    IVIM_FITTING_METHODS,
    IVIM_MODELS,
    BayesianFittingConfig,
    FullFittingConfig,
    SegmentedFittingConfig,
    fit_ivim,
)
from osipy.pipeline import (
    DSCPipeline,
    DSCPipelineConfig,
    IVIMPipeline,
    IVIMPipelineConfig,
)

pytestmark = pytest.mark.integration


class LateFitterConfig(MethodConfig):
    """Configuration of the throwaway fitter (``"late_fitter"``)."""

    method: Literal["late_fitter"] = "late_fitter"
    max_iterations: int = Field(default=100, gt=0)


def register_late(registry: Registry[Any], base: str, name: str, **kwargs: Any) -> None:
    """Register a subclass of the built-in component ``base`` as ``name``."""
    late = type(f"Late{name.title()}", (registry.component_class(base),), {})
    registry.register(name, **kwargs)(late)


@pytest.fixture
def restore_registries():
    """Remove the components that a test registers."""
    saved = [(reg, dict(reg._classes), dict(reg._configs)) for reg in all_registries()]
    yield
    for reg, classes, configs in saved:
        reg._classes.clear()
        reg._classes.update(classes)
        reg._configs.clear()
        reg._configs.update(configs)


@pytest.fixture
def late_fitter(restore_registries):
    """Register the fitter ``late_fitter`` for the time of one test."""
    register_late(FITTERS, "lm", "late_fitter", config=LateFitterConfig)


def validate_yaml(text: str) -> Any:
    """Validate YAML text the way ``load_config`` does."""
    config = PipelineConfig(**yaml.safe_load(text))
    return config.get_modality_config()


DCE_FITTER_YAML = """
modality: dce
pipeline:
  t1_mapping:
    method: {t1_method}
    fitter:
      method: late_fitter
      max_iterations: 7
  fitting:
    fitter:
      method: late_fitter
      max_iterations: 8
"""

ASL_FITTER_YAML = """
modality: asl
pipeline:
  acquisition:
    pld: [500.0, 1000.0, 1500.0]
  quantification:
    method: multi_pld
    fitter:
      method: late_fitter
      max_iterations: 9
"""


IVIM_FITTER_YAML = """
modality: ivim
pipeline:
  fitting:
    method: {method}
    fitter:
      method: late_fitter
      max_iterations: 6
"""


class TestLateFitter:
    """A fitter registered after import is a valid nested selection."""

    def test_not_selectable_before_registration(self):
        assert "late_fitter" not in FITTERS
        with pytest.raises(ValidationError, match="Valid: bayesian, lm"):
            DCEFittingYAML(fitter={"method": "late_fitter"})
        with pytest.raises(ValidationError, match="Valid: bayesian, lm"):
            validate_yaml(DCE_FITTER_YAML.format(t1_method="vfa"))

    @pytest.mark.usefixtures("late_fitter")
    def test_dce_fitting_block(self):
        late = LateFitterConfig(max_iterations=7)
        assert DCEFittingYAML(fitter=late).fitter is late
        block = DCEFittingYAML(fitter={"method": "late_fitter", "max_iterations": 7})
        assert block.fitter == late
        assert DCEFittingYAML(fitter="late_fitter").fitter == LateFitterConfig()

    @pytest.mark.usefixtures("late_fitter")
    @pytest.mark.parametrize("config_cls", [VFAConfig, LookLockerConfig])
    def test_t1_method_fitter(self, config_cls):
        late = LateFitterConfig(max_iterations=7)
        assert config_cls(fitter=late).fitter is late
        from_mapping = config_cls(fitter={"method": "late_fitter", "max_iterations": 7})
        assert from_mapping.fitter == late
        method = T1_METHODS.create(from_mapping)
        fitter = FITTERS.create(method.fitter)
        assert type(fitter).__name__ == "LateLate_Fitter"
        assert fitter.max_iterations == 7

    @pytest.mark.usefixtures("late_fitter")
    def test_multi_pld_fitter(self):
        late = LateFitterConfig(max_iterations=7)
        assert MultiPLDConfig(fitter=late).fitter is late
        assert MultiPLDConfig(fitter="late_fitter").fitter == LateFitterConfig()
        config = MultiPLDConfig(fitter={"method": "late_fitter", "max_iterations": 7})
        method = QUANTIFICATION_METHODS.create(config)
        assert FITTERS.create(method.fitter).max_iterations == 7

    @pytest.mark.usefixtures("late_fitter")
    @pytest.mark.parametrize("t1_method", ["vfa", "look_locker"])
    def test_dce_yaml(self, t1_method):
        config = validate_yaml(DCE_FITTER_YAML.format(t1_method=t1_method))
        assert isinstance(config, DCEPipelineYAML)
        assert config.t1_mapping.fitter == LateFitterConfig(max_iterations=7)
        assert config.fitting.fitter == LateFitterConfig(max_iterations=8)

    @pytest.mark.usefixtures("late_fitter")
    def test_asl_yaml(self):
        config = validate_yaml(ASL_FITTER_YAML)
        assert isinstance(config, ASLPipelineYAML)
        assert config.quantification.fitter == LateFitterConfig(max_iterations=9)

    @pytest.mark.usefixtures("late_fitter")
    @pytest.mark.parametrize(
        "config_cls",
        [SegmentedFittingConfig, FullFittingConfig, BayesianFittingConfig],
    )
    def test_ivim_fitting_method_fitter(self, config_cls):
        late = LateFitterConfig(max_iterations=7)
        assert config_cls(fitter=late).fitter is late
        assert config_cls(fitter="late_fitter").fitter == LateFitterConfig()
        config = config_cls(fitter={"method": "late_fitter", "max_iterations": 7})
        method = IVIM_FITTING_METHODS.create(config)
        fitter = FITTERS.create(method.fitter)
        assert type(fitter).__name__ == "LateLate_Fitter"
        assert fitter.max_iterations == 7

    @pytest.mark.usefixtures("late_fitter")
    @pytest.mark.parametrize("method", ["segmented", "full", "bayesian"])
    def test_ivim_yaml(self, method):
        config = validate_yaml(IVIM_FITTER_YAML.format(method=method))
        assert isinstance(config, IVIMPipelineYAML)
        assert config.fitting.method == method
        assert config.fitting.fitter == LateFitterConfig(max_iterations=6)

    @pytest.mark.usefixtures("late_fitter")
    def test_option_of_other_fitter_is_rejected(self):
        with pytest.raises(ValidationError) as excinfo:
            DCEFittingYAML(fitter={"method": "late_fitter", "tolerance": 1e-3})
        assert excinfo.value.errors()[0]["type"] == "extra_forbidden"

    @pytest.mark.usefixtures("late_fitter")
    def test_yaml_round_trip(self):
        config = validate_yaml(DCE_FITTER_YAML.format(t1_method="look_locker"))
        for mode in ("python", "json"):
            assert DCEPipelineYAML.model_validate(config.model_dump(mode=mode)) == (
                config
            )


class TestLateAIFComponents:
    """A population AIF and an AIF detector registered after import."""

    @pytest.fixture(autouse=True)
    def _register(self, restore_registries):
        register_late(POPULATION_AIFS, "parker", "late_aif")
        register_late(AIF_DETECTORS, "multi_criteria", "late_detector")

    def test_population_source_config(self):
        late = POPULATION_AIFS.to_config("late_aif")
        assert PopulationAIFSourceConfig(model=late).model is late
        assert PopulationAIFSourceConfig(model="late_aif").model == late
        config = PopulationAIFSourceConfig(model={"method": "late_aif"})
        assert config.model == late
        source = AIF_SOURCES.create(config)
        assert source.model == late

    def test_detected_source_config(self):
        late = AIF_DETECTORS.to_config("late_detector")
        assert DetectedAIFSourceConfig(detector=late).detector is late
        config = DetectedAIFSourceConfig(detector={"method": "late_detector"})
        assert config.detector == late
        assert AIF_SOURCES.create(config).detector == late

    def test_population_yaml(self):
        config = validate_yaml(
            """
            modality: dce
            pipeline:
              aif:
                method: population
                model:
                  method: late_aif
            """
        )
        assert config.aif.model == POPULATION_AIFS.to_config("late_aif")

    def test_detected_yaml(self):
        config = validate_yaml(
            """
            modality: dce
            pipeline:
              aif:
                method: detected
                detector:
                  method: late_detector
            """
        )
        assert config.aif.detector == AIF_DETECTORS.to_config("late_detector")

    def test_builtin_detector_option_is_rejected_for_late_detector(self):
        with pytest.raises(ValidationError) as excinfo:
            DetectedAIFSourceConfig(
                detector={"method": "late_detector", "n_candidates": 5}
            )
        assert excinfo.value.errors()[0]["type"] == "extra_forbidden"


# (modality, pipeline block, registry, built-in component to subclass)
TOP_LEVEL_SELECTIONS = [
    ("dce", "model", DCE_MODELS, "tofts"),
    ("dce", "t1_mapping", T1_METHODS, "vfa"),
    ("dce", "concentration", CONCENTRATION_MODELS, "spgr"),
    ("dce", "aif", AIF_SOURCES, "provided"),
    ("dsc", "leakage", LEAKAGE_METHODS, "none"),
    ("dsc", "deconvolution", DECONVOLUTION_METHODS, "cSVD"),
    ("asl", "m0", M0_CALIBRATIONS, "single"),
    ("asl", "difference", DIFFERENCE_METHODS, "pairwise"),
    ("asl", "quantification", QUANTIFICATION_METHODS, "single_pld"),
    ("ivim", "model", IVIM_MODELS, "biexponential"),
    ("ivim", "fitting", IVIM_FITTING_METHODS, "segmented"),
]


@pytest.mark.usefixtures("restore_registries")
@pytest.mark.parametrize(
    ("modality", "block", "registry", "base"),
    TOP_LEVEL_SELECTIONS,
    ids=[f"{modality}-{block}" for modality, block, _, _ in TOP_LEVEL_SELECTIONS],
)
class TestLateTopLevelSelection:
    """A component registered after import is a valid YAML selection."""

    def test_yaml(self, modality, block, registry, base):
        name = f"late_{block}"
        text = f"modality: {modality}\npipeline:\n  {block}:\n    method: {name}\n"
        with pytest.raises(ValidationError) as excinfo:
            validate_yaml(text)
        message = str(excinfo.value)
        assert f"Unknown {registry.kind} '{name}'" in message
        assert f"Valid: {', '.join(registry.names())}" in message

        register_late(registry, base, name)

        selected = getattr(validate_yaml(text), block)
        assert selected == registry.to_config(name)
        assert type(registry.create(selected)).__name__ == f"Late{name.title()}"

    def test_dump_defaults_lists_the_name(self, modality, block, registry, base):
        name = f"late_{block}"
        before = dump_defaults(modality)
        assert name not in before

        register_late(registry, base, name)

        choices = " | ".join(registry.names())
        assert name in choices
        default = registry_default(modality, block)
        assert f"  {block}:\n    method: {default}  # {choices}\n" in (
            dump_defaults(modality)
        )


PIPELINE_MODELS = {
    "dce": DCEPipelineYAML,
    "dsc": DSCPipelineYAML,
    "asl": ASLPipelineYAML,
    "ivim": IVIMPipelineYAML,
}


def registry_default(modality: str, block: str) -> str:
    """Return the default method name of a pipeline block."""
    field_choice = registry_choice_of(PIPELINE_MODELS[modality].model_fields[block])
    assert field_choice is not None
    assert field_choice.default is not None
    return field_choice.default.method


class TestLateIVIMComponents:
    """An IVIM model and an IVIM fitting method registered after import."""

    @pytest.fixture(autouse=True)
    def _register(self, restore_registries):
        register_late(IVIM_MODELS, "biexponential", "late_model")
        register_late(IVIM_FITTING_METHODS, "full", "late_fitting")

    def test_pipeline_config_accepts_names(self):
        config = IVIMPipelineConfig(model="late_model", fitting="late_fitting")
        assert config.model == IVIM_MODELS.to_config("late_model")
        assert config.fitting == IVIM_FITTING_METHODS.to_config("late_fitting")

    def test_pipeline_config_accepts_config_instances(self):
        model = IVIM_MODELS.to_config("late_model")
        fitting = IVIM_FITTING_METHODS.to_config("late_fitting")
        config = IVIMPipelineConfig(model=model, fitting=fitting)
        assert config.model is model
        assert config.fitting is fitting

    def test_yaml(self):
        config = validate_yaml(
            """
            modality: ivim
            pipeline:
              model:
                method: late_model
              fitting:
                method: late_fitting
            """
        )
        assert isinstance(config, IVIMPipelineYAML)
        assert config.model == IVIM_MODELS.to_config("late_model")
        assert config.fitting == IVIM_FITTING_METHODS.to_config("late_fitting")

    def test_late_components_give_the_result_of_their_base_classes(self, ivim_dro):
        signal = ivim_dro["signal"][8:24, 8:24, :1].astype(float)
        b_values = ivim_dro["b_values"].astype(float)
        base = fit_ivim(signal, b_values, model="biexponential", fitting="full")
        late = fit_ivim(signal, b_values, model="late_model", fitting="late_fitting")
        np.testing.assert_array_equal(late.d_map.values, base.d_map.values)
        np.testing.assert_array_equal(late.f_map.values, base.f_map.values)

        config = IVIMPipelineConfig(
            model="late_model", fitting="late_fitting", normalize_signal=False
        )
        result = IVIMPipeline(config).run(signal, b_values)
        np.testing.assert_array_equal(result.fit_result.d_map.values, base.d_map.values)


class TestLateDSCComponents:
    """A deconvolver and a leakage method registered after import."""

    @pytest.fixture(autouse=True)
    def _register(self, restore_registries):
        register_late(DECONVOLUTION_METHODS, "cSVD", "late_deconvolver")
        register_late(LEAKAGE_METHODS, "bsw", "late_leakage")

    def test_pipeline_config_accepts_names(self):
        config = DSCPipelineConfig(
            leakage="late_leakage", deconvolution="late_deconvolver"
        )
        assert config.leakage == LEAKAGE_METHODS.to_config("late_leakage")
        assert config.deconvolution == DECONVOLUTION_METHODS.to_config(
            "late_deconvolver"
        )

    def test_pipeline_config_accepts_config_instances(self):
        leakage = LEAKAGE_METHODS.to_config("late_leakage")
        deconvolution = DECONVOLUTION_METHODS.to_config("late_deconvolver")
        config = DSCPipelineConfig(leakage=leakage, deconvolution=deconvolution)
        assert config.leakage is leakage
        assert config.deconvolution is deconvolution

    def test_yaml(self):
        config = validate_yaml(
            """
            modality: dsc
            pipeline:
              leakage:
                method: late_leakage
              deconvolution:
                method: late_deconvolver
            """
        )
        assert isinstance(config, DSCPipelineYAML)
        assert config.leakage == LEAKAGE_METHODS.to_config("late_leakage")
        assert config.deconvolution == DECONVOLUTION_METHODS.to_config(
            "late_deconvolver"
        )

    def test_builtin_option_is_rejected_for_late_component(self):
        # The late components have a generated config without options.
        with pytest.raises(ValidationError) as excinfo:
            DSCPipelineYAML(
                deconvolution={"method": "late_deconvolver", "threshold": 0.1}
            )
        assert excinfo.value.errors()[0]["type"] == "extra_forbidden"

    def test_late_components_give_the_result_of_their_base_classes(self, dsc_dro):
        signal = dsc_dro["signal"][8:16, 8:16, :1].astype(float)
        time = dsc_dro["time"].astype(float)
        mask = dsc_dro["mask"][8:16, 8:16, :1]
        aif = signal[mask].mean(axis=0)

        base = DSCPipeline(DSCPipelineConfig(leakage="bsw", deconvolution="cSVD")).run(
            signal, time, aif_signal=aif, mask=mask
        )
        late = DSCPipeline(
            DSCPipelineConfig(leakage="late_leakage", deconvolution="late_deconvolver")
        ).run(signal, time, aif_signal=aif, mask=mask)

        np.testing.assert_array_equal(
            late.perfusion_maps.cbf.values, base.perfusion_maps.cbf.values
        )
        np.testing.assert_array_equal(late.delta_r2, base.delta_r2)


class TestDumpDefaultsNestedChoices:
    """The YAML template lists late names of nested selections."""

    def test_fitter_and_population_aif(self, restore_registries):
        before = dump_defaults("dce")
        assert before.count("method: lm  # bayesian | lm\n") == 2
        assert "method: parker  # fritz_hansen | georgiou | mcgrath | parker" in before

        register_late(FITTERS, "lm", "late_fitter", config=LateFitterConfig)
        register_late(POPULATION_AIFS, "parker", "late_aif")

        after = dump_defaults("dce")
        assert after.count("method: lm  # bayesian | late_fitter | lm\n") == 2
        assert (
            "method: parker  # fritz_hansen | georgiou | late_aif | mcgrath | parker"
            in after
        )

    def test_template_is_restored(self, restore_registries):
        before = {m: dump_defaults(m) for m in ("dce", "dsc", "asl", "ivim")}
        register_late(FITTERS, "lm", "late_fitter", config=LateFitterConfig)
        register_late(DCE_MODELS, "tofts", "late_model")
        assert dump_defaults("dce") != before["dce"]
        for registry, name in ((FITTERS, "late_fitter"), (DCE_MODELS, "late_model")):
            del registry._classes[name]
            del registry._configs[name]
        assert {m: dump_defaults(m) for m in before} == before


class TestUnknownNames:
    """An unknown name fails validation and the message lists the valid names."""

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            (
                "modality: dce\npipeline:\n  model:\n    method: nope\n",
                "Unknown DCE model 'nope'. Valid: 2cum, 2cxm, extended_tofts, "
                "patlak, tofts",
            ),
            (
                "modality: dce\npipeline:\n  fitting:\n    fitter:\n      method: nope\n",
                "Unknown fitter 'nope'. Valid: bayesian, lm",
            ),
            (
                "modality: dce\npipeline:\n  aif:\n    method: population\n"
                "    model:\n      method: nope\n",
                "Valid: fritz_hansen, georgiou, mcgrath, parker, weinmann",
            ),
            (
                "modality: asl\npipeline:\n  m0:\n    method: nope\n",
                "Valid: reference_region, single, voxelwise",
            ),
            (
                "modality: asl\npipeline:\n  quantification: nope\n",
                "Valid: multi_pld, single_pld",
            ),
            (
                "modality: dsc\npipeline:\n  deconvolution:\n    method: nope\n",
                "Unknown deconvolution method 'nope'. Valid: cSVD, oSVD, sSVD, "
                "tikhonov",
            ),
            (
                "modality: dsc\npipeline:\n  leakage: nope\n",
                "Unknown leakage correction method 'nope'. Valid: bsw, none",
            ),
            (
                "modality: ivim\npipeline:\n  model:\n    method: nope\n",
                "Unknown IVIM model 'nope'. Valid: biexponential, simplified",
            ),
            (
                "modality: ivim\npipeline:\n  fitting: nope\n",
                "Unknown IVIM fitting method 'nope'. Valid: bayesian, full, segmented",
            ),
            (
                "modality: ivim\npipeline:\n  fitting:\n    fitter:\n"
                "      method: nope\n",
                "Unknown fitter 'nope'. Valid: bayesian, lm",
            ),
        ],
    )
    def test_yaml(self, text, message):
        with pytest.raises(ValidationError) as excinfo:
            validate_yaml(text)
        assert message in str(excinfo.value)

    def test_python_config(self):
        with pytest.raises(ValidationError, match="Valid: bayesian, lm"):
            VFAConfig(fitter="nope")
        with pytest.raises(ValidationError, match="Valid: multi_criteria"):
            DetectedAIFSourceConfig(detector={"method": "nope"})


class TestBlockWithoutMethod:
    """A block without ``method`` selects the default method of the field."""

    def test_nested_fitter(self):
        config = VFAConfig(fitter={"max_iterations": 20})
        assert config.fitter == LMFitterConfig(max_iterations=20)

    def test_top_level_block(self):
        config = validate_yaml(
            "modality: asl\npipeline:\n  quantification:\n    t1_blood: 1600.0\n"
        )
        assert config.quantification.method == "single_pld"
        assert config.quantification.t1_blood == 1600.0

    def test_ivim_nested_fitter_keeps_the_default_of_the_method(self):
        # The default fitter of the segmented method has 500 iterations. A
        # block without ``method`` changes only the keys that it gives.
        config = SegmentedFittingConfig(fitter={"tolerance": 1e-3})
        assert config.fitter == LMFitterConfig(max_iterations=500, tolerance=1e-3)
        assert SegmentedFittingConfig(fitter="lm").fitter == LMFitterConfig(
            max_iterations=500
        )
        # The stage 1 fitter of the bayesian method has the plain LM defaults.
        assert BayesianFittingConfig(fitter={"tolerance": 1e-3}).fitter == (
            LMFitterConfig(tolerance=1e-3)
        )

    def test_dsc_top_level_block(self):
        config = validate_yaml(
            "modality: dsc\npipeline:\n  deconvolution:\n"
            "    default_threshold: 0.1\n  leakage:\n    use_t2_correction: false\n"
        )
        assert config.deconvolution.method == "oSVD"
        assert config.deconvolution.default_threshold == 0.1
        assert config.deconvolution.oscillation_index == 0.035
        assert config.leakage.method == "bsw"
        assert config.leakage.use_t2_correction is False

    def test_ivim_top_level_block(self):
        config = validate_yaml(
            "modality: ivim\npipeline:\n  fitting:\n    b_threshold: 150.0\n"
        )
        assert config.fitting.method == "segmented"
        assert config.fitting.b_threshold == 150.0
        assert config.fitting.fitter == LMFitterConfig(max_iterations=500)

    def test_option_of_other_method_is_rejected(self):
        with pytest.raises(ValidationError) as excinfo:
            VFAConfig(fitter={"n_samples": 5})
        assert excinfo.value.errors()[0]["type"] == "extra_forbidden"
