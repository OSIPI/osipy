"""Tests for fitter registry, aliases, and bounds override."""

import pytest
from pydantic import BaseModel, ValidationError

from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import (
    FITTERS,
    BayesianFitterConfig,
    LMFitterConfig,
)
from osipy.common.fitting.base import BaseFitter
from osipy.common.fitting.bayesian import BayesianFitter
from osipy.common.fitting.least_squares import LevenbergMarquardtFitter
from osipy.common.models.base import BaseComponent
from osipy.common.registry import Registry, all_registries


class TestFitterRegistry:
    def test_list_fitters_is_the_signal_model_fitters(self):
        """The shared registry holds only the signal-model fitters."""
        import osipy.dsc.deconvolution.svd_fitters  # noqa: F401

        assert FITTERS.names() == ["bayesian", "lm", "wls"]

    def test_svd_fitters_are_in_the_dsc_registry(self):
        """The DSC deconvolution fitters are not shared fitters."""
        from osipy.dsc.deconvolution import DECONVOLUTION_METHODS, BaseDeconvolver

        assert isinstance(DECONVOLUTION_METHODS, Registry)
        assert DECONVOLUTION_METHODS.base is BaseDeconvolver
        assert issubclass(BaseDeconvolver, BaseFitter)
        assert DECONVOLUTION_METHODS.names() == ["cSVD", "oSVD", "sSVD", "tikhonov"]
        for name in DECONVOLUTION_METHODS.names():
            assert name not in FITTERS
            with pytest.raises(DataValidationError, match="Unknown fitter"):
                FITTERS.create(name)

    def test_get_fitter_returns_new_default_instance(self):
        first = FITTERS.create("lm")
        second = FITTERS.create("lm")
        assert first is not second
        assert first.max_iterations == 100
        assert first.tolerance == 1e-6
        assert first.r2_threshold == 0.5

    def test_fitters_is_a_registry(self):
        assert isinstance(FITTERS, Registry)
        assert FITTERS.kind == "fitter"
        assert FITTERS.base is BaseFitter
        assert FITTERS in all_registries()

    def test_wrappers_use_fitters(self):
        assert FITTERS.names() == FITTERS.names()
        assert "lm" in FITTERS
        assert FITTERS.component_class("lm") is LevenbergMarquardtFitter
        assert FITTERS.component_class("bayesian") is BayesianFitter
        assert FITTERS.config_class("lm") is LMFitterConfig
        assert FITTERS.config_class("bayesian") is BayesianFitterConfig

    def test_register_fitter_rejects_non_fitter(self):
        with pytest.raises(TypeError, match="not a subclass of BaseFitter"):
            FITTERS.register("not_a_fitter")(dict)
        assert "not_a_fitter" not in FITTERS

    def test_register_fitter_rejects_config_mismatch(self):
        class WrongDefault(LMFitterConfig):
            max_iterations: int = 5

        with pytest.raises(TypeError, match="max_iterations"):
            FITTERS.register("lm", config=WrongDefault)(LevenbergMarquardtFitter)
        assert FITTERS.config_class("lm") is LMFitterConfig

    def test_fitters_are_components(self):
        from osipy.dsc.deconvolution import DECONVOLUTION_METHODS

        assert issubclass(BaseFitter, BaseComponent)
        fitters = [FITTERS.create(name) for name in ["lm", "bayesian"]]
        fitters += [
            DECONVOLUTION_METHODS.create(name)
            for name in ["sSVD", "cSVD", "oSVD", "tikhonov"]
        ]
        for fitter in fitters:
            assert isinstance(fitter, BaseComponent)
            assert fitter.name
            assert fitter.reference

    def test_svd_fitters_keep_constructor_options(self):
        from osipy.dsc.deconvolution import DECONVOLUTION_METHODS

        assert (
            DECONVOLUTION_METHODS.component_class("sSVD")(threshold=0.1).threshold
            == 0.1
        )
        assert (
            DECONVOLUTION_METHODS.component_class("tikhonov")(lambda_=0.5).lambda_
            == 0.5
        )
        assert list(DECONVOLUTION_METHODS.config_class("oSVD").model_fields) == [
            "method",
            "oscillation_index",
            "default_threshold",
        ]


class TestLMFitterConfig:
    def test_defaults(self):
        cfg = LMFitterConfig()
        assert cfg.method == "lm"
        assert cfg.max_iterations == 100
        assert cfg.tolerance == 1e-6
        assert cfg.r2_threshold == 0.5

    def test_validates_from_dict(self):
        cfg = LMFitterConfig.model_validate(
            {"method": "lm", "max_iterations": 20, "tolerance": 1e-4}
        )
        assert cfg.max_iterations == 20
        assert cfg.tolerance == 1e-4

    def test_rejects_unknown_key(self):
        with pytest.raises(ValidationError):
            LMFitterConfig.model_validate({"max_iter": 20})

    def test_rejects_other_method(self):
        with pytest.raises(ValidationError):
            LMFitterConfig.model_validate({"method": "bayesian"})

    @pytest.mark.parametrize(
        "values",
        [
            {"max_iterations": 0},
            {"tolerance": 0.0},
            {"r2_threshold": -0.1},
            {"r2_threshold": 1.1},
        ],
    )
    def test_rejects_out_of_range(self, values):
        with pytest.raises(ValidationError):
            LMFitterConfig.model_validate(values)

    def test_build_applies_options(self):
        fitter = FITTERS.create(
            LMFitterConfig(max_iterations=7, tolerance=1e-3, r2_threshold=0.9)
        )
        assert isinstance(fitter, LevenbergMarquardtFitter)
        assert fitter.max_iterations == 7
        assert fitter.tolerance == 1e-3
        assert fitter.r2_threshold == 0.9

    def test_build_by_name_equals_default_constructor(self):
        built = FITTERS.create("lm")
        default = LevenbergMarquardtFitter()
        assert isinstance(built, LevenbergMarquardtFitter)
        assert vars(built) == vars(default)


class TestBayesianFitterConfig:
    def test_defaults(self):
        cfg = BayesianFitterConfig()
        assert cfg.method == "bayesian"
        assert cfg.n_samples == 100
        assert cfg.noise_std is None
        assert cfg.compute_uncertainty is False
        assert cfg.tolerance == 1e-6
        assert cfg.r2_threshold == 0.5

    def test_validates_from_dict(self):
        cfg = BayesianFitterConfig.model_validate(
            {"method": "bayesian", "n_samples": 30, "noise_std": 0.02}
        )
        assert cfg.n_samples == 30
        assert cfg.noise_std == 0.02

    def test_rejects_unknown_key(self):
        with pytest.raises(ValidationError):
            BayesianFitterConfig.model_validate({"max_iterations": 20})

    def test_constructor_only_parameters_have_no_field(self):
        assert "prior_std" not in BayesianFitterConfig.model_fields
        assert "chunk_size" not in BayesianFitterConfig.model_fields
        with pytest.raises(ValidationError):
            BayesianFitterConfig.model_validate({"chunk_size": 10})

    @pytest.mark.parametrize(
        "values",
        [
            {"n_samples": 0},
            {"noise_std": 0.0},
            {"tolerance": -1.0},
            {"r2_threshold": 2.0},
        ],
    )
    def test_rejects_out_of_range(self, values):
        with pytest.raises(ValidationError):
            BayesianFitterConfig.model_validate(values)

    def test_build_applies_options(self):
        fitter = FITTERS.create(
            BayesianFitterConfig(
                n_samples=7,
                noise_std=0.05,
                compute_uncertainty=True,
                tolerance=1e-3,
                r2_threshold=0.9,
            )
        )
        assert isinstance(fitter, BayesianFitter)
        assert fitter.n_samples == 7
        assert fitter.noise_std == 0.05
        assert fitter.compute_uncertainty is True
        assert fitter.tolerance == 1e-3
        assert fitter.r2_threshold == 0.9

    def test_default_r2_threshold_is_unchanged(self):
        assert BayesianFitter().r2_threshold == 0.5
        assert BayesianFitter(r2_threshold=0.8).r2_threshold == 0.8
        built = FITTERS.create("bayesian")
        assert isinstance(built, BayesianFitter)
        assert built.r2_threshold == 0.5
        assert built.n_samples == 100


class TestFitterChoice:
    def test_selects_config_by_method(self):
        class Holder(BaseModel):
            fitter: MethodConfig = FITTERS.choice()

        holder = Holder.model_validate({"fitter": {"method": "lm", "tolerance": 1e-3}})
        assert isinstance(holder.fitter, LMFitterConfig)
        assert FITTERS.create(holder.fitter).tolerance == 1e-3

    def test_rejects_cross_method_key(self):
        class Holder(BaseModel):
            fitter: MethodConfig = FITTERS.choice()

        with pytest.raises(ValidationError):
            Holder.model_validate({"fitter": {"method": "lm", "n_samples": 5}})


class TestMergeBounds:
    def test_merge_none_returns_original(self):
        model_bounds = {"Ktrans": (0.0, 1.0), "ve": (0.0, 1.0)}
        result = BaseFitter._merge_bounds(model_bounds, None)
        assert result == model_bounds

    def test_merge_overrides_specific_param(self):
        model_bounds = {"Ktrans": (0.0, 1.0), "ve": (0.0, 1.0)}
        overrides = {"Ktrans": (0.0, 5.0)}
        result = BaseFitter._merge_bounds(model_bounds, overrides)
        assert result["Ktrans"] == (0.0, 5.0)
        assert result["ve"] == (0.0, 1.0)

    def test_merge_does_not_mutate_original(self):
        model_bounds = {"Ktrans": (0.0, 1.0), "ve": (0.0, 1.0)}
        overrides = {"Ktrans": (0.0, 5.0)}
        BaseFitter._merge_bounds(model_bounds, overrides)
        assert model_bounds["Ktrans"] == (0.0, 1.0)


class TestWLSFitterRegistry:
    def test_wls_is_registered_with_its_config(self):
        from osipy.common.fitting import WeightedLeastSquaresFitter, WLSFitterConfig

        assert FITTERS.component_class("wls") is WeightedLeastSquaresFitter
        assert FITTERS.config_class("wls") is WLSFitterConfig
        assert isinstance(FITTERS.create("wls"), WeightedLeastSquaresFitter)

    def test_wls_config_sets_the_options(self):
        from osipy.common.fitting import WLSFitterConfig

        config = WLSFitterConfig(max_iterations=3, tolerance=0.0, r2_threshold=0.9)
        fitter = FITTERS.create(config)
        assert fitter.max_iterations == 3
        assert fitter.tolerance == 0.0
        assert fitter.r2_threshold == 0.9
        with pytest.raises(ValidationError):
            WLSFitterConfig(max_iterations=-1)
