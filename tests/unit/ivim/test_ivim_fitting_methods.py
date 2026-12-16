"""Tests for the IVIM fitting methods: registry, configs, recovery and options."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from pydantic import Field, ValidationError

from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import FITTERS, BayesianFitterConfig, LMFitterConfig
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from osipy.ivim import (
    IVIM_FITTING_METHODS,
    IVIM_MODELS,
    BaseIVIMFittingMethod,
    BayesianFittingConfig,
    FullFittingConfig,
    SegmentedFittingConfig,
    SimplifiedModelConfig,
    fit_ivim,
)
from osipy.ivim.fitting import (
    BayesianIVIMFitting,
    FullIVIMFitting,
    SegmentedIVIMFitting,
)
from tests.conftest import generate_ivim_model_signal, generate_synthetic_ivim_data

METHODS = ["segmented", "full", "bayesian"]
MODELS = ["biexponential", "simplified"]
CONFIGS: dict[str, type[MethodConfig]] = {
    "segmented": SegmentedFittingConfig,
    "full": FullFittingConfig,
    "bayesian": BayesianFittingConfig,
}
CLASSES: dict[str, type[BaseIVIMFittingMethod]] = {
    "segmented": SegmentedIVIMFitting,
    "full": FullIVIMFitting,
    "bayesian": BayesianIVIMFitting,
}
# Default fitter of the segmented and full methods. The values are the IVIM
# defaults that these methods gave to the LM fitter before they had a nested
# fitter config.
IVIM_LM_DEFAULT = LMFitterConfig(max_iterations=500)


@pytest.fixture(scope="module")
def noisy() -> dict[str, Any]:
    """Noisy IVIM signals of the shared generator (16 x 16 x 2 voxels)."""
    data = generate_synthetic_ivim_data(shape=(16, 16, 2))
    return {
        "signal": data["signal"].astype(float),
        "b_values": data["b_values"].astype(float),
        "mask": data["mask"],
    }


def _maps(noisy: dict[str, Any], model: Any, fitting: Any) -> np.ndarray:
    """Fit the noisy data and return the D, D*, f and S0 maps as one array."""
    result = fit_ivim(
        noisy["signal"],
        noisy["b_values"],
        mask=noisy["mask"],
        model=model,
        fitting=fitting,
    )
    return np.stack(
        [
            result.d_map.values,
            result.d_star_map.values,
            result.f_map.values,
            result.s0_map.values,
            result.quality_mask.astype(float),
        ]
    )


_DEFAULT_MAPS: dict[tuple[str, str], np.ndarray] = {}


def _default_maps(noisy: dict[str, Any], model: str, name: str) -> np.ndarray:
    """Return the maps of the method ``name`` with default options (cached)."""
    key = (model, name)
    if key not in _DEFAULT_MAPS:
        _DEFAULT_MAPS[key] = _maps(noisy, model, CONFIGS[name]())
    return _DEFAULT_MAPS[key]


def _differs(a: np.ndarray, b: np.ndarray) -> bool:
    return not np.allclose(a, b, rtol=1e-3, atol=1e-9)


def _within_default_tolerance(
    estimate: np.ndarray, truth: np.ndarray, parameter: str
) -> np.ndarray:
    """Apply the OSIPI tolerance rule of ``validate_against_dro``."""
    tolerance = DEFAULT_TOLERANCES[parameter]
    absolute = np.abs(estimate - truth)
    relative = absolute / (np.abs(truth) + 1e-10)
    return (absolute <= tolerance["absolute"]) | (relative <= tolerance["relative"])


class TestIVIMFittingMethodRegistry:
    """Registry of the IVIM fitting methods."""

    def test_list(self) -> None:
        assert IVIM_FITTING_METHODS.names() == ["bayesian", "full", "segmented"]
        assert IVIM_FITTING_METHODS.names() == IVIM_FITTING_METHODS.names()

    @pytest.mark.parametrize("name", METHODS)
    def test_get_returns_the_method(self, name: str) -> None:
        method = IVIM_FITTING_METHODS.create(name)
        assert isinstance(method, BaseIVIMFittingMethod)
        assert type(method) is CLASSES[name]
        assert method.name == name
        assert IVIM_FITTING_METHODS.config_class(name) is CONFIGS[name]

    def test_unknown_raises(self) -> None:
        with pytest.raises(
            DataValidationError,
            match="Unknown IVIM fitting method 'unknown'",
        ):
            IVIM_FITTING_METHODS.create("unknown")

    def test_a_fitter_name_is_not_a_fitting_method(self) -> None:
        """``lm`` is a fitter of ``FITTERS``, not an IVIM fitting method."""
        assert "lm" in FITTERS
        with pytest.raises(DataValidationError):
            IVIM_FITTING_METHODS.create("lm")

    def test_register_a_method_with_a_config(self) -> None:
        class TightConfig(MethodConfig):
            """Configuration of the throwaway method (``"test_tight"``)."""

            method: Literal["test_tight"] = "test_tight"
            upper_f: float = Field(default=0.3, gt=0.0)

        try:

            @IVIM_FITTING_METHODS.register("test_tight", config=TightConfig)
            class TightFitting(FullIVIMFitting):
                def __init__(self, upper_f: float = 0.3) -> None:
                    super().__init__(bounds={"f": (0.0, upper_f)})

            assert "test_tight" in IVIM_FITTING_METHODS.names()
            built = IVIM_FITTING_METHODS.create(TightConfig(upper_f=0.2))
            assert isinstance(built, TightFitting)
            assert built.bounds == {"f": (0.0, 0.2)}
        finally:
            IVIM_FITTING_METHODS._classes.pop("test_tight", None)
            IVIM_FITTING_METHODS._configs.pop("test_tight", None)

    def test_register_rejects_a_class_that_is_not_a_fitting_method(self) -> None:
        with pytest.raises(TypeError, match="not a subclass"):

            @IVIM_FITTING_METHODS.register("test_wrong")
            class NotAMethod:
                pass


class TestIVIMFittingConfigs:
    """Config models of the fitting methods and the components they build."""

    def test_segmented_defaults(self) -> None:
        config = SegmentedFittingConfig()
        assert config.method == "segmented"
        assert config.b_threshold == 200.0
        assert config.bounds is None
        assert config.initial_guess is None
        assert config.fitter == IVIM_LM_DEFAULT

    def test_full_defaults(self) -> None:
        config = FullFittingConfig()
        assert config.method == "full"
        assert "b_threshold" not in FullFittingConfig.model_fields
        assert config.bounds is None
        assert config.initial_guess is None
        assert config.fitter == IVIM_LM_DEFAULT

    def test_bayesian_defaults(self) -> None:
        config = BayesianFittingConfig()
        assert config.method == "bayesian"
        assert config.b_threshold == 200.0
        assert config.bounds is None
        assert config.initial_guess is None
        assert config.prior_scale == 1.5
        assert config.noise_std is None
        assert config.compute_uncertainty is True
        # Stage 1 uses the plain defaults of the LM fitter.
        assert config.fitter == LMFitterConfig()
        assert config.fitter.max_iterations == 100

    @pytest.mark.parametrize("name", METHODS)
    def test_no_flat_fitter_options(self, name: str) -> None:
        """``max_iterations`` and ``tolerance`` are options of the nested fitter."""
        fields = CONFIGS[name].model_fields
        assert "max_iterations" not in fields
        assert "tolerance" not in fields
        with pytest.raises(ValidationError):
            CONFIGS[name](max_iterations=50)

    def test_prior_options_only_on_bayesian(self) -> None:
        assert "prior_scale" in BayesianFittingConfig.model_fields
        assert "prior_scale" not in SegmentedFittingConfig.model_fields
        assert "prior_scale" not in FullFittingConfig.model_fields

    @pytest.mark.parametrize("name", METHODS)
    def test_extra_keys_forbidden(self, name: str) -> None:
        with pytest.raises(ValidationError):
            CONFIGS[name](nonsense=1)

    @pytest.mark.parametrize("name", METHODS)
    def test_config_is_frozen(self, name: str) -> None:
        config = CONFIGS[name]()
        with pytest.raises(ValidationError):
            config.bounds = {"D": (1e-4, 3e-3)}  # type: ignore[misc]

    @pytest.mark.parametrize("name", METHODS)
    def test_bounds_validation(self, name: str) -> None:
        with pytest.raises(ValidationError, match="must be"):
            CONFIGS[name](bounds={"D": [1e-4]})
        with pytest.raises(ValidationError, match="Lower bound > upper bound"):
            CONFIGS[name](bounds={"D": [3e-3, 1e-4]})
        config = CONFIGS[name](bounds={"D": [1e-4, 3e-3]})
        assert config.bounds == {"D": (1e-4, 3e-3)}  # type: ignore[attr-defined]

    @pytest.mark.parametrize("name", ["segmented", "bayesian"])
    def test_b_threshold_must_be_positive(self, name: str) -> None:
        with pytest.raises(ValidationError):
            CONFIGS[name](b_threshold=0.0)

    def test_segmented_config_builds_the_component_with_its_options(self) -> None:
        config = SegmentedFittingConfig(
            b_threshold=150.0,
            bounds={"D": [1e-4, 3e-3]},
            initial_guess={"f": 0.2},
            fitter={"max_iterations": 40, "tolerance": 1e-4, "r2_threshold": 0.8},
        )
        method = IVIM_FITTING_METHODS.create(config)
        assert isinstance(method, SegmentedIVIMFitting)
        assert method.b_threshold == 150.0
        assert method.bounds == {"D": (1e-4, 3e-3)}
        assert method.initial_guess == {"f": 0.2}
        fitter = FITTERS.create(method.fitter)
        assert fitter.max_iterations == 40
        assert fitter.tolerance == 1e-4
        assert fitter.r2_threshold == 0.8

    def test_full_config_builds_the_component_with_its_options(self) -> None:
        config = FullFittingConfig(
            bounds={"f": [0.0, 0.4]},
            initial_guess={"D": 1.2e-3},
            fitter=BayesianFitterConfig(n_samples=20),
        )
        method = IVIM_FITTING_METHODS.create(config)
        assert isinstance(method, FullIVIMFitting)
        assert method.bounds == {"f": (0.0, 0.4)}
        assert method.initial_guess == {"D": 1.2e-3}
        assert method.fitter == BayesianFitterConfig(n_samples=20)

    def test_bayesian_config_builds_the_component_with_its_options(self) -> None:
        config = BayesianFittingConfig(
            b_threshold=120.0,
            bounds={"D*": [5e-3, 0.05]},
            initial_guess={"D*": 0.02},
            prior_scale=2.5,
            noise_std=0.03,
            compute_uncertainty=False,
            fitter={"max_iterations": 30},
        )
        method = IVIM_FITTING_METHODS.create(config)
        assert isinstance(method, BayesianIVIMFitting)
        assert method.b_threshold == 120.0
        assert method.bounds == {"D*": (5e-3, 0.05)}
        assert method.initial_guess == {"D*": 0.02}
        assert method.prior_scale == 2.5
        assert method.noise_std == 0.03
        assert method.compute_uncertainty is False
        assert method.fitter == LMFitterConfig(max_iterations=30)

    @pytest.mark.parametrize("name", ["segmented", "full"])
    def test_fitter_name_keeps_the_default_of_the_method(self, name: str) -> None:
        """The name ``lm`` selects the default fitter of the method."""
        assert CLASSES[name](fitter="lm").fitter == IVIM_LM_DEFAULT  # type: ignore[call-arg]
        assert CLASSES[name]().fitter == IVIM_LM_DEFAULT  # type: ignore[attr-defined]
        assert CONFIGS[name](fitter="lm").fitter == IVIM_LM_DEFAULT  # type: ignore[attr-defined]

    @pytest.mark.parametrize("name", METHODS)
    def test_unknown_fitter_raises(self, name: str) -> None:
        with pytest.raises(DataValidationError, match="Unknown fitter 'nope'"):
            CLASSES[name](fitter="nope")  # type: ignore[call-arg]
        with pytest.raises(ValidationError, match="Valid: bayesian, lm"):
            CONFIGS[name](fitter="nope")

    def test_component_copies_its_mappings(self) -> None:
        bounds = {"D": (1e-4, 3e-3)}
        guess = {"f": 0.2}
        method = SegmentedIVIMFitting(bounds=bounds, initial_guess=guess)
        bounds["D"] = (0.0, 1.0)
        guess["f"] = 0.5
        assert method.bounds == {"D": (1e-4, 3e-3)}
        assert method.initial_guess == {"f": 0.2}


class TestRecovery:
    """Each method recovers known parameters with each model.

    The truth maps come from the shared IVIM generator. The signals come
    from the model equations and have no noise. The noisy signals of the
    generator do not reach the OSIPI tolerances for f and D* with any
    method, thus they are not used here.
    """

    @pytest.fixture(scope="class")
    def truth(self) -> dict[str, Any]:
        data = generate_synthetic_ivim_data(shape=(16, 16, 2))
        return {
            "b_values": data["b_values"].astype(float),
            "mask": data["mask"],
            "D": data["d"].astype(float),
            "D*": data["d_star"].astype(float),
            "f": data["f"].astype(float),
        }

    @pytest.mark.parametrize("method", METHODS)
    def test_biexponential(self, truth: dict[str, Any], method: str) -> None:
        signal = generate_ivim_model_signal(
            truth["b_values"], truth["D"], truth["f"], d_star=truth["D*"]
        )
        mask = truth["mask"]
        result = fit_ivim(
            signal, truth["b_values"], mask=mask, model="biexponential", fitting=method
        )
        assert result.quality_mask[mask].all()
        for name, estimate in (
            ("D", result.d_map),
            ("D*", result.d_star_map),
            ("f", result.f_map),
        ):
            within = _within_default_tolerance(
                estimate.values[mask], truth[name][mask], name
            )
            assert within.all(), f"{name}: {within.mean():.1%} within tolerance"

    @pytest.mark.parametrize("method", METHODS)
    def test_simplified(self, truth: dict[str, Any], method: str) -> None:
        # Known limitation: the method ``full`` replaces the cutoff of the
        # simplified model with 0. It thus recovers the parameters of a
        # signal that has the perfusion term only at b = 0, and not of a
        # signal with the configured cutoff of 200 s/mm^2.
        cutoff = 0.0 if method == "full" else 200.0
        signal = generate_ivim_model_signal(
            truth["b_values"], truth["D"], truth["f"], b_threshold=cutoff
        )
        mask = truth["mask"]
        result = fit_ivim(
            signal, truth["b_values"], mask=mask, model="simplified", fitting=method
        )
        assert result.quality_mask[mask].all()
        for name, estimate in (("D", result.d_map), ("f", result.f_map)):
            within = _within_default_tolerance(
                estimate.values[mask], truth[name][mask], name
            )
            assert within.all(), f"{name}: {within.mean():.1%} within tolerance"
        # The simplified model has no D*. The result holds a map of zeros.
        assert not result.d_star_map.values.any()

    def test_full_does_not_recover_the_simplified_model_with_its_cutoff(
        self, truth: dict[str, Any]
    ) -> None:
        # Known limitation: see ``test_simplified``. With a signal made with
        # the default cutoff of the model (200 s/mm^2), ``full`` gives f
        # outside the tolerance in all voxels.
        signal = generate_ivim_model_signal(truth["b_values"], truth["D"], truth["f"])
        mask = truth["mask"]
        result = fit_ivim(
            signal, truth["b_values"], mask=mask, model="simplified", fitting="full"
        )
        within = _within_default_tolerance(
            result.f_map.values[mask], truth["f"][mask], "f"
        )
        assert not within.any()


class TestOptions:
    """An option that is set through the config changes the output."""

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("name", ["segmented", "bayesian"])
    def test_b_threshold(self, noisy: dict[str, Any], name: str, model: str) -> None:
        default = _default_maps(noisy, model, name)
        changed = _maps(noisy, model, CONFIGS[name](b_threshold=50.0))
        assert _differs(default, changed)

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("name", METHODS)
    def test_bounds(self, noisy: dict[str, Any], name: str, model: str) -> None:
        bounds = {"D": (1.5e-3, 3e-3)}
        default = _default_maps(noisy, model, name)
        changed = _maps(noisy, model, CONFIGS[name](bounds=bounds))
        assert _differs(default, changed)
        mask = noisy["mask"]
        # The D map is the first map. The fit keeps D inside the new bounds.
        assert (changed[0][mask] >= 1.5e-3).all()
        assert (default[0][mask] < 1.5e-3).any()

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("name", METHODS)
    def test_initial_guess(self, noisy: dict[str, Any], name: str, model: str) -> None:
        # A converged fit does not depend on its start values. Two iterations
        # keep the fit near the start values, thus the option shows.
        guess = {"D": 3e-3, "f": 0.5}
        short = {"method": "lm", "max_iterations": 2}
        default = _maps(noisy, model, CONFIGS[name](fitter=short))
        changed = _maps(noisy, model, CONFIGS[name](initial_guess=guess, fitter=short))
        assert _differs(default, changed)

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("name", METHODS)
    @pytest.mark.parametrize(
        "fitter",
        [{"max_iterations": 2}, {"tolerance": 0.5}],
        ids=lambda f: next(iter(f)),
    )
    def test_nested_fitter_option(
        self, noisy: dict[str, Any], name: str, model: str, fitter: dict[str, Any]
    ) -> None:
        default = _default_maps(noisy, model, name)
        changed = _maps(noisy, model, CONFIGS[name](fitter=fitter))
        assert _differs(default, changed)

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("name", METHODS)
    def test_nested_fitter_r2_threshold_has_no_effect(
        self, noisy: dict[str, Any], name: str, model: str
    ) -> None:
        # Known limitation: the fitter option ``r2_threshold`` does not change
        # the output. The fitters do not apply an R-squared cutoff to the
        # quality mask, and the IVIM quality mask has no R-squared term. A
        # voxel with a low R-squared thus stays valid.
        default = _default_maps(noisy, model, name)
        changed = _maps(noisy, model, CONFIGS[name](fitter={"r2_threshold": 0.999}))
        np.testing.assert_array_equal(default, changed)
        result = fit_ivim(
            noisy["signal"],
            noisy["b_values"],
            mask=noisy["mask"],
            model=model,
            fitting=CONFIGS[name](fitter={"r2_threshold": 0.999}),
        )
        assert result.r_squared is not None
        assert (result.r_squared[result.quality_mask] < 0.999).any()

    @pytest.mark.parametrize("name", METHODS)
    def test_nested_fitter_selection(self, noisy: dict[str, Any], name: str) -> None:
        """A different fitter from ``FITTERS`` changes the output."""
        default = _default_maps(noisy, "biexponential", name)
        changed = _maps(
            noisy, "biexponential", CONFIGS[name](fitter=BayesianFitterConfig())
        )
        assert _differs(default, changed)

    @pytest.mark.parametrize(
        ("option", "value"), [("prior_scale", 0.05), ("noise_std", 0.2)]
    )
    def test_bayesian_prior_option(
        self, noisy: dict[str, Any], option: str, value: float
    ) -> None:
        default = _default_maps(noisy, "biexponential", "bayesian")
        changed = _maps(
            noisy, "biexponential", BayesianFittingConfig(**{option: value})
        )
        assert _differs(default, changed)

    def test_bayesian_compute_uncertainty(self, noisy: dict[str, Any]) -> None:
        model = IVIM_MODELS.create("biexponential")
        outputs = {}
        for flag in (True, False):
            method = IVIM_FITTING_METHODS.create(
                BayesianFittingConfig(compute_uncertainty=flag)
            )
            outputs[flag] = method.fit(
                noisy["signal"], noisy["b_values"], model, noisy["mask"]
            )
        std_keys = {"S0_std", "D_std", "D*_std", "f_std"}
        assert std_keys <= set(outputs[True])
        assert not std_keys & set(outputs[False])
        for key in std_keys:
            assert (outputs[True][key].values >= 0).all()
            assert outputs[True][key].units == outputs[True][key[:-4]].units

    def test_bayesian_compute_uncertainty_has_no_effect_on_fit_ivim(
        self, noisy: dict[str, Any]
    ) -> None:
        # Known limitation: ``IVIMFitResult`` has no field for the
        # ``{param}_std`` maps. ``fit_ivim`` and the pipeline thus give the
        # same result with ``compute_uncertainty`` True and False.
        with_maps = _default_maps(noisy, "biexponential", "bayesian")
        without = _maps(
            noisy, "biexponential", BayesianFittingConfig(compute_uncertainty=False)
        )
        np.testing.assert_array_equal(with_maps, without)

    def test_segmented_and_full_differ_only_in_the_initial_estimates(self) -> None:
        # Known limitation: ``segmented`` is not a two-step fit. It runs the
        # same joint fit as ``full`` from different initial estimates. On
        # signals without noise the two methods give the same parameters.
        data = generate_synthetic_ivim_data(shape=(16, 16, 2))
        b_values = data["b_values"].astype(float)
        mask = data["mask"]
        signal = generate_ivim_model_signal(
            b_values, data["d"], data["f"], d_star=data["d_star"]
        )
        segmented = fit_ivim(signal, b_values, mask=mask, fitting="segmented")
        full = fit_ivim(signal, b_values, mask=mask, fitting="full")
        np.testing.assert_allclose(
            segmented.d_map.values[mask], full.d_map.values[mask], rtol=1e-6
        )
        np.testing.assert_allclose(
            segmented.f_map.values[mask], full.f_map.values[mask], rtol=1e-6
        )


class TestModelCutoffWithEachMethod:
    """``model.b_threshold`` and ``fitting.b_threshold`` are separate options."""

    @pytest.mark.parametrize("name", ["segmented", "bayesian"])
    def test_model_cutoff_changes_the_output(
        self, noisy: dict[str, Any], name: str
    ) -> None:
        default = _default_maps(noisy, "simplified", name)
        changed = _maps(noisy, SimplifiedModelConfig(b_threshold=50.0), CONFIGS[name]())
        assert _differs(default, changed)

    def test_the_two_thresholds_are_independent(self, noisy: dict[str, Any]) -> None:
        both = _maps(
            noisy,
            SimplifiedModelConfig(b_threshold=50.0),
            SegmentedFittingConfig(b_threshold=50.0),
        )
        only_model = _maps(
            noisy, SimplifiedModelConfig(b_threshold=50.0), SegmentedFittingConfig()
        )
        only_fitting = _maps(
            noisy, SimplifiedModelConfig(), SegmentedFittingConfig(b_threshold=50.0)
        )
        assert _differs(both, only_model)
        assert _differs(both, only_fitting)
        assert _differs(only_model, only_fitting)

    def test_model_cutoff_has_no_effect_with_full(self, noisy: dict[str, Any]) -> None:
        # Known limitation: the method ``full`` replaces the cutoff of the
        # simplified model with 0. The model option ``b_threshold`` thus does
        # not change the output with this method.
        default = _default_maps(noisy, "simplified", "full")
        changed = _maps(
            noisy, SimplifiedModelConfig(b_threshold=50.0), FullFittingConfig()
        )
        np.testing.assert_array_equal(default, changed)

    def test_full_does_not_change_the_model_of_the_caller(
        self, noisy: dict[str, Any]
    ) -> None:
        model = IVIM_MODELS.create(SimplifiedModelConfig(b_threshold=150.0))
        FullIVIMFitting().fit(noisy["signal"], noisy["b_values"], model, noisy["mask"])
        assert model.b_threshold == 150.0  # type: ignore[attr-defined]


class TestParameterNames:
    """``bounds`` and ``initial_guess`` name parameters of the selected model."""

    @pytest.mark.parametrize("name", METHODS)
    @pytest.mark.parametrize("option", ["bounds", "initial_guess"])
    def test_unknown_name_raises(
        self, noisy: dict[str, Any], name: str, option: str
    ) -> None:
        value: Any = (2e-3, 0.1) if option == "bounds" else 0.01
        config = CONFIGS[name](**{option: {"D_star": value}})
        with pytest.raises(DataValidationError) as excinfo:
            fit_ivim(noisy["signal"], noisy["b_values"], fitting=config)
        message = str(excinfo.value)
        assert message.startswith(f"{option} names parameters")
        assert "D_star" in message
        assert "Valid: S0, D, D*, f" in message

    @pytest.mark.parametrize("option", ["bounds", "initial_guess"])
    def test_names_follow_the_selected_model(
        self, noisy: dict[str, Any], option: str
    ) -> None:
        value: Any = (5e-3, 0.05) if option == "bounds" else 0.02
        config = SegmentedFittingConfig(**{option: {"D*": value}})
        # ``D*`` is a parameter of the bi-exponential model.
        fit_ivim(noisy["signal"], noisy["b_values"], mask=noisy["mask"], fitting=config)
        # The simplified model has no ``D*``.
        with pytest.raises(DataValidationError, match="Valid: S0, D, f"):
            fit_ivim(
                noisy["signal"], noisy["b_values"], model="simplified", fitting=config
            )

    def test_check_model(self) -> None:
        method = SegmentedIVIMFitting(bounds={"D": (1e-4, 3e-3)})
        method.check_model(IVIM_MODELS.create("biexponential"))
        method.check_model(IVIM_MODELS.create("simplified"))
        with pytest.raises(DataValidationError, match="initial_guess names"):
            FullIVIMFitting(initial_guess={"d": 1e-3}).check_model(
                IVIM_MODELS.create("biexponential")
            )


class TestFitIVIMSelections:
    """``fit_ivim`` selects the model and the method by name or by config."""

    def test_defaults(self, noisy: dict[str, Any]) -> None:
        default = fit_ivim(noisy["signal"], noisy["b_values"], mask=noisy["mask"])
        explicit = fit_ivim(
            noisy["signal"],
            noisy["b_values"],
            mask=noisy["mask"],
            model="biexponential",
            fitting=SegmentedFittingConfig(),
        )
        np.testing.assert_array_equal(default.d_map.values, explicit.d_map.values)
        np.testing.assert_array_equal(
            default.d_star_map.values, explicit.d_star_map.values
        )

    @pytest.mark.parametrize("argument", ["model", "fitting"])
    def test_unknown_name_raises(self, noisy: dict[str, Any], argument: str) -> None:
        kind = "IVIM model" if argument == "model" else "IVIM fitting method"
        with pytest.raises(DataValidationError, match=f"Unknown {kind} 'nope'"):
            fit_ivim(noisy["signal"], noisy["b_values"], **{argument: "nope"})

    def test_wrong_config_type_raises(self, noisy: dict[str, Any]) -> None:
        with pytest.raises(DataValidationError):
            fit_ivim(noisy["signal"], noisy["b_values"], fitting=LMFitterConfig())
        with pytest.raises(DataValidationError):
            fit_ivim(
                noisy["signal"], noisy["b_values"], fitting=SimplifiedModelConfig()
            )
        with pytest.raises(DataValidationError):
            fit_ivim(noisy["signal"], noisy["b_values"], model=SegmentedFittingConfig())

    @pytest.mark.parametrize("argument", ["model", "fitting"])
    def test_mapping_and_none_raise_type_error(
        self, noisy: dict[str, Any], argument: str
    ) -> None:
        for value in ({"method": "segmented"}, None):
            with pytest.raises(TypeError):
                fit_ivim(noisy["signal"], noisy["b_values"], **{argument: value})

    def test_removed_arguments_raise_type_error(self, noisy: dict[str, Any]) -> None:
        with pytest.raises(TypeError):
            fit_ivim(noisy["signal"], noisy["b_values"], method="full")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            fit_ivim(noisy["signal"], noisy["b_values"], params=None)  # type: ignore[call-arg]

    def test_nested_fitter_settings_reach_the_fitter(
        self, noisy: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The fitter that runs has the options of the nested config."""
        from osipy.common.fitting import LevenbergMarquardtFitter

        seen: list[tuple[int, float]] = []
        original = LevenbergMarquardtFitter.fit_batch

        def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append((self.max_iterations, self.tolerance))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(LevenbergMarquardtFitter, "fit_batch", spy)
        for name, expected in (
            ("segmented", (500, 1e-6)),
            ("full", (500, 1e-6)),
            ("bayesian", (100, 1e-6)),
        ):
            seen.clear()
            fit_ivim(
                noisy["signal"], noisy["b_values"], mask=noisy["mask"], fitting=name
            )
            assert seen == [expected]
            seen.clear()
            fit_ivim(
                noisy["signal"],
                noisy["b_values"],
                mask=noisy["mask"],
                fitting=CONFIGS[name](fitter={"max_iterations": 7, "tolerance": 1e-3}),
            )
            assert seen == [(7, 1e-3)]


class TestConstructorValidation:
    """A component that is built without a config validates its options."""

    @pytest.mark.parametrize("name", METHODS)
    @pytest.mark.parametrize(
        ("bounds", "message"),
        [
            ({"D": (1e-4,)}, "must be"),
            ({"D": (1e-4, 2e-3, 3e-3)}, "must be"),
            ({"D": 1e-3}, "must be"),
            ({"D": "ab"}, "must be"),
            ({"D": (3e-3, 1e-4)}, "Lower bound > upper bound"),
            ({"D": (1e-4, float("inf"))}, "finite"),
            ({"D": (float("nan"), 3e-3)}, "finite"),
            ({"D": ("a", "b")}, "finite"),
            ([("D", (1e-4, 3e-3))], "mapping"),
        ],
        ids=[
            "one_value",
            "three_values",
            "scalar",
            "string",
            "order",
            "infinite",
            "nan",
            "not_numbers",
            "not_a_mapping",
        ],
    )
    def test_bounds(self, name: str, bounds: Any, message: str) -> None:
        with pytest.raises(DataValidationError, match=message):
            CLASSES[name](bounds=bounds)  # type: ignore[call-arg]

    @pytest.mark.parametrize("name", METHODS)
    @pytest.mark.parametrize(
        "guess",
        [{"D": float("nan")}, {"D": float("inf")}, {"D": "1e-3"}, {"D": None}, [1e-3]],
        ids=["nan", "infinite", "string", "none", "not_a_mapping"],
    )
    def test_initial_guess(self, name: str, guess: Any) -> None:
        with pytest.raises(DataValidationError, match="initial_guess"):
            CLASSES[name](initial_guess=guess)  # type: ignore[call-arg]

    @pytest.mark.parametrize("name", ["segmented", "bayesian"])
    @pytest.mark.parametrize(
        "value", [0.0, -50.0, float("nan"), float("inf"), "200", None, True]
    )
    def test_b_threshold(self, name: str, value: Any) -> None:
        with pytest.raises(DataValidationError, match="b_threshold"):
            CLASSES[name](b_threshold=value)  # type: ignore[call-arg]

    @pytest.mark.parametrize("option", ["prior_scale", "noise_std"])
    @pytest.mark.parametrize(
        "value", [0.0, -1.0, float("nan"), float("inf"), "1.5", True]
    )
    def test_bayesian_positive_options(self, option: str, value: Any) -> None:
        """The constructor and the config reject the same values."""
        with pytest.raises(DataValidationError, match=option):
            BayesianIVIMFitting(**{option: value})
        if isinstance(value, float):  # pydantic converts "1.5" and True
            with pytest.raises(ValidationError, match=option):
                BayesianFittingConfig(**{option: value})

    def test_bayesian_noise_std_none_and_positive_values(self) -> None:
        assert BayesianIVIMFitting(noise_std=None).noise_std is None
        method = BayesianIVIMFitting(prior_scale=2, noise_std=0.01)
        assert method.prior_scale == 2.0
        assert method.noise_std == 0.01
        assert BayesianFittingConfig(noise_std=0.01).noise_std == 0.01

    @pytest.mark.parametrize("name", METHODS)
    def test_valid_options_are_accepted(self, name: str) -> None:
        method = CLASSES[name](  # type: ignore[call-arg]
            bounds={"D": [1e-4, 3e-3], "f": (0, 0.5), "S0": (np.float32(0.5), 2)},
            initial_guess={"D": np.float64(1e-3), "f": 0},
        )
        assert method.bounds is not None
        assert method.bounds["D"] == (1e-4, 3e-3)
        assert method.bounds["f"] == (0, 0.5)
        assert method.initial_guess == {"D": 1e-3, "f": 0}
        if name != "full":
            assert CLASSES[name](b_threshold=150).b_threshold == 150  # type: ignore[call-arg,attr-defined]

    @pytest.mark.parametrize("name", METHODS)
    def test_config_rejects_the_same_values(self, name: str) -> None:
        """The config model and the constructor accept the same values."""
        with pytest.raises(ValidationError, match="finite"):
            CONFIGS[name](bounds={"D": (1e-4, float("inf"))})
        with pytest.raises(ValidationError, match="finite"):
            CONFIGS[name](initial_guess={"D": float("nan")})

    def test_full_runs_with_its_internal_threshold_of_0(
        self, noisy: dict[str, Any]
    ) -> None:
        """The check does not apply to the value 0 that ``full`` uses inside."""
        for model in MODELS:
            result = fit_ivim(
                noisy["signal"],
                noisy["b_values"],
                mask=noisy["mask"],
                model=model,
                fitting="full",
            )
            assert result.quality_mask.any()
