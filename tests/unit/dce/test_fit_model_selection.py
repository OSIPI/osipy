"""Tests for the selections and the fit options of ``fit_model``.

The model and the fitter are selected by name or by config. The tests cover
recovery by config, each option of the fitter config, the fitter instance, and
the ``initial_guess`` option.
"""

from __future__ import annotations

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import (
    FITTERS,
    BayesianFitter,
    BayesianFitterConfig,
    LevenbergMarquardtFitter,
    LMFitterConfig,
)
from osipy.common.registry import Registry
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from osipy.dce import (
    CONCENTRATION_MODELS,
    DCE_MODELS,
    BasePerfusionModel,
    fit_model,
)
from tests.conftest import generate_synthetic_dce_data

MODEL_NAMES = ["2cum", "2cxm", "extended_tofts", "patlak", "tofts"]


def _within_default_tolerance(
    estimate: np.ndarray, truth: np.ndarray, parameter: str
) -> np.ndarray:
    """Apply the OSIPI tolerance rule of ``validate_against_dro``."""
    tolerance = DEFAULT_TOLERANCES[parameter]
    absolute = np.abs(estimate - truth)
    relative = absolute / (np.abs(truth) + 1e-10)
    return (absolute <= tolerance["absolute"]) | (relative <= tolerance["relative"])


@pytest.fixture(scope="module")
def dro() -> dict[str, np.ndarray]:
    """Shared DCE generator output, with time in seconds and truth maps.

    ``Fp`` and ``PS`` are not in the generator. They are derived from its
    Ktrans map, in the range of the model bounds.
    """
    data = generate_synthetic_dce_data(shape=(8, 8, 2), n_timepoints=40)
    ktrans = data["ktrans"].astype(np.float64)
    return {
        "signal": data["signal"].astype(np.float64),
        "time": data["time"].astype(np.float64) * 60.0,
        "aif": data["aif"].astype(np.float64),
        "mask": data["mask"],
        "Ktrans": ktrans,
        "ve": data["ve"].astype(np.float64),
        "vp": data["vp"].astype(np.float64),
        "Fp": 20.0 + 100.0 * ktrans,
        "PS": 50.0 * ktrans,
    }


def _model_curves(dro: dict[str, np.ndarray], name: str) -> np.ndarray:
    """Concentration curves made with the model ``name`` and the truth maps."""
    model = DCE_MODELS.create(name)
    mask = dro["mask"]
    params = np.stack([dro[p][mask] for p in model.parameters])
    predicted = model.predict_batch(dro["time"], dro["aif"], params, np)
    curves = np.zeros((*mask.shape, len(dro["time"])))
    curves[mask] = predicted.T
    return curves


class TestDCEModelRegistry:
    """Tests for ``DCE_MODELS`` and its wrappers."""

    def test_is_a_registry(self) -> None:
        assert isinstance(DCE_MODELS, Registry)
        assert DCE_MODELS.base is BasePerfusionModel

    def test_list(self) -> None:
        assert DCE_MODELS.names() == MODEL_NAMES

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_generated_config_has_no_options(self, name: str) -> None:
        config_cls = DCE_MODELS.config_class(name)
        assert list(config_cls.model_fields) == ["method"]
        assert isinstance(
            DCE_MODELS.create(config_cls()), DCE_MODELS.component_class(name)
        )

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown DCE model"):
            DCE_MODELS.create("no_such_model")

    def test_register_rejects_non_model(self) -> None:
        with pytest.raises(TypeError, match="not a subclass of BasePerfusionModel"):

            @DCE_MODELS.register("test_not_a_model")
            class NotAModel:
                pass


class TestFitModelSelection:
    """Tests for the ``model`` and ``fitter`` arguments of ``fit_model``."""

    def test_unknown_model_raises(self, dro) -> None:
        with pytest.raises(DataValidationError, match="Unknown DCE model"):
            fit_model("no_such_model", dro["signal"], dro["aif"], dro["time"])

    def test_wrong_model_config_type_is_rejected(self, dro) -> None:
        with pytest.raises(DataValidationError):
            fit_model(
                CONCENTRATION_MODELS.to_config("spgr"),
                dro["signal"],
                dro["aif"],
                dro["time"],
            )

    def test_unknown_fitter_raises(self, dro) -> None:
        with pytest.raises(DataValidationError, match="Unknown fitter"):
            fit_model(
                "tofts", dro["signal"], dro["aif"], dro["time"], fitter="no_such_fitter"
            )

    def test_wrong_fitter_config_type_is_rejected(self, dro) -> None:
        with pytest.raises(DataValidationError):
            fit_model(
                "tofts",
                dro["signal"],
                dro["aif"],
                dro["time"],
                fitter=CONCENTRATION_MODELS.to_config("spgr"),
            )

    def test_fitter_none_is_rejected(self, dro) -> None:
        with pytest.raises(TypeError, match="name or a MethodConfig"):
            fit_model(
                "tofts",
                dro["signal"],
                dro["aif"],
                dro["time"],
                fitter=None,  # type: ignore[arg-type]
            )

    def test_default_equals_name_config_and_instance(self, dro) -> None:
        args = ("extended_tofts", dro["signal"], dro["aif"], dro["time"], dro["mask"])
        default = fit_model(*args)
        variants = [
            fit_model(DCE_MODELS.to_config("extended_tofts"), *args[1:]),
            fit_model(*args, fitter="lm"),
            fit_model(*args, fitter=LMFitterConfig()),
            fit_model(*args, fitter=LevenbergMarquardtFitter()),
        ]
        for variant in variants:
            for name, pmap in default.parameter_maps.items():
                np.testing.assert_array_equal(
                    variant.parameter_maps[name].values, pmap.values
                )
            np.testing.assert_array_equal(variant.r_squared_map, default.r_squared_map)


class TestFitModelRecovery:
    """``fit_model`` recovers the truth when the model is selected by config."""

    def test_extended_tofts_on_fixture_signal(self, dro) -> None:
        result = fit_model(
            DCE_MODELS.to_config("extended_tofts"),
            dro["signal"],
            dro["aif"],
            dro["time"],
            mask=dro["mask"],
            fitter=FITTERS.to_config("lm"),
        )
        mask = dro["mask"]
        for parameter in ("Ktrans", "ve", "vp"):
            estimate = result.parameter_maps[parameter].values[mask]
            within = _within_default_tolerance(
                estimate, dro[parameter][mask], parameter
            )
            assert within.all(), parameter

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_each_model_on_its_own_curves(self, dro, name: str) -> None:
        curves = _model_curves(dro, name)
        result = fit_model(
            DCE_MODELS.to_config(name),
            curves,
            dro["aif"],
            dro["time"],
            mask=dro["mask"],
        )
        mask = dro["mask"]
        assert set(result.parameter_maps) == set(DCE_MODELS.create(name).parameters)
        for parameter, pmap in result.parameter_maps.items():
            within = _within_default_tolerance(
                pmap.values[mask], dro[parameter][mask], parameter
            )
            assert within.all(), (name, parameter)


class TestFitterOptionsChangeOutput:
    """A fitter option that is changed through the config changes the fit."""

    @pytest.mark.parametrize(
        "fitter",
        [
            LMFitterConfig(max_iterations=2),
            LMFitterConfig(tolerance=0.1),
            BayesianFitterConfig(),
            BayesianFitterConfig(n_samples=3),
        ],
        ids=["lm.max_iterations", "lm.tolerance", "method", "bayesian.n_samples"],
    )
    def test_option_changes_parameter_maps(self, dro, fitter) -> None:
        args = ("extended_tofts", dro["signal"], dro["aif"], dro["time"], dro["mask"])
        default = fit_model(*args)
        changed = fit_model(*args, fitter=fitter)
        assert not np.array_equal(
            default.parameter_maps["Ktrans"].values,
            changed.parameter_maps["Ktrans"].values,
        )

    @pytest.mark.parametrize(
        "config_cls", [LMFitterConfig, BayesianFitterConfig], ids=["lm", "bayesian"]
    )
    def test_r2_threshold_has_no_effect(self, dro, config_cls) -> None:
        # Known limitation: the fitters do not apply ``r2_threshold`` to the
        # quality mask. The quality mask marks the voxels that were fit, thus
        # a threshold of 1.0 changes no output.
        args = ("extended_tofts", dro["signal"], dro["aif"], dro["time"], dro["mask"])
        default = fit_model(*args, fitter=config_cls())
        changed = fit_model(*args, fitter=config_cls(r2_threshold=1.0))
        np.testing.assert_array_equal(default.quality_mask, changed.quality_mask)
        np.testing.assert_array_equal(default.quality_mask, dro["mask"])
        for name, pmap in default.parameter_maps.items():
            np.testing.assert_array_equal(
                changed.parameter_maps[name].values, pmap.values
            )

    def test_bayesian_returns_no_uncertainty_maps(self, dro) -> None:
        # Known limitation: with ``compute_uncertainty=True`` the Bayesian
        # fitter gives its uncertainty as extra ``<name>_std`` maps, and
        # ``fit_model`` does not attach them to the parameter maps.
        result = fit_model(
            "tofts",
            dro["signal"],
            dro["aif"],
            dro["time"],
            mask=dro["mask"],
            fitter=BayesianFitterConfig(compute_uncertainty=True),
        )
        assert result.parameter_maps["Ktrans"].uncertainty is None

    def test_fitter_instance_passes_constructor_only_argument(self, dro) -> None:
        # ``prior_std`` has no config field. A fitter instance is the way to
        # set it.
        args = ("tofts", dro["signal"], dro["aif"], dro["time"], dro["mask"])
        default = fit_model(*args, fitter="bayesian")
        changed = fit_model(*args, fitter=BayesianFitter(prior_std=np.array([1e-3])))
        assert not np.array_equal(
            default.parameter_maps["Ktrans"].values,
            changed.parameter_maps["Ktrans"].values,
        )


class TestInitialGuess:
    """Tests for the ``initial_guess`` option of ``fit_model``."""

    def test_none_and_empty_equal_default(self, dro) -> None:
        args = ("extended_tofts", dro["signal"], dro["aif"], dro["time"], dro["mask"])
        default = fit_model(*args)
        for guess in (None, {}):
            result = fit_model(*args, initial_guess=guess)
            for name, pmap in default.parameter_maps.items():
                np.testing.assert_array_equal(
                    result.parameter_maps[name].values, pmap.values
                )

    def test_start_values_are_used(self, dro) -> None:
        # With one iteration the fit stays near its start values, thus the
        # start values are visible in the result.
        args = ("extended_tofts", dro["signal"], dro["aif"], dro["time"], dro["mask"])
        fitter = LMFitterConfig(max_iterations=1)
        default = fit_model(*args, fitter=fitter)
        changed = fit_model(
            *args, fitter=fitter, initial_guess={"Ktrans": 0.4, "ve": 0.5, "vp": 0.08}
        )
        assert not np.array_equal(
            default.parameter_maps["Ktrans"].values,
            changed.parameter_maps["Ktrans"].values,
        )

    def test_converged_fit_still_recovers_truth(self, dro) -> None:
        result = fit_model(
            "extended_tofts",
            dro["signal"],
            dro["aif"],
            dro["time"],
            mask=dro["mask"],
            initial_guess={"Ktrans": 0.4, "ve": 0.5, "vp": 0.08},
        )
        mask = dro["mask"]
        for parameter in ("Ktrans", "ve", "vp"):
            estimate = result.parameter_maps[parameter].values[mask]
            within = _within_default_tolerance(
                estimate, dro[parameter][mask], parameter
            )
            assert within.all(), parameter

    def test_unknown_parameter_name_raises(self, dro) -> None:
        with pytest.raises(DataValidationError, match="initial_guess names"):
            fit_model(
                "tofts",
                dro["signal"],
                dro["aif"],
                dro["time"],
                initial_guess={"vp": 0.1},
            )

    def test_delay_is_a_valid_name_with_fit_delay(self, dro) -> None:
        result = fit_model(
            "tofts",
            dro["signal"],
            dro["aif"],
            dro["time"],
            mask=dro["mask"],
            fit_delay=True,
            initial_guess={"delay": 1.0},
        )
        assert "delay" in result.parameter_maps
        with pytest.raises(DataValidationError, match="initial_guess names"):
            fit_model(
                "tofts",
                dro["signal"],
                dro["aif"],
                dro["time"],
                initial_guess={"delay": 1.0},
            )
