"""Unit tests for osipy.common.fitting module."""

from typing import Any

import numpy as np
import pytest


class TestEmptyMask:
    """A fit with no voxel in the mask returns maps of zeros."""

    @pytest.mark.parametrize("fitter_name", ["lm", "bayesian"])
    def test_fit_image_with_all_false_mask(self, fitter_name: str) -> None:
        from osipy.common.fitting import FITTERS
        from osipy.dce.models.binding import BoundDCEModel
        from osipy.dce.models.tofts import ToftsModel

        time = np.linspace(0, 300, 20)
        aif = np.exp(-time / 60) * 2
        model = BoundDCEModel(ToftsModel(), time, aif)
        data = np.ones((2, 2, 1, 20))
        mask = np.zeros((2, 2, 1), dtype=bool)

        fitter = FITTERS.create(fitter_name)
        maps = fitter.fit_image(model, data, mask=mask)

        assert set(maps) >= {"Ktrans", "ve", "r_squared"}
        for name in ("Ktrans", "ve", "r_squared"):
            assert maps[name].values.shape == (2, 2, 1)
            assert not maps[name].values.any()
            assert not maps[name].quality_mask.any()
        assert maps["Ktrans"].units == "1/min"
        assert maps["Ktrans"].model_name == model.name
        assert maps["Ktrans"].fitting_method == fitter.fitting_method_name


class _ProtocolOnlyLinearModel:
    """Model ``y = a * x + b`` with only the ``FittableModel`` members.

    It has no ``ensure_device`` method.
    """

    def __init__(self, x: np.ndarray) -> None:
        self._x = x

    @property
    def name(self) -> str:
        return "Linear"

    @property
    def parameters(self) -> list[str]:
        return ["a", "b"]

    @property
    def parameter_units(self) -> dict[str, str]:
        return {"a": "", "b": ""}

    @property
    def reference(self) -> str:
        return "Test model"

    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {"a": (-10.0, 10.0), "b": (-10.0, 10.0)}

    def get_initial_guess_batch(self, observed_batch: Any, xp: Any, /) -> Any:
        return xp.ones((2, observed_batch.shape[1]), dtype=observed_batch.dtype)

    def predict_array_batch(self, params_batch: Any, xp: Any, /) -> Any:
        x = xp.asarray(self._x)[:, None]
        return params_batch[0][None, :] * x + params_batch[1][None, :]

    def compute_jacobian_batch(
        self, params_batch: Any, predicted: Any, xp: Any, /
    ) -> None:
        return None


class TestModelWithoutEnsureDevice:
    """``ensure_device`` is optional for a model."""

    def test_fit_image(self) -> None:
        from osipy.common.fitting import LevenbergMarquardtFitter
        from osipy.common.models.fittable import FittableModel

        x = np.linspace(0.0, 1.0, 10)
        model = _ProtocolOnlyLinearModel(x)
        assert isinstance(model, FittableModel)
        assert not hasattr(model, "ensure_device")
        data = np.broadcast_to(2.0 * x + 0.5, (2, 2, 1, 10)).copy()

        maps = LevenbergMarquardtFitter().fit_image(model, data)

        np.testing.assert_allclose(maps["a"].values, 2.0, rtol=1e-4)
        np.testing.assert_allclose(maps["b"].values, 0.5, rtol=1e-4)


class TestConvergenceFlag:
    """The loop flags a voxel as converged only at a minimum of the cost."""

    def test_converged_voxels_are_at_the_minimum(self) -> None:
        """Fit the OSIPI 2CUM curves from start values spread over the bounds.

        With only the test on the cost change, some of the 108 fits stop
        with a cost that is 0.1 % to 0.9 % above the reference, and have
        the flag.
        """
        from osipy.common.fitting.least_squares import levenberg_marquardt_loop
        from osipy.dce.models import DCE_MODELS
        from osipy.dce.models.binding import BoundDCEModel
        from tests.fixtures.osipi_codecollection.dce_csv_loader import load_osipi_dro

        cases = load_osipi_dro("2cum")
        model = BoundDCEModel(
            DCE_MODELS.create("2cum"), cases[0]["time"], cases[0]["aif"]
        )
        names = list(model.parameters)
        bounds = model.get_bounds()
        lower = np.array([bounds[n][0] for n in names])[:, np.newaxis]
        upper = np.array([bounds[n][1] for n in names])[:, np.newaxis]
        n_starts = 4
        observed = np.tile(
            np.stack([c["concentration"] for c in cases], axis=1), (1, n_starts)
        )
        truth = np.tile(
            np.array([[c["true_params"][n] for c in cases] for n in names], float),
            (1, n_starts),
        )
        rng = np.random.default_rng(0)
        start = lower + (upper - lower) * rng.uniform(size=truth.shape)

        def cost(params: np.ndarray) -> np.ndarray:
            residuals = observed - model.predict_array_batch(params, np)
            return np.sum(residuals**2, axis=0)

        # Reference minimum: a fit from the true values with a strict tolerance
        reference, _, _ = levenberg_marquardt_loop(
            model, observed, truth.copy(), (lower, upper), 200, 1e-10, np
        )
        fitted, _, converged = levenberg_marquardt_loop(
            model, observed, start.copy(), (lower, upper), 100, 1e-6, np
        )

        ratio = cost(fitted) / cost(reference)
        assert converged.sum() > 0.7 * converged.size
        assert (ratio[converged] < 1.001).all()

    @pytest.mark.parametrize("model_name", ["tofts", "extended_tofts", "2cxm", "2cum"])
    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_exact_curves_converge(self, model_name: str, dtype: type) -> None:
        """A fit of curves without noise ends with a cost of rounding error.

        The loop flags these voxels as converged for each floating-point type.
        """
        from osipy.common.backend.array_module import ignore_fp_errors
        from osipy.common.fitting.least_squares import levenberg_marquardt_loop
        from osipy.dce.models import DCE_MODELS
        from osipy.dce.models.binding import BoundDCEModel

        time = np.linspace(0.0, 300.0, 61).astype(dtype)
        minutes = time / 60.0
        aif = (5.0 * np.exp(-minutes / 0.5) + 2.0 * np.exp(-minutes / 3.0)).astype(
            dtype
        )
        model = BoundDCEModel(DCE_MODELS.create(model_name), time, aif)
        names = list(model.parameters)
        bounds = model.get_bounds()
        lower = np.array([bounds[n][0] for n in names], dtype)[:, np.newaxis]
        upper = np.array([bounds[n][1] for n in names], dtype)[:, np.newaxis]
        rng = np.random.default_rng(0)
        fraction = rng.uniform(0.2, 0.6, size=(len(names), 20))
        truth = (lower + (upper - lower) * fraction).astype(dtype)
        observed = model.predict_array_batch(truth, np).astype(dtype)
        start = np.clip(model.get_initial_guess_batch(observed, np), lower, upper)

        # The fitters run the loop in this context also
        with ignore_fp_errors(np):
            _, _, converged = levenberg_marquardt_loop(
                model, observed, start.astype(dtype), (lower, upper), 100, 1e-6, np
            )

        assert converged.all()


class TestPredictedRelativeReduction:
    """The helper agrees with a direct solve of the reduced system."""

    @pytest.mark.parametrize("n_params", [1, 2, 3, 4, 6])
    @pytest.mark.parametrize("column_scale", [1.0, 1e-5])
    def test_agrees_with_direct_solve(self, n_params: int, column_scale: float) -> None:
        from osipy.common.fitting.least_squares import (
            _predicted_relative_reduction,
        )

        rng = np.random.default_rng(n_params)
        n_voxels = 30
        jacobian = rng.normal(size=(n_params, 40, n_voxels)) * column_scale
        if n_params > 1:
            jacobian[0, :, :5] = 0.0  # a parameter without effect
        residuals = rng.normal(size=(40, n_voxels))
        jtj = np.einsum("ptn,qtn->pqn", jacobian, jacobian)
        jtr = np.einsum("ptn,tn->pn", jacobian, residuals)
        cost = np.sum(residuals**2, axis=0)
        on_lower = rng.uniform(size=jtr.shape) < 0.2
        on_upper = ~on_lower & (rng.uniform(size=jtr.shape) < 0.2)

        result = _predicted_relative_reduction(
            jtj.copy(), jtr.copy(), cost, (on_lower, on_upper), np
        )

        for voxel in range(n_voxels):
            free = ~(
                (on_lower[:, voxel] & (jtr[:, voxel] < 0))
                | (on_upper[:, voxel] & (jtr[:, voxel] > 0))
                | (np.diag(jtj[:, :, voxel]) == 0)
            )
            expected = 0.0
            if free.any():
                d = jtr[free, voxel]
                expected = d @ np.linalg.solve(jtj[:, :, voxel][np.ix_(free, free)], d)
            np.testing.assert_allclose(
                result[voxel], expected / (cost[voxel] + 1e-10), rtol=1e-5, atol=1e-12
            )

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_nearly_parallel_columns(self, dtype: type) -> None:
        """Two columns that differ by 1 %, residual along the difference."""
        from osipy.common.fitting.least_squares import (
            _predicted_relative_reduction,
        )

        rng = np.random.default_rng(0)
        first = rng.normal(size=(40, 10))
        other = rng.normal(size=(40, 10))
        other -= first * np.sum(first * other, axis=0) / np.sum(first**2, axis=0)
        jacobian = np.stack([first, first + 0.01 * other]).astype(dtype)
        residuals = other.astype(dtype)
        jtj = np.einsum("ptn,qtn->pqn", jacobian, jacobian)
        jtr = np.einsum("ptn,tn->pn", jacobian, residuals)
        cost = np.sum(residuals**2, axis=0)
        free = np.zeros(jtr.shape, dtype=bool)

        result = _predicted_relative_reduction(jtj, jtr, cost, (free, free), np)

        # The residual is in the column space, thus the step removes all of it
        np.testing.assert_allclose(result, 1.0, rtol=0.05)

    def test_nan_stays_nan(self) -> None:
        from osipy.common.fitting.least_squares import (
            _predicted_relative_reduction,
        )

        jtj = np.ones((2, 2, 1)) + np.eye(2)[:, :, np.newaxis]
        jtj[0, 0, 0] = np.nan
        jtr = np.ones((2, 1))
        free = np.zeros(jtr.shape, dtype=bool)

        result = _predicted_relative_reduction(jtj, jtr, np.ones(1), (free, free), np)

        assert np.isnan(result).all()

    def test_zero_cost_gives_zero(self) -> None:
        from osipy.common.fitting.least_squares import (
            _predicted_relative_reduction,
        )

        jtj = (
            np.ones((2, 2, 3), dtype=np.float32)
            + np.eye(2, dtype=np.float32)[:, :, None]
        )
        zeros = np.zeros((2, 3), dtype=np.float32)
        result = _predicted_relative_reduction(
            jtj, zeros, np.zeros(3, np.float32), (zeros > 0, zeros > 0), np
        )

        assert (result == 0).all()
