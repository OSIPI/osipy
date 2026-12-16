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
        Each curve is fitted 50 times, with a change of a few units in the last
        place, because the steps at a cost of rounding error depend on that
        rounding (it differs between CPUs). At such a point each step is
        rejected, and the voxel must still converge.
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
        exact = model.predict_array_batch(truth, np).astype(dtype)
        ulps = rng.integers(-3, 4, size=(exact.shape[0], 50 * exact.shape[1]))
        observed = (np.tile(exact, 50) * (1 + ulps * np.finfo(dtype).eps)).astype(dtype)
        start = np.clip(model.get_initial_guess_batch(observed, np), lower, upper)

        # The fitters run the loop in this context also
        with ignore_fp_errors(np):
            _, _, converged = levenberg_marquardt_loop(
                model, observed, start.astype(dtype), (lower, upper), 100, 1e-6, np
            )

        assert converged.all()


class TestBoundsAndDamping:
    """The hold of parameters on the bounds and the update of the damping."""

    def test_voxel_with_every_parameter_on_a_bound_converges(self) -> None:
        """The minimum is the corner of the bounds: the step is zero there.

        A step of zero does not change the cost, thus it must count as
        accepted, or the voxel never converges.
        """
        from osipy.common.fitting.least_squares import LevenbergMarquardtFitter
        from osipy.dce.models import ToftsModel
        from osipy.dce.models.binding import BoundDCEModel

        model = ToftsModel()
        bounds = model.get_bounds()
        corner = np.array([[bounds["Ktrans"][1]], [bounds["ve"][1]]])
        time = np.linspace(0.0, 300.0, 65)
        aif = _reference_aif(time)
        curve = 3.0 * np.asarray(model.predict(time[:, None], aif[:, None], corner, np))

        params, _, converged = LevenbergMarquardtFitter().fit_batch(
            BoundDCEModel(model, time, aif), curve
        )

        assert converged.all()
        np.testing.assert_array_equal(params, corner)

    def test_damping_update_follows_the_gain_ratio(self) -> None:
        """Madsen et al. Eq. 2.21: accepted steps by the gain ratio, rejected by nu."""
        from osipy.common.fitting.least_squares import _update_damping

        damping = np.full(6, 1e-3)
        nu = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 8.0])
        accepted = np.array([True, True, True, True, False, False])
        gain_ratio = np.array([0.0, 0.25, 0.5, 2.0, 0.0, 0.0])

        new_damping, new_nu = _update_damping(damping, nu, accepted, gain_ratio, np)

        factors = [2.0, 1.0 + 0.5**3, 1.0, 1.0 / 3.0, 2.0, 8.0]
        np.testing.assert_allclose(new_damping, 1e-3 * np.array(factors), rtol=1e-15)
        np.testing.assert_array_equal(new_nu, [2.0, 2.0, 2.0, 2.0, 4.0, 16.0])

    def test_damping_update_has_no_overflow(self) -> None:
        """A large gain ratio, and nu at its upper limit, in float32."""
        from osipy.common.fitting.least_squares import _update_damping

        damping = np.full(2, 1e9, dtype=np.float32)
        nu = np.full(2, 1e20, dtype=np.float32)
        accepted = np.array([True, False])
        gain_ratio = np.array([1e30, 0.0], dtype=np.float32)

        new_damping, new_nu = _update_damping(damping, nu, accepted, gain_ratio, np)

        assert np.all(np.isfinite(new_damping)) and np.all(np.isfinite(new_nu))
        assert new_damping[0] == pytest.approx(1e9 / 3.0, rel=1e-6)
        assert new_damping[1] == np.float32(1e10)
        assert new_nu[1] <= 1e20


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


# Agreement with the reference minimum. The LM fitter stops at a relative
# predicted cost reduction of 1e-6 (its default tolerance). The largest cost
# excess measured on these problems is 1e-7, thus 1e-5 is a margin of 100.
# The largest parameter differences measured are 7e-4 relative and 1e-4 of
# the bound range; the tolerances below are 7 and 5 times larger.
COST_TOLERANCE = 1e-5
PARAMETER_RTOL = 5e-3
PARAMETER_ATOL = 5e-4


def _reference_aif(time: np.ndarray) -> np.ndarray:
    """Return a bolus with a recirculation tail, in mM, for ``time`` in seconds."""
    minutes = time / 60.0
    return 5.0 * np.exp(-minutes / 0.5) * (minutes > 0.2) + 2.0 * np.exp(-minutes / 3.0)


def _reference_problem(model_name: str) -> tuple[Any, np.ndarray]:
    """Return a DCE model and noisy curves of shape ``(65, n_voxels)``.

    The first 20 voxels have true values inside the bounds. Each further group
    of 20 voxels has one true value outside the bounds (``vp`` below 0 for
    Extended Tofts, ``ve`` above 1 for each model), thus the minimum of the
    fit is on a bound. The 2CXM model
    has 4 parameters, which uses the general linear solve of the LM step.
    """
    from osipy.dce.models import ExtendedToftsModel, ToftsModel, TwoCompartmentModel

    rng = np.random.default_rng(20261216)
    n = 20
    ve_inside = rng.uniform(0.2, 0.5, 2 * n)
    ve_above = rng.uniform(1.2, 1.6, n)
    vp_inside = rng.uniform(0.02, 0.08, 2 * n)
    vp_below = rng.uniform(-0.04, -0.01, n)
    ve = np.concatenate([ve_inside[:n], ve_above])
    if model_name == "tofts":
        model: Any = ToftsModel()
        true = np.stack([rng.uniform(0.05, 0.3, 2 * n), ve])
    elif model_name == "extended_tofts":
        model = ExtendedToftsModel()
        true = np.stack(
            [
                rng.uniform(0.05, 0.3, 3 * n),
                np.concatenate([ve_inside, ve_above]),
                np.concatenate([vp_inside[:n], vp_below, vp_inside[n:]]),
            ]
        )
    else:
        model = TwoCompartmentModel()
        true = np.stack(
            [
                rng.uniform(20.0, 60.0, 2 * n),
                rng.uniform(2.0, 10.0, 2 * n),
                ve,
                vp_inside[: 2 * n],
            ]
        )
    time = np.linspace(0.0, 300.0, 65)
    curves = np.asarray(
        model.predict(time[:, None], _reference_aif(time)[:, None], true, np)
    )
    return model, curves + rng.normal(0.0, 0.01, curves.shape)


def _array_module(backend: str) -> Any:
    """Return numpy, or cupy if ``backend`` is ``"cupy"`` and a GPU is available."""
    if backend == "numpy":
        return np
    from osipy.common.backend import is_gpu_available

    if not is_gpu_available():
        pytest.skip("GPU (CuPy) not available")
    import cupy

    return cupy


def _assert_at_reference_minimum(
    model: Any,
    curves: np.ndarray,
    params: np.ndarray,
    label: str,
    prior: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Assert that each voxel of ``params`` is at the minimum that SciPy finds.

    The cost is the sum of squared residuals, plus ``sum(weights * (params -
    mean) ** 2)`` with ``prior = (weights, mean)``. SciPy starts from the start
    value of the fitter and from ``params``; the lower cost of the two is the
    reference.
    """
    import scipy
    from scipy.optimize import least_squares

    from osipy.dce.models.binding import BoundDCEModel

    time = np.linspace(0.0, 300.0, 65)
    reference_model = BoundDCEModel(model, time, _reference_aif(time))
    bounds = reference_model.get_bounds()
    lower = np.array([bounds[name][0] for name in reference_model.parameters])
    upper = np.array([bounds[name][1] for name in reference_model.parameters])
    start = np.clip(
        reference_model.get_initial_guess_batch(curves, np),
        lower[:, None],
        upper[:, None],
    )

    def residuals(values: np.ndarray, voxel: int) -> np.ndarray:
        predicted = reference_model.predict_array_batch(values[:, None], np)
        result = predicted[:, 0] - curves[:, voxel]
        if prior is None:
            return result
        weights, mean = prior
        penalty = np.sqrt(weights[:, 0]) * (values - mean[:, voxel])
        return np.concatenate([result, penalty])

    label = f"SciPy {scipy.__version__}, {label}"
    inside = (lower + 1e-9 * (upper - lower), upper - 1e-9 * (upper - lower))
    for voxel in range(curves.shape[1]):
        reference = min(
            (
                least_squares(
                    residuals,
                    np.clip(begin, *inside),
                    bounds=(lower, upper),
                    method="trf",
                    x_scale="jac",
                    xtol=1e-14,
                    ftol=1e-14,
                    gtol=1e-14,
                    max_nfev=10_000,
                    args=(voxel,),
                )
                for begin in (start[:, voxel], params[:, voxel])
            ),
            key=lambda result: result.cost,
        )
        fitted_cost = float(np.sum(residuals(params[:, voxel], voxel) ** 2))
        reference_cost = 2.0 * reference.cost
        assert fitted_cost <= reference_cost * (1.0 + COST_TOLERANCE), (
            f"{label}, voxel {voxel}: cost {fitted_cost} against {reference_cost}"
        )
        difference = np.abs(params[:, voxel] - reference.x)
        allowed = PARAMETER_RTOL * np.abs(reference.x) + PARAMETER_ATOL * (
            upper - lower
        )
        assert np.all(difference <= allowed), (
            f"{label}, voxel {voxel}: parameters {params[:, voxel]} against "
            f"{reference.x}"
        )


class TestAgainstScipyReference:
    """The LM loop finds the minimum that SciPy finds, also on the bounds.

    SciPy's trust-region-reflective solver (``least_squares`` with
    ``method="trf"``) handles bounds in each step. It is a reference only:
    SciPy is a development dependency and the library does not import it.
    """

    @pytest.mark.parametrize("backend", ["numpy", "cupy"])
    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("model_name", ["tofts", "extended_tofts", "2cxm"])
    def test_lm_reaches_the_minimum_of_scipy(
        self, model_name: str, dtype: type, backend: str
    ) -> None:
        """float32 is the default type of a fit on the GPU."""
        from osipy.common.backend import to_numpy
        from osipy.common.fitting.least_squares import LevenbergMarquardtFitter
        from osipy.dce.models.binding import BoundDCEModel

        xp = _array_module(backend)
        model, curves = _reference_problem(model_name)
        time = np.linspace(0.0, 300.0, 65)
        fitted_model = BoundDCEModel(
            model,
            xp.asarray(time, dtype=dtype),
            xp.asarray(_reference_aif(time), dtype=dtype),
        )

        params, _, converged = LevenbergMarquardtFitter().fit_batch(
            fitted_model, xp.asarray(curves, dtype=dtype)
        )

        converged = to_numpy(converged)
        params = to_numpy(params).astype(np.float64)
        label = f"{backend}, {np.dtype(dtype).name}, {model_name}"
        assert converged.all(), f"{label}: not converged {np.flatnonzero(~converged)}"
        bounds = fitted_model.get_bounds()
        lower = np.array([[bounds[name][0]] for name in fitted_model.parameters])
        upper = np.array([[bounds[name][1]] for name in fitted_model.parameters])
        on_bound = ((params <= lower) | (params >= upper)).any(axis=0)
        assert on_bound.sum() >= 10, f"{label}: the problem must test the bounds"
        _assert_at_reference_minimum(model, curves, params, label)

    @pytest.mark.parametrize("backend", ["numpy", "cupy"])
    def test_loop_with_a_prior_reaches_the_minimum_of_scipy(self, backend: str) -> None:
        """The loop of the Bayesian MAP fitter, with the prior in the cost."""
        from osipy.common.backend import to_numpy
        from osipy.common.fitting.least_squares import (
            _bound_arrays,
            levenberg_marquardt_loop,
        )
        from osipy.dce.models.binding import BoundDCEModel

        xp = _array_module(backend)
        model, curves = _reference_problem("extended_tofts")
        time = np.linspace(0.0, 300.0, 65)
        fitted_model = BoundDCEModel(
            model, xp.asarray(time), xp.asarray(_reference_aif(time))
        )
        observed = xp.asarray(curves)
        lower, upper = _bound_arrays(
            fitted_model.parameters, fitted_model.get_bounds(), observed.dtype, xp
        )
        mean = fitted_model.get_initial_guess_batch(observed, xp)
        # Weights large enough that the fit without the prior fails the check
        weights = xp.asarray((0.1 / np.array([[0.5], [0.5], [0.1]])) ** 2)

        def fit(prior: Any) -> tuple[Any, Any]:
            params, _, converged = levenberg_marquardt_loop(
                fitted_model,
                observed,
                xp.clip(mean, lower, upper),
                (lower, upper),
                100,
                1e-6,
                xp,
                prior=prior,
            )
            return params, converged

        params, converged = fit((weights, mean))
        without_prior, _ = fit(None)

        assert not np.allclose(
            to_numpy(params), to_numpy(without_prior), rtol=1e-3, atol=1e-4
        ), "the prior has no effect on the fit"
        converged = to_numpy(converged)
        label = f"{backend}, extended_tofts with a prior"
        assert converged.all(), f"{label}: not converged {np.flatnonzero(~converged)}"
        _assert_at_reference_minimum(
            model,
            curves,
            to_numpy(params),
            label,
            prior=(to_numpy(weights), to_numpy(mean)),
        )


def test_library_does_not_import_scipy() -> None:
    """SciPy is a reference for the tests only: no file of the library imports it."""
    import ast
    from pathlib import Path

    import osipy

    package = Path(osipy.__file__).parent
    found = []
    for path in sorted(package.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name == "scipy" or name.startswith("scipy.") for name in names):
                found.append(f"{path.relative_to(package)}:{node.lineno}")
    assert not found, f"the library imports scipy: {found}"


class TestSolveNormalEquationsSkip:
    """The ``skip`` mask of ``solve_normal_equations``."""

    @staticmethod
    def _systems(n_params: int, n_voxels: int) -> tuple[Any, Any]:
        rng = np.random.default_rng(n_params)
        a = rng.normal(size=(n_params + 3, n_params, n_voxels))
        jtj = np.einsum("tpn,tqn->pqn", a, a)
        jtr = rng.normal(size=(n_params, n_voxels))
        return jtj, jtr

    @pytest.mark.parametrize("n_params", [2, 3, 4, 6])
    def test_skipped_voxels_get_zero_and_the_others_do_not_change(
        self, n_params: int
    ) -> None:
        from osipy.common.fitting.least_squares import solve_normal_equations

        jtj, jtr = self._systems(n_params, 5)
        skip = np.array([False, True, False, False, True])

        delta = solve_normal_equations(jtj, jtr, np, skip=skip)

        assert not delta[:, skip].any()
        alone = solve_normal_equations(jtj[:, :, ~skip], jtr[:, ~skip], np)
        np.testing.assert_array_equal(delta[:, ~skip], alone)

    def test_singular_skipped_voxel_does_not_change_the_other_voxels(self) -> None:
        from osipy.common.fitting.least_squares import solve_normal_equations

        jtj, jtr = self._systems(4, 5)
        expected = solve_normal_equations(jtj[:, :, 1:], jtr[:, 1:], np)
        # The solver adds 1e-12 to the diagonal, thus this voxel is singular
        # and the batched solve fails if the voxel is in it.
        jtj[:, :, 0] = -1e-12 * np.eye(4)
        skip = np.array([True, False, False, False, False])

        delta = solve_normal_equations(jtj, jtr, np, skip=skip)

        np.testing.assert_array_equal(delta[:, 1:], expected)
        assert not delta[:, 0].any()
        assert not np.array_equal(solve_normal_equations(jtj, jtr, np)[:, 1:], expected)

    def test_all_voxels_skipped(self) -> None:
        from osipy.common.fitting.least_squares import solve_normal_equations

        jtj, jtr = self._systems(4, 3)
        delta = solve_normal_equations(jtj, jtr, np, skip=np.ones(3, dtype=bool))
        assert delta.shape == jtr.shape
        assert not delta.any()
