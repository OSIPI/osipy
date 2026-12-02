"""Tests for the linear weighted least squares fitter."""

from typing import ClassVar

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError, FittingError
from osipy.common.fitting import FITTERS, WeightedLeastSquaresFitter

X = np.linspace(200.0, 800.0, 7)


class LineModel:
    """Generic linear model ``y = intercept - slope * x + constant``."""

    name = "Line"
    parameters: ClassVar = ["intercept", "slope"]
    parameter_units: ClassVar = {"intercept": "", "slope": ""}
    reference = ""

    def __init__(self, x=X, constant=0.0, jacobian=False, bounds=None):
        self.x = x
        self.constant = constant
        self.jacobian = jacobian
        self.bounds = bounds or {}

    def get_bounds(self):
        return self.bounds

    def get_initial_guess_batch(self, observed_batch, xp):
        raise AssertionError("A linear fit needs no initial guess")

    def predict_array_batch(self, params_batch, xp):
        x = xp.asarray(self.x)[:, None]
        return params_batch[0] - x * params_batch[1] + self.constant

    def compute_jacobian_batch(self, params_batch, predicted, xp):
        if not self.jacobian:
            return None
        x = xp.broadcast_to(xp.asarray(self.x)[:, None], predicted.shape)
        return xp.stack([xp.ones_like(predicted), -x])


class ExponentialModel(LineModel):
    """Non-linear in ``slope``."""

    def predict_array_batch(self, params_batch, xp):
        x = xp.asarray(self.x)[:, None]
        return params_batch[0] * xp.exp(-x * params_batch[1])


class DegenerateModel(LineModel):
    """Two parameters with identical effect, so the system is singular."""

    def predict_array_batch(self, params_batch, xp):
        x = xp.asarray(self.x)[:, None]
        return x * (params_batch[0] + params_batch[1])


def signal_weights(predicted, xp):
    return xp.exp(2 * predicted)


def noisy_data(n_voxels=5, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    intercept = rng.uniform(-0.3, 0.0, n_voxels)
    slope = rng.uniform(0.8e-3, 1.5e-3, n_voxels)
    data = intercept - X[:, None] * slope
    data += rng.normal(0, noise, data.shape)
    return data, np.stack([intercept, slope])


def numpy_wls(y, weights, constant=0.0):
    design = np.stack([np.ones_like(X), -X], axis=1)
    root = np.sqrt(weights)
    return np.linalg.lstsq(design * root[:, None], (y - constant) * root, rcond=None)[0]


@pytest.mark.parametrize("jacobian", [False, True])
def test_recovers_exact_parameters(jacobian):
    data, truth = noisy_data(noise=0.0)
    params, r2, converged = WeightedLeastSquaresFitter().fit_batch(
        LineModel(jacobian=jacobian), data
    )
    np.testing.assert_allclose(params, truth, rtol=1e-8)
    np.testing.assert_allclose(r2, 1.0)
    assert converged.all()


def test_unweighted_matches_numpy_with_offset():
    data, _ = noisy_data()
    params, _, _ = WeightedLeastSquaresFitter().fit_batch(LineModel(constant=3.0), data)
    for v in range(data.shape[1]):
        expected = numpy_wls(data[:, v], np.ones_like(X), constant=3.0)
        np.testing.assert_allclose(params[:, v], expected, rtol=1e-8)


def test_fixed_observation_weights_and_r2():
    data, _ = noisy_data()
    weights = np.arange(1.0, len(X) + 1)
    fitter = WeightedLeastSquaresFitter(lambda pred, xp: weights[:, None])
    params, r2, converged = fitter.fit_batch(LineModel(), data)

    assert converged.all()
    for v in range(data.shape[1]):
        beta = numpy_wls(data[:, v], weights)
        np.testing.assert_allclose(params[:, v], beta, rtol=1e-8)
        pred = beta[0] - X * beta[1]
        mean = np.average(data[:, v], weights=weights)
        expected_r2 = 1 - np.sum(weights * (data[:, v] - pred) ** 2) / np.sum(
            weights * (data[:, v] - mean) ** 2
        )
        assert r2[v] == pytest.approx(expected_r2)


def test_zero_weight_ignores_corrupted_observation():
    data, truth = noisy_data(noise=0.0)
    data[3] += 5.0
    weights = np.ones((len(X), 1))
    weights[3] = 0.0
    fitter = WeightedLeastSquaresFitter(lambda pred, xp: weights)
    params, r2, _ = fitter.fit_batch(LineModel(), data)
    np.testing.assert_allclose(params, truth, rtol=1e-8)
    np.testing.assert_allclose(r2, 1.0)


def test_iterative_reweighting_matches_per_voxel_loop():
    data, _ = noisy_data()
    fitter = WeightedLeastSquaresFitter(signal_weights, tolerance=0.0)
    params, _, converged = fitter.fit_batch(LineModel(), data)

    # tolerance=0 always runs every iteration, so nothing is flagged converged
    assert not converged.any()
    design = np.stack([np.ones_like(X), -X], axis=1)
    for v in range(data.shape[1]):
        beta = numpy_wls(data[:, v], np.ones_like(X))
        for _ in range(50):
            beta = numpy_wls(data[:, v], np.exp(2 * design @ beta))
        np.testing.assert_allclose(params[:, v], beta, rtol=1e-8)


def test_converged_voxels_leave_the_working_set():
    data, truth = noisy_data()
    # One noise-free voxel converges before the noisy ones
    data[:, 0] = truth[0, 0] - X * truth[1, 0]
    sizes = []

    def weights(predicted, xp):
        sizes.append(predicted.shape[1])
        return signal_weights(predicted, xp)

    params, _, converged = WeightedLeastSquaresFitter(
        weights, tolerance=1e-10
    ).fit_batch(LineModel(), data)

    assert converged.all()
    assert sizes[0] == data.shape[1]
    assert sizes[-1] < sizes[0]
    assert len(sizes) < 50
    # Each voxel gives the same result when fitted on its own
    for v in range(data.shape[1]):
        single, _, _ = WeightedLeastSquaresFitter(
            signal_weights, tolerance=1e-10
        ).fit_batch(LineModel(), data[:, v : v + 1])
        np.testing.assert_allclose(params[:, v], single[:, 0], rtol=1e-8)


def test_bounds_clip_solution():
    data, truth = noisy_data(noise=0.0)
    model = LineModel(bounds={"slope": (0.0, 1.0)})
    params, _, _ = WeightedLeastSquaresFitter().fit_batch(
        model, data, bounds_override={"slope": (0.0, 1e-3)}
    )
    np.testing.assert_allclose(params[1], np.minimum(truth[1], 1e-3))
    # Other parameters are not refitted
    np.testing.assert_allclose(params[0], truth[0], rtol=1e-8)


@pytest.mark.parametrize("bad_value", [np.nan, -np.inf])
def test_non_finite_voxel_is_not_solved(bad_value):
    data, truth = noisy_data(noise=0.0)
    data[2, 1] = bad_value
    params, r2, converged = WeightedLeastSquaresFitter(signal_weights).fit_batch(
        LineModel(), data
    )
    assert not converged[1]
    assert r2[1] == 0.0
    np.testing.assert_array_equal(params[:, 1], 0.0)
    good = [0, 2, 3, 4]
    assert converged[good].all()
    np.testing.assert_allclose(params[:, good], truth[:, good], rtol=1e-8)


def test_singular_system_is_not_solved():
    data, _ = noisy_data()
    params, r2, converged = WeightedLeastSquaresFitter().fit_batch(
        DegenerateModel(), data
    )
    assert not converged.any()
    np.testing.assert_array_equal(params, 0.0)
    np.testing.assert_array_equal(r2, 0.0)


def test_singular_weights_keep_unweighted_solution():
    data, _ = noisy_data()
    weights = np.zeros((len(X), 1))
    weights[0] = 1.0  # one observation cannot determine two parameters
    params, _, converged = WeightedLeastSquaresFitter(
        lambda pred, xp: weights
    ).fit_batch(LineModel(), data)
    unweighted, _, _ = WeightedLeastSquaresFitter().fit_batch(LineModel(), data)
    assert not converged.any()
    np.testing.assert_allclose(params, unweighted)


def test_non_linear_model_raises():
    data, _ = noisy_data()
    with pytest.raises(FittingError, match="not linear"):
        WeightedLeastSquaresFitter().fit_batch(ExponentialModel(), data)


@pytest.mark.parametrize(
    ("weight_function", "message"),
    [
        (lambda pred, xp: -xp.ones_like(pred), "non-negative"),
        (lambda pred, xp: xp.ones(pred.shape[0]), "shape"),
    ],
)
def test_invalid_weights_raise(weight_function, message):
    data, _ = noisy_data()
    with pytest.raises(DataValidationError, match=message):
        WeightedLeastSquaresFitter(weight_function).fit_batch(LineModel(), data)


def test_float32_data():
    data, truth = noisy_data(noise=0.0)
    params, _, converged = WeightedLeastSquaresFitter(signal_weights).fit_batch(
        LineModel(), data.astype(np.float32)
    )
    assert params.dtype == np.float32
    assert converged.all()
    np.testing.assert_allclose(params, truth, rtol=1e-3)


def test_registry():
    assert isinstance(FITTERS.create("wls"), WeightedLeastSquaresFitter)


def test_fit_image():
    data, truth = noisy_data(n_voxels=8, noise=0.0)
    image = data.T.reshape(2, 2, 2, len(X))
    mask = np.ones((2, 2, 2), dtype=bool)
    mask[0, 0, 0] = False

    maps = WeightedLeastSquaresFitter(signal_weights, chunk_size=3).fit_image(
        LineModel(), image, mask=mask
    )

    assert set(maps) == {"intercept", "slope", "r_squared"}
    np.testing.assert_allclose(
        maps["slope"].values[mask], truth[1].reshape(2, 2, 2)[mask], rtol=1e-6
    )
    assert maps["slope"].values[0, 0, 0] == 0.0
    assert maps["slope"].fitting_method == "weighted_least_squares"
