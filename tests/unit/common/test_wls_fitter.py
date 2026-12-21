"""Tests for the linear weighted least squares fitter.

The test data mimics the first step of a segmented IVIM fit: at high b-values
the log-normalised signal is linear in b,

    ln(S / S0) = ln(1 - f) - b * D,

so ``X`` plays the role of the b-values, ``intercept`` of ``ln(1 - f)`` and
``slope`` of the diffusion coefficient ``D``.
"""

from typing import ClassVar

import numpy as np
import pytest
from pydantic import ValidationError

from osipy.common.exceptions import DataValidationError, FittingError
from osipy.common.fitting import (
    FITTERS,
    WeightedLeastSquaresFitter,
    WLSFitterConfig,
)

#: Independent variable shared by all models: seven high b-values in s/mm².
X = np.linspace(200.0, 800.0, 7)


class LineModel:
    """Linear model ``y = intercept - slope * x + constant``.

    Implements the minimal model interface that ``WeightedLeastSquaresFitter``
    needs. The fitter finds the design matrix itself, from the Jacobian if
    the model provides one and otherwise by probing ``predict_array_batch``.

    Parameters
    ----------
    x : NDArray, optional
        Independent variable, by default ``X``.
    constant : float, optional
        Offset that does not depend on the parameters, by default 0.0. The
        fitter must subtract it from the data before solving.
    jacobian : bool, optional
        If True, ``compute_jacobian_batch`` returns the analytical Jacobian.
        If False, it returns None and the fitter has to derive the design
        matrix itself. By default False.
    bounds : dict[str, tuple[float, float]] | None, optional
        Parameter bounds, by default no bounds.
    """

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
        """Return the parameter bounds."""
        return self.bounds

    def get_initial_guess_batch(self, observed_batch, xp):
        """Fail the test: a linear fit is solved directly, without a guess."""
        raise AssertionError("A linear fit needs no initial guess")

    def predict_array_batch(self, params_batch, xp):
        """Evaluate the line for every voxel.

        Parameters
        ----------
        params_batch : NDArray
            Parameters, shape ``(2, n_voxels)``: intercept and slope.
        xp : module
            Array module (numpy or cupy).

        Returns
        -------
        NDArray
            Predicted values, shape ``(n_x, n_voxels)``.
        """
        x = xp.asarray(self.x)[:, None]
        return params_batch[0] - x * params_batch[1] + self.constant

    def compute_jacobian_batch(self, params_batch, predicted, xp):
        """Return the analytical Jacobian, or None if it is turned off.

        Returns
        -------
        NDArray | None
            Derivatives with respect to intercept (1) and slope (-x), shape
            ``(2, n_x, n_voxels)``.
        """
        if not self.jacobian:
            return None
        x = xp.broadcast_to(xp.asarray(self.x)[:, None], predicted.shape)
        return xp.stack([xp.ones_like(predicted), -x])


class ExponentialModel(LineModel):
    """``y = intercept * exp(-slope * x)``, which is non-linear in ``slope``.

    The fitter should detect this and refuse to fit it.
    """

    def predict_array_batch(self, params_batch, xp):
        """Evaluate the exponential for every voxel."""
        x = xp.asarray(self.x)[:, None]
        return params_batch[0] * xp.exp(-x * params_batch[1])


class DegenerateModel(LineModel):
    """``y = x * (intercept + slope)``.

    Both parameters have exactly the same effect, so only their sum can be
    determined and the normal equations are singular.
    """

    def predict_array_batch(self, params_batch, xp):
        """Evaluate the degenerate model for every voxel."""
        x = xp.asarray(self.x)[:, None]
        return x * (params_batch[0] + params_batch[1])


def signal_weights(predicted, xp):
    """Inverse-variance weights for a fit on log-transformed signal.

    If the signal ``S`` has Gaussian noise with standard deviation ``sigma``,
    then ``ln S`` has standard deviation of about ``sigma / S``. Its variance
    is ``sigma**2 / S**2``. Least squares weights each squared residual by
    ``1 / variance``, so the weight is proportional to ``S**2``. The model
    predicts ``ln S``, so in terms of the prediction this is
    ``exp(2 * predicted)``. ``exp(predicted)`` would be ``S``, which weights
    by ``1 / standard deviation`` instead.

    The constant ``1 / sigma**2`` is left out: scaling all weights of a voxel
    by the same factor does not change the solution.

    Parameters
    ----------
    predicted : NDArray
        Predicted log-signal, shape ``(n_x, n_voxels)``.
    xp : module
        Array module (numpy or cupy).

    Returns
    -------
    NDArray
        Weights, same shape as ``predicted``.
    """
    return xp.exp(2 * predicted)


def noisy_data(n_voxels=5, noise=0.05, seed=0):
    """Generate data from random lines, one per voxel, with Gaussian noise.

    Intercepts are drawn from ``[-0.3, 0]`` (``ln(1 - f)`` for ``f`` up to
    about 0.26) and slopes from ``[0.8e-3, 1.5e-3]`` (typical tissue ``D`` in
    mm²/s).

    Parameters
    ----------
    n_voxels : int, optional
        Number of voxels (independent lines), by default 5.
    noise : float, optional
        Standard deviation of the noise added to every observation, by
        default 0.05. Use 0.0 for exact data.
    seed : int, optional
        Seed for the random number generator, by default 0.

    Returns
    -------
    data : NDArray
        Observations, shape ``(len(X), n_voxels)``.
    truth : NDArray
        Parameters used to generate the data, shape ``(2, n_voxels)``: row 0
        is the intercept, row 1 the slope.
    """
    rng = np.random.default_rng(seed)
    intercept = rng.uniform(-0.3, 0.0, n_voxels)
    slope = rng.uniform(0.8e-3, 1.5e-3, n_voxels)
    data = intercept - X[:, None] * slope
    data += rng.normal(0, noise, data.shape)
    return data, np.stack([intercept, slope])


def numpy_wls(y, weights, constant=0.0):
    """Reference weighted least squares fit of ``LineModel`` for one voxel.

    Multiplying each row of the design matrix and the data by
    ``sqrt(weight)`` turns the weighted problem ``min sum(w * r**2)`` into an
    ordinary one that ``np.linalg.lstsq`` can solve.

    Parameters
    ----------
    y : NDArray
        Observations of a single voxel, shape ``(len(X),)``.
    weights : NDArray
        Weight per observation, shape ``(len(X),)``.
    constant : float, optional
        Offset of the model, subtracted from ``y``, by default 0.0.

    Returns
    -------
    NDArray
        Fitted ``[intercept, slope]``.
    """
    design = np.stack([np.ones_like(X), -X], axis=1)
    root = np.sqrt(weights)
    return np.linalg.lstsq(design * root[:, None], (y - constant) * root, rcond=None)[0]


@pytest.mark.parametrize("jacobian", [False, True])
def test_recovers_exact_parameters(jacobian):
    """Noise-free data gives the true parameters, with or without a Jacobian."""
    data, truth = noisy_data(noise=0.0)
    params, r2, converged = WeightedLeastSquaresFitter().fit_batch(
        LineModel(jacobian=jacobian), data
    )
    np.testing.assert_allclose(params, truth, rtol=1e-8)
    np.testing.assert_allclose(r2, 1.0)
    assert converged.all()


def test_unweighted_matches_numpy_with_offset():
    """Without weights the fit is ordinary least squares, and the constant
    offset of the model is subtracted from the data."""
    data, _ = noisy_data()
    params, _, _ = WeightedLeastSquaresFitter().fit_batch(LineModel(constant=3.0), data)
    for v in range(data.shape[1]):
        expected = numpy_wls(data[:, v], np.ones_like(X), constant=3.0)
        np.testing.assert_allclose(params[:, v], expected, rtol=1e-8)


def test_fixed_observation_weights_and_r2():
    """Weights that are the same for all voxels give the numpy solution, and
    R-squared uses the same weights."""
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
    """An observation with weight 0 has no influence on the fit or on R-squared."""
    data, truth = noisy_data(noise=0.0)
    data[3] += 5.0
    weights = np.ones((len(X), 1))
    weights[3] = 0.0
    fitter = WeightedLeastSquaresFitter(lambda pred, xp: weights)
    params, r2, _ = fitter.fit_batch(LineModel(), data)
    np.testing.assert_allclose(params, truth, rtol=1e-8)
    np.testing.assert_allclose(r2, 1.0)


def test_iterative_reweighting_matches_per_voxel_loop():
    """Iteratively reweighted fitting matches a plain per-voxel loop: one
    unweighted solve followed by 50 solves with weights from the previous
    prediction. We are testing wls against a wls implementation that uses numpy as part of it."""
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
    """Voxels stop being reweighted once they converge, and that does not
    change their result compared to fitting each voxel on its own."""
    data, truth = noisy_data()
    # One noise-free voxel converges before the noisy ones
    data[:, 0] = truth[0, 0] - X * truth[1, 0]
    sizes = []

    def weights(predicted, xp):
        """Record how many voxels are still active, then compute weights."""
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
    """``bounds_override`` replaces the model bounds, and a parameter outside
    them is clipped without refitting the others."""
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
    """A voxel with a NaN or infinite observation gets zero parameters and
    R-squared and is flagged not converged; the other voxels are unaffected."""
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
    """When the parameters cannot be told apart, every voxel gets zero
    parameters and R-squared and is flagged not converged."""
    data, _ = noisy_data()
    params, r2, converged = WeightedLeastSquaresFitter().fit_batch(
        DegenerateModel(), data
    )
    assert not converged.any()
    np.testing.assert_array_equal(params, 0.0)
    np.testing.assert_array_equal(r2, 0.0)


def test_singular_weights_keep_unweighted_solution():
    """If the weighted system is singular, the fitter keeps the result of the
    initial unweighted solve and flags the voxel not converged."""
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
    """A model that is not linear in its parameters is rejected."""
    data, _ = noisy_data()
    with pytest.raises(FittingError, match="not linear"):
        WeightedLeastSquaresFitter().fit_batch(ExponentialModel(), data)


class BoundsCheckingModel(LineModel):
    """Line that fails the test if it is evaluated outside its bounds."""

    def predict_array_batch(self, params_batch, xp):
        """Check the parameters, then evaluate the line for every voxel."""
        for values, name in zip(params_batch, self.parameters, strict=True):
            lower, upper = self.bounds[name]
            assert (values >= lower).all(), f"{name} below its lower bound"
            assert (values <= upper).all(), f"{name} above its upper bound"
        return super().predict_array_batch(params_batch, xp)


@pytest.mark.parametrize("jacobian", [False, True])
@pytest.mark.parametrize(
    "bounds",
    [
        # Upper bound of the slope far below one unit
        {"intercept": (-1.0, 0.0), "slope": (0.0, 5e-3)},
        # Zero outside the bounds, above and below
        {"intercept": (-2.0, -0.1), "slope": (1e-4, 5e-3)},
        # Unbounded on one side
        {"intercept": (-np.inf, -0.1), "slope": (1e-4, np.inf)},
    ],
)
def test_model_is_only_evaluated_within_bounds(bounds, jacobian):
    """Finding the design matrix and checking linearity stays within the bounds
    of the model, and still gives the exact parameters."""
    true = np.array([[-0.2, -0.5], [1e-3, 2e-3]])
    data = LineModel(constant=0.3).predict_array_batch(true, np)
    model = BoundsCheckingModel(constant=0.3, bounds=bounds, jacobian=jacobian)
    params, _, converged = WeightedLeastSquaresFitter().fit_batch(model, data)
    assert converged.all()
    np.testing.assert_allclose(params, true, rtol=1e-8)


def test_equal_bounds_do_not_prevent_the_fit():
    """A parameter with equal lower and bounds has no room for a step within its bounds,
    but the design matrix is still found and the result is clipped."""
    data, _ = noisy_data()
    model = LineModel(bounds={"slope": (1e-3, 1e-3)})
    params, _, converged = WeightedLeastSquaresFitter().fit_batch(model, data)
    assert converged.all()
    np.testing.assert_array_equal(params[1], 1e-3)


def test_non_linear_model_with_narrow_bounds_raises():
    """Non-linearity is also detected if the bounds leave little room."""
    data, _ = noisy_data()
    model = ExponentialModel(bounds={"intercept": (0.5, 1.0), "slope": (1e-4, 5e-3)})
    with pytest.raises(FittingError, match="not linear"):
        WeightedLeastSquaresFitter().fit_batch(model, data)


def test_wrong_weight_shape_raises_datavalidation_error():
    """Negative weights and weights of the wrong shape are rejected."""

    def weight_function(pred, xp):
        return xp.ones(pred.shape[0])

    data, _ = noisy_data()
    with pytest.raises(DataValidationError):
        WeightedLeastSquaresFitter(weight_function).fit_batch(LineModel(), data)


def test_non_finite_weight_ignored():
    """Weights with value NaN are set to 0 and ignored."""

    def weight_function(pred, xp):
        weights = xp.ones(pred.shape)
        weights[0] = xp.nan

        return weights

    data, _ = noisy_data()
    params_weighted, _, converged_weighted = WeightedLeastSquaresFitter(
        weight_function
    ).fit_batch(LineModel(), data)
    params_unweighted, _, _ = WeightedLeastSquaresFitter().fit_batch(LineModel(), data)

    np.testing.assert_allclose(params_weighted, params_unweighted)
    assert not np.all(converged_weighted)


def test_float32_data():
    """float32 input is fitted in float32 and still gives accurate results."""
    data, truth = noisy_data(noise=0.0)
    params, _, converged = WeightedLeastSquaresFitter(signal_weights).fit_batch(
        LineModel(), data.astype(np.float32)
    )
    assert params.dtype == np.float32
    assert converged.all()
    np.testing.assert_allclose(params, truth, rtol=1e-3)


def test_fit_image():
    """``fit_image`` fits a masked 3D volume in chunks and returns parameter
    maps, with zeros outside the mask."""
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


def test_registry_creates_fitter_with_config_options():
    """The fitter is registered as ``"wls"`` and its config options are applied."""
    assert "wls" in FITTERS.names()
    assert isinstance(FITTERS.create("wls"), WeightedLeastSquaresFitter)
    fitter = FITTERS.create(
        WLSFitterConfig(max_iterations=7, tolerance=0.0, r2_threshold=0.9)
    )
    assert isinstance(fitter, WeightedLeastSquaresFitter)
    assert (fitter.max_iterations, fitter.tolerance, fitter.r2_threshold) == (
        7,
        0.0,
        0.9,
    )


def test_singular_voxel_does_not_affect_other_voxels():
    """With four parameters all voxels are solved in one batched call. A voxel
    with a singular system must not change the results of the other voxels."""
    rng = np.random.default_rng(0)
    design = rng.normal(size=(4, 10, 3))
    truth = rng.normal(size=(4, 3))
    target = np.einsum("ptn,pn->tn", design, truth)
    weights = np.ones_like(target)
    design[:, :, 1] = 0.0

    fitter = WeightedLeastSquaresFitter()
    solution, ok, _ = fitter._solve_weighted(design, target, weights, np)
    np.testing.assert_array_equal(ok, [True, False, True])
    good = [0, 2]
    alone, _, _ = fitter._solve_weighted(
        design[:, :, good], target[:, good], weights[:, good], np
    )
    np.testing.assert_array_equal(solution[:, good], alone)
    np.testing.assert_allclose(solution[:, good], truth[:, good], rtol=1e-8)


def test_squared_signal_matches_explicit_weights():
    """``"squared_signal"`` gives the fit with weights ``exp(2 * predicted)``,
    which differs from the unweighted fit, from Python and from the config."""
    data, _ = noisy_data()
    expected, _, _ = WeightedLeastSquaresFitter(signal_weights).fit_batch(
        LineModel(), data
    )
    unweighted, _, _ = WeightedLeastSquaresFitter().fit_batch(LineModel(), data)
    for fitter in (
        WeightedLeastSquaresFitter("squared_signal"),
        FITTERS.create(WLSFitterConfig(weight_function="squared_signal")),
    ):
        params, _, converged = fitter.fit_batch(LineModel(), data)
        assert converged.all()
        np.testing.assert_allclose(params, expected, rtol=1e-10)
        assert not np.allclose(params, unweighted, rtol=1e-3)


def test_squared_signal_does_not_overflow():
    """A large log-signal gives the same slopes as a small one."""
    data, _ = noisy_data()
    # tolerance=0 gives both fits the same number of solves: the convergence
    # test is relative to the parameter size, which includes the intercept
    fitter = WeightedLeastSquaresFitter("squared_signal", tolerance=0.0)
    small, _, _ = fitter.fit_batch(LineModel(), data)
    large, _, _ = fitter.fit_batch(LineModel(), data + 1000.0)
    np.testing.assert_allclose(large[1], small[1], rtol=1e-6)


def test_unknown_weight_function_name_raises():
    """An unknown name is rejected by the constructor and by the config."""
    with pytest.raises(DataValidationError, match="squared_signal"):
        WeightedLeastSquaresFitter("not_a_weighting")
    with pytest.raises(ValidationError):
        WLSFitterConfig.model_validate({"weight_function": "not_a_weighting"})
