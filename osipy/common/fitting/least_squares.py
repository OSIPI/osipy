"""Levenberg-Marquardt model fitting for osipy.

This module provides non-linear least squares optimization using
xp-compatible operations. Works on any ``FittableModel``: the fitter
never knows about modality-specific context (time, AIF, b-values).

NO scipy dependency: uses custom vectorized Levenberg-Marquardt
implementation that processes all voxels in parallel via batch
operations. Works identically on CPU (NumPy) and GPU (CuPy).

References
----------
Marquardt (1963). An Algorithm for Least-Squares Estimation of
Nonlinear Parameters. Journal of the Society for Industrial and
Applied Mathematics, 11(2), 431-441.

More JJ (1977). The Levenberg-Marquardt algorithm: implementation and
theory. Conference on numerical analysis, Dundee, UK, 28 Jun 1977.
Argonne National Laboratory, report CONF-770636-1.
https://www.osti.gov/biblio/7256021
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, Literal, override

from pydantic import Field

from osipy.common.backend.array_module import get_array_module, ignore_fp_errors
from osipy.common.backend.config import get_backend
from osipy.common.config import MethodConfig
from osipy.common.fitting.base import BaseFitter
from osipy.common.fitting.registry import FITTERS

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.models.fittable import FittableModel

logger = logging.getLogger(__name__)


class LMFitterConfig(MethodConfig):
    """Configuration of the Levenberg-Marquardt fitter (``"lm"``)."""

    method: Literal["lm"] = "lm"
    max_iterations: int = Field(
        default=100, gt=0, description="Maximum number of LM iterations per batch."
    )
    tolerance: float = Field(
        default=1e-6,
        gt=0.0,
        description=(
            "Convergence tolerance. A voxel converges when the relative cost "
            "change of the last accepted step and the relative cost reduction "
            "that a Gauss-Newton step predicts are both below this value."
        ),
    )
    r2_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum R-squared value for a valid fit.",
    )


@FITTERS.register("lm", config=LMFitterConfig)
class LevenbergMarquardtFitter(BaseFitter):
    """Vectorized Levenberg-Marquardt fitter.

    Processes all voxels simultaneously using batched array operations.
    GPU/CPU is automatic via ``xp = get_array_module()``, without a manual
    ``use_gpu`` flag.

    Supports analytical Jacobians via ``FittableModel.compute_jacobian_batch()``.
    Falls back to numerical finite differences when the model returns ``None``.

    Parameters
    ----------
    max_iterations : int
        Maximum number of LM iterations per batch.
    tolerance : float
        Convergence tolerance. A voxel converges when the relative cost
        change of the last accepted step and the relative cost reduction that
        a Gauss-Newton step predicts are both below this value.
    chunk_size : int | None
        Number of voxels per processing chunk for memory management.
        Defaults to ``get_backend().default_batch_size``.
    r2_threshold : float
        Minimum R-squared value for a valid fit.

    Examples
    --------
    Here ``bound_model`` is a ``BaseBoundModel`` (for example
    ``BoundDCEModel(model, t, aif)``), ``data_4d`` is the data
    ``(x, y, z, t)`` and ``brain_mask`` is a boolean array ``(x, y, z)``.

    >>> from osipy.common.fitting.least_squares import LevenbergMarquardtFitter
    >>> fitter = LevenbergMarquardtFitter(max_iterations=100)
    >>> result = fitter.fit_image(bound_model, data_4d, mask=brain_mask)
    """

    fitting_method_name = "levenberg_marquardt"
    name = "Levenberg-Marquardt"
    reference = (
        "Marquardt (1963). An Algorithm for Least-Squares Estimation of "
        "Nonlinear Parameters. Journal of the Society for Industrial and "
        "Applied Mathematics, 11(2), 431-441."
    )

    def __init__(
        self,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
        chunk_size: int | None = None,
        r2_threshold: float = 0.5,
    ) -> None:
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.chunk_size = (
            chunk_size if chunk_size is not None else get_backend().default_batch_size
        )
        self.r2_threshold = r2_threshold

    # ------------------------------------------------------------------
    # Core batch LM algorithm
    # ------------------------------------------------------------------

    @override
    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        xp = get_array_module(observed_batch)
        bounds = self._merge_bounds(model.get_bounds(), bounds_override)
        lower_bounds, upper_bounds = _bound_arrays(
            model.parameters, bounds, observed_batch.dtype, xp
        )
        # Use model's data-dependent initial guesses
        params = model.get_initial_guess_batch(observed_batch, xp)
        params = xp.clip(params, lower_bounds, upper_bounds)
        return levenberg_marquardt_loop(
            model,
            observed_batch,
            params,
            (lower_bounds, upper_bounds),
            self.max_iterations,
            self.tolerance,
            xp,
        )


def levenberg_marquardt_loop(
    model: FittableModel,
    observed_batch: NDArray[np.floating[Any]],
    params: NDArray[Any],
    bounds: tuple[NDArray[Any], NDArray[Any]],
    max_iterations: int,
    tolerance: float,
    xp: Any,
    prior: tuple[NDArray[Any], NDArray[Any]] | None = None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Run the batched Levenberg-Marquardt loop, with an optional Gaussian prior.

    The LM fitter and the Bayesian MAP fitter share this loop. Without
    ``prior``, the cost is the sum of squared residuals. With ``prior``, the
    cost also has the penalty ``sum(weights * (params - mean) ** 2)``.

    Parameters
    ----------
    model : FittableModel
        Model with independent variables bound.
    observed_batch : NDArray
        Observed data, shape ``(n_observations, n_voxels)``.
    params : NDArray
        Start values inside the bounds, shape ``(n_params, n_voxels)``.
        The function writes the result into this array.
    bounds : tuple[NDArray, NDArray]
        Lower and upper bounds as ``(n_params, 1)`` columns.
    max_iterations : int
        Maximum number of iterations.
    tolerance : float
        Convergence tolerance. See Notes.
    xp : module
        Array module (numpy or cupy).
    prior : tuple[NDArray, NDArray] | None
        ``(weights, mean)`` of the Gaussian prior: the weights have shape
        ``(n_params, 1)`` and the mean has shape ``(n_params, n_voxels)``.

    Returns
    -------
    params : NDArray
        Fitted parameters, shape ``(n_params, n_voxels)``.
    r2 : NDArray
        R-squared values of the residuals (without the prior penalty),
        shape ``(n_voxels,)``.
    converged : NDArray
        Convergence flags, shape ``(n_voxels,)``.

    Notes
    -----
    A voxel converges when two values are below ``tolerance``:

    1. The relative cost change of the last step. For an accepted step it
       is the change from the cost before the step. For a rejected step it
       is the difference between the cost of the trial point and the
       present cost: at a minimum that is only rounding error, each step is
       rejected, and the cost of the trial point is the present cost.
    2. The relative cost reduction that the linear model predicts for a
       Gauss-Newton step, ``d^T (J^T J)^-1 d / (cost + 1e-10)``, where ``d = J^T r``
       and ``r`` is the residual (observed minus predicted). The value is
       calculated at the parameters before the last step. A parameter that
       is on a bound, and that the step would move out of the bounds, is
       not a part of this step.

    The first condition alone stops a voxel that makes small steps because
    its damping is large, at a point that is not a minimum. The second
    condition has the form of the convergence test of More (Eq. 8.4) [1]_,
    which is the relative difference between ``||f + J p||^2`` and
    ``||f||^2``. More uses the damped step for ``p``. This function uses the
    step without damping, because the reduction that a damped step predicts
    is small when the damping is large.

    The step does not move a parameter that is on a bound when the gradient
    pushes it out of the bounds. These parameters are the set ``I+(x)`` of
    Bertsekas (Eq. 17) [2]_. Their rows and columns of ``J^T J`` are set to
    zero, apart from the diagonal, and their values of ``J^T r`` are set to
    zero. Thus the step of these parameters is zero, and the other parameters
    get the step of the problem without them. This is the condition of
    Proposition 1 of [2]_ (a matrix that is diagonal with respect to
    ``I+(x)``, Eq. 18). The second condition also leaves out these
    parameters. The set is calculated again in each iteration, thus a
    parameter that the gradient moves into the bounds is free in the next
    step. Bertsekas uses bounds of 0 only, a set that is larger by a margin
    (Eq. 32) and a step length from an Armijo rule. He uses the margin
    because the set without it can make the iterates zigzag near a bound.
    This function uses the lower and the upper bounds, no margin, and the
    damping and the cost test of the LM method: a step that goes past a
    bound is cut at the bound, and a step that increases the cost is
    rejected.

    A step is accepted when the new cost is finite and does not increase.
    A step of zero (for
    example when all parameters are held on their bounds) thus gives a cost
    change of zero, and the voxel converges if the second condition is also
    true.

    The damping ``lambda`` multiplies the diagonal of ``J^T J`` (Marquardt
    scaling). It changes with the gain ratio ``rho`` of Madsen et al.
    (Eq. 2.18) [3]_, the actual cost reduction divided by the reduction that
    the linear model predicts for the step. After an accepted step,
    ``lambda`` is multiplied by ``max(1/3, 1 - (2 rho - 1)^3)`` and ``nu`` is
    set to 2. After a rejected step, ``lambda`` is multiplied by ``nu`` and
    ``nu`` by 2 (Eq. 2.21 of [3]_, from Nielsen 1999). The start value of
    ``nu`` is 2. Madsen et al. accept a step when ``rho > 0`` and damp with
    ``lambda I``. This function accepts a step that does not increase the
    cost, uses the diagonal of ``J^T J``, and calculates the predicted
    reduction for the step after the clip to the bounds. ``lambda`` stays
    between 1e-10 and 1e10.

    References
    ----------
    .. [1] More JJ (1977). The Levenberg-Marquardt algorithm: implementation
       and theory. Conference on numerical analysis, Dundee, UK. Argonne
       National Laboratory, report CONF-770636-1.
       https://www.osti.gov/biblio/7256021
    .. [2] Bertsekas DP (1982). Projected Newton methods for optimization
       problems with simple constraints. SIAM J Control Optim 20(2):221-246.
       doi:10.1137/0320018
    .. [3] Madsen K, Nielsen HB, Tingleff O (2004). Methods for non-linear
       least squares problems, 2nd edition. Informatics and Mathematical
       Modelling, Technical University of Denmark.
       http://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf
    """
    lower_bounds, upper_bounds = bounds
    n_params, n_voxels = params.shape
    converged = xp.zeros(n_voxels, dtype=bool)

    # Vectorized diagonal index for damping
    diag_idx = xp.arange(n_params)

    # Working-set arrays, compacted each iteration as voxels converge.
    # active_idx maps working-set columns back to the full batch.
    active_idx = xp.arange(n_voxels)
    act_obs = observed_batch
    act_params = params.copy()
    if prior is not None:
        prior_weights, act_mean = prior
    # Levenberg-Marquardt damping parameter, and the factor that increases it
    # after a rejected step (see Notes)
    act_lambda = 1e-3 * xp.ones(n_voxels, dtype=observed_batch.dtype)
    act_nu = xp.full(n_voxels, 2.0, dtype=observed_batch.dtype)
    act_prev_cost = xp.full(n_voxels, xp.inf, dtype=observed_batch.dtype)
    # Relative cost reduction that a Gauss-Newton step predicts, at the
    # parameters before the last step
    act_predicted = xp.full(n_voxels, xp.inf, dtype=observed_batch.dtype)

    # Prediction and cost at act_params. After the first iteration, they come
    # from the trial step of the iteration before, thus each iteration has
    # one model evaluation for the trial step and one for the Jacobian.
    pred = model.predict_array_batch(act_params, xp)
    cost = _cost(
        act_obs,
        pred,
        act_params,
        None if prior is None else (prior_weights, act_mean),
        xp,
    )

    for _iteration in range(max_iterations):
        residuals = act_obs - pred

        newly_converged = (
            _relative_cost_change(act_prev_cost, cost, xp) < tolerance
        ) & (act_predicted < tolerance)

        # Integer indices of still-active voxels: 1 sync (index count)
        still_active = xp.nonzero(~newly_converged)[0]

        # All converged? (.shape[0] is host-side metadata, no sync)
        if still_active.shape[0] == 0:
            # Write back final params for all remaining active voxels
            params[:, active_idx] = act_params
            converged[active_idx] = True
            break

        # Compact working set if any voxels converged this iteration
        if still_active.shape[0] < act_params.shape[1]:
            # Write back converged voxels' params to the master array
            params[:, active_idx] = act_params
            converged[active_idx] = converged[active_idx] | newly_converged

            # Compact all working-set arrays via integer indexing (no sync)
            active_idx = active_idx[still_active]
            act_obs = act_obs[:, still_active]
            act_params = act_params[:, still_active]
            if prior is not None:
                act_mean = act_mean[:, still_active]
            act_lambda = act_lambda[still_active]
            act_nu = act_nu[still_active]
            act_prev_cost = act_prev_cost[still_active]
            act_predicted = act_predicted[still_active]

            # Also compact already-computed arrays for this iteration
            pred = pred[:, still_active]
            residuals = residuals[:, still_active]
            cost = cost[still_active]

        # --- Jacobian (active voxels only) ---
        jacobian = model.compute_jacobian_batch(act_params, pred, xp)
        if jacobian is None:
            jacobian = numerical_jacobian(model, act_params, pred, xp)

        # --- LM update ---
        jtr = xp.einsum("ptn,tn->pn", jacobian, residuals)
        jtj = xp.einsum("ptn,qtn->pqn", jacobian, jacobian)
        if prior is not None:
            # Gradient and Hessian of the prior penalty
            jtr -= prior_weights * (act_params - act_mean)
            jtj[diag_idx, diag_idx, :] += prior_weights[:, 0].reshape(n_params, 1)

        on_lower = act_params <= lower_bounds
        on_upper = act_params >= upper_bounds
        act_predicted = _predicted_relative_reduction(
            jtj, jtr, cost, (on_lower, on_upper), xp
        )

        # A parameter on a bound that the gradient pushes out of the bounds
        # does not move in this step (see Notes)
        held = (on_lower & (jtr < 0)) | (on_upper & (jtr > 0))
        diagonal = jtj[diag_idx, diag_idx, :]
        jtr = xp.where(held, 0.0, jtr)
        jtj = xp.where(held[:, xp.newaxis, :] | held[xp.newaxis, :, :], 0.0, jtj)
        jtj[diag_idx, diag_idx, :] = xp.where(held & (diagonal == 0), 1.0, diagonal)

        # Vectorized damping, on a copy: the predicted gain below uses the
        # matrix without the damping
        undamped = jtj
        jtj = jtj.copy()
        jtj[diag_idx, diag_idx, :] += act_lambda * (jtj[diag_idx, diag_idx, :] + 1e-10)

        delta_params = solve_normal_equations(jtj, jtr, xp)

        new_params = xp.clip(act_params + delta_params, lower_bounds, upper_bounds)
        step = new_params - act_params
        # Cost reduction that the linear model predicts for the step:
        # 2 s^T J^T r - s^T J^T J s, with J^T J without the damping
        predicted_gain = 2.0 * xp.sum(step * jtr, axis=0) - xp.einsum(
            "pn,pqn,qn->n", step, undamped, step
        )

        # Cost check for acceptance
        pred_new = model.predict_array_batch(new_params, xp)
        new_cost = _cost(
            act_obs,
            pred_new,
            new_params,
            None if prior is None else (prior_weights, act_mean),
            xp,
        )

        # Accept/reject per voxel, and update the damping from the gain ratio
        improved = xp.isfinite(new_cost) & (new_cost <= cost)
        has_gain = predicted_gain > 0
        gain_ratio = xp.where(
            has_gain, (cost - new_cost) / xp.where(has_gain, predicted_gain, 1.0), 1.0
        )
        act_lambda, act_nu = _update_damping(
            act_lambda, act_nu, improved, gain_ratio, xp
        )
        act_params = xp.where(improved, new_params, act_params)
        # Cost to compare with at the next check: the cost before an
        # accepted step, or the cost of a rejected trial point (see Notes)
        act_prev_cost = xp.where(improved, cost, new_cost)
        pred = xp.where(improved, pred_new, pred)
        cost = xp.where(improved, new_cost, cost)

    # Write back any remaining active (unconverged) voxels after loop exits
    if active_idx.shape[0] > 0:
        params[:, active_idx] = act_params

    r2 = _r_squared(observed_batch, model.predict_array_batch(params, xp), xp)
    return params, r2, converged


def _update_damping(
    damping: NDArray[np.floating],
    nu: NDArray[np.floating],
    accepted: NDArray[np.bool_],
    gain_ratio: NDArray[np.floating],
    xp: Any,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Return the next damping and ``nu`` of each voxel (Madsen et al. Eq. 2.21).

    After an accepted step, the damping is multiplied by
    ``max(1/3, 1 - (2 rho - 1)^3)`` and ``nu`` is set to 2. After a rejected
    step, the damping is multiplied by ``nu`` and ``nu`` is doubled. The
    damping is kept between 1e-10 and 1e10.

    ``rho`` is clipped to [0, 1] first. This gives the same factor (it is
    1/3 for each ``rho`` of 1 or more) and the cube cannot overflow. ``nu``
    is kept at 1e20 or less: the damping is then at its upper limit after
    one more rejected step, thus a larger ``nu`` has no effect and could
    overflow in float32.
    """
    rho = xp.clip(gain_ratio, 0.0, 1.0)
    decrease = xp.maximum(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
    damping = xp.where(accepted, damping * decrease, damping * nu)
    nu = xp.where(accepted, 2.0, xp.minimum(2.0 * nu, 1e20))
    return xp.clip(damping, 1e-10, 1e10), nu


def numerical_jacobian(
    model: FittableModel,
    params: NDArray[Any],
    pred: NDArray[Any],
    xp: Any,
) -> NDArray[Any]:
    """Compute the Jacobian with forward finite differences.

    Parameters
    ----------
    model : FittableModel
        Model.
    params : NDArray
        Current parameters, shape ``(n_params, n_voxels)``.
    pred : NDArray
        Current predictions, shape ``(n_obs, n_voxels)``.
    xp : module
        Array module.

    Returns
    -------
    NDArray
        Jacobian, shape ``(n_params, n_obs, n_voxels)``.
    """
    n_params = params.shape[0]
    n_obs, n_voxels = pred.shape

    # One model evaluation for all the steps: column block p of params_plus
    # has the step in parameter p. The model is evaluated column by column,
    # thus the values are the same as with one evaluation for each step.
    eps = 1e-7
    params_plus = xp.tile(params, (1, n_params))
    for p in range(n_params):
        params_plus[p, p * n_voxels : (p + 1) * n_voxels] += eps

    pred_plus = model.predict_array_batch(params_plus, xp)
    pred_plus = pred_plus.reshape(n_obs, n_params, n_voxels).transpose(1, 0, 2)
    # A C-contiguous result keeps the sums of J^T J the same as before
    jacobian = xp.empty((n_params, n_obs, n_voxels), dtype=pred_plus.dtype)
    xp.subtract(pred_plus, pred, out=jacobian)
    jacobian /= eps
    return jacobian


def solve_normal_equations(
    jtj: NDArray[Any],
    jtr: NDArray[Any],
    xp: Any,
) -> NDArray[Any]:
    """Solve ``JtJ @ delta = Jtr`` for all voxels.

    Uses analytical matrix inversion for small matrices (2x2, 3x3)
    which is more efficient than batched solve on GPU.

    Parameters
    ----------
    jtj : NDArray
        J^T @ J matrices, shape ``(n_params, n_params, n_voxels)``.
    jtr : NDArray
        J^T @ residuals, shape ``(n_params, n_voxels)``.
    xp : module
        Array module (numpy or cupy).

    Returns
    -------
    NDArray
        Parameter updates, shape ``(n_params, n_voxels)``. For 4 or more
        parameters, the update is 0 if the batched solve fails twice.
    """
    n_params = jtj.shape[0]
    delta = xp.zeros_like(jtr)

    if n_params == 2:
        # Analytical 2x2 inverse
        a = jtj[0, 0, :]
        b = jtj[0, 1, :]
        c = jtj[1, 0, :]
        d = jtj[1, 1, :]

        det = a * d - b * c
        det_safe = xp.where(xp.abs(det) > 1e-15, det, 1e-15)

        delta[0, :] = (d * jtr[0, :] - b * jtr[1, :]) / det_safe
        delta[1, :] = (-c * jtr[0, :] + a * jtr[1, :]) / det_safe

    elif n_params == 3:
        # Analytical 3x3 inverse using cofactor expansion
        a = jtj[0, 0, :]
        b = jtj[0, 1, :]
        c = jtj[0, 2, :]
        d = jtj[1, 0, :]
        e = jtj[1, 1, :]
        f = jtj[1, 2, :]
        g = jtj[2, 0, :]
        h = jtj[2, 1, :]
        i = jtj[2, 2, :]

        det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        det_safe = xp.where(xp.abs(det) > 1e-15, det, 1e-15)

        # Cofactor matrix (transpose = adjugate)
        A = e * i - f * h
        B = -(d * i - f * g)
        C = d * h - e * g
        D = -(b * i - c * h)
        E = a * i - c * g
        F = -(a * h - b * g)
        G = b * f - c * e
        H = -(a * f - c * d)
        II = a * e - b * d

        delta[0, :] = (A * jtr[0, :] + D * jtr[1, :] + G * jtr[2, :]) / det_safe
        delta[1, :] = (B * jtr[0, :] + E * jtr[1, :] + H * jtr[2, :]) / det_safe
        delta[2, :] = (C * jtr[0, :] + F * jtr[1, :] + II * jtr[2, :]) / det_safe

    else:
        # Vectorized batched solve for 4+ parameter models.
        # Transpose from (n_params, n_params, n_voxels) to
        # (n_voxels, n_params, n_params) for batched linalg.solve.
        jtj_batch = jtj.transpose((2, 0, 1))
        # (n_voxels, n_params, 1): batched solve requires 3-D RHS
        jtr_batch = jtr.T[:, :, None]

        # Add small regularization to diagonal for numerical
        # stability (handles near-singular matrices).
        reg = 1e-12 * xp.eye(n_params, dtype=jtj.dtype)
        jtj_batch = jtj_batch + reg

        try:
            delta[:] = xp.linalg.solve(jtj_batch, jtr_batch)[:, :, 0].T
        except xp.linalg.LinAlgError:
            # If batched solve fails, increase regularization
            # and retry once.
            reg_large = 1e-6 * xp.eye(n_params, dtype=jtj.dtype)
            jtj_batch = jtj_batch + reg_large
            # If the retry also fails, delta stays zero for all voxels.
            with contextlib.suppress(xp.linalg.LinAlgError):
                delta[:] = xp.linalg.solve(jtj_batch, jtr_batch)[:, :, 0].T

    return delta


def _bound_arrays(
    param_names: list[str],
    bounds: dict[str, tuple[float, float]],
    dtype: Any,
    xp: Any,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Return the lower and upper bounds as ``(n_params, 1)`` columns.

    A parameter without bounds gets ``-inf`` and ``inf``. The column shape
    lets one ``xp.clip`` call clip all voxels.
    """
    n_params = len(param_names)
    lower_bounds = xp.full((n_params, 1), -xp.inf, dtype=dtype)
    upper_bounds = xp.full((n_params, 1), xp.inf, dtype=dtype)
    for i, name in enumerate(param_names):
        if name in bounds:
            lower_bounds[i, 0] = bounds[name][0]
            upper_bounds[i, 0] = bounds[name][1]
    return lower_bounds, upper_bounds


def _predicted_relative_reduction(
    jtj: NDArray[Any],
    jtr: NDArray[Any],
    cost: NDArray[Any],
    on_bound: tuple[NDArray[Any], NDArray[Any]],
    xp: Any,
) -> NDArray[Any]:
    """Return the relative cost reduction that a Gauss-Newton step predicts.

    The value is ``d^T (J^T J)^-1 d / (cost + 1e-10)`` for each voxel, with
    ``d = jtr`` of shape ``(n_params, n_voxels)`` and ``jtj`` of shape
    ``(n_params, n_params, n_voxels)``, without damping. The term ``1e-10``
    is the same as in ``_relative_cost_change``: a cost that is only rounding
    error counts as converged.

    ``on_bound`` has the two boolean arrays "on the lower bound" and "on the
    upper bound". A parameter that the step would move out of the bounds
    cannot move, thus its row and column are removed from the system. A
    parameter with a zero column in ``J`` is removed also.

    The system is solved with a unit diagonal (each row and column divided
    by the root of the diagonal value). This keeps the determinant away from
    the limit in ``solve_normal_equations``. A term of 4 times the machine
    precision is added to the diagonal, for columns of ``J`` that are
    parallel. A NaN in ``jtj`` or ``jtr`` gives NaN, which is not converged.
    """
    on_lower, on_upper = on_bound
    diag_idx = xp.arange(jtr.shape[0])
    diagonal = jtj[diag_idx, diag_idx, :]
    removed = (on_lower & (jtr < 0)) | (on_upper & (jtr > 0)) | (diagonal == 0)
    scale = xp.where(removed, 1.0, xp.sqrt(xp.where(removed, 1.0, diagonal)))
    direction = xp.where(removed, 0.0, jtr / scale)
    system = xp.where(
        removed[:, xp.newaxis, :] | removed[xp.newaxis, :, :],
        0.0,
        jtj / (scale[:, xp.newaxis, :] * scale[xp.newaxis, :, :]),
    )
    # The diagonal is 1, plus a small term for columns of J that are parallel
    ridge = 4.0 * float(xp.finfo(jtj.dtype).eps)
    system[diag_idx, diag_idx, :] = 1.0 + ridge
    step = solve_normal_equations(system, direction, xp)
    return xp.abs(xp.sum(direction * step, axis=0)) / (cost + 1e-10)


def _cost(
    observed: NDArray[Any],
    predicted: NDArray[Any],
    params: NDArray[Any],
    prior: tuple[NDArray[Any], NDArray[Any]] | None,
    xp: Any,
) -> NDArray[Any]:
    """Return the cost of each voxel: squared residuals plus the prior penalty.

    ``prior`` is ``(weights, mean)`` with the shapes ``(n_params, 1)`` and
    ``(n_params, n_voxels)``, or ``None``.
    """
    cost = xp.sum((observed - predicted) ** 2, axis=0)
    if prior is None:
        return cost
    weights, mean = prior
    return cost + xp.sum(weights * (params - mean) ** 2, axis=0)


def _relative_cost_change(
    prev_cost: NDArray[Any], cost: NDArray[Any], xp: Any
) -> NDArray[Any]:
    """Return ``|prev_cost - cost| / (|prev_cost| + 1e-10)`` for each voxel.

    A voxel without a previous cost (``inf``, the first iteration) gets 1,
    so that it does not converge before its first step.
    """
    has_prev = xp.isfinite(prev_cost)
    safe_prev = xp.where(has_prev, prev_cost, xp.ones_like(cost))
    safe_cost = xp.where(has_prev, cost, xp.zeros_like(cost))
    return xp.abs(safe_prev - safe_cost) / (xp.abs(safe_prev) + 1e-10)


def _r_squared(
    observed: NDArray[Any], predicted: NDArray[Any], xp: Any
) -> NDArray[Any]:
    """Return the coefficient of determination of each voxel.

    A voxel with a constant signal (total sum of squares <= 1e-10) gets 0.
    """
    ss_res = xp.sum((observed - predicted) ** 2, axis=0)
    ss_tot = xp.sum((observed - xp.mean(observed, axis=0)) ** 2, axis=0)
    with ignore_fp_errors(xp):
        return xp.where(ss_tot > 1e-10, 1.0 - ss_res / ss_tot, 0.0)
