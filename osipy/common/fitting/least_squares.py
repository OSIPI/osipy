"""Least squares model fitting for osipy.

This module provides non-linear least squares optimization using
xp-compatible operations. Works on any ``FittableModel``: the fitter
never knows about modality-specific context (time, AIF, b-values).

- ``LevenbergMarquardtFitter``: non-linear least squares.
- ``WeightedLeastSquaresFitter``: linear weighted least squares, optionally
  iteratively reweighted, for models that are linear in their parameters.

NO scipy dependency: uses custom vectorized implementations that process
all voxels in parallel via batch operations. Works identically on CPU
(NumPy) and GPU (CuPy).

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
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Literal, override

from pydantic import Field

from osipy.common.backend.array_module import get_array_module, ignore_fp_errors
from osipy.common.backend.config import get_backend
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError, FittingError
from osipy.common.fitting.base import BaseFitter
from osipy.common.fitting.registry import FITTERS

if TYPE_CHECKING:
    from collections.abc import Callable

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
    GPU/CPU is automatic via ``xp = get_array_module()`` — no manual
    ``use_gpu`` flag needed.

    Supports analytical Jacobians via ``FittableModel.compute_jacobian_batch()``.
    Falls back to numerical finite differences when the model returns ``None``.

    Parameters
    ----------
    max_iterations : int
        Maximum number of LM iterations per batch.
    tolerance : float
        Convergence tolerance for relative cost change.
    chunk_size : int | None
        Number of voxels per processing chunk for memory management.
        Defaults to ``get_backend().default_batch_size``.
    r2_threshold : float
        Minimum R-squared value for a valid fit.

    Examples
    --------
    >>> from osipy.common.fitting.least_squares import LevenbergMarquardtFitter
    >>> fitter = LevenbergMarquardtFitter(max_iterations=100)
    >>> result = fitter.fit_image(bound_model, data_4d, mask=brain_mask)
    """

    fitting_method_name = "levenberg_marquardt"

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

    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Fit a batch of voxels using vectorized Levenberg-Marquardt.

        Parameters
        ----------
        model : FittableModel
            Model with independent variables bound.
        observed_batch : NDArray
            Observed data, shape ``(n_observations, n_voxels)``.
        bounds_override : dict, optional
            Per-parameter bound overrides.

        Returns
        -------
        params : NDArray
            Fitted parameters, shape ``(n_params, n_voxels)``.
        r2 : NDArray
            R-squared values, shape ``(n_voxels,)``.
        converged : NDArray
            Convergence flags, shape ``(n_voxels,)``.
        """
        xp = get_array_module(observed_batch)

        _n_obs, n_voxels = observed_batch.shape
        param_names = model.parameters
        n_params = len(param_names)
        bounds = self._merge_bounds(model.get_bounds(), bounds_override)

        # Pre-compute bound arrays for vectorized clipping
        lower_bounds = xp.full((n_params, 1), -xp.inf, dtype=observed_batch.dtype)
        upper_bounds = xp.full((n_params, 1), xp.inf, dtype=observed_batch.dtype)
        for i, name in enumerate(param_names):
            if name in bounds:
                lower_bounds[i, 0] = bounds[name][0]
                upper_bounds[i, 0] = bounds[name][1]

        # Use model's data-dependent initial guesses
        params = model.get_initial_guess_batch(observed_batch, xp)
        params = xp.clip(params, lower_bounds, upper_bounds)

        # Levenberg-Marquardt damping parameter
        lambda_lm = 1e-3 * xp.ones(n_voxels, dtype=observed_batch.dtype)

        converged = xp.zeros(n_voxels, dtype=bool)
        prev_cost = xp.full(n_voxels, xp.inf, dtype=observed_batch.dtype)

        # Vectorized diagonal index for damping
        diag_idx = xp.arange(n_params)

        # Working-set arrays — compacted each iteration as voxels converge.
        # active_idx maps working-set columns back to the full batch.
        active_idx = xp.arange(n_voxels)
        act_obs = observed_batch
        act_params = params.copy()
        act_lambda = lambda_lm.copy()
        act_prev_cost = prev_cost.copy()

        for _iteration in range(self.max_iterations):
            # --- Forward pass (active voxels only) ---
            pred = model.predict_array_batch(act_params, xp)
            residuals = act_obs - pred
            cost = xp.sum(residuals**2, axis=0)

            # --- Convergence check ---
            has_prev = xp.isfinite(act_prev_cost)
            safe_prev = xp.where(has_prev, act_prev_cost, xp.ones_like(cost))
            safe_cost = xp.where(has_prev, cost, xp.zeros_like(cost))
            cost_change = xp.abs(safe_prev - safe_cost) / (xp.abs(safe_prev) + 1e-10)
            newly_converged = cost_change < self.tolerance

            # Integer indices of still-active voxels — 1 sync (index count)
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
                act_lambda = act_lambda[still_active]
                act_prev_cost = act_prev_cost[still_active]

                # Also compact already-computed arrays for this iteration
                pred = pred[:, still_active]
                residuals = residuals[:, still_active]
                cost = cost[still_active]

            # --- Jacobian (active voxels only) ---
            jacobian = model.compute_jacobian_batch(act_params, pred, xp)
            if jacobian is None:
                jacobian = self._compute_jacobian_numerical(model, act_params, pred, xp)

            # --- LM update ---
            jtr = xp.einsum("ptn,tn->pn", jacobian, residuals)
            jtj = xp.einsum("ptn,qtn->pqn", jacobian, jacobian)

            # Vectorized damping
            jtj[diag_idx, diag_idx, :] += act_lambda * (
                jtj[diag_idx, diag_idx, :] + 1e-10
            )

            # Solve — all voxels in working set are active, pass all-False mask
            no_conv = xp.zeros(act_params.shape[1], dtype=bool)
            delta_params = self._batch_solve(jtj, jtr, no_conv, xp)

            # Bounds clipping
            new_params = xp.clip(act_params + delta_params, lower_bounds, upper_bounds)

            # Cost check for acceptance
            pred_new = model.predict_array_batch(new_params, xp)
            new_cost = xp.sum((act_obs - pred_new) ** 2, axis=0)

            # Accept/reject per voxel
            improved = new_cost < cost
            act_params = xp.where(improved, new_params, act_params)
            act_prev_cost = xp.where(improved, cost, act_prev_cost)
            act_lambda = xp.where(improved, act_lambda * 0.5, act_lambda * 2.0)
            act_lambda = xp.clip(act_lambda, 1e-10, 1e10)

        # Write back any remaining active (unconverged) voxels after loop exits
        if active_idx.shape[0] > 0:
            params[:, active_idx] = act_params

        # Compute final R-squared values
        pred_final = model.predict_array_batch(params, xp)
        ss_res = xp.sum((observed_batch - pred_final) ** 2, axis=0)
        ss_tot = xp.sum((observed_batch - xp.mean(observed_batch, axis=0)) ** 2, axis=0)
        if hasattr(xp, "errstate"):
            with xp.errstate(divide="ignore", invalid="ignore"):
                r2 = xp.where(ss_tot > 1e-10, 1.0 - ss_res / ss_tot, 0.0)
        else:
            r2 = xp.where(ss_tot > 1e-10, 1.0 - ss_res / ss_tot, 0.0)

        return params, r2, converged

    # ------------------------------------------------------------------
    # Batch helpers
    # ------------------------------------------------------------------

    def _compute_jacobian_numerical(
        self,
        model: FittableModel,
        params: NDArray[Any],
        pred: NDArray[Any],
        xp: Any,
    ) -> NDArray[Any]:
        """Compute Jacobian via numerical finite differences.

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

        jacobian = xp.zeros((n_params, n_obs, n_voxels), dtype=params.dtype)

        eps = 1e-7
        for p in range(n_params):
            params_plus = params.copy()
            params_plus[p, :] += eps

            pred_plus = model.predict_array_batch(params_plus, xp)
            jacobian[p, :, :] = (pred_plus - pred) / eps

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
        converged : NDArray
            Boolean mask of converged voxels.
        xp : module
            Array module (numpy or cupy).

        Returns
        -------
        NDArray
            Parameter updates, shape ``(n_params, n_voxels)``.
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
            delta[:, converged] = 0.0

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
            delta[:, converged] = 0.0

        else:
            # Vectorized batched solve for 4+ parameter models.
            # Transpose from (n_params, n_params, n_voxels) to
            # (n_voxels, n_params, n_params) for batched linalg.solve.
            active = ~converged
            if xp.any(active):
                jtj_act = jtj[:, :, active].transpose((2, 0, 1))
                # (n_active, n_params, 1) — batched solve requires 3-D RHS
                jtr_act = jtr[:, active].T[:, :, None]

                # Add small regularization to diagonal for numerical
                # stability (handles near-singular matrices).
                reg = 1e-12 * xp.eye(n_params, dtype=jtj.dtype)
                jtj_act = jtj_act + reg

                try:
                    delta_act = xp.linalg.solve(jtj_act, jtr_act)
                    delta[:, active] = delta_act[:, :, 0].T
                except xp.linalg.LinAlgError:
                    # If batched solve fails, increase regularization
                    # and retry once.
                    reg_large = 1e-6 * xp.eye(n_params, dtype=jtj.dtype)
                    jtj_act = jtj_act + reg_large
                    try:
                        delta_act = xp.linalg.solve(jtj_act, jtr_act)
                        delta[:, active] = delta_act[:, :, 0].T
                    except xp.linalg.LinAlgError:
                        pass  # delta stays zero for all active voxels

        return delta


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
class LevenbergMarquardtFitter(_NormalEquationsFitter):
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




class WLSFitterConfig(MethodConfig):
    """Configuration of the Weighted Least Squares fitter."""

    method: Literal["wls"] = "wls"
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

@register_fitter("wls")
class WeightedLeastSquaresFitter(_NormalEquationsFitter):
    """Vectorized linear weighted least squares fitter.

    Fits models that are linear in their parameters, ``y = X @ beta + c``,
    by solving ``(X^T W X) beta = X^T W (y - c)`` for all voxels
    simultaneously. ``X`` and ``c`` are obtained from the model, so no
    initial guess is needed.

    Without a ``weight_function`` this is a single ordinary least squares
    solve. With one, that solution is used as a starting point, after which
    the weights are recomputed from the predicted values and the system is
    solved again (iteratively reweighted least squares).

    Bounds are applied by clipping the final solution. A clipped solution is
    not the constrained optimum, as the other parameters are not refitted.

    R-squared is weighted with the weights of the final solve, and describes
    the fit to the data as passed in (e.g. to log-transformed values).

    Parameters
    ----------
    weight_function : Callable | None
        Called as ``weight_function(predicted, xp)``, where ``predicted``
        has shape ``(n_observations, n_voxels)``. Must return non-negative
        weights of that shape, or ``(n_observations, 1)`` to use the same
        weights for all voxels. The number of voxels shrinks as voxels
        converge, so per-voxel weights must be derived from ``predicted``.
        If None, all observations are weighted equally.
    max_iterations : int
        Maximum number of reweighted solves after the initial unweighted one.
    tolerance : float
        Convergence tolerance for the relative parameter change, with each
        parameter scaled by its effect on the prediction. Use 0 to always
        run ``max_iterations`` reweighted solves.
    chunk_size : int | None
        Number of voxels per processing chunk for memory management.
        Defaults to ``get_backend().default_batch_size``.
    r2_threshold : float
        Minimum R-squared value for a valid fit.

    Examples
    --------
    >>> from osipy.common.fitting.least_squares import WeightedLeastSquaresFitter
    >>> fitter = WeightedLeastSquaresFitter(
    ...     weight_function=lambda predicted, xp: xp.exp(2 * predicted)
    ... )
    >>> result = fitter.fit_image(linear_model, data_4d, mask=brain_mask)
    """

    fitting_method_name = "weighted_least_squares"

    def __init__(
        self,
        weight_function: Callable[[Any, Any], Any] | None = None,
        max_iterations: int = 50,
        tolerance: float = 1e-6,
        chunk_size: int | None = None,
        r2_threshold: float = 0.5,
    ) -> None:
        self.weight_function = weight_function
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.chunk_size = (
            chunk_size if chunk_size is not None else get_backend().default_batch_size
        )
        self.r2_threshold = r2_threshold

    # ------------------------------------------------------------------
    # Core batch WLS algorithm
    # ------------------------------------------------------------------

    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Fit a batch of voxels using linear weighted least squares.

        Parameters
        ----------
        model : FittableModel
            Model with independent variables bound. Must be linear in its
            parameters.
        observed_batch : NDArray
            Observed data, shape ``(n_observations, n_voxels)``.
        bounds_override : dict, optional
            Per-parameter bound overrides.

        Returns
        -------
        params : NDArray
            Fitted parameters, shape ``(n_params, n_voxels)``. Zero for
            voxels that could not be solved (non-finite data or a singular
            system).
        r2 : NDArray
            R-squared values, shape ``(n_voxels,)``.
        converged : NDArray
            Convergence flags, shape ``(n_voxels,)``. Without a
            ``weight_function``, True for every voxel that could be solved.

        Raises
        ------
        FittingError
            If the model is not linear in its parameters.
        DataValidationError
            If the weight function returns negative or wrongly shaped weights.
        """
        xp = get_array_module(observed_batch)

        _n_obs, n_voxels = observed_batch.shape
        param_names = model.parameters
        n_params = len(param_names)
        bounds = self._merge_bounds(model.get_bounds(), bounds_override)

        # Pre-compute bound arrays for vectorized clipping
        lower_bounds = xp.full((n_params, 1), -xp.inf, dtype=observed_batch.dtype)
        upper_bounds = xp.full((n_params, 1), xp.inf, dtype=observed_batch.dtype)
        for i, name in enumerate(param_names):
            if name in bounds:
                lower_bounds[i, 0] = bounds[name][0]
                upper_bounds[i, 0] = bounds[name][1]

        design, offset = self._linear_terms(model, n_voxels, observed_batch.dtype, xp)

        # Blank out voxels with non-finite values; their system becomes
        # singular, so they are reported as unsolved.
        target = observed_batch - offset
        finite = xp.all(xp.isfinite(target), axis=0) & xp.all(
            xp.isfinite(design), axis=(0, 1)
        )
        target = xp.where(finite, target, 0.0)
        design = xp.where(finite, design, 0.0)

        # --- Initial unweighted solve ---
        weights = xp.ones_like(target)
        params, solved, _scale = self._solve_weighted(design, target, weights, xp)
        params = xp.where(solved, params, 0.0)

        if self.weight_function is None:
            converged = solved
        else:
            converged = xp.zeros(n_voxels, dtype=bool)
            # active_idx maps working-set columns back to the full batch
            active_idx = xp.nonzero(solved)[0]

            for _iteration in range(self.max_iterations):
                if active_idx.shape[0] == 0:
                    break

                # --- Reweight and solve (active voxels only) ---
                act_design = design[:, :, active_idx]
                act_params = params[:, active_idx]
                predicted = offset[:, active_idx] + xp.einsum(
                    "ptn,pn->tn", act_design, act_params
                )
                act_weights = self._compute_weights(predicted, xp)
                new_params, ok, scale = self._solve_weighted(
                    act_design, target[:, active_idx], act_weights, xp
                )

                # --- Convergence check ---
                step = xp.max(xp.abs(scale * (new_params - act_params)), axis=0)
                size = xp.max(xp.abs(scale * new_params), axis=0)
                change = step / (size + xp.finfo(observed_batch.dtype).tiny)
                newly_converged = ok & (change < self.tolerance)

                # Voxels that could not be solved keep their previous result
                accepted = active_idx[ok]
                params[:, accepted] = new_params[:, ok]
                weights[:, accepted] = act_weights[:, ok]
                converged[active_idx] = newly_converged

                active_idx = active_idx[ok & ~newly_converged]

        params = xp.where(solved, xp.clip(params, lower_bounds, upper_bounds), 0.0)

        # Compute final weighted R-squared values
        pred_final = offset + xp.einsum("ptn,pn->tn", design, params)
        observed = xp.where(solved, observed_batch, 0.0)
        pred_final = xp.where(solved, pred_final, 0.0)
        weight_sum = xp.sum(weights, axis=0)
        mean = xp.sum(weights * observed, axis=0) / xp.where(
            weight_sum > 0, weight_sum, 1.0
        )
        ss_res = xp.sum(weights * (observed - pred_final) ** 2, axis=0)
        ss_tot = xp.sum(weights * (observed - mean) ** 2, axis=0)
        valid = solved & (ss_tot > 1e-10)
        r2 = xp.where(valid, 1.0 - ss_res / xp.where(valid, ss_tot, 1.0), 0.0)

        return params, r2, converged

    # ------------------------------------------------------------------
    # Batch helpers
    # ------------------------------------------------------------------

    def _linear_terms(
        self,
        model: FittableModel,
        n_voxels: int,
        dtype: Any,
        xp: Any,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Extract the design matrix and offset of a linear model.

        Parameters
        ----------
        model : FittableModel
            Model that is linear in its parameters.
        n_voxels : int
            Number of voxels in the batch.
        dtype : dtype
            Working data type.
        xp : module
            Array module.

        Returns
        -------
        design : NDArray
            Design matrix, shape ``(n_params, n_obs, n_voxels)``.
        offset : NDArray
            Prediction with all parameters zero, shape ``(n_obs, n_voxels)``.

        Raises
        ------
        FittingError
            If the model is not linear in its parameters.
        """
        n_params = len(model.parameters)
        zeros = xp.zeros((n_params, n_voxels), dtype=dtype)
        offset = model.predict_array_batch(zeros, xp)

        # For a linear model the Jacobian is the design matrix
        design = model.compute_jacobian_batch(zeros, offset, xp)
        if design is None:
            # Unit steps are exact for a linear model
            columns = []
            for p in range(n_params):
                unit = zeros.copy()
                unit[p, :] = 1.0
                columns.append(model.predict_array_batch(unit, xp) - offset)
            design = xp.stack(columns)

        # Models may promote to float64; keep the precision of the data
        offset = offset.astype(dtype)
        design = design.astype(dtype)

        # Check linearity at a point away from those used above
        probe = xp.zeros_like(zeros)
        for p in range(n_params):
            probe[p, :] = (-1.0) ** p * (p + 2)
        quiet = (
            xp.errstate(over="ignore", invalid="ignore")
            if hasattr(xp, "errstate")
            else nullcontext()
        )
        with quiet:
            actual = model.predict_array_batch(probe, xp)
        expected = offset + xp.einsum("ptn,pn->tn", design, probe)
        magnitude = xp.abs(offset) + xp.einsum(
            "ptn,pn->tn", xp.abs(design), xp.abs(probe)
        )
        rtol = xp.finfo(dtype).eps ** 0.5
        if not bool(xp.all(xp.abs(actual - expected) <= rtol * magnitude)):
            msg = (
                f"Model '{model.name}' is not linear in its parameters; "
                "use a non-linear fitter such as 'lm'."
            )
            raise FittingError(msg)

        return design, offset

    def _compute_weights(
        self,
        predicted: NDArray[Any],
        xp: Any,
    ) -> NDArray[Any]:
        """Evaluate the weight function and normalize the weights per voxel.

        Parameters
        ----------
        predicted : NDArray
            Predicted values, shape ``(n_obs, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Weights scaled to a maximum of 1 per voxel, shape
            ``(n_obs, n_voxels)``. All zero for voxels with non-finite weights.

        Raises
        ------
        DataValidationError
            If the weights are negative or wrongly shaped.
        """
        weights = xp.asarray(self.weight_function(predicted, xp), dtype=predicted.dtype)
        n_obs, n_voxels = predicted.shape
        if weights.shape not in ((n_obs, n_voxels), (n_obs, 1)):
            msg = (
                f"Weights must have shape {(n_obs, n_voxels)} or {(n_obs, 1)}, "
                f"got {weights.shape}"
            )
            raise DataValidationError(msg)
        if xp.any(weights < 0):
            msg = "Weights must be non-negative"
            raise DataValidationError(msg)

        weights = xp.broadcast_to(weights, predicted.shape)
        weights = xp.where(xp.all(xp.isfinite(weights), axis=0), weights, 0.0)
        largest = xp.max(weights, axis=0)
        return weights / xp.where(largest > 0, largest, 1.0)

    def _solve_weighted(
        self,
        design: NDArray[Any],
        target: NDArray[Any],
        weights: NDArray[Any],
        xp: Any,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Solve the weighted normal equations for all voxels.

        Columns are scaled to unit norm before solving, which keeps
        parameters of very different magnitudes numerically stable.

        Parameters
        ----------
        design : NDArray
            Design matrix, shape ``(n_params, n_obs, n_voxels)``.
        target : NDArray
            Observed data minus the model offset, shape ``(n_obs, n_voxels)``.
        weights : NDArray
            Weights, shape ``(n_obs, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        solution : NDArray
            Parameters, shape ``(n_params, n_voxels)``.
        ok : NDArray
            False where the system is singular, shape ``(n_voxels,)``.
        scale : NDArray
            Weighted column norms, shape ``(n_params, n_voxels)``.
        """
        n_params = design.shape[0]
        normal = xp.einsum("ptn,tn,qtn->pqn", design, weights, design)
        rhs = xp.einsum("ptn,tn,tn->pn", design, weights, target)

        diag_idx = xp.arange(n_params)
        scale = xp.sqrt(normal[diag_idx, diag_idx, :])
        ok = xp.all(scale > 0, axis=0)
        scale = xp.where(scale > 0, scale, 1.0)
        normal = normal / (scale[:, None, :] * scale[None, :, :])
        rhs = rhs / scale

        # With unit diagonal the determinant lies in [0, 1]; near 0 means the
        # columns are (numerically) linearly dependent.
        det = xp.linalg.det(normal.transpose((2, 0, 1)))
        ok = ok & (det > 100 * xp.finfo(design.dtype).eps)

        solution = self._batch_solve(normal, rhs, ~ok, xp) / scale
        ok = ok & xp.all(xp.isfinite(solution), axis=0)

        return solution, ok, scale
