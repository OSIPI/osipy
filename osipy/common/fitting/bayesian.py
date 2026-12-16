"""Bayesian model fitting for osipy.

This module provides Bayesian inference for model fitting with
uncertainty estimation via maximum a posteriori (MAP) estimation.

GPU/CPU agnostic using the xp array module pattern.
NO scipy dependency: uses custom bounded optimization implementation.
"""

import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.backend.array_module import get_array_module, to_gpu, to_numpy
from osipy.common.backend.config import get_backend, use_gpu
from osipy.common.config import MethodConfig
from osipy.common.fitting.base import BaseFitter
from osipy.common.fitting.least_squares import (
    _bound_arrays,
    levenberg_marquardt_loop,
    numerical_jacobian,
)
from osipy.common.fitting.registry import FITTERS
from osipy.common.models.fittable import _move_to_device
from osipy.common.parameter_map import ParameterMap

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from osipy.common.models.fittable import FittableModel

logger = logging.getLogger(__name__)


class BayesianFitterConfig(MethodConfig):
    """Configuration of the Bayesian MAP fitter (``"bayesian"``)."""

    method: Literal["bayesian"] = "bayesian"
    n_samples: int = Field(
        default=100, gt=0, description="Maximum number of MAP iterations."
    )
    noise_std: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Assumed noise standard deviation. If null, it is estimated from the data."
        ),
    )
    compute_uncertainty: bool = Field(
        default=False,
        description=(
            "If true, add a '{param}_std' map for each parameter, from a "
            "Laplace approximation at the MAP estimate."
        ),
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


@FITTERS.register("bayesian", config=BayesianFitterConfig)
class BayesianFitter(BaseFitter):
    """Bayesian fitter with uncertainty estimation.

    Uses maximum a posteriori (MAP) estimation with Laplace
    approximation for posterior uncertainty estimation.

    GPU/CPU is automatic via ``xp = get_array_module()``.

    Parameters
    ----------
    n_samples : int
        Maximum number of MAP iterations.
    prior_std : NDArray
        Per-parameter standard deviations for Gaussian priors,
        shape ``(n_params,)``.
    noise_std : float | None
        Assumed noise standard deviation. If None, estimated from data.
    chunk_size : int | None
        Number of voxels per processing chunk.
    compute_uncertainty : bool
        If True, add ``{param}_std`` ParameterMap objects to the
        ``fit_image()`` result via Laplace approximation at the MAP
        estimate.
    tolerance : float
        Convergence tolerance. A voxel converges when the relative cost
        change of the last accepted step and the relative cost reduction that
        a Gauss-Newton step predicts are both below this value.
    r2_threshold : float
        Minimum R-squared value for a valid fit.
    """

    fitting_method_name = "bayesian"
    name = "Bayesian MAP"
    reference = "No literature reference"

    def __init__(
        self,
        n_samples: int = 100,
        prior_std: "NDArray[np.floating[Any]] | None" = None,
        noise_std: float | None = None,
        chunk_size: int | None = None,
        compute_uncertainty: bool = False,
        tolerance: float = 1e-6,
        r2_threshold: float = 0.5,
    ) -> None:
        self.n_samples = n_samples
        self.tolerance = tolerance
        if prior_std is None:
            prior_std = np.ones(1)
        self.prior_std = np.atleast_1d(np.asarray(prior_std, dtype=np.float64))
        self.noise_std = noise_std
        self.chunk_size = (
            chunk_size if chunk_size is not None else get_backend().default_batch_size
        )
        self.r2_threshold = r2_threshold
        self.compute_uncertainty = compute_uncertainty

    # ------------------------------------------------------------------
    # Batch fitting (MAP via damped LM with prior)
    # ------------------------------------------------------------------

    def fit_batch(
        self,
        model: "FittableModel",
        observed_batch: "NDArray[np.floating[Any]]",
        bounds_override: dict[str, tuple[float, float]] | None = None,
        initial_params: "NDArray[np.floating[Any]] | None" = None,
    ) -> tuple["NDArray[Any]", "NDArray[Any]", "NDArray[Any]"]:
        """Fit a batch of voxels using vectorized MAP estimation.

        Runs the loop of the LM fitter (``levenberg_marquardt_loop``) with a
        prior penalty in the cost function.

        Parameters
        ----------
        model : FittableModel
            Model with independent variables bound.
        observed_batch : NDArray
            Observed data, shape ``(n_observations, n_voxels)``.
        bounds_override : dict, optional
            Per-parameter bound overrides.
        initial_params : NDArray, optional
            Initial parameter values, shape ``(n_params, n_voxels)``.
            If provided, used instead of ``model.get_initial_guess_batch()``.
            It is also the prior mean.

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
        n_params = len(model.parameters)
        bounds = self._merge_bounds(model.get_bounds(), bounds_override)
        lower_bounds, upper_bounds = _bound_arrays(
            model.parameters, bounds, observed_batch.dtype, xp
        )

        # Initial guess (also the prior mean)
        if initial_params is not None:
            params = xp.asarray(initial_params)
        else:
            params = model.get_initial_guess_batch(observed_batch, xp)
        prior_mean = params.copy()
        params = xp.clip(params, lower_bounds, upper_bounds)

        noise_std = self._noise_std(observed_batch, xp)
        prior_std = self._prior_std(n_params, observed_batch.dtype, xp)
        # Per-parameter prior weights: (n_params, 1) for broadcasting
        prior_weights = (noise_std / prior_std.reshape(n_params, 1)) ** 2

        return levenberg_marquardt_loop(
            model,
            observed_batch,
            params,
            (lower_bounds, upper_bounds),
            self.n_samples,
            self.tolerance,
            xp,
            prior=(prior_weights, prior_mean),
        )

    # ------------------------------------------------------------------
    # Image-level fitting with optional uncertainty maps
    # ------------------------------------------------------------------

    def fit_image(
        self,
        model: "FittableModel",
        data: "NDArray[np.floating[Any]]",
        mask: "NDArray[np.bool_] | None" = None,
        bounds_override: (dict[str, tuple[float, float]] | None) = None,
        progress_callback: "Callable[[float], None] | None" = None,
    ) -> dict[str, Any]:
        """Fit model to image with optional uncertainty maps.

        Calls ``super().fit_image()`` for MAP fitting, then adds
        ``{param}_std`` ParameterMap objects via Laplace approximation
        when ``compute_uncertainty`` is True.

        Parameters
        ----------
        model : FittableModel
            Model with independent variables bound.
        data : NDArray
            Image data, shape ``(x, y, z, n_observations)``.
        mask : NDArray[np.bool_] | None
            Boolean mask of voxels to fit.
        bounds_override : dict, optional
            Per-parameter bound overrides.
        progress_callback : Callable, optional
            Progress callback.

        Returns
        -------
        dict[str, ParameterMap]
            Parameter maps, plus ``{param}_std`` maps if uncertainty
            estimation is enabled.
        """
        param_maps = super().fit_image(
            model, data, mask, bounds_override, progress_callback
        )

        if self.compute_uncertainty:
            self._compute_uncertainty_maps(model, data, mask, param_maps)

        return param_maps

    def _compute_uncertainty_maps(
        self,
        model: "FittableModel",
        data: "NDArray[np.floating[Any]]",
        mask: "NDArray[np.bool_] | None",
        param_maps: dict[str, Any],
    ) -> None:
        """Add per-parameter std maps via Laplace approximation.

        Computes H = J^T J + prior_weight * I at the MAP estimate,
        inverts per-voxel, and extracts sqrt(diag) for each parameter.
        Results are added in-place as ``{name}_std`` ParameterMap
        entries.
        """
        nx, ny, nz, _nt = data.shape

        if mask is None:
            mask = np.ones((nx, ny, nz), dtype=bool)

        voxel_indices = np.argwhere(to_numpy(mask))
        n_voxels = len(voxel_indices)

        if n_voxels == 0:
            return

        param_names = model.parameters
        n_params = len(param_names)
        param_units = model.parameter_units

        # Extract fitted parameter values at masked voxels
        fitted = np.zeros((n_params, n_voxels), dtype=np.float64)
        for i, name in enumerate(param_names):
            vol = param_maps[name].values
            fitted[i, :] = vol[
                voxel_indices[:, 0],
                voxel_indices[:, 1],
                voxel_indices[:, 2],
            ]

        on_gpu = use_gpu()
        fitted_dev = to_gpu(fitted) if on_gpu else fitted
        xp = get_array_module(fitted_dev)
        _move_to_device(model, xp)

        # Prior weights as in fit_batch, with the noise of all masked voxels
        observed_masked = data[mask].T  # (nt, n_voxels)
        if on_gpu:
            observed_masked = to_gpu(observed_masked)
        noise_std = self._noise_std(observed_masked, xp)
        prior_std_arr = self._prior_std(n_params, fitted_dev.dtype, xp)

        # Compute uncertainty in chunks
        std_values = np.zeros((n_params, n_voxels), dtype=np.float64)

        chunk_size = self.chunk_size
        for start in range(0, n_voxels, chunk_size):
            end = min(start + chunk_size, n_voxels)
            params_chunk = fitted_dev[:, start:end]

            pred = model.predict_array_batch(params_chunk, xp)

            jacobian = model.compute_jacobian_batch(params_chunk, pred, xp)
            if jacobian is None:
                jacobian = numerical_jacobian(model, params_chunk, pred, xp)

            # H = J^T J + diag(prior_weights)
            # jacobian: (n_params, n_obs, n_chunk)
            jtj = xp.einsum("ptn,qtn->pqn", jacobian, jacobian)
            for p in range(n_params):
                pw = (noise_std / float(to_numpy(prior_std_arr[p]))) ** 2
                jtj[p, p, :] += pw

            # (n_chunk, n_params, n_params) for batched inv
            h_batch = xp.transpose(jtj, (2, 0, 1))

            try:
                h_inv = xp.linalg.inv(h_batch)
            except Exception:
                jitter = 1e-6 * xp.eye(n_params, dtype=h_batch.dtype)
                h_inv = xp.linalg.inv(h_batch + jitter[xp.newaxis, :, :])

            for p in range(n_params):
                diag_vals = xp.maximum(h_inv[:, p, p], 0.0)
                std_values[p, start:end] = to_numpy(xp.sqrt(diag_vals))

        # Create _std ParameterMap objects
        quality_mask_vol = param_maps[param_names[0]].quality_mask
        affine = param_maps[param_names[0]].affine

        for i, name in enumerate(param_names):
            std_vol = np.zeros((nx, ny, nz), dtype=np.float64)
            std_vol[
                voxel_indices[:, 0],
                voxel_indices[:, 1],
                voxel_indices[:, 2],
            ] = std_values[i, :]

            std_name = f"{name}_std"
            param_maps[std_name] = ParameterMap(
                name=std_name,
                symbol=f"std({name})",
                values=std_vol,
                affine=affine,
                units=param_units.get(name, ""),
                quality_mask=quality_mask_vol.copy(),
                model_name=model.name,
                fitting_method=self.fitting_method_name,
                literature_reference=model.reference,
            )

    def _noise_std(self, observed: "NDArray[Any]", xp: Any) -> float:
        """Return the noise standard deviation of the cost function.

        If ``noise_std`` is None, the estimate is the mean over voxels of the
        standard deviation of the first ``min(5, n_obs // 4)`` observations
        (the baseline). If that is below 1e-10, the estimate is 1% of the
        largest absolute observed value.
        """
        if self.noise_std is not None:
            return self.noise_std
        n_baseline = min(5, observed.shape[0] // 4)
        baseline_std = xp.std(observed[:n_baseline, :], axis=0)
        noise_std = float(to_numpy(xp.mean(baseline_std)))
        if noise_std < 1e-10:
            noise_std = 0.01 * float(to_numpy(xp.max(xp.abs(observed))))
        return noise_std

    def _prior_std(self, n_params: int, dtype: Any, xp: Any) -> "NDArray[Any]":
        """Return ``prior_std`` with one value for each parameter.

        A single value applies to all parameters.
        """
        prior_std = xp.asarray(self.prior_std, dtype=dtype)
        if prior_std.shape[0] == 1 and n_params > 1:
            prior_std = xp.broadcast_to(prior_std, (n_params,))
        return prior_std
