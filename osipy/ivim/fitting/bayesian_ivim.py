"""Two-stage Bayesian IVIM fitting with empirical priors.

Implements the Barbieri et al. (MRM 2016) approach:
1. Stage 1: Least-squares fit on all voxels
2. Build empirical per-parameter priors from the population of Stage 1 fits
3. Stage 2: MAP fitting with empirical priors and per-voxel initial guesses

References
----------
.. [1] Barbieri S, Donati OF, Froehlich JM, Thoeny HC. Impact of the
       calculation algorithm on biexponential fitting of diffusion-weighted
       MRI in upper abdominal organs. Magn Reson Med 2016;75(5):2175-2184.
       doi:10.1002/mrm.25765
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field, field_validator

from osipy.common.backend.array_module import get_array_module, to_gpu, to_numpy
from osipy.common.backend.config import (
    get_gpu_batch_size,
    use_gpu,
    working_dtype,
)
from osipy.common.checks import check_in_validator, check_positive
from osipy.common.config import MethodConfig
from osipy.common.fitting import DEFAULT_FITTER, FITTERS
from osipy.common.fitting.batch import create_empty_maps, create_parameter_maps
from osipy.common.fitting.bayesian import BayesianFitter
from osipy.common.models.fittable import _move_to_device
from osipy.ivim.fitting.base import (
    BaseIVIMFittingMethod,
    ParameterBounds,
    ParameterGuess,
    SplitBThreshold,
    apply_ivim_quality_and_swap,
    checked_bounds,
    checked_initial_guess,
    prepare_fit_data,
)
from osipy.ivim.fitting.registry import IVIM_FITTING_METHODS
from osipy.ivim.models.base import check_b_threshold
from osipy.ivim.models.binding import BoundIVIMModel

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from osipy.common.models.fittable import FittableModel
    from osipy.common.parameter_map import ParameterMap
    from osipy.ivim.models.base import IVIMModel

logger = logging.getLogger(__name__)

# Parameters best modeled in log-space (lognormal distribution)
_LOG_SPACE_PARAMS = {"D", "D*"}

# Value of ``ParameterMap.fitting_method`` in the output maps.
_FITTING_METHOD_NAME = "two_stage_bayesian"


class BayesianFittingConfig(MethodConfig):
    """Configuration of the two-stage Bayesian IVIM fit (``"bayesian"``)."""

    method: Literal["bayesian"] = "bayesian"
    b_threshold: SplitBThreshold = 200.0
    bounds: ParameterBounds = None
    initial_guess: ParameterGuess = None
    prior_scale: float = Field(
        default=1.5, gt=0.0, description="scale of the empirical priors"
    )
    noise_std: float | None = Field(
        default=None,
        description="measurement noise std (estimated from data when omitted)",
        examples=[0.01],
    )
    compute_uncertainty: bool = Field(
        default=True, description="propagate posterior uncertainty"
    )
    fitter: MethodConfig = FITTERS.choice(
        default=DEFAULT_FITTER,
        description="fitter for the stage 1 fit + parameters",
    )

    @field_validator("prior_scale")
    @classmethod
    def validate_prior_scale(cls, v: float) -> float:
        """Validate that ``prior_scale`` is a finite number above 0."""
        return check_in_validator(check_positive, "prior_scale", v)

    @field_validator("noise_std")
    @classmethod
    def validate_noise_std(cls, v: float | None) -> float | None:
        """Validate that ``noise_std`` is None or a finite number above 0."""
        return check_in_validator(_checked_noise_std, v)


@IVIM_FITTING_METHODS.register("bayesian", config=BayesianFittingConfig)
class BayesianIVIMFitting(BaseIVIMFittingMethod):
    """Two-stage Bayesian IVIM fit with empirical priors (``"bayesian"``).

    Stage 1 runs a least-squares fit with ``fitter`` to obtain point
    estimates. Those estimates are used to build per-parameter empirical
    priors (mean + std). Stage 2 runs a Bayesian MAP fit that uses those
    priors as regularization and the stage 1 estimates as start values.

    The stage 2 fit uses the ``BayesianFitter`` with its default number of
    iterations and tolerance. These values are not options of this method.

    The parameter names in ``bounds`` and ``initial_guess`` are the
    parameter names of the signal model (``S0``, ``D``, ``D*``, ``f``).

    Parameters
    ----------
    b_threshold : float
        b-value in s/mm^2 that separates the two segments of the initial
        estimates for stage 1.
    bounds : Mapping[str, tuple[float, float]] | None
        Per-parameter bound overrides, ``{name: (lower, upper)}``. A
        parameter that is not named keeps the bounds of the signal model.
    initial_guess : Mapping[str, float] | None
        Per-parameter start values for stage 1. A parameter that is not
        named keeps its data-driven estimate.
    prior_scale : float
        Scale factor applied to empirical prior standard deviations.
        Larger values create weaker priors.
    noise_std : float | None
        Assumed noise standard deviation. If None, estimated from data.
    compute_uncertainty : bool
        If True, compute posterior uncertainty maps (``{param}_std``) via
        Laplace approximation after stage 2.
    fitter : str | MethodConfig
        Fitter for stage 1: a name in the ``FITTERS`` registry, or the
        config of a fitter with its options. The default is ``"lm"`` with its
        default options.

    Raises
    ------
    DataValidationError
        If ``b_threshold``, ``prior_scale`` or ``noise_std`` (when given) is
        not a finite number above 0, if a bound is not a pair of finite
        numbers with lower <= upper, if a start value is not a finite
        number, or if ``fitter`` does not select a registered fitter.
    TypeError
        If ``fitter`` is not a name or a ``MethodConfig``.

    References
    ----------
    .. [1] Barbieri S, Donati OF, Froehlich JM, Thoeny HC. Impact of the
           calculation algorithm on biexponential fitting of diffusion-weighted
           MRI in upper abdominal organs. Magn Reson Med 2016;75(5):2175-2184.
           doi:10.1002/mrm.25765
    """

    name = "bayesian"
    reference = (
        "Barbieri S, Donati OF, Froehlich JM, Thoeny HC. Impact of the "
        "calculation algorithm on biexponential fitting of diffusion-weighted "
        "MRI in upper abdominal organs. Magn Reson Med 2016;75(5):2175-2184. "
        "doi:10.1002/mrm.25765"
    )

    def __init__(
        self,
        b_threshold: float = 200.0,
        bounds: Mapping[str, tuple[float, float]] | None = None,
        initial_guess: Mapping[str, float] | None = None,
        prior_scale: float = 1.5,
        noise_std: float | None = None,
        compute_uncertainty: bool = True,
        fitter: str | MethodConfig = DEFAULT_FITTER,
    ) -> None:
        check_b_threshold(b_threshold)
        self.b_threshold = b_threshold
        self.bounds = checked_bounds(bounds)
        self.initial_guess = checked_initial_guess(initial_guess)
        self.prior_scale = check_positive("prior_scale", prior_scale)
        self.noise_std = _checked_noise_std(noise_std)
        self.compute_uncertainty = compute_uncertainty
        self.fitter = FITTERS.to_config(fitter, default=DEFAULT_FITTER)

    def fit(
        self,
        signal: NDArray[np.floating[Any]],
        b_values: NDArray[np.floating[Any]],
        model: IVIMModel,
        mask: NDArray[np.bool_] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, ParameterMap]:
        """Fit the signal model with the two-stage Bayesian approach.

        Parameters
        ----------
        signal : NDArray[np.floating]
            DWI signal, shape (x, y, z, n_b), (x, y, n_b) or
            (n_voxels, n_b).
        b_values : NDArray[np.floating]
            b-values in s/mm^2.
        model : IVIMModel
            Signal model to fit.
        mask : NDArray[np.bool_] | None
            Mask of the voxels to fit.
        progress_callback : Callable[[float], None] | None
            Progress callback (0.0 to 1.0).

        Returns
        -------
        dict[str, ParameterMap]
            One 3D map for each model parameter, and ``"r_squared"``. With
            ``compute_uncertainty``, also one ``{param}_std`` map for each
            parameter.
        """
        signal_4d, b_values, mask_3d = prepare_fit_data(signal, b_values, mask)

        bound_model = BoundIVIMModel(
            model,
            b_values,
            b_threshold=self.b_threshold,
            initial_guess=self.initial_guess,
        )

        param_maps = self._fit_two_stage(
            bound_model,
            signal_4d,
            mask_3d,
            bounds_override=self.bounds or None,
            progress_callback=progress_callback,
        )

        apply_ivim_quality_and_swap(param_maps)
        return param_maps

    def _fit_two_stage(
        self,
        model: FittableModel,
        data: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_],
        bounds_override: dict[str, tuple[float, float]] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        """Run stage 1, the empirical priors and stage 2 on a bound model.

        ``data`` has shape ``(x, y, z, n_observations)`` and ``mask`` has shape
        ``(x, y, z)``. The result is a dict of parameter maps.
        """
        nx, ny, nz, _nt = data.shape

        voxel_indices = np.argwhere(to_numpy(mask))
        n_voxels = len(voxel_indices)

        if n_voxels == 0:
            logger.warning("No voxels in mask to fit")
            return create_empty_maps(
                model, (nx, ny, nz), fitting_method=_FITTING_METHOD_NAME
            )

        # Determine device
        on_gpu = use_gpu()
        logger.info(
            "Two-stage Bayesian: fitting %d voxels (%s)",
            n_voxels,
            "GPU" if on_gpu else "CPU",
        )

        # Extract masked voxels: (nt, n_voxels)
        observed_masked = data[mask].T

        if on_gpu:
            observed_masked = to_gpu(observed_masked)

        xp = get_array_module(observed_masked)

        observed_masked = observed_masked.astype(working_dtype(xp))
        _move_to_device(model, xp)

        # Select chunk size
        if on_gpu:
            gpu_threads = get_gpu_batch_size()
            chunk_size = gpu_threads if gpu_threads > 0 else 10000
        else:
            chunk_size = 10000

        # ==================================================================
        # Stage 1: least-squares fit with the configured fitter
        # ==================================================================
        logger.info("Stage 1: least-squares fit")
        stage1_fitter = FITTERS.create(self.fitter)
        stage1_params, stage1_r2, stage1_converged = _fit_in_chunks(
            lambda batch, _voxels: stage1_fitter.fit_batch(
                model, batch, bounds_override
            ),
            observed_masked,
            len(model.parameters),
            chunk_size,
            progress_callback,
            progress_start=0.0,
            progress_span=0.4,
        )

        # ==================================================================
        # Stage 2: Empirical priors + Bayesian MAP
        # ==================================================================
        logger.info("Stage 2: Computing empirical priors")
        prior_stds = self._compute_empirical_priors(
            stage1_params,
            stage1_r2,
            stage1_converged,
            model.parameters,
            model.get_bounds(),
            xp,
        )
        logger.info(
            "Empirical prior stds: %s",
            dict(zip(model.parameters, to_numpy(prior_stds).tolist(), strict=False)),
        )

        bayesian_fitter = BayesianFitter(
            prior_std=to_numpy(prior_stds),
            noise_std=self.noise_std,
            compute_uncertainty=self.compute_uncertainty,
        )

        logger.info("Stage 2: Bayesian MAP fit")
        stage2_params, stage2_r2, stage2_converged = _fit_in_chunks(
            lambda batch, voxels: bayesian_fitter.fit_batch(
                model,
                batch,
                bounds_override,
                initial_params=stage1_params[:, voxels],
            ),
            observed_masked,
            len(model.parameters),
            chunk_size,
            progress_callback,
            progress_start=0.4,
            progress_span=0.55,
        )

        # ==================================================================
        # Assemble parameter maps
        # ==================================================================
        fitted_np = to_numpy(stage2_params)
        r2_np = to_numpy(stage2_r2)
        converged_np = to_numpy(stage2_converged)

        param_maps = create_parameter_maps(
            model,
            fitted_np,
            r2_np,
            converged_np,
            voxel_indices,
            (nx, ny, nz),
            fitting_method=_FITTING_METHOD_NAME,
        )

        if progress_callback is not None:
            progress_callback(0.95)

        # Optional uncertainty maps. BayesianFitter.fit_image would refit, so
        # the uncertainty step of the fitter runs on the stage 2 maps.
        if bayesian_fitter.compute_uncertainty:
            bayesian_fitter._compute_uncertainty_maps(model, data, mask, param_maps)

        if progress_callback is not None:
            progress_callback(1.0)

        return param_maps

    def _compute_empirical_priors(
        self,
        params: NDArray[np.floating[Any]],
        r2: NDArray[np.floating[Any]],
        converged: NDArray[np.bool_],
        param_names: list[str],
        bounds: dict[str, tuple[float, float]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Compute empirical per-parameter prior standard deviations.

        For D and D*: uses log-space statistics (lognormal approx).
        For f and S0: uses direct statistics.
        Falls back to bounds-based priors when fewer than 10 valid voxels.

        ``params``, ``r2`` and ``converged`` are the stage 1 results; ``params``
        has shape ``(n_params, n_voxels)``. The result has shape ``(n_params,)``.
        """
        n_params = len(param_names)

        # Valid voxels: converged and reasonable R²
        valid = converged & (r2 >= 0.3)
        n_valid = int(to_numpy(xp.sum(valid)))

        prior_stds = xp.zeros(n_params, dtype=params.dtype)

        if n_valid < 10:
            # Fallback: use bounds range / 4
            logger.warning(
                "Only %d valid Stage 1 voxels; using bounds-based priors",
                n_valid,
            )
            for i, name in enumerate(param_names):
                if name in bounds:
                    lo, hi = bounds[name]
                    prior_stds[i] = (hi - lo) / 4.0
                else:
                    prior_stds[i] = 1.0
            fallback: NDArray[np.floating[Any]] = xp.maximum(
                prior_stds * self.prior_scale, 1e-10
            )
            return fallback

        for i, name in enumerate(param_names):
            values = params[i, valid]

            if name in _LOG_SPACE_PARAMS:
                # Lognormal: compute std in log-space
                safe_vals = xp.maximum(values, 1e-10)
                log_vals = xp.log(safe_vals)
                std = float(to_numpy(xp.std(log_vals)))
                # Convert back: for lognormal, the "spread" in
                # original space is roughly mean * log_std
                mean_val = float(to_numpy(xp.mean(safe_vals)))
                prior_stds[i] = max(mean_val * std, 1e-10)
            else:
                # Direct statistics
                std = float(to_numpy(xp.std(values)))
                prior_stds[i] = max(std, 1e-10)

        scaled: NDArray[np.floating[Any]] = xp.maximum(
            prior_stds * self.prior_scale, 1e-10
        )
        return scaled


def _fit_in_chunks(
    fit_batch: Callable[
        [NDArray[np.floating[Any]], slice],
        tuple[NDArray[Any], NDArray[Any], NDArray[Any]],
    ],
    observed: NDArray[np.floating[Any]],
    n_params: int,
    chunk_size: int,
    progress_callback: Callable[[float], None] | None,
    *,
    progress_start: float,
    progress_span: float,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Run ``fit_batch`` on chunks of ``chunk_size`` voxels and join the results.

    ``fit_batch`` gets the observed curves of the chunk, shape
    ``(n_observations, n_chunk)``, and the slice of the chunk in the voxel
    axis. It returns the parameters, R-squared and convergence flags of
    ``BaseFitter.fit_batch``. ``observed`` has shape
    ``(n_observations, n_voxels)``, in the working dtype. ``n_params`` is the
    number of free parameters.

    After each chunk, ``progress_callback`` gets ``progress_start`` plus the
    done fraction of ``progress_span``.

    The results have shapes ``(n_params, n_voxels)``, ``(n_voxels,)`` and
    ``(n_voxels,)``.
    """
    xp = get_array_module(observed)
    n_voxels = observed.shape[1]
    params = xp.zeros((n_params, n_voxels), dtype=observed.dtype)
    r2 = xp.zeros(n_voxels, dtype=observed.dtype)
    converged = xp.zeros(n_voxels, dtype=bool)

    total_chunks = (n_voxels + chunk_size - 1) // chunk_size
    for chunk_idx, start in enumerate(range(0, n_voxels, chunk_size)):
        voxels = slice(start, min(start + chunk_size, n_voxels))
        params[:, voxels], r2[voxels], converged[voxels] = fit_batch(
            observed[:, voxels], voxels
        )
        if progress_callback is not None:
            progress_callback(
                progress_start + progress_span * (chunk_idx + 1) / total_chunks
            )
    return params, r2, converged


def _checked_noise_std(noise_std: object) -> float | None:
    """Return ``noise_std`` as a float, or None.

    Raises ``DataValidationError`` if ``noise_std`` is not None and not a finite
    number above 0.
    """
    return None if noise_std is None else check_positive("noise_std", noise_std)


__all__ = ["BayesianFittingConfig", "BayesianIVIMFitting"]
