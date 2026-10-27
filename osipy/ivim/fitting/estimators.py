"""IVIM parameter estimation algorithms.

This module implements the fitting methods ``"segmented"`` and ``"full"``
for IVIM parameters, and ``fit_ivim``, which builds a signal model and a
fitting method from their registries.

Output parameter maps:

- D: diffusion coefficient in mm^2/s
- D*: pseudo-diffusion coefficient in mm^2/s
- f: perfusion fraction, dimensionless

GPU/CPU agnostic using the xp array module pattern.
The fit uses a fitter from the ``FITTERS`` registry and the ``BoundIVIMModel``
binding.

References
----------
.. [1] Federau C et al. (2012). Quantitative measurement of brain perfusion
   with intravoxel incoherent motion MR imaging. Radiology 265(3):874-881.
.. [2] Lemke A et al. (2011). Toward an optimal distribution of b values for
   intravoxel incoherent motion imaging. Magn Reson Imaging 29(6):766-776.
"""

from __future__ import annotations

import logging
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, override

import numpy as np

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.backend.config import use_gpu
from osipy.common.config import MethodConfig
from osipy.common.exceptions import FittingError
from osipy.common.fitting import FITTERS, LMFitterConfig, fitting_statistics
from osipy.common.parameter_map import ParameterMap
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
from osipy.ivim.fitting.registry import (
    IVIM_FITTING_METHODS,
)
from osipy.ivim.models.base import check_b_threshold
from osipy.ivim.models.biexponential import IVIMSimplifiedModel
from osipy.ivim.models.binding import BoundIVIMModel
from osipy.ivim.models.registry import IVIM_MODELS
import numpy as np
import statsmodels.api as sm
import scipy

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from osipy.ivim.models.base import IVIMModel

logger = logging.getLogger(__name__)


# Default fitter of this module: ``lm`` with 500 iterations.
_DEFAULT_FITTER: MethodConfig = LMFitterConfig(max_iterations=500)


def _zero_map(name: str, units: str, like: ParameterMap) -> ParameterMap:
    """Return a map of zeros with the geometry and quality mask of ``like``."""
    return ParameterMap(
        name=name,
        symbol=name,
        units=units,
        values=np.zeros_like(like.values),
        affine=like.affine,
        quality_mask=like.quality_mask,
    )

class SegmentedFittingConfig(MethodConfig):
    """Configuration of the segmented IVIM fit (``"segmented"``)."""

    method: Literal["segmented"] = "segmented"
    b_threshold: SplitBThreshold = 200.0
    bounds: ParameterBounds = None
    initial_guess: ParameterGuess = None
    fitter: MethodConfig = FITTERS.choice(
        default=_DEFAULT_FITTER,
        description="fitter for the signal model + parameters",
    )


class FullFittingConfig(MethodConfig):
    """Configuration of the full IVIM fit (``"full"``).

    The method uses all b-values for the initial estimates. It thus has no
    ``b_threshold`` option.
    """

    method: Literal["full"] = "full"
    bounds: ParameterBounds = None
    initial_guess: ParameterGuess = None
    fitter: MethodConfig = FITTERS.choice(
        default=_DEFAULT_FITTER,
        description="fitter for the signal model + parameters",
    )


@dataclass
class IVIMFitResult:
    """Result of IVIM fitting.

    Attributes
    ----------
    d_map : ParameterMap
        Diffusion coefficient (D) map in mm^2/s.
    d_star_map : ParameterMap
        Pseudo-diffusion coefficient (D*) map in mm^2/s.
    f_map : ParameterMap
        Perfusion fraction (f) map, dimensionless.
    s0_map : ParameterMap
        S0 (b=0 signal) map in arbitrary units.
    quality_mask : NDArray[np.bool_]
        Mask of successfully fitted voxels.
    r_squared : NDArray[np.floating] | None
        Goodness of fit (R^2) map.
    fitting_stats : dict[str, Any]
        Fitting statistics.
    """

    d_map: ParameterMap
    d_star_map: ParameterMap
    f_map: ParameterMap
    s0_map: ParameterMap
    quality_mask: NDArray[np.bool_]
    r_squared: NDArray[np.floating[Any]] | None = None
    fitting_stats: dict[str, Any] = field(default_factory=dict)


@IVIM_FITTING_METHODS.register("segmented", config=SegmentedFittingConfig)
class SegmentedIVIMFitting(BaseIVIMFittingMethod):
    """IVIM fit with segmented initial estimates (``"segmented"``).

    The method computes the initial estimates in two segments: a log-linear
    fit of the b-values at or above ``b_threshold`` gives D and f, and the
    b-values below ``b_threshold`` give D*. A fitter then fits all
    parameters of the signal model to all b-values.

    Known limitation: the method does not do a two-step fit that holds D
    constant in the second step. ``b_threshold`` changes only the initial
    estimates. The method ``"full"`` does the same fit from different
    initial estimates.

    The parameter names in ``bounds`` and ``initial_guess`` are the
    parameter names of the signal model (``S0``, ``D``, ``D*``, ``f``).

    Parameters
    ----------
    b_threshold : float
        b-value in s/mm^2 that separates the two segments of the initial
        estimates.
    bounds : Mapping[str, tuple[float, float]] | None
        Per-parameter bound overrides, ``{name: (lower, upper)}``. A
        parameter that is not named keeps the bounds of the signal model.
    initial_guess : Mapping[str, float] | None
        Per-parameter start values. A parameter that is not named keeps
        its data-driven estimate.
    fitter : str | MethodConfig
        Fitter for the fit: a name in the ``FITTERS`` registry, or the
        config of a fitter with its options. The default is ``"lm"`` with
        ``max_iterations=500``.

    Raises
    ------
    DataValidationError
        If ``b_threshold`` is not a finite number above 0, if a bound is not
        a pair of finite numbers with lower <= upper, if a start value is
        not a finite number, or if ``fitter`` does not select a registered
        fitter.
    TypeError
        If ``fitter`` is not a name or a ``MethodConfig``.
    """

    name = "segmented"
    reference = "No literature reference"

    def __init__(
        self,
        b_threshold: float = 200.0,
        bounds: Mapping[str, tuple[float, float]] | None = None,
        initial_guess: Mapping[str, float] | None = None,
        fitter: str | MethodConfig = _DEFAULT_FITTER,
    ) -> None:
        check_b_threshold(b_threshold)
        self.b_threshold = b_threshold
        self.bounds = checked_bounds(bounds)
        self.initial_guess = checked_initial_guess(initial_guess)
        self.fitter = FITTERS.to_config(fitter, default=_DEFAULT_FITTER)

    @override
    def fit(
        self,
        signal: NDArray[np.floating[Any]],
        b_values: NDArray[np.floating[Any]],
        model: IVIMModel,
        mask: NDArray[np.bool_] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, ParameterMap]:
        return _fit_joint(
            signal,
            b_values,
            model,
            mask,
            b_threshold=self.b_threshold,
            bounds=self.bounds,
            initial_guess=self.initial_guess,
            fitter=self.fitter,
            progress_callback=progress_callback,
        )


@IVIM_FITTING_METHODS.register("full", config=FullFittingConfig)
class FullIVIMFitting(BaseIVIMFittingMethod):
    """IVIM fit of all b-values without segmentation (``"full"``).

    The method computes the initial estimates of D and f from a log-linear
    fit of all b-values, and sets the initial D* to 10 times D. A fitter
    then fits all parameters of the signal model to all b-values.

    Known limitation: with the simplified signal model, the method replaces
    the cutoff of the model (``b_threshold``) with 0. The model option
    ``b_threshold`` thus has no effect with this method.

    The parameter names in ``bounds`` and ``initial_guess`` are the
    parameter names of the signal model (``S0``, ``D``, ``D*``, ``f``).

    Parameters
    ----------
    bounds : Mapping[str, tuple[float, float]] | None
        Per-parameter bound overrides, ``{name: (lower, upper)}``. A
        parameter that is not named keeps the bounds of the signal model.
    initial_guess : Mapping[str, float] | None
        Per-parameter start values. A parameter that is not named keeps
        its data-driven estimate.
    fitter : str | MethodConfig
        Fitter for the fit: a name in the ``FITTERS`` registry, or the
        config of a fitter with its options. The default is ``"lm"`` with
        ``max_iterations=500``.

    Raises
    ------
    DataValidationError
        If a bound is not a pair of finite numbers with lower <= upper, if
        a start value is not a finite number, or if ``fitter`` does not
        select a registered fitter.
    TypeError
        If ``fitter`` is not a name or a ``MethodConfig``.
    """

    name = "full"
    reference = "No literature reference"

    def __init__(
        self,
        bounds: Mapping[str, tuple[float, float]] | None = None,
        initial_guess: Mapping[str, float] | None = None,
        fitter: str | MethodConfig = _DEFAULT_FITTER,
    ) -> None:
        self.bounds = checked_bounds(bounds)
        self.initial_guess = checked_initial_guess(initial_guess)
        self.fitter = FITTERS.to_config(fitter, default=_DEFAULT_FITTER)

    @override
    def fit(
        self,
        signal: NDArray[np.floating[Any]],
        b_values: NDArray[np.floating[Any]],
        model: IVIMModel,
        mask: NDArray[np.bool_] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, ParameterMap]:
        # Known limitation: the simplified signal model gets a cutoff of 0
        # here. The configured cutoff of the model (``b_threshold``) is not
        # used with this method.
        if isinstance(model, IVIMSimplifiedModel):
            model = copy(model)
            model.b_threshold = 0

        return _fit_joint(
            signal,
            b_values,
            model,
            mask,
            b_threshold=0,
            bounds=self.bounds,
            initial_guess=self.initial_guess,
            fitter=self.fitter,
            progress_callback=progress_callback,
        )


def fit_ivim(
    signal: NDArray[np.floating[Any]],
    b_values: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_] | None = None,
    model: str | MethodConfig = "biexponential",
    fitting: str | MethodConfig = "segmented",
    progress_callback: Callable[[float], None] | None = None,
) -> IVIMFitResult:
    """Fit an IVIM signal model to DWI data.

    Builds the signal model through the ``IVIM_MODELS`` registry and the
    fitting method through the ``IVIM_FITTING_METHODS`` registry, and calls
    the ``fit()`` method of the fitting method.

    Parameters
    ----------
    signal : NDArray[np.floating]
        DWI signal data, shape (..., n_b_values).
        Last dimension corresponds to b-values.
    b_values : NDArray[np.floating]
        b-values in s/mm^2.
    mask : NDArray[np.bool_] | None
        Brain/tissue mask. If None, all voxels are fitted.
    model : str | MethodConfig
        Signal model: a name in the ``IVIM_MODELS`` registry
        (``"biexponential"``, ``"simplified"``, or a name added with
        ``IVIM_MODELS.register()``), or the config of a model with its
        options. A name selects the default options.
    fitting : str | MethodConfig
        Fitting method: a name in the ``IVIM_FITTING_METHODS`` registry
        (``"segmented"``, ``"full"``, ``"bayesian"``, or a name added with
        ``IVIM_FITTING_METHODS.register()``), or the config of a method with
        its options. A name selects the default options.
    progress_callback : Callable[[float], None] | None
        Progress callback function.

    Returns
    -------
    IVIMFitResult
        Fitted parameter maps.

    Raises
    ------
    DataValidationError
        If ``model`` or ``fitting`` does not select a registered component,
        or if ``bounds`` or ``initial_guess`` of the fitting method names a
        parameter that the model does not have.
    TypeError
        If ``model`` or ``fitting`` is not a name or a ``MethodConfig``.
    FittingError
        If the last axis of ``signal`` and ``b_values`` have different
        lengths, or if there are fewer than 4 b-values.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.common.fitting import LMFitterConfig
    >>> from osipy.ivim import SegmentedFittingConfig, fit_ivim
    >>> signal = np.random.rand(8, 8, 2, 8) * 1000
    >>> b_values = np.array([0, 10, 20, 50, 100, 200, 400, 800])
    >>> result = fit_ivim(signal, b_values)
    >>> result = fit_ivim(
    ...     signal,
    ...     b_values,
    ...     model="simplified",
    ...     fitting=SegmentedFittingConfig(
    ...         b_threshold=150.0, fitter=LMFitterConfig(max_iterations=200)
    ...     ),
    ... )
    """
    signal_model = IVIM_MODELS.create(model)
    method = IVIM_FITTING_METHODS.create(fitting)
    method.check_model(signal_model)

    if signal.shape[-1] != len(b_values):
        msg = (
            f"Signal last dimension ({signal.shape[-1]}) "
            f"!= number of b-values ({len(b_values)})"
        )
        raise FittingError(msg)

    # The limit is the number of parameters of the bi-exponential model. It
    # applies to each model.
    if len(b_values) < 4:
        msg = f"IVIM fitting requires at least 4 b-values, got {len(b_values)}"
        raise FittingError(msg)

    xp = get_array_module(signal)

    spatial_shape = signal.shape[:-1]

    if mask is None:
        mask = xp.ones(spatial_shape, dtype=bool)

    logger.debug(
        "Fitting %d voxels using %s (vectorized)",
        int(to_numpy(xp.sum(mask))),
        "GPU" if use_gpu() else "CPU",
    )

    param_maps = method.fit(signal, b_values, signal_model, mask, progress_callback)

    # Extract named maps (fitter.fit_image already created ParameterMaps).
    # A model without D* (the simplified model) or without S0 gets a map of
    # zeros.
    d_map = param_maps["D"]
    f_map = param_maps["f"]
    d_star_map = param_maps.get("D*") or _zero_map("D*", "mm^2/s", d_map)
    s0_map = param_maps.get("S0") or _zero_map("S0", "a.u.", d_map)

    quality_mask = d_map.quality_mask if d_map.quality_mask is not None else mask
    r_squared = param_maps.get("r_squared")
    r_squared_values = r_squared.values if r_squared is not None else None

    fitting_stats = fitting_statistics(
        {"D": d_map.values, "D*": d_star_map.values, "f": f_map.values},
        quality_mask,
        statistics=("mean", "std", "median"),
    )

    return IVIMFitResult(
        d_map=d_map,
        d_star_map=d_star_map,
        f_map=f_map,
        s0_map=s0_map,
        quality_mask=quality_mask,
        r_squared=r_squared_values,
        fitting_stats=fitting_stats,
    )


def _fit_joint(
    signal: NDArray[np.floating[Any]],
    b_values: NDArray[np.floating[Any]],
    model: IVIMModel,
    mask: NDArray[np.bool_] | None,
    *,
    b_threshold: float,
    bounds: dict[str, tuple[float, float]] | None,
    initial_guess: dict[str, float] | None,
    fitter: MethodConfig,
    progress_callback: Callable[[float], None] | None,
) -> dict[str, ParameterMap]:
    """Fit all parameters of the signal model jointly with one fitter.

    Creates a ``BoundIVIMModel`` with analytical Jacobian and delegates to
    the fitter for the optimization. Returns the ParameterMaps from
    ``fitter.fit_image()`` (D, D*, f, S0, r_squared), with the IVIM
    post-processing (D*/D swap, domain quality mask) applied.

    ``signal`` has shape (..., n_b_values) and ``b_values`` is in s/mm^2.
    ``b_threshold`` is the b-value (s/mm^2) that splits the data for the
    initial estimates.
    """
    signal_4d, b_values, mask_3d = prepare_fit_data(signal, b_values, mask)

    # Create BoundIVIMModel with analytical Jacobian, seeding any
    # user-supplied initial guesses.
    bound_model = BoundIVIMModel(
        model,
        b_values,
        b_threshold=b_threshold,
        initial_guess=initial_guess,
    )

    # Use shared fitter — returns dict[str, ParameterMap]
    fitter = fitter or LevenbergMarquardtFitter(
        max_iterations=params.max_iterations, tolerance=params.tolerance
    )
    param_maps = fitter.fit_image(
        model=bound_model,
        data=signal_4d,
        mask=mask_3d,
        bounds_override=params.bounds,
        progress_callback=progress_callback,
    )

    # Apply IVIM-specific post-processing (quality mask + D*/D swap)
    _apply_ivim_quality_and_swap(param_maps)

    return param_maps


def _apply_ivim_quality_and_swap(param_maps: dict[str, ParameterMap]) -> None:
    """Apply IVIM domain constraints and D*/D swap in-place.

    Refines the fitter's quality mask with physiological bounds and
    ensures D* > D by swapping values where needed.

    Parameters
    ----------
    param_maps : dict[str, ParameterMap]
        Parameter maps to modify in-place.
    """
    d_map = param_maps["D"]
    d_vals = d_map.values
    xp = get_array_module(d_vals)

    fitter_qmask = (
        d_map.quality_mask
        if d_map.quality_mask is not None
        else xp.ones_like(d_vals, dtype=bool)
    )

    f_vals = param_maps["f"].values

    if "D*" in param_maps:
        ds_vals = param_maps["D*"].values

        # Domain quality mask
        quality = (
            fitter_qmask
            & (d_vals > 0)
            & (d_vals < 5e-3)
            & (ds_vals > d_vals)
            & (ds_vals < 100e-3)
            & (f_vals >= 0)
            & (f_vals <= 0.7)
        )

        # Ensure D* > D (swap if needed)
        swap = d_vals > ds_vals
        d_swapped = xp.where(swap, ds_vals, d_vals)
        ds_swapped = xp.where(swap, d_vals, ds_vals)

        # Update values in-place via array views
        d_map.values[...] = d_swapped
        param_maps["D*"].values[...] = ds_swapped
    else:
        quality = (
            fitter_qmask
            & (d_vals > 0)
            & (d_vals < 5e-3)
            & (f_vals >= 0)
            & (f_vals <= 0.7)
        )

    # Update quality mask on all parameter maps
    for pmap in param_maps.values():
        if pmap.quality_mask is not None:
            pmap.quality_mask[...] = quality


# --- Registered IVIM fitting strategies ---
from osipy.ivim.fitting.registry import register_ivim_fitter


@register_ivim_fitter("segmented")
def _ivim_segmented(
    signal, b_values, mask, params, use_gpu, progress_callback=None
) -> dict[str, ParameterMap]:
    """Segmented IVIM fitting strategy."""
    return _fit_ivim_vectorized(
        signal, b_values, mask, params, use_gpu, progress_callback
    )


@register_ivim_fitter("segmented_wls")
def _ivim_segmented_wls(
    signal, b_values, mask, params, use_gpu, progress_callback=None
) -> dict[str, ParameterMap]:
    """Segmented IVIM fitting with iterative WLS (OSIPI TF2.4 reference)."""
    from osipy.ivim.fitting.segmented_wls import SegmentedWLSIVIMFitter

    return _fit_ivim_vectorized(
        signal,
        b_values,
        mask,
        params,
        use_gpu,
        progress_callback,
        fitter=SegmentedWLSIVIMFitter(),
    )


@register_ivim_fitter("full")
def _ivim_full(
    signal, b_values, mask, params, use_gpu, progress_callback=None
) -> dict[str, ParameterMap]:
    """Full bi-exponential IVIM fitting (no segmentation)."""
    from copy import copy

    full_params = copy(params)
    full_params.b_threshold = 0
    return _fit_ivim_vectorized(
        signal, b_values, mask, full_params, use_gpu, progress_callback
    )


@register_ivim_fitter("bayesian")
def _ivim_bayesian(
    signal, b_values, mask, params, use_gpu, progress_callback=None
) -> dict[str, ParameterMap]:
    """Two-stage Bayesian MAP IVIM fitting with empirical priors."""
    from osipy.ivim.fitting.bayesian_ivim import TwoStageBayesianIVIMFitter

    # Ensure 4D for fit_image
    if signal.ndim == 3:
        signal_4d = signal[:, :, np.newaxis, :]
        mask_3d = mask[:, :, np.newaxis]
    elif signal.ndim == 4:
        signal_4d = signal
        mask_3d = mask
    else:
        signal_4d = signal[:, np.newaxis, np.newaxis, :]
        mask_3d = mask[:, np.newaxis, np.newaxis]

    # GPU transfer
    from osipy.common.backend.config import get_backend

    if use_gpu and is_gpu_available() and not get_backend().force_cpu:
        signal_4d = to_gpu(signal_4d)
        b_values = to_gpu(b_values)
        mask_3d = to_gpu(mask_3d)

    model = _build_signal_model(params)
    bound_model = BoundIVIMModel(
        model,
        b_values,
        b_threshold=params.b_threshold,
        initial_guess=params.initial_guess,
    )

    bayesian_cfg = getattr(params, "bayesian_params", None) or {}
    fitter = TwoStageBayesianIVIMFitter(
        noise_std=bayesian_cfg.get("noise_std", None),
        compute_uncertainty=bayesian_cfg.get("compute_uncertainty", True),
        prior_scale=bayesian_cfg.get("prior_scale", 1.5),
    )

    bounds = {k: tuple(v) for k, v in params.bounds.items()} if params.bounds else None
    param_maps = fitter.fit_image(
        model=bound_model,
        data=signal_4d,
        mask=mask_3d,
        bounds_override=bounds,
        progress_callback=progress_callback,
    )

    # Apply IVIM-specific post-processing (quality mask + D*/D swap)
    apply_ivim_quality_and_swap(param_maps)

    return param_maps


def _compute_fitting_stats(
    d: "NDArray[np.floating[Any]]",
    d_star: "NDArray[np.floating[Any]]",
    f: "NDArray[np.floating[Any]]",
    quality_mask: "NDArray[np.bool_]",
) -> dict[str, Any]:
    """Compute fitting statistics.

    Parameters
    ----------
    d, d_star, f : NDArray
        Fitted parameter maps.
    quality_mask : NDArray
        Quality mask.

    Returns
    -------
    dict
        Fitting statistics.
    """
    xp = get_array_module(d)

    stats: dict[str, Any] = {}

    stats["n_voxels_total"] = int(quality_mask.size)
    stats["n_voxels_fitted"] = int(to_numpy(xp.sum(quality_mask)))
    stats["fit_success_rate"] = (
        float(to_numpy(xp.sum(quality_mask))) / quality_mask.size
    )

    for name, data in [("D", d), ("D*", d_star), ("f", f)]:
        valid = data[quality_mask]
        if len(valid) > 0:
            stats[f"{name}_mean"] = float(to_numpy(xp.mean(valid)))
            stats[f"{name}_std"] = float(to_numpy(xp.std(valid)))
            # percentile/median: convert to numpy for reduction
            valid_np = to_numpy(valid)
            stats[f"{name}_median"] = float(np.median(valid_np))

    return stats


def ivim_biexp(bvalues, D, f, Dp, S0=1):
    return (S0 * (f * np.exp(-bvalues * Dp) + (1 - f) * np.exp(-bvalues * D)))


def segmented_IVIM_fit(bvalues, dw_data, b_cutoff = 200, bounds=([0.0001, 0.0, 0.001], [0.004, 0.7, 0.01])):
    """
        A segmented fitting implementation for a bi-exponential model.
        First D is fitted using a mono exponential model on all signal above the bvalue cutoff using an iterative WLLSVertrekpassage, Schiphol
        Then f is fitted by using the b=0 intercept from the mono expontential fit and substracting this from the measured signal at b=0
        Then D* is fitted using a bi-exponential model with fixed D and f

        """
    bvalues_D = bvalues[bvalues >= b_cutoff]
    dw_data_D = dw_data[bvalues >= b_cutoff]
    dw_data_D = np.clip(dw_data_D, 1e-6, None) # ensure we do not get 0 or negative values that cause nans/infs
    log_data_D = np.log(dw_data_D)

    D, b0_intercept = d_fit_iterative_wls(bvalues_D, log_data_D)

    D = np.clip(D, bounds[0][0], bounds[1][0])
    S0 = dw_data[bvalues == 0].item()
    f = (S0 - b0_intercept) / S0
    f = np.clip(f, bounds[0][1], bounds[1][1])

    Dp = scipy.optimize.least_squares(
    fun=lambda Dp: ivim_biexp(bvalues, D, f, Dp[0]) - dw_data,
    x0=np.clip(D * 10, bounds[0][2], bounds[1][2]), # Initial guess for D*
    bounds=(bounds[0][2], bounds[1][2]))

    Dp = Dp.x[0]

    return D, f, Dp


def d_fit_iterative_wls(bvalues_D, log_signal, max_iter=50):
    """
    Function to calculate D using an iterative wlls on the log(signal)
    weights for the wlls are initialized from the predicted signal of a lls as described in
    http://dx.doi.org/10.1016/j.neuroimage.2013.05.028 equation (7)

    Parameters:
    log_signal: the log() of the signal above the threshold for segmented fitting

    bvalues_D: all bvalues above the threshold for fitting D

    max_iter: the maximum number of iterations for WLS

    """

    bvals = sm.add_constant(-bvalues_D)
    # First do a LLS to initialize the weights
    beta_lls = np.linalg.lstsq(bvals, log_signal, rcond=None)[0]
    # initialize the weights based on the predicted signals W=diag(exp(2*X*Beta_lls))
    init_weights = np.exp(2*bvals@beta_lls)
    weights = init_weights

    for i in range(max_iter):
        # Weighted linear regression
        model = sm.WLS(log_signal, bvals, weights=weights)
        results = model.fit()
        # The weights for the next iteration are based on the predicted signal of this iteration
        new_weights = np.exp(2*bvals@results.params)
        weights = new_weights

    ln_b0_intercept, D  = results.params
    b0_intercept = np.exp(ln_b0_intercept)
    return D, b0_intercept


__all__ = [
"FullFittingConfig",
"FullIVIMFitting",
"IVIMFitResult",
"SegmentedFittingConfig",
"SegmentedIVIMFitting",
"fit_ivim",
]
