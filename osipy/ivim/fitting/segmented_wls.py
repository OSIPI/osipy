"""
Code to calculate IVIM maps.

Segmented fitting approach
First fit D using a WLLS

"""

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import statsmodels.api as sm

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.fitting import LevenbergMarquardtFitter
from osipy.common.fitting.batch import create_empty_maps, create_parameter_maps
from osipy.ivim.fitting.estimators import IVIMFitParams, ParameterMap
from osipy.ivim.models.binding import BoundIVIMModel
from osipy.ivim.models.registry import get_ivim_model

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Default bounds of the TF2.4 reference implementation. They apply to any
# parameter that ``IVIMFitParams.bounds`` does not name.
REFERENCE_BOUNDS: dict[str, tuple[float, float]] = {
    "D": (0.0001, 0.004),
    "f": (0.0, 0.7),
    "D*": (0.001, 0.01),
}


def ivim_biexp(bvalues, D, f, Dp, S0=1):
    """IVIM biexponential model definition.

    Parameters
    ----------
    bvalues : _type_
        _description_
    D : _type_
        _description_
    f : _type_
        _description_
    Dp : _type_
        _description_
    S0 : int, optional
        _description_, by default 1

    Returns
    -------
    _type_
        _description_
    """
    return S0 * (f * np.exp(-bvalues * Dp) + (1 - f) * np.exp(-bvalues * D))


def fit_segmented_IVIM_wrapper(
    signal: np.array,
    b_values: np.array | list,
    mask: np.array | None = None,
    params: IVIMFitParams | None = None,
    use_gpu: bool = False,
    progress_callback: callable | None = None,
) -> dict[str, ParameterMap]:
    """Fit IVIM per voxel with the TF2.4 segmented WLS reference algorithm.

    Matches the registered IVIM fitter signature and returns the same
    ``dict[str, ParameterMap]`` (S0, D, D*, f, r_squared) as the other fitters.
    ``use_gpu`` is ignored: the reference implementation is CPU only.
    """
    xp = get_array_module(signal)  # noqa: F841
    signal = np.asarray(to_numpy(signal), dtype=np.float64)
    b_values = np.asarray(to_numpy(b_values), dtype=np.float64)
    mask = (
        np.asarray(to_numpy(mask), dtype=bool)
        if mask is not None
        else np.ones(signal.shape[:-1], dtype=bool)
    )

    # Normalise to (nx, ny, nz, n_b) / (nx, ny, nz), as the other fitters do.
    if signal.ndim == 3:
        signal = signal[:, :, np.newaxis, :]
        mask = mask[:, :, np.newaxis]
    elif signal.ndim == 2:
        signal = signal[:, np.newaxis, np.newaxis, :]
        mask = mask[:, np.newaxis, np.newaxis]
    shape = mask.shape

    model = get_ivim_model("biexponential")
    voxel_indices = np.argwhere(mask)
    n_voxels = len(voxel_indices)
    if n_voxels == 0:
        return create_empty_maps(model, shape)

    names = model.parameters  # ["S0", "D", "D*", "f"]
    fitted = np.zeros((len(names), n_voxels))
    r2 = np.zeros(n_voxels)
    converged = np.zeros(n_voxels, dtype=bool)

    for i, (x, y, z) in enumerate(voxel_indices):
        voxel_signal = signal[x, y, z, :]
        D, f, Dp = segmented_IVIM_fit(b_values, voxel_signal, params)

        S0 = voxel_signal[b_values == 0].item()
        fitted[names.index("S0"), i] = S0
        fitted[names.index("D"), i] = D
        fitted[names.index("D*"), i] = Dp
        fitted[names.index("f"), i] = f

        pred = ivim_biexp(b_values, D, f, Dp, S0)
        ss_res = np.sum((voxel_signal - pred) ** 2)
        ss_tot = np.sum((voxel_signal - voxel_signal.mean()) ** 2)
        r2[i] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        converged[i] = np.all(np.isfinite([D, f, Dp]))

        if progress_callback is not None and i % 100 == 0:
            progress_callback((i + 1) / n_voxels)

    if progress_callback is not None:
        progress_callback(1.0)

    return create_parameter_maps(
        model,
        fitted,
        r2,
        converged,
        voxel_indices,
        shape,
        fitting_method="segmented",
    )


def segmented_IVIM_fit(
    bvalues: "NDArray[np.floating[Any]]",
    dw_data: "NDArray[np.floating[Any]]",
    params: IVIMFitParams | None = None,
) -> tuple[float, float, float]:
    """Fit a bi-exponential IVIM model on a single voxel using a segmented approach.

    The diffusion coefficient ``D`` is first estimated from measurements at
    or above ``params.b_threshold`` using iterative weighted least squares on
    the logarithm of the signal. The perfusion fraction ``f`` is then
    estimated from the mono-exponential fit's intercept and the measured
    signal at ``b=0``. Finally, ``D*`` is fitted with ``D`` and ``f`` held
    fixed.

    Parameters
    ----------
    bvalues : numpy.ndarray
        B-values corresponding to the measurements.
    dw_data : array-like
        Diffusion-weighted signal measurements at a single voxel corresponding
        to ``bvalues``. Contains exactly one ``b=0`` measurement, which is used
        as S0. Normalizing the data to the b=0 signal beforehand (so S0 == 1)
        reproduces the reference implementation.
    params : IVIMFitParams | None
        Fitting parameters. Used fields:

        - ``b_threshold``: b-values at or above it are used to fit ``D``.
        - ``bounds``: per-parameter bounds for ``D``, ``f`` and ``D*``.
          Parameters not named fall back to the TF2.4 reference bounds
          (``REFERENCE_BOUNDS``).
        - ``initial_guess``: an entry for ``D*`` replaces the default start
          value of ``10 * D``.
        - ``max_iterations`` and ``tolerance``: passed to the
          Levenberg-Marquardt fit of ``D*``.

        ``method`` and ``signal_model`` are ignored: this fit is always the
        segmented bi-exponential fit.

    Returns
    -------
    D : float
        Estimated tissue diffusion coefficient.
    f : float
        Estimated perfusion fraction.
    Dp : float
        Estimated pseudo-diffusion coefficient (``D*``).
    """
    params = params or IVIMFitParams()
    bounds = {**REFERENCE_BOUNDS, **(params.bounds or {})}
    initial_guess = params.initial_guess or {}
    b_cutoff = params.b_threshold

    bvalues_D = bvalues[bvalues >= b_cutoff]
    dw_data_D = dw_data[bvalues >= b_cutoff]
    dw_data_D = np.clip(
        dw_data_D, 1e-6, None
    )  # ensure we do not get 0 or negative values that cause nans/infs
    log_data_D = np.log(dw_data_D)

    # Step 1: Fit D and b0_intercept using iterative WLS.
    D, b0_intercept = d_fit_iterative_wls(bvalues_D, log_data_D)

    D = np.clip(D, *bounds["D"])
    S0 = dw_data[bvalues == 0].item()
    f = (S0 - b0_intercept) / S0
    f = np.clip(f, *bounds["f"])

    model = get_ivim_model("biexponential")

    # Only D* is unfixed. S0 is the measured b=0 signal (the same value used for
    # f above); it equals 1 when the data is normalized to b=0, as in the
    # reference. The default start value D*=10*D also matches the reference.
    dp_start = initial_guess.get("D*", D * 10)
    bound_model = BoundIVIMModel(
        model,
        b_values=bvalues,
        fixed={"S0": S0, "D": D, "f": f},
        b_threshold=b_cutoff,
        initial_guess={"D*": float(np.clip(dp_start, *bounds["D*"]))},
    )

    # TODO: LevenbergMarquardtFitter should be used on the entire image at once, not per voxel.
    fitter = LevenbergMarquardtFitter(
        max_iterations=params.max_iterations, tolerance=params.tolerance
    )
    param_maps, _r2, _converged = fitter.fit_batch(
        bound_model,
        dw_data[:, np.newaxis],
        bounds_override={"D*": bounds["D*"]},
    )

    # Because  we are fitting on one voxel, the param_maps will hold only one value for D*, so we can extract it directly.
    return D, f, param_maps.item()


def d_fit_iterative_wls(bvalues_D, log_signal, max_iter=50):
    """
    Function to calculate D using an iterative wlls on the log(signal).

    Weights for the wlls are initialized from the predicted signal of a lls as described in
    http://dx.doi.org/10.1016/j.neuroimage.2013.05.028 equation (7).

    Parameters
    ----------
    log_signal: the log() of the signal above the threshold for segmented fitting

    bvalues_D: all bvalues above the threshold for fitting D

    max_iter: the maximum number of iterations for WLS

    """
    bvals = sm.add_constant(-bvalues_D)
    # First do a LLS to initialize the weights
    beta_lls = np.linalg.lstsq(bvals, log_signal, rcond=None)[0]
    # initialize the weights based on the predicted signals W=diag(exp(2*X*Beta_lls))
    init_weights = np.exp(2 * bvals @ beta_lls)
    weights = init_weights

    for i in range(max_iter):  # noqa: B007
        # Weighted linear regression
        model = sm.WLS(log_signal, bvals, weights=weights)
        results = model.fit()
        # The weights for the next iteration are based on the predicted signal of this iteration
        new_weights = np.exp(2 * bvals @ results.params)
        weights = new_weights

    ln_b0_intercept, D = results.params
    b0_intercept = np.exp(ln_b0_intercept)
    return D, b0_intercept
