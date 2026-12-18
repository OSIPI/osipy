"""L-curve choice of the Tikhonov regularization parameter for DSC deconvolution.

The corner is a curvature maximum of (log rho, log eta), using Hansen's closed
form, in which the logarithms cancel analytically. It is taken as the first
peak met from large lambda; a voxel with no peak gets the largest lambda.

References
----------
.. [1] Hansen PC, O'Leary DP. The use of the L-curve in the regularization of
   discrete ill-posed problems. SIAM J Sci Comput 1993;14(6):1487-1503.
.. [2] Calamante F, Gadian DG, Connelly A. MRM 2003;50(6):1237-1247.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from osipy.common.backend.array_module import get_array_module
from osipy.common.exceptions import AIFError, DataValidationError

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Arr = NDArray[np.floating[Any]]

DEFAULT_N_LAMBDA = 400
DEFAULT_LAMBDA_MIN = 1e-9
DEFAULT_LAMBDA_MAX = 10.0


def _curvature(
    S: Arr, UtC: Arr, n_lambda: int, lambda_min: float, lambda_max: float
) -> tuple[float, Arr, Arr]:
    """Negative curvature ``g`` of the L-curve on a log grid of lambda.

    Returns ``s_max, u, g``: the grid is ``s_max * u``, shape ``(n_lambda,)``,
    and ``g`` has shape ``(n_lambda, n_voxels)``. Computed in units where
    ``max(S) == 1`` and ``max|UtC| == 1`` per voxel, which leave ``g``
    unchanged. With ``f = s**2/d`` and ``phi = u**2/d``, both in [0, 1]::

        rho = sum phi**2 b**2,  u**2 eta = sum f phi b**2,
        u**3 eta' = -4 sum f phi**2 b**2

    and every power of ``u`` cancels from Hansen's formula, so nothing here
    under- or overflows in float32, even at ``u = 1e-9``.
    """
    xp = get_array_module(S, UtC)

    s_max = float(xp.max(S))
    if not 0 < s_max < float("inf"):
        raise AIFError(
            f"AIF matrix has largest singular value {s_max}; "
            "the AIF must be non-zero and finite"
        )
    if not 0 < lambda_min < lambda_max:
        raise DataValidationError(
            f"Need 0 < lambda_min < lambda_max, got {lambda_min}, {lambda_max}"
        )
    if n_lambda < 3:
        raise DataValidationError(f"n_lambda must be at least 3, got {n_lambda}")

    dtype = UtC.dtype
    k = xp.arange(n_lambda, dtype=dtype)
    u = lambda_min * (lambda_max / lambda_min) ** (k / (n_lambda - 1))
    s2 = ((S / s_max) ** 2).astype(dtype, copy=False)[None, :]

    c = xp.max(xp.abs(UtC), axis=0)
    c = xp.where(c > 0, c, 1)
    b2 = (UtC / c) ** 2

    d = s2 + u[:, None] ** 2
    f, phi = s2 / d, u[:, None] ** 2 / d
    rho = phi**2 @ b2
    eta_u = (f * phi) @ b2
    deta_u = -4 * ((f * phi**2) @ b2)

    ok = deta_u != 0  # false only for all-zero voxels
    num = 2 * eta_u * rho * (deta_u * rho + 2 * eta_u * rho + eta_u * deta_u)
    den = xp.where(ok, deta_u * (eta_u**2 + rho**2) ** 1.5, 1)
    g = xp.where(ok, num / den, 0.0)
    return s_max, u, g


def _corner_index(g: Arr) -> NDArray[np.integer[Any]]:
    """Index of the first strict local minimum of ``g`` met from large lambda.

    A voxel with any non-finite ``g`` (from non-finite data, which reaches
    every lambda) or with no corner gets the last index, the largest lambda.
    """
    xp = get_array_module(g)
    finite = xp.all(xp.isfinite(g), axis=0)
    is_min = finite & (g[1:-1] < g[:-2]) & (g[1:-1] < g[2:])
    k = is_min.shape[0] - xp.argmax(is_min[::-1], axis=0)
    return xp.where(xp.any(is_min, axis=0), k, g.shape[0] - 1)


def select_lambda(
    S: Arr,
    UtC: Arr,
    n_lambda: int = DEFAULT_N_LAMBDA,
    lambda_min: float = DEFAULT_LAMBDA_MIN,
    lambda_max: float = DEFAULT_LAMBDA_MAX,
) -> Arr:
    """Per-voxel lambda at the L-curve corner, shape ``(n_voxels,)``.

    ``g`` is the negative curvature, so the corner is a minimum of ``g``.

    Parameters
    ----------
    S : NDArray
        Singular values of the AIF matrix, shape ``(n_sv,)``.
    UtC : NDArray
        ``U.T @ C``, shape ``(n_sv, n_voxels)``.
    n_lambda, lambda_min, lambda_max : int, float, float
        Grid size and bounds relative to ``max(S)``.

    Raises
    ------
    AIFError
        If the AIF matrix is all zero (or not finite).
    DataValidationError
        If the lambda grid is invalid.
    """
    s_max, u, g = _curvature(S, UtC, n_lambda, lambda_min, lambda_max)
    return s_max * u[_corner_index(g)]


def tikhonov_filter_factors(S: Arr, lambdas: Arr) -> Arr:
    """Filter factors ``s / (s**2 + lam**2)``, shape ``(n_sv, n_voxels)``."""
    return S[:, None] / (S[:, None] ** 2 + lambdas[None, :] ** 2)


def solve_tikhonov_lcurve(
    U: Arr,
    S: Arr,
    Vh: Arr,
    concentration: Arr,
    n_lambda: int = DEFAULT_N_LAMBDA,
    lambda_min: float = DEFAULT_LAMBDA_MIN,
    lambda_max: float = DEFAULT_LAMBDA_MAX,
) -> tuple[Arr, Arr]:
    """Tikhonov deconvolution with lambda chosen per voxel by the L-curve.

    Parameters
    ----------
    U, S, Vh : NDArray
        SVD of the AIF convolution matrix.
    concentration : NDArray
        Tissue curves, shape ``(n_timepoints, n_voxels)``.
    n_lambda, lambda_min, lambda_max : int, float, float
        As for :func:`select_lambda`.

    Returns
    -------
    residue : NDArray
        Shape ``(Vh.shape[1], n_voxels)``.
    lambdas : NDArray
        Shape ``(n_voxels,)``.
    """
    UtC = U.T @ concentration
    lambdas = select_lambda(S, UtC, n_lambda, lambda_min, lambda_max)
    return Vh.T @ (tikhonov_filter_factors(S, lambdas) * UtC), lambdas
