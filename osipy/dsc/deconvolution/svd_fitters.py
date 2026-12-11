"""SVD-based fitters for DSC deconvolution.

These fitters work with ``BoundDSCModel`` which pre-computes the SVD
of the AIF convolution matrix. Each fitter implements a different
regularization strategy and declares, as ``matrix_type``, which convolution
matrix (``"toeplitz"`` or ``"circulant"``) the model must be built with.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.fitting.base import BaseFitter
from osipy.common.fitting.registry import register_fitter
from osipy.dsc.deconvolution.lcurve import solve_tikhonov_lcurve

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.models.fittable import FittableModel


def _extract_perfusion_params(
    residue_batch: NDArray[np.floating[Any]],
    dt: float,
    xp: Any,
) -> tuple[
    NDArray[np.floating[Any]],
    NDArray[np.floating[Any]],
    NDArray[np.floating[Any]],
]:
    """Extract CBF, MTT, Ta from residue functions.

    Parameters
    ----------
    residue_batch : NDArray
        Residue functions, shape ``(n_timepoints, n_voxels)``.
    dt : float
        Time step in seconds.
    xp : module
        Array module.

    Returns
    -------
    cbf, mtt, ta : NDArray
        Each shape ``(n_voxels,)``.
    """
    # Non-negative
    residue_batch = xp.maximum(residue_batch, 0.0)

    cbf = xp.max(residue_batch, axis=0)
    mtt = xp.where(
        cbf > 0,
        xp.sum(residue_batch, axis=0) * dt / cbf,
        0.0,
    )
    ta = xp.argmax(residue_batch, axis=0).astype(residue_batch.dtype) * dt
    return cbf, mtt, ta


def _compute_r2(
    observed: NDArray[np.floating[Any]],
    predicted: NDArray[np.floating[Any]],
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Compute R-squared for batch."""
    ss_res = xp.sum((observed - predicted) ** 2, axis=0)
    ss_tot = xp.sum(
        (observed - xp.mean(observed, axis=0, keepdims=True)) ** 2,
        axis=0,
    )
    return xp.where(ss_tot > 0, 1.0 - ss_res / (ss_tot + 1e-10), 0.0)


def _reconstruct_r2(
    observed: NDArray[np.floating[Any]],
    R_batch: NDArray[np.floating[Any]],
    model: FittableModel,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Compute R2 from reconstructed signal."""
    R_nn = xp.maximum(R_batch, 0.0)
    recon = model._U @ (model._S[:, xp.newaxis] * (model._Vh @ R_nn))
    return _compute_r2(observed, recon, xp)


@register_fitter("sSVD")
class SSVDFitter(BaseFitter):
    """Standard SVD fitter with truncation.

    Uses a Toeplitz (causal) convolution matrix.

    References
    ----------
    .. [1] Ostergaard L et al. MRM 1996;36(5):715-725.
    """

    fitting_method_name = "sSVD"
    matrix_type = "toeplitz"

    def __init__(self, threshold: float = 0.2) -> None:
        self.threshold = threshold

    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Fit a batch of voxels via standard SVD truncation.

        Parameters
        ----------
        model : FittableModel
            Bound DSC model with pre-computed SVD.
        observed_batch : NDArray
            Observed concentration curves, shape ``(n_timepoints, n_voxels)``.
        bounds_override : dict or None
            Not used by SVD fitters; accepted for interface compatibility.

        Returns
        -------
        params : NDArray
            Fitted [CBF, MTT, Ta], shape ``(3, n_voxels)``.
        r2 : NDArray
            R-squared goodness-of-fit, shape ``(n_voxels,)``.
        converged : NDArray
            Boolean convergence flags, shape ``(n_voxels,)``.
        """
        xp = get_array_module(observed_batch)
        _n_t, n_voxels = observed_batch.shape

        S = model._S
        s_max = S[0]
        S_inv = xp.where(self.threshold * s_max < S, 1.0 / S, 0.0)

        UtC = model._U.T @ observed_batch
        R_batch = model._Vh.T @ (S_inv[:, xp.newaxis] * UtC)

        cbf, mtt, ta = _extract_perfusion_params(R_batch, model._dt, xp)
        params = xp.stack([cbf, mtt, ta])

        r2 = _reconstruct_r2(observed_batch, R_batch, model, xp)
        converged = xp.ones(n_voxels, dtype=bool)
        return params, r2, converged


@register_fitter("cSVD")
class CSVDFitter(BaseFitter):
    """Circular SVD fitter with truncation.

    Uses a block-circulant convolution matrix, making deconvolution
    insensitive to bolus arrival time delays.

    References
    ----------
    .. [1] Wu O et al. MRM 2003;50(1):164-174.
    """

    fitting_method_name = "cSVD"
    matrix_type = "circulant"

    def __init__(self, threshold: float = 0.2) -> None:
        self.threshold = threshold

    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Fit a batch of voxels via circular SVD truncation.

        Parameters
        ----------
        model : FittableModel
            Bound DSC model with pre-computed SVD (circulant matrix).
        observed_batch : NDArray
            Observed concentration curves, shape ``(n_timepoints, n_voxels)``.
        bounds_override : dict or None
            Not used by SVD fitters; accepted for interface compatibility.

        Returns
        -------
        params : NDArray
            Fitted [CBF, MTT, Ta], shape ``(3, n_voxels)``.
        r2 : NDArray
            R-squared goodness-of-fit, shape ``(n_voxels,)``.
        converged : NDArray
            Boolean convergence flags, shape ``(n_voxels,)``.
        """
        xp = get_array_module(observed_batch)
        _n_t, n_voxels = observed_batch.shape

        S = model._S
        s_max = S[0]
        S_inv = xp.where(self.threshold * s_max < S, 1.0 / S, 0.0)

        UtC = model._U.T @ observed_batch
        R_batch = model._Vh.T @ (S_inv[:, xp.newaxis] * UtC)

        cbf, mtt, ta = _extract_perfusion_params(R_batch, model._dt, xp)
        params = xp.stack([cbf, mtt, ta])

        r2 = _reconstruct_r2(observed_batch, R_batch, model, xp)
        converged = xp.ones(n_voxels, dtype=bool)
        return params, r2, converged


@register_fitter("oSVD")
class OSVDFitter(BaseFitter):
    """Oscillation-index SVD fitter.

    Automatically selects the SVD truncation threshold per voxel
    to minimize oscillations in R(t) while preserving CBF estimates.

    References
    ----------
    .. [1] Wu O et al. MRM 2003;50(1):164-174.
    """

    fitting_method_name = "oSVD"
    matrix_type = "circulant"

    def __init__(
        self,
        oscillation_index: float = 0.035,
        default_threshold: float = 0.2,
    ) -> None:
        self.oscillation_index = oscillation_index
        self.default_threshold = default_threshold

    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Fit a batch of voxels via oscillation-index SVD.

        Searches for the optimal per-voxel truncation threshold that
        minimizes the oscillation index of R(t) below the target value.

        Parameters
        ----------
        model : FittableModel
            Bound DSC model with pre-computed SVD (circulant matrix).
        observed_batch : NDArray
            Observed concentration curves, shape ``(n_timepoints, n_voxels)``.
        bounds_override : dict or None
            Not used by SVD fitters; accepted for interface compatibility.

        Returns
        -------
        params : NDArray
            Fitted [CBF, MTT, Ta], shape ``(3, n_voxels)``.
        r2 : NDArray
            R-squared goodness-of-fit, shape ``(n_voxels,)``.
        converged : NDArray
            Boolean convergence flags, shape ``(n_voxels,)``.
        """
        from osipy.dsc.deconvolution.svd import (
            _compute_oscillation_index_batch,
        )

        xp = get_array_module(observed_batch)
        n_t, n_voxels = observed_batch.shape

        S = model._S
        s_max = S[0]
        target_oi = self.oscillation_index

        UtC = model._U.T @ observed_batch

        # Search optimal threshold per voxel
        thresholds = xp.linspace(0.01, 0.5, 20)
        best_threshold = xp.full(
            n_voxels,
            self.default_threshold,
            dtype=observed_batch.dtype,
        )
        best_oi = xp.full(
            n_voxels,
            xp.inf,
            dtype=observed_batch.dtype,
        )

        for k in range(len(thresholds)):
            thresh_val = thresholds[k]
            s_thresh = thresh_val * s_max
            S_inv = xp.where(s_thresh < S, 1.0 / S, 0.0)
            r_all = (model._Vh.T @ (S_inv[:, xp.newaxis] * UtC)).T  # (n_voxels, n_t)

            oi = _compute_oscillation_index_batch(r_all, xp)
            improved = (oi < target_oi) & (oi < best_oi)
            best_oi = xp.where(improved, oi, best_oi)
            best_threshold = xp.where(
                improved,
                thresh_val,
                best_threshold,
            )

        # Apply per-voxel thresholds
        unique_thresholds = xp.unique(best_threshold)
        R_batch = xp.zeros(
            (n_t, n_voxels),
            dtype=observed_batch.dtype,
        )

        for thresh in unique_thresholds:
            thresh_float = float(to_numpy(thresh))
            voxel_sel = best_threshold == thresh
            s_thresh = thresh_float * float(to_numpy(s_max))
            S_inv = xp.where(s_thresh < S, 1.0 / S, 0.0)
            r_sel = model._Vh.T @ (S_inv[:, xp.newaxis] * UtC[:, voxel_sel])
            R_batch[:, voxel_sel] = r_sel

        cbf, mtt, ta = _extract_perfusion_params(
            R_batch,
            model._dt,
            xp,
        )
        params = xp.stack([cbf, mtt, ta])

        r2 = _reconstruct_r2(observed_batch, R_batch, model, xp)
        converged = xp.ones(n_voxels, dtype=bool)
        return params, r2, converged


@register_fitter("Tikhonov")
class TikhonovFitter(BaseFitter):
    """Tikhonov-regularized SVD fitter, lambda chosen per voxel by the L-curve.

    Filter factors ``S / (S**2 + lambda**2)``; see
    :mod:`osipy.dsc.deconvolution.lcurve`. Lambda is not a user parameter: a
    fixed value would depend on the units of the AIF and the time step.

    References
    ----------
    .. [1] Calamante F, Gadian DG, Connelly A. Quantification of
       bolus-tracking MRI: improved characterization of the tissue
       residue function using Tikhonov regularization. MRM
       2003;50(6):1237-1247.
    .. [2] Hansen PC, O'Leary DP. SIAM J Sci Comput 1993;14(6):1487-1503.
    """

    fitting_method_name = "Tikhonov"
    matrix_type = "toeplitz"

    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Fit a batch of voxels via Tikhonov-regularized SVD.

        Parameters
        ----------
        model : FittableModel
            Bound DSC model with pre-computed SVD (Toeplitz matrix).
        observed_batch : NDArray
            Observed concentration curves, shape ``(n_timepoints, n_voxels)``.
        bounds_override : dict or None
            Not used by SVD fitters; accepted for interface compatibility.

        Returns
        -------
        params : NDArray
            Fitted [CBF, MTT, Ta], shape ``(3, n_voxels)``.
        r2 : NDArray
            R-squared goodness-of-fit, shape ``(n_voxels,)``.
        converged : NDArray
            Boolean convergence flags, shape ``(n_voxels,)``.
        """
        xp = get_array_module(observed_batch)
        n_voxels = observed_batch.shape[1]

        R_batch, _ = solve_tikhonov_lcurve(
            model._U, model._S, model._Vh, observed_batch
        )

        cbf, mtt, ta = _extract_perfusion_params(R_batch, model._dt, xp)
        params = xp.stack([cbf, mtt, ta])

        r2 = _reconstruct_r2(observed_batch, R_batch, model, xp)
        converged = xp.ones(n_voxels, dtype=bool)
        return params, r2, converged
