"""SVD-based deconvolution methods for DSC-MRI.

Each method is a ``BaseDeconvolver`` subclass in the
``DECONVOLUTION_METHODS`` registry, with a ``MethodConfig`` that declares its
options. The methods work with ``BoundDSCModel``, which pre-computes the SVD of
the AIF convolution matrix. Each method has a different regularization
strategy.

References
----------
.. [1] Ostergaard L et al. MRM 1996;36(5):715-725.
.. [2] Wu O et al. MRM 2003;50(1):164-174.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, cast, override

from pydantic import Field

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.checks import check_fraction, check_positive
from osipy.common.config import MethodConfig
from osipy.dsc.deconvolution.base import (
    BaseDeconvolver,
    _compute_r2,
    _extract_perfusion_params,
)
from osipy.dsc.deconvolution.registry import DECONVOLUTION_METHODS
from osipy.dsc.deconvolution.svd import _compute_oscillation_index_batch

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.models.fittable import FittableModel
    from osipy.dsc.deconvolution.signal_model import BoundDSCModel


#: Type of a truncation threshold: a fraction of the largest singular value.
_Fraction = Annotated[float, Field(gt=0.0, lt=1.0, allow_inf_nan=False)]


class SSVDConfig(MethodConfig):
    """Standard truncated-SVD deconvolution (single global threshold)."""

    method: Literal["sSVD"] = "sSVD"
    threshold: _Fraction = Field(
        default=0.2,
        description=(
            "SVD truncation threshold (fraction of max); default is the optimum "
            "of Wu et al. 2003 for TR 1 s and SNR 20"
        ),
    )


class CSVDConfig(MethodConfig):
    """Block-circulant SVD deconvolution (delay-insensitive)."""

    method: Literal["cSVD"] = "cSVD"
    threshold: _Fraction = Field(
        default=0.1,
        description=(
            "SVD truncation threshold (fraction of max); default is the optimum "
            "of Wu et al. 2003 for TR 1 s and SNR 20"
        ),
    )


class OSVDConfig(MethodConfig):
    """Oscillation-index SVD deconvolution (per-voxel adaptive threshold)."""

    method: Literal["oSVD"] = "oSVD"
    oscillation_index: float = Field(
        default=0.035,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "target oscillation index (Wu et al. 2003, Eq. 6); default is the "
            "optimum of Wu et al. 2003 for TR 1 s and SNR 20"
        ),
    )
    default_threshold: _Fraction = Field(
        default=0.2, description="fallback truncation threshold"
    )


class TikhonovConfig(MethodConfig):
    """Tikhonov-regularized deconvolution (one lambda for the image)."""

    method: Literal["tikhonov"] = "tikhonov"
    lambda_: float = Field(
        default=0.1,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "regularization parameter, in the units of the singular values "
            "of the AIF matrix"
        ),
    )


class _TruncatedSVDFitter(BaseDeconvolver):
    """Deconvolution with one truncation threshold for all voxels.

    A subclass gives the convolution matrix type (``matrix_type``), the
    name and the reference.
    """

    def __init__(self, threshold: float = 0.2) -> None:
        self.threshold = check_fraction("threshold", threshold)

    @override
    def solve_residue(
        self,
        model: BoundDSCModel,
        observed_batch: NDArray[np.floating[Any]],
    ) -> tuple[NDArray[np.floating[Any]], float | None]:
        xp = get_array_module(observed_batch)
        residue = _truncated_solve(model, observed_batch, self.threshold, xp)
        return residue, self.threshold


@DECONVOLUTION_METHODS.register("sSVD", config=SSVDConfig)
class SSVDFitter(_TruncatedSVDFitter):
    """Standard SVD deconvolution with truncation.

    Uses a Toeplitz (causal) convolution matrix (``matrix_type`` is
    ``"toeplitz"``). The result is sensitive to bolus arrival time delays.

    Parameters
    ----------
    threshold : float
        SVD truncation threshold as a fraction of the largest singular
        value, between 0 and 1.

    Raises
    ------
    DataValidationError
        If ``threshold`` is not between 0 and 1.

    References
    ----------
    .. [1] Ostergaard L et al. MRM 1996;36(5):715-725.
    """

    fitting_method_name = "sSVD"
    matrix_type: ClassVar[Literal["circulant", "toeplitz"]] = "toeplitz"
    name = "Standard SVD"
    reference = "Ostergaard L et al. MRM 1996;36(5):715-725."

    @override
    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        xp = get_array_module(observed_batch)
        _n_t, n_voxels = observed_batch.shape
        bound = cast("BoundDSCModel", model)

        R_batch, _ = self.solve_residue(bound, observed_batch)

        cbf, mtt, delay = _extract_perfusion_params(R_batch, observed_batch, bound, xp)
        params = xp.stack([cbf, mtt, delay])

        # R2: reconstruct and compare
        R_nn = xp.maximum(R_batch, 0.0)
        peak = xp.max(R_nn, axis=0, keepdims=True) + 1e-10
        predicted = cbf[xp.newaxis, :] * R_nn / peak
        U, S, Vh = bound.svd
        A_recon = U @ (S[:, xp.newaxis] * (Vh @ (predicted * bound.dt)))
        r2 = _compute_r2(observed_batch, A_recon, xp)

        converged = xp.ones(n_voxels, dtype=bool)
        return params, r2, converged


@DECONVOLUTION_METHODS.register("cSVD", config=CSVDConfig)
class CSVDFitter(_TruncatedSVDFitter):
    """Circular SVD deconvolution with truncation.

    Uses the block-circulant convolution matrix D of Wu 2003
    (``matrix_type`` is ``"circulant"``), of size ``L`` x ``L`` with
    ``L = 2n``. The AIF and the tissue curve are zero-padded to ``L``
    points. A shift of the tissue curve gives the same shift of the
    solution, thus CBF does not depend on the arrival time.

    Parameters
    ----------
    threshold : float
        SVD truncation threshold as a fraction of the largest singular
        value, between 0 and 1. The default 0.1 is the optimum of Wu 2003
        for TR 1 s and SNR 20. For SNR 100, Wu 2003 gives 0.05 (TR 1 s)
        and 0.03 (TR 1.5 s).

    Raises
    ------
    DataValidationError
        If ``threshold`` is not between 0 and 1.

    References
    ----------
    .. [1] Wu O et al. MRM 2003;50(1):164-174.
    """

    fitting_method_name = "cSVD"
    name = "Circular SVD"
    reference = "Wu O et al. MRM 2003;50(1):164-174."

    def __init__(self, threshold: float = 0.1) -> None:
        super().__init__(threshold)


@DECONVOLUTION_METHODS.register("oSVD", config=OSVDConfig)
class OSVDFitter(BaseDeconvolver):
    """Oscillation-index SVD deconvolution.

    Selects the SVD truncation threshold of each voxel from the
    oscillation index of the solution (Wu 2003, Eq. [6]). Uses the
    block-circulant convolution matrix D of Wu 2003, as ``CSVDFitter``
    does.

    Parameters
    ----------
    oscillation_index : float
        Target oscillation index of the residue function, above 0. The
        default 0.035 is the optimum of Wu 2003 for TR 1 s and SNR 20. For
        SNR 100, Wu 2003 gives 0.065 (TR 1 s) and 0.085 (TR 1.5 s).
    default_threshold : float
        Truncation threshold for a voxel where no candidate threshold
        reaches the target, between 0 and 1.

    Raises
    ------
    DataValidationError
        If ``oscillation_index`` is not above 0 or ``default_threshold``
        is not between 0 and 1.

    References
    ----------
    .. [1] Wu O et al. MRM 2003;50(1):164-174.
    """

    fitting_method_name = "oSVD"
    name = "Oscillation-index SVD"
    reference = "Wu O et al. MRM 2003;50(1):164-174."

    def __init__(
        self,
        oscillation_index: float = 0.035,
        default_threshold: float = 0.2,
    ) -> None:
        self.oscillation_index = check_positive("oscillation_index", oscillation_index)
        self.default_threshold = check_fraction("default_threshold", default_threshold)

    def solve_residue(
        self,
        model: BoundDSCModel,
        observed_batch: NDArray[np.floating[Any]],
    ) -> tuple[NDArray[np.floating[Any]], float | None]:
        """Recover the residue functions via oscillation-index SVD.

        Increases the threshold of each voxel until the oscillation index
        of the solution falls below the target (Wu 2003: "P_SVD can be
        varied until the estimated residue function's oscillation index
        falls below a user-specified value"). The thresholds are 40
        values from 0.01 to 0.95. Wu 2003 does not give these values. A
        voxel where no threshold meets the target uses
        ``default_threshold``.

        Parameters
        ----------
        model : BoundDSCModel
            Bound DSC model with pre-computed SVD (circulant matrix).
        observed_batch : NDArray
            Observed concentration curves, zero-padded to the matrix size,
            shape ``(m, n_voxels)``.

        Returns
        -------
        residue : NDArray
            Full solutions ``f``, shape ``(m, n_voxels)``. The oscillation
            index (Wu 2003, Eq. [6]) is computed on all ``m`` points.
        threshold_used : float
            Mean of the per-voxel truncation thresholds.
        """
        xp = get_array_module(observed_batch)
        n_rows, n_voxels = observed_batch.shape

        U, S, Vh = model.svd
        s_max = S[0]
        target_oi = self.oscillation_index

        UtC = U.T @ observed_batch

        # Search per-voxel threshold, ascending (least truncation first).
        # Take the FIRST threshold whose OI meets the target -- not the one
        # that minimizes OI, which would keep increasing regularization all
        # the way to the top of the range and over-smooth the residue.
        thresholds = xp.linspace(0.01, 0.95, 40)
        best_threshold = xp.full(
            n_voxels,
            self.default_threshold,
            dtype=observed_batch.dtype,
        )
        found = xp.zeros(n_voxels, dtype=bool)

        for k in range(len(thresholds)):
            thresh_val = thresholds[k]
            s_thresh = thresh_val * s_max
            S_inv = xp.where(s_thresh < S, 1.0 / S, 0.0)
            r_all = (Vh.T @ (S_inv[:, xp.newaxis] * UtC)).T  # (n_voxels, L)

            oi = _compute_oscillation_index_batch(r_all, xp)
            meets_target = (oi < target_oi) & (~found)
            best_threshold = xp.where(meets_target, thresh_val, best_threshold)
            found = found | meets_target

        # Apply per-voxel thresholds
        unique_thresholds = xp.unique(best_threshold)
        R_batch = xp.zeros(
            (n_rows, n_voxels),
            dtype=observed_batch.dtype,
        )

        for thresh in unique_thresholds:
            thresh_float = float(to_numpy(thresh))
            voxel_sel = best_threshold == thresh
            s_thresh = thresh_float * float(to_numpy(s_max))
            S_inv = xp.where(s_thresh < S, 1.0 / S, 0.0)
            r_sel = Vh.T @ (S_inv[:, xp.newaxis] * UtC[:, voxel_sel])
            R_batch[:, voxel_sel] = r_sel

        if n_voxels == 0:
            return R_batch, self.default_threshold
        return R_batch, float(to_numpy(xp.mean(best_threshold)))


@DECONVOLUTION_METHODS.register("tikhonov", config=TikhonovConfig)
class TikhonovFitter(BaseDeconvolver):
    """Tikhonov regularization for DSC deconvolution.

    Uses Tikhonov filtering: filter_i = S_i / (S_i^2 + lambda^2), with one
    fixed lambda for all voxels. Uses a block-circulant convolution matrix.

    Parameters
    ----------
    lambda_ : float
        Regularization parameter, above 0, in the units of the singular
        values of the AIF convolution matrix.

    Raises
    ------
    DataValidationError
        If ``lambda_`` is not above 0.

    References
    ----------
    .. [1] Calamante F, Gadian DG, Connelly A. Quantification of
       bolus-tracking MRI: improved characterization of the tissue
       residue function using Tikhonov regularization. MRM
       2003;50(6):1237-1247.
    """

    fitting_method_name = "tikhonov"
    name = "Tikhonov regularization"
    reference = (
        "Calamante F, Gadian DG, Connelly A. Quantification of "
        "bolus-tracking MRI: improved characterization of the tissue "
        "residue function using Tikhonov regularization. MRM "
        "2003;50(6):1237-1247."
    )

    def __init__(self, lambda_: float = 0.1) -> None:
        self.lambda_ = check_positive("lambda_", lambda_)

    def solve_residue(
        self,
        model: BoundDSCModel,
        observed_batch: NDArray[np.floating[Any]],
    ) -> tuple[NDArray[np.floating[Any]], float | None]:
        """Recover the residue functions via Tikhonov-filtered SVD.

        Applies the filter S_i / (S_i^2 + lambda^2) to the singular values.

        Parameters
        ----------
        model : BoundDSCModel
            Bound DSC model with pre-computed SVD.
        observed_batch : NDArray
            Observed concentration curves, zero-padded to the matrix size,
            shape ``(m, n_voxels)``.

        Returns
        -------
        residue : NDArray
            Full solutions, shape ``(m, n_voxels)``.
        threshold_used : None
            The method does not truncate the singular values.
        """
        xp = get_array_module(observed_batch)
        U, S, Vh = model.svd
        filter_factors = S / (S**2 + self.lambda_**2)

        UtC = U.T @ observed_batch
        residue: NDArray[np.floating[Any]] = Vh.T @ (
            filter_factors[:, xp.newaxis] * UtC
        )
        return residue, None


def _truncated_solve(
    model: BoundDSCModel,
    observed_batch: NDArray[np.floating[Any]],
    threshold: float,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Invert with the singular values below ``threshold * S_max`` removed."""
    U, S, Vh = model.svd
    s_max = S[0]
    S_inv = xp.where(threshold * s_max < S, 1.0 / S, 0.0)

    UtC = U.T @ observed_batch
    residue: NDArray[np.floating[Any]] = Vh.T @ (S_inv[:, xp.newaxis] * UtC)
    return residue


__all__ = [
    "CSVDConfig",
    "CSVDFitter",
    "OSVDConfig",
    "OSVDFitter",
    "SSVDConfig",
    "SSVDFitter",
    "TikhonovConfig",
    "TikhonovFitter",
]
