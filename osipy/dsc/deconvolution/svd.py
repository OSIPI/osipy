"""Matrix and oscillation helpers for SVD-based DSC deconvolution.

This module builds the AIF convolution matrices and computes the oscillation
index of a residue function. The deconvolution methods that use these
helpers are in ``osipy.dsc.deconvolution.svd_fitters``.

GPU/CPU Agnostic:
    Uses the array module ``xp`` (numpy or cupy) that the caller passes.

NO scipy dependency.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Ostergaard L et al. (1996). High resolution measurement of cerebral blood
   flow using intravascular tracer bolus passages. Part I: Mathematical
   approach and statistical analysis. Magn Reson Med 36(5):715-725.
.. [3] Wu O et al. (2003). Tracer arrival timing-insensitive technique for
   estimating flow in MR perfusion-weighted imaging using singular value
   decomposition with a block-circulant deconvolution matrix.
   Magn Reson Med 50(1):164-174.
.. [4] Dickie BR et al. (2024). A community-endorsed open-source lexicon for
   contrast agent-based perfusion MRI: A consensus guidelines report from the
   ISMRM Open Science Initiative for Perfusion Imaging (OSIPI). Magn Reson Med
   91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def _compute_oscillation_index_batch(
    r: NDArray[np.floating[Any]],
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Compute the oscillation index of each residue function (Wu Eq. 6).

    ``r`` has shape (n_voxels, L) and holds the full solution of the
    deconvolution (L = 2n for the circulant matrix). The index is
    ``O = 1 / (L * f_max) * sum_{k=2}^{L-1} |f(k) - 2 f(k-1) + f(k-2)|``,
    where ``f_max`` is the maximum of ``f``. A voxel with ``f_max <= 1e-10``
    gets 0. The result has shape (n_voxels,).

    References
    ----------
    .. [1] Wu O et al. MRM 2003;50(1):164-174, Eq. [6].
    """
    L = r.shape[1]
    f_max = xp.max(r, axis=1)  # (n_voxels,)
    second_diff = xp.sum(xp.abs(r[:, 2:] - 2.0 * r[:, 1:-1] + r[:, :-2]), axis=1)
    safe_max = xp.where(f_max > 1e-10, f_max, 1.0)
    oi: NDArray[np.floating[Any]] = xp.where(
        f_max > 1e-10,
        second_diff / (L * safe_max),
        0.0,
    )
    return oi


def _filtered_aif_column(
    aif: NDArray[np.floating[Any]],
    length: int,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Return the first column of the AIF matrix, without the factor dt.

    The AIF is zero-padded to ``length`` points, and each element is
    ``(Ca(t_{k-1}) + 4 Ca(t_k) + Ca(t_{k+1})) / 6`` with ``Ca = 0`` outside
    the padded series (Ostergaard 1996, Eq. [14]; Wu 2003, Eq. [5]).
    """
    n = aif.shape[0]
    padded = xp.zeros(length + 2, dtype=aif.dtype)
    padded[1 : n + 1] = aif
    column: NDArray[np.floating[Any]] = (
        padded[:-2] + 4.0 * padded[1:-1] + padded[2:]
    ) / 6.0
    return column


def _build_circulant_matrix_xp(
    aif: NDArray[np.floating[Any]],
    n: int,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Build the ``2n`` x ``2n`` block-circulant convolution matrix of ``aif``.

    ``d[i, j] = a[(i - j) mod L]`` with ``L = 2n``, where ``a`` is the first
    column of the AIF matrix with the AIF zero-padded to ``L`` points (Wu
    2003, Eq. [5] and the definition of D). The upper-left ``n`` x ``n``
    block is the Toeplitz matrix. The other blocks hold the wraparound terms
    that make the deconvolution insensitive to the delay of the tissue curve.
    A curve must be zero-padded to ``L`` points before it is multiplied with
    this matrix or its inverse. The factor dt is not included.
    """
    L = 2 * n
    column = _filtered_aif_column(aif, L, xp)
    idx = (xp.arange(L)[:, None] - xp.arange(L)[None, :]) % L
    A: NDArray[np.floating[Any]] = column[idx]
    return A


def _build_toeplitz_matrix_xp(
    aif: NDArray[np.floating[Any]],
    n: int,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Build the ``n`` x ``n`` lower-triangular Toeplitz convolution matrix.

    ``a[i, j] = (Ca(t_{i-j-1}) + 4 Ca(t_{i-j}) + Ca(t_{i-j+1})) / 6`` for
    ``j <= i`` and 0 otherwise (Ostergaard 1996, Eq. [14]; Wu 2003, Eq. [5]).
    The factor dt is not included.
    """
    column = _filtered_aif_column(aif, n, xp)
    row_idx = xp.arange(n)[:, None]
    col_idx = xp.arange(n)[None, :]
    diff = row_idx - col_idx
    A: NDArray[np.floating[Any]] = xp.where(diff >= 0, column[diff], 0.0)
    return A
