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
    """Compute the oscillation index of each residue function.

    ``r`` has shape (n_voxels, n_timepoints). The result has shape (n_voxels,).
    """
    r_max = xp.max(xp.abs(r), axis=1)  # (n_voxels,)
    n_t = r.shape[1]

    diff_sum = xp.sum(xp.abs(r[:, 1:] - r[:, :-1]), axis=1)  # (n_voxels,)

    oi: NDArray[np.floating[Any]] = xp.where(
        r_max > 1e-10,
        diff_sum / (r_max * n_t),
        0.0,
    )
    return oi


def _build_circulant_matrix_xp(
    aif: NDArray[np.floating[Any]],
    n: int,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Build the ``2n`` x ``2n`` block-circulant convolution matrix of ``aif``.

    The AIF is zero-padded to ``2n`` points. Its upper-left ``n`` x ``n``
    block is the lower-triangular Toeplitz matrix. The other blocks hold the
    wraparound terms that make the deconvolution insensitive to the delay
    of the tissue curve. A curve must be zero-padded to ``2n`` points before
    it is multiplied with this matrix or its inverse.
    """
    # Pad AIF to double length for circulant
    aif_padded = xp.zeros(2 * n, dtype=aif.dtype)
    aif_padded[:n] = aif

    # Build circulant matrix using index arithmetic:
    # A[i,j] = aif_padded[(i-j) mod 2n]
    idx = (xp.arange(2 * n)[:, None] - xp.arange(2 * n)[None, :]) % (2 * n)
    A: NDArray[np.floating[Any]] = aif_padded[idx]
    return A


def _build_toeplitz_matrix_xp(
    aif: NDArray[np.floating[Any]],
    n: int,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Build the ``n`` x ``n`` lower-triangular Toeplitz convolution matrix of ``aif``."""
    # A[i,j] = aif[i-j] for j <= i, else 0 (lower-triangular Toeplitz)
    row_idx = xp.arange(n)[:, None]
    col_idx = xp.arange(n)[None, :]
    diff = row_idx - col_idx
    A: NDArray[np.floating[Any]] = xp.where(diff >= 0, aif[diff], 0.0)
    return A
