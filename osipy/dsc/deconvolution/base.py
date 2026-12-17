"""Base class for DSC deconvolution methods.

Deconvolution recovers the tissue residue function R(t) from the observed
concentration-time curve C(t) and the arterial input function (AIF):

    C(t) = CBF * AIF(t) ** R(t)

where ** denotes convolution. The residue function describes the fraction of
tracer still present in the tissue at time t after an ideal bolus injection.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for
   contrast agent-based perfusion MRI: A consensus guidelines report from
   the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI).
   MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from osipy.common.backend.array_module import get_array_module
from osipy.common.fitting.base import BaseFitter

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.models.fittable import FittableModel
    from osipy.dsc.deconvolution.signal_model import BoundDSCModel


def _extract_perfusion_params(
    solution: NDArray[np.floating[Any]],
    model: BoundDSCModel,
    xp: Any,
) -> tuple[
    NDArray[np.floating[Any]],
    NDArray[np.floating[Any]],
    NDArray[np.floating[Any]],
]:
    """Derive CBF, MTT and the arterial delay from the deconvolution solution.

    ``solution`` is the full solution ``f`` of the deconvolution, shape
    ``(L, n_voxels)``, with ``L = n`` for a Toeplitz matrix and ``L = 2n``
    for a circulant matrix. The values below 0 stay in ``f``.

    - CBF is the maximum of ``f`` (Wu 2003, after Eq. [6]).
    - The delay is ``m * dt`` for the position ``m`` of that maximum. For a
      circulant matrix, ``m >= L/2`` gives the negative delay
      ``-(L - m) * dt`` (Wu 2003, Methods).
    - MTT is the area under ``f`` divided by its maximum, in seconds. For a
      circulant matrix, the area of ``f`` is the ratio of the areas of the
      tissue curve and the AIF, thus MTT is CBV / CBF (central volume
      theorem, Wu 2003, Methods).

    Each result has shape ``(n_voxels,)``. A voxel with CBF <= 0 gets MTT 0.
    MTT is negative where the area under ``f`` is negative. The caller
    flags such a voxel (``compute_perfusion_maps`` excludes it from the
    quality mask).
    """
    L = solution.shape[0]
    n = model.n_timepoints
    dt = model.dt

    cbf = xp.max(solution, axis=0)
    m = xp.argmax(solution, axis=0)
    if n < L:
        m = xp.where(m < L // 2, m, m - L)
    delay = m.astype(solution.dtype) * dt

    # The safe divisor keeps 0 / 0 out of a voxel with CBF 0.
    area = xp.sum(solution, axis=0) * dt
    mtt = xp.where(cbf > 0, area / xp.where(cbf > 0, cbf, 1.0), 0.0)
    return cbf, mtt, delay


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
    r2: NDArray[np.floating[Any]] = xp.where(
        ss_tot > 0, 1.0 - ss_res / (ss_tot + 1e-10), 0.0
    )
    return r2


def _reconstruct_r2(
    observed: NDArray[np.floating[Any]],
    solution: NDArray[np.floating[Any]],
    model: BoundDSCModel,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Compute R2 of the curve that the solution gives.

    ``solution`` is the full solution, shape ``(L, n_voxels)``, with its
    values below 0. The reconstruction keeps the first ``n`` points.
    """
    n_t = observed.shape[0]
    U, S, Vh = model.svd
    recon = (U @ (S[:, xp.newaxis] * (Vh @ solution)))[:n_t]
    return _compute_r2(observed, recon, xp)


@dataclass
class DeconvolutionResult:
    """Result of deconvolution.

    Attributes
    ----------
    residue_function : NDArray
        Estimated residue function R(t) scaled by CBF: the full solution of
        the deconvolution, with its values below 0. The shape is
        (..., L), with ``L = n_timepoints`` for a Toeplitz matrix (sSVD) and
        ``L = 2 * n_timepoints`` for a circulant matrix. For a circulant
        matrix, point ``m`` is at time ``m * dt`` for ``m < L/2`` and at
        time ``-(L - m) * dt`` for ``m >= L/2`` (Wu 2003). Thus the maximum,
        which gives CBF, is always in this array.
    cbf : NDArray
        Cerebral blood flow (OSIPI: Q.PH1.003), the maximum of the full
        solution (Wu 2003), shape (...). Units depend on input scaling.
    mtt : NDArray
        Mean transit time (OSIPI: Q.PH1.006), the area under the full
        solution divided by its maximum, shape (...). The values of the
        solution below 0 are part of the area. Units are the units of the
        time input. A voxel with CBF <= 0 has MTT 0. MTT is negative where
        the area is negative: such a voxel is not valid, and the caller
        must exclude it.
    delay : NDArray
        Arterial delay Ta (OSIPI: Q.PH1.007), the time of the maximum of the
        solution, shape (...). For a circulant matrix it is negative when
        the tissue curve arrives before the AIF (Wu 2003).
    threshold_used : float | None
        SVD truncation threshold that the method used, as a fraction of the
        largest singular value. For a method that selects a threshold for
        each voxel, this is the mean. None if the method does not truncate.
    """

    residue_function: NDArray[np.floating[Any]]
    cbf: NDArray[np.floating[Any]]
    mtt: NDArray[np.floating[Any]]
    delay: NDArray[np.floating[Any]]
    threshold_used: float | None


class BaseDeconvolver(BaseFitter):
    """Abstract base class for deconvolution methods.

    A deconvolver is a fitter for ``BoundDSCModel``. That model holds the
    SVD of the AIF convolution matrix. A subclass regularizes the inversion
    in ``solve_residue()``. For a circulant matrix (``2n`` x ``2n``), the
    base class zero-pads each curve to ``2n`` points before
    ``solve_residue()``. The base class derives CBF (OSIPI: Q.PH1.003) and
    the arterial delay Ta (OSIPI: Q.PH1.007) from the full solution, and MTT
    (OSIPI: Q.PH1.006) as the area under the full solution divided by its
    maximum. The returned residue function is the full solution, with its
    values below 0. Thus a subclass implements only
    ``solve_residue()``
    and the ``name`` and ``reference`` properties.

    There are two ways to use a deconvolver:

    - ``fit_image()`` (from ``BaseFitter``) returns ``ParameterMap`` objects
      for CBF, MTT and ``delay``. ``compute_perfusion_maps`` and the pipeline use
      it.
    - ``deconvolve()`` returns a ``DeconvolutionResult`` that also holds the
      residue function.

    Attributes
    ----------
    matrix_type : {"circulant", "toeplitz"}
        Convolution matrix that the method needs. ``bind()`` builds the
        ``BoundDSCModel`` with this value.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """

    matrix_type: ClassVar[Literal["circulant", "toeplitz"]] = "circulant"

    @abstractmethod
    def solve_residue(
        self,
        model: BoundDSCModel,
        observed_batch: NDArray[np.floating[Any]],
    ) -> tuple[NDArray[np.floating[Any]], float | None]:
        """Recover the residue functions of a batch of voxels.

        Parameters
        ----------
        model : BoundDSCModel
            Bound DSC model with pre-computed SVD.
        observed_batch : NDArray
            Observed concentration curves, zero-padded to the size of the
            convolution matrix: shape ``(m, n_voxels)``, where ``m`` is
            ``n_timepoints`` for a Toeplitz matrix and ``2 * n_timepoints``
            for a circulant matrix.

        Returns
        -------
        residue : NDArray
            Residue functions scaled by CBF, shape ``(m, n_voxels)``. The
            caller keeps the first ``n_timepoints`` points. Values below 0
            are not removed.
        threshold_used : float | None
            SVD truncation threshold (the mean of the voxels for a per-voxel
            threshold), or None if the method does not truncate.
        """
        ...

    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Deconvolve a batch of voxels and derive CBF, MTT and the delay.

        Parameters
        ----------
        model : FittableModel
            Bound DSC model with pre-computed SVD (``BoundDSCModel``).
        observed_batch : NDArray
            Observed concentration curves, shape ``(n_timepoints, n_voxels)``.
        bounds_override : dict or None
            Not used by deconvolution; accepted for interface compatibility.

        Returns
        -------
        params : NDArray
            Fitted [CBF, MTT, delay], shape ``(3, n_voxels)``.
        r2 : NDArray
            R-squared of the curve that the residue function gives, shape
            ``(n_voxels,)``.
        converged : NDArray
            Boolean flags, shape ``(n_voxels,)``. Deconvolution is not
            iterative, thus each flag is True.
        """
        xp = get_array_module(observed_batch)
        _n_t, n_voxels = observed_batch.shape
        bound = cast("BoundDSCModel", model)

        solution = self._solve_padded(bound, observed_batch)[0]

        cbf, mtt, delay = _extract_perfusion_params(solution, bound, xp)
        params = xp.stack([cbf, mtt, delay])

        r2 = _reconstruct_r2(observed_batch, solution, bound, xp)
        converged = xp.ones(n_voxels, dtype=bool)
        return params, r2, converged

    def bind(
        self,
        aif: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
    ) -> BoundDSCModel:
        """Return the DSC model bound to ``aif`` and ``time`` for this method.

        Parameters
        ----------
        aif : NDArray[np.floating]
            Arterial input function, shape ``(n_timepoints,)``.
        time : NDArray[np.floating]
            Time points in seconds, shape ``(n_timepoints,)``.

        Returns
        -------
        BoundDSCModel
            Model with the convolution matrix of ``matrix_type``.
        """
        from osipy.dsc.deconvolution.signal_model import (
            BoundDSCModel,
            DSCConvolutionModel,
        )

        return BoundDSCModel(
            DSCConvolutionModel(), aif, time, matrix_type=self.matrix_type
        )

    def deconvolve(
        self,
        concentration: NDArray[np.floating[Any]],
        aif: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
    ) -> DeconvolutionResult:
        """Perform deconvolution and keep the residue function.

        Parameters
        ----------
        concentration : NDArray[np.floating]
            Tissue concentration curves, shape (..., n_timepoints).
        aif : NDArray[np.floating]
            Arterial input function, shape (n_timepoints,).
        time : NDArray[np.floating]
            Time points in seconds.
        mask : NDArray[np.bool_] | None
            Brain mask, shape (...). If None, all voxels are used.

        Returns
        -------
        DeconvolutionResult
            Residue function and derived perfusion parameters. Voxels
            outside the mask hold 0.
        """
        xp = get_array_module(concentration, aif, time)
        concentration = xp.asarray(concentration)
        aif = xp.asarray(aif)
        time = xp.asarray(time)

        spatial_shape = concentration.shape[:-1]
        n_timepoints = concentration.shape[-1]
        mask = xp.ones(spatial_shape, dtype=bool) if mask is None else xp.asarray(mask)

        model = self.bind(aif, time)

        flat_conc = concentration.reshape(-1, n_timepoints)
        flat_mask = mask.ravel()
        masked_conc = flat_conc[flat_mask]  # (n_masked, n_timepoints)

        solution, threshold_used = self._solve_padded(model, masked_conc.T)
        masked_cbf, masked_mtt, masked_delay = _extract_perfusion_params(
            solution, model, xp
        )
        residue = xp.zeros(
            (flat_conc.shape[0], solution.shape[0]), dtype=concentration.dtype
        )
        residue[flat_mask] = solution.T
        n_flat = flat_conc.shape[0]
        cbf = xp.zeros(n_flat, dtype=concentration.dtype)
        cbf[flat_mask] = masked_cbf
        mtt = xp.zeros(n_flat, dtype=concentration.dtype)
        mtt[flat_mask] = masked_mtt
        delay = xp.zeros(n_flat, dtype=concentration.dtype)
        delay[flat_mask] = masked_delay

        return DeconvolutionResult(
            residue_function=residue.reshape((*spatial_shape, solution.shape[0])),
            cbf=cbf.reshape(spatial_shape),
            mtt=mtt.reshape(spatial_shape),
            delay=delay.reshape(spatial_shape),
            threshold_used=threshold_used,
        )

    def _solve_padded(
        self,
        model: BoundDSCModel,
        observed_batch: NDArray[np.floating[Any]],
    ) -> tuple[NDArray[np.floating[Any]], float | None]:
        """Run ``solve_residue()`` on curves zero-padded to the matrix size.

        ``observed_batch`` has shape ``(n_timepoints, n_voxels)``. The
        result is the full solution, shape ``(L, n_voxels)`` (Wu 2003:
        ``g`` is the zero-padded tissue curve, ``f`` the solution).
        """
        from osipy.dsc.deconvolution.signal_model import _pad_to_matrix_size

        xp = get_array_module(observed_batch)
        U, _S, _Vh = model.svd
        padded = _pad_to_matrix_size(observed_batch, U.shape[0], xp)
        return self.solve_residue(model, padded)


__all__ = ["BaseDeconvolver", "DeconvolutionResult"]
