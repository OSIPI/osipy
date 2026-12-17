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
    observed: NDArray[np.floating[Any]],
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
    for a circulant matrix. ``observed`` has shape ``(n, n_voxels)``.

    - CBF is the maximum of ``f`` (Wu 2003, after Eq. [6]).
    - The delay is ``m * dt`` for the position ``m`` of that maximum. For a
      circulant matrix, ``m >= L/2`` gives the negative delay
      ``-(L - m) * dt`` (Wu 2003, Methods).
    - MTT is CBV / CBF (central volume theorem, Wu 2003, Methods), with CBV
      the ratio of the integrals of the tissue curve and the AIF.

    Each result has shape ``(n_voxels,)``. A voxel with CBF <= 0 gets MTT 0.
    """
    L = solution.shape[0]
    n = model.n_timepoints
    dt = model.dt

    cbf = xp.max(solution, axis=0)
    m = xp.argmax(solution, axis=0)
    if L > n:
        m = xp.where(m < L // 2, m, m - L)
    delay = m.astype(solution.dtype) * dt

    aif_integral = xp.trapezoid(model.aif, dx=dt)
    cbv = xp.trapezoid(observed, dx=dt, axis=0) / aif_integral
    # The safe divisor keeps 0 / 0 out of a voxel with CBF 0.
    mtt = xp.where(cbf > 0, cbv / xp.where(cbf > 0, cbf, 1.0), 0.0)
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

    ``solution`` is the full solution, shape ``(L, n_voxels)``. Values
    below 0 are set to 0 before the forward operator. The reconstruction
    keeps the first ``n`` points.
    """
    n_t = observed.shape[0]
    U, S, Vh = model.svd
    f_nn = xp.maximum(solution, 0.0)
    recon = (U @ (S[:, xp.newaxis] * (Vh @ f_nn)))[:n_t]
    return _compute_r2(observed, recon, xp)


@dataclass
class DeconvolutionResult:
    """Result of deconvolution.

    Attributes
    ----------
    residue_function : NDArray
        Estimated residue function R(t), shape (..., n_timepoints). Values
        below 0 are set to 0.
    cbf : NDArray
        Cerebral blood flow (OSIPI: Q.PH1.003), max of scaled R(t),
        shape (...). Units depend on input scaling.
    mtt : NDArray
        Mean transit time (OSIPI: Q.PH1.006), area/max of R(t),
        shape (...). Units are same as time input.
    delay : NDArray
        Arterial delay Ta (OSIPI: Q.PH1.007) relative to AIF, shape (...).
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
    ``solve_residue()`` and keeps the first ``n`` points of the residue
    function. The base class derives CBF (OSIPI: Q.PH1.003),
    MTT (OSIPI: Q.PH1.006) and arterial delay Ta (OSIPI: Q.PH1.007) from the
    residue function. Thus a subclass implements only ``solve_residue()``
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

        cbf, mtt, delay = _extract_perfusion_params(
            solution, observed_batch, bound, xp
        )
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
            solution, masked_conc.T, model, xp
        )
        masked_residue = xp.maximum(solution[:n_timepoints].T, 0.0)

        residue = xp.zeros_like(flat_conc)
        residue[flat_mask] = masked_residue
        n_flat = flat_conc.shape[0]
        cbf = xp.zeros(n_flat, dtype=concentration.dtype)
        cbf[flat_mask] = masked_cbf
        mtt = xp.zeros(n_flat, dtype=concentration.dtype)
        mtt[flat_mask] = masked_mtt
        delay = xp.zeros(n_flat, dtype=concentration.dtype)
        delay[flat_mask] = masked_delay

        return DeconvolutionResult(
            residue_function=residue.reshape(concentration.shape),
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
