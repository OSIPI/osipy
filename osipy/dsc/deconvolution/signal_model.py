"""DSC perfusion forward model and binding adapter.

Implements ``C(t) = CBF * AIF(t) * R(t)`` (convolution) as a
``BaseSignalModel`` with pre-computed SVD via ``BoundDSCModel``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, override

from osipy.common.backend.array_module import get_array_module
from osipy.common.exceptions import DataValidationError
from osipy.common.models.base import BaseSignalModel
from osipy.common.models.fittable import BaseBoundModel

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class DSCConvolutionModel(BaseSignalModel):
    """DSC perfusion forward model: C(t) = CBF * AIF(t) * R(t).

    Parameters are CBF (mL/100g/min), MTT (s), and the arterial delay
    ``delay`` (s), symbol Ta (OSIPI: Q.PH1.007).

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Ostergaard L et al. MRM 1996;36(5):715-725.
    """

    name = "DSC Convolution"
    reference = "Ostergaard L et al. MRM 1996;36(5):715-725."
    parameters: ClassVar[list[str]] = ["CBF", "MTT", "delay"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {
        "CBF": "mL/100g/min",
        "MTT": "s",
        "delay": "s",
    }
    """Unit of each parameter."""

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "CBF": (0.0, 1000.0),
            "MTT": (0.0, 60.0),
            "delay": (0.0, 30.0),
        }


class BoundDSCModel(BaseBoundModel):
    """DSC model with AIF and time bound, SVD pre-computed.

    Pre-computes the SVD of the AIF convolution matrix once. The
    fitter uses the pre-computed SVD components to recover R(t)
    via regularized inversion.

    Parameters
    ----------
    model : DSCConvolutionModel
        The signal model.
    aif : NDArray
        Arterial input function (delta-R2*), shape ``(n_timepoints,)``.
    time : NDArray
        Time points in seconds, shape ``(n_timepoints,)``.
    matrix_type : str
        ``'circulant'`` (default, delay-insensitive) or ``'toeplitz'`` (causal).
    fixed : dict[str, float] | None
        Parameters to fix.

    Raises
    ------
    DataValidationError
        If ``matrix_type`` is not ``'circulant'`` or ``'toeplitz'``.
    """

    def __init__(
        self,
        model: DSCConvolutionModel,
        aif: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        matrix_type: str = "circulant",
        fixed: dict[str, float] | None = None,
    ) -> None:
        super().__init__(model, fixed)
        from osipy.dsc.deconvolution.svd import (
            _build_circulant_matrix_xp,
            _build_toeplitz_matrix_xp,
        )

        xp = get_array_module(aif)
        self._aif = xp.asarray(aif)
        self._time = xp.asarray(time)
        n = len(time)
        dt = float(time[1] - time[0]) if n > 1 else 1.0
        self._dt = dt
        self._n_timepoints = n

        if matrix_type == "circulant":
            A = _build_circulant_matrix_xp(self._aif, n, xp) * dt
        elif matrix_type == "toeplitz":
            A = _build_toeplitz_matrix_xp(self._aif, n, xp) * dt
        else:
            msg = f"matrix_type must be 'circulant' or 'toeplitz', got {matrix_type!r}"
            raise DataValidationError(msg)

        self._U, self._S, self._Vh = xp.linalg.svd(A, full_matrices=False)

    @property
    def dt(self) -> float:
        """Return the time step in seconds."""
        return self._dt

    @property
    def aif(self) -> NDArray[np.floating[Any]]:
        """Return the arterial input function, shape ``(n_timepoints,)``."""
        return self._aif

    @property
    def n_timepoints(self) -> int:
        """Return the number of time points of a curve.

        The circulant convolution matrix has ``2 * n_timepoints`` rows.
        """
        return self._n_timepoints

    @property
    def svd(
        self,
    ) -> tuple[
        NDArray[np.floating[Any]],
        NDArray[np.floating[Any]],
        NDArray[np.floating[Any]],
    ]:
        """Return the SVD ``(U, S, Vh)`` of the AIF convolution matrix.

        The matrix is ``U @ diag(S) @ Vh``, and it includes the factor
        ``dt``. ``S`` is in descending order. The matrix is ``n`` x ``n``
        for ``'toeplitz'`` and ``2n`` x ``2n`` for ``'circulant'``, where
        ``n`` is ``n_timepoints``.
        """
        return self._U, self._S, self._Vh

    @override
    def ensure_device(self, xp: Any) -> None:
        super().ensure_device(xp)
        self._aif = xp.asarray(self._aif)
        self._time = xp.asarray(self._time)
        self._U = xp.asarray(self._U)
        self._S = xp.asarray(self._S)
        self._Vh = xp.asarray(self._Vh)

    def predict_array_batch(
        self,
        free_params_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Forward model: reconstruct C(t) from CBF, MTT, delay.

        Parameters
        ----------
        free_params_batch : NDArray
            Free parameter values, shape ``(n_free, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Predicted concentration, shape ``(n_timepoints, n_voxels)``.
        """
        full_params = self._expand_params(free_params_batch, xp)
        all_names = self._model.parameters

        cbf = full_params[all_names.index("CBF"), :]
        mtt = full_params[all_names.index("MTT"), :]
        delay = full_params[all_names.index("delay"), :]

        # Build R(t) = exp(-t/MTT) shifted by the delay
        t = self._time[:, xp.newaxis]  # (n_t, 1)
        dt_arr = t - delay[xp.newaxis, :]  # (n_t, n_voxels)
        mtt_safe = xp.maximum(mtt[xp.newaxis, :], 1e-10)
        R = xp.where(dt_arr >= 0, xp.exp(-dt_arr / mtt_safe), 0.0)

        # C(t) = CBF * A @ R (convolution via pre-computed matrix).
        # For the circulant matrix (2*n_t x 2*n_t), R must be zero-padded
        # before applying the operator.
        R_padded = _pad_to_matrix_size(R, self._U.shape[0], xp)
        A = (self._U @ (self._S[:, xp.newaxis] * (self._Vh @ R_padded)))[
            : self._n_timepoints
        ]
        return cbf[xp.newaxis, :] * A

    def get_initial_guess_batch(
        self,
        observed_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Compute initial guesses from signal shape.

        Parameters
        ----------
        observed_batch : NDArray
            Observed data, shape ``(n_timepoints, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Initial guesses, shape ``(n_free, n_voxels)``.
        """
        _n_t, n_voxels = observed_batch.shape
        all_names = self._model.parameters

        full_guess = xp.zeros((len(all_names), n_voxels), dtype=observed_batch.dtype)

        # CBF initial: from peak of deconvolved signal
        peak_conc = xp.max(observed_batch, axis=0)
        aif_peak = xp.max(self._aif)
        cbf_init = xp.where(aif_peak > 0, peak_conc / (aif_peak + 1e-10), 10.0)
        full_guess[all_names.index("CBF"), :] = cbf_init

        # MTT initial: 4 seconds
        full_guess[all_names.index("MTT"), :] = 4.0

        # Delay initial: from TTP
        peak_idx = xp.argmax(observed_batch, axis=0)
        delay_init = self._time[peak_idx]
        full_guess[all_names.index("delay"), :] = delay_init

        return self._select_free(full_guess, xp)


def _pad_to_matrix_size(
    arr: NDArray[np.floating[Any]],
    target_len: int,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Zero-pad ``arr`` (n_t, n_voxels) along axis 0 to ``target_len`` rows.

    No-op if already at ``target_len`` (the Toeplitz case, where the AIF
    matrix is ``n x n`` rather than the circulant ``2n x 2n``).
    """
    n_t = arr.shape[0]
    if n_t == target_len:
        return arr
    padded = xp.zeros((target_len, arr.shape[1]), dtype=arr.dtype)
    padded[:n_t] = arr
    return padded


__all__ = ["BoundDSCModel", "DSCConvolutionModel"]
