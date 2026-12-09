"""T1 mapping binding adapters for the shared fitting infrastructure.

``BoundSPGRModel``, ``BoundLookLockerModel`` and ``BoundHIFIModel`` wrap the
corresponding signal models together with their fixed independent variables
(flip angles / TR, inversion times, per-volume acquisition description),
producing ``FittableModel`` instances that the shared
``LevenbergMarquardtFitter`` can use.

All provide analytical Jacobians for efficient convergence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.exceptions import DataValidationError
from osipy.common.models.fittable import BaseBoundModel

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.dce.t1_mapping.models import (
        HIFISignalModel,
        LookLockerSignalModel,
        SPGRSignalModel,
    )


class BoundSPGRModel(BaseBoundModel):
    """SPGR model with flip angles and TR bound.

    Wraps an ``SPGRSignalModel`` so the fitter only sees
    free parameters [T1, M0].

    Parameters
    ----------
    model : SPGRSignalModel
        SPGR signal model.
    flip_angles_rad : NDArray
        Flip angles in radians.
    tr : float
        Repetition time in milliseconds.
    fixed : dict[str, float] | None
        Parameters to fix at constant values during fitting.
    """

    def __init__(
        self,
        model: SPGRSignalModel,
        flip_angles_rad: NDArray[np.floating[Any]],
        tr: float,
        fixed: dict[str, float] | None = None,
    ) -> None:
        super().__init__(model, fixed)
        xp = get_array_module(flip_angles_rad)
        self._flip_angles_rad = xp.asarray(flip_angles_rad)
        self._tr = tr
        # Precompute trig values
        self._sin_fa = xp.sin(self._flip_angles_rad)
        self._cos_fa = xp.cos(self._flip_angles_rad)

    def ensure_device(self, xp: Any) -> None:
        """Transfer flip angle arrays to the target device."""
        super().ensure_device(xp)
        self._flip_angles_rad = xp.asarray(self._flip_angles_rad)
        self._sin_fa = xp.asarray(self._sin_fa)
        self._cos_fa = xp.asarray(self._cos_fa)

    def predict_array_batch(
        self,
        free_params_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Predict SPGR signal for a batch of voxels.

        Parameters
        ----------
        free_params_batch : NDArray
            Free parameter values, shape ``(n_free, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Predicted signal, shape ``(n_fa, n_voxels)``.
        """
        full_params = self._expand_params(free_params_batch, xp)

        # Extract parameters: full_params shape (n_all, n_voxels)
        all_params = self._model.parameters
        t1_idx = all_params.index("T1")
        m0_idx = all_params.index("M0")

        t1 = full_params[t1_idx, :]  # (n_voxels,)
        m0 = full_params[m0_idx, :]  # (n_voxels,)

        # Clamp T1 to avoid numerical issues
        t1_safe = xp.clip(t1, 1.0, 50000.0)

        # E1 = exp(-TR / T1): (n_voxels,)
        e1 = xp.exp(-self._tr / t1_safe)

        # S = M0 * sin(a) * (1 - E1) / (1 - E1 * cos(a))
        # Broadcasting: (1, n_voxels) and (n_fa, 1)
        sin_fa = self._sin_fa[:, xp.newaxis]  # (n_fa, 1)
        cos_fa = self._cos_fa[:, xp.newaxis]  # (n_fa, 1)
        e1_row = e1[xp.newaxis, :]  # (1, n_voxels)
        m0_row = m0[xp.newaxis, :]  # (1, n_voxels)

        one_minus_e1 = 1.0 - e1_row
        denom = 1.0 - e1_row * cos_fa
        denom = xp.where(xp.abs(denom) < 1e-10, 1e-10, denom)

        return m0_row * sin_fa * one_minus_e1 / denom

    def get_initial_guess_batch(
        self,
        observed_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Get initial parameter guesses from data.

        Uses T1=1000 ms and M0=2*max(signal) as defaults.

        Parameters
        ----------
        observed_batch : NDArray
            Observed data, shape ``(n_fa, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Initial guesses, shape ``(n_free, n_voxels)``.
        """
        n_voxels = observed_batch.shape[1]
        all_params = self._model.parameters
        n_all = len(all_params)

        full_guess = xp.zeros((n_all, n_voxels), dtype=observed_batch.dtype)

        t1_idx = all_params.index("T1")
        m0_idx = all_params.index("M0")

        full_guess[t1_idx, :] = 1000.0
        full_guess[m0_idx, :] = 2.0 * xp.max(observed_batch, axis=0)

        if not self._fixed:
            return full_guess

        # Filter to free params only
        free_guess = xp.zeros((self._n_free, n_voxels), dtype=full_guess.dtype)
        for free_idx, all_idx in enumerate(self._free_indices):
            free_guess[free_idx, :] = full_guess[all_idx, :]
        return free_guess

    def compute_jacobian_batch(
        self,
        params_batch: NDArray[np.floating[Any]],
        _predicted: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Compute analytical Jacobian for SPGR model.

        Parameters
        ----------
        params_batch : NDArray
            Free parameter values, shape ``(n_free, n_voxels)``.
        _predicted : NDArray
            Predicted signal (unused, Jacobian computed from params).
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Jacobian, shape ``(n_free, n_fa, n_voxels)``.
        """
        full_params = self._expand_params(params_batch, xp)
        all_params = self._model.parameters
        t1_idx = all_params.index("T1")
        m0_idx = all_params.index("M0")

        t1 = full_params[t1_idx, :]  # (n_voxels,)
        m0 = full_params[m0_idx, :]  # (n_voxels,)
        t1_safe = xp.clip(t1, 1.0, 50000.0)

        e1 = xp.exp(-self._tr / t1_safe)  # (n_voxels,)

        sin_fa = self._sin_fa[:, xp.newaxis]  # (n_fa, 1)
        cos_fa = self._cos_fa[:, xp.newaxis]  # (n_fa, 1)
        e1_row = e1[xp.newaxis, :]  # (1, n_voxels)
        m0_row = m0[xp.newaxis, :]  # (1, n_voxels)

        one_minus_e1 = 1.0 - e1_row
        denom = 1.0 - e1_row * cos_fa
        denom = xp.where(xp.abs(denom) < 1e-10, 1e-10, denom)

        # dS/dM0 = sin(a) * (1 - E1) / (1 - E1 * cos(a))
        dS_dM0 = sin_fa * one_minus_e1 / denom  # (n_fa, n_voxels)

        # dS/dT1 = M0 * sin(a) * dE1/dT1 * d/dE1[(1-E1)/(1-E1*cos)]
        # dE1/dT1 = E1 * TR / T1^2
        # d/dE1[(1-E1)/(1-E1*cos)] = (-v + u*cos) / v^2
        #   where u = 1-E1, v = 1-E1*cos
        #   = (-(1-E1*cos) + (1-E1)*cos) / v^2
        #   = (-1 + cos) / v^2  (simplified: cos - 1 terms cancel)
        # Full: dS/dT1 = M0 * sin(a) * E1 * TR / T1^2 * (cos - 1) / v^2
        #              = -M0 * sin(a) * E1 * TR / T1^2 * (1 - cos) / v^2
        t1_sq = t1_safe**2
        one_minus_cos = 1.0 - cos_fa  # (n_fa, 1)
        denom_sq = denom**2

        dS_dT1 = (
            -m0_row
            * sin_fa
            * e1_row
            * self._tr
            / t1_sq[xp.newaxis, :]
            * one_minus_cos
            / denom_sq
        )  # (n_fa, n_voxels)

        # Build Jacobian: select only free parameter columns
        all_cols = {
            "T1": dS_dT1,
            "M0": dS_dM0,
        }
        return xp.stack([all_cols[p] for p in self._free_params])


class BoundLookLockerModel(BaseBoundModel):
    """Look-Locker model with inversion times bound.

    Wraps a ``LookLockerSignalModel`` so the fitter only sees
    free parameters [T1_star, A, B].

    Parameters
    ----------
    model : LookLockerSignalModel
        Look-Locker signal model.
    ti_times : NDArray
        Inversion times in milliseconds.
    fixed : dict[str, float] | None
        Parameters to fix at constant values during fitting.
    """

    def __init__(
        self,
        model: LookLockerSignalModel,
        ti_times: NDArray[np.floating[Any]],
        fixed: dict[str, float] | None = None,
    ) -> None:
        super().__init__(model, fixed)
        xp = get_array_module(ti_times)
        self._ti_times = xp.asarray(ti_times)

    def ensure_device(self, xp: Any) -> None:
        """Transfer TI times array to the target device."""
        super().ensure_device(xp)
        self._ti_times = xp.asarray(self._ti_times)

    def predict_array_batch(
        self,
        free_params_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Predict Look-Locker signal for a batch of voxels.

        S(TI) = A - B * exp(-TI / T1*)

        Parameters
        ----------
        free_params_batch : NDArray
            Free parameter values, shape ``(n_free, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Predicted signal, shape ``(n_ti, n_voxels)``.
        """
        full_params = self._expand_params(free_params_batch, xp)
        all_params = self._model.parameters
        t1s_idx = all_params.index("T1_star")
        a_idx = all_params.index("A")
        b_idx = all_params.index("B")

        t1_star = full_params[t1s_idx, :]  # (n_voxels,)
        a = full_params[a_idx, :]  # (n_voxels,)
        b = full_params[b_idx, :]  # (n_voxels,)

        t1_star_safe = xp.clip(t1_star, 1.0, 50000.0)

        # Broadcasting: (n_ti, 1) and (1, n_voxels)
        ti = self._ti_times[:, xp.newaxis]  # (n_ti, 1)
        exp_term = xp.exp(-ti / t1_star_safe[xp.newaxis, :])

        return a[xp.newaxis, :] - b[xp.newaxis, :] * exp_term

    def get_initial_guess_batch(
        self,
        observed_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Get initial parameter guesses from data.

        Uses T1*=median(TI), A=max(S), B=max(S)+min(S).

        Parameters
        ----------
        observed_batch : NDArray
            Observed data, shape ``(n_ti, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Initial guesses, shape ``(n_free, n_voxels)``.
        """
        n_voxels = observed_batch.shape[1]
        all_params = self._model.parameters
        n_all = len(all_params)

        full_guess = xp.zeros((n_all, n_voxels), dtype=observed_batch.dtype)

        t1s_idx = all_params.index("T1_star")
        a_idx = all_params.index("A")
        b_idx = all_params.index("B")

        # T1* ~ median of TI times
        median_ti = float(xp.median(self._ti_times))
        full_guess[t1s_idx, :] = median_ti

        # A ~ max signal (steady state)
        a_init = xp.max(observed_batch, axis=0)
        full_guess[a_idx, :] = a_init

        # B ~ A - min(signal) (at TI→0, S≈A-B, so B≈A-min(S))
        b_init = a_init - xp.min(observed_batch, axis=0)
        full_guess[b_idx, :] = xp.maximum(b_init, 1.0)

        if not self._fixed:
            return full_guess

        # Filter to free params only
        free_guess = xp.zeros((self._n_free, n_voxels), dtype=full_guess.dtype)
        for free_idx, all_idx in enumerate(self._free_indices):
            free_guess[free_idx, :] = full_guess[all_idx, :]
        return free_guess

    def compute_jacobian_batch(
        self,
        params_batch: NDArray[np.floating[Any]],
        _predicted: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Compute analytical Jacobian for Look-Locker model.

        Parameters
        ----------
        params_batch : NDArray
            Free parameter values, shape ``(n_free, n_voxels)``.
        _predicted : NDArray
            Predicted signal (unused, Jacobian computed from params).
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Jacobian, shape ``(n_free, n_ti, n_voxels)``.
        """
        full_params = self._expand_params(params_batch, xp)
        all_params = self._model.parameters
        t1s_idx = all_params.index("T1_star")
        b_idx = all_params.index("B")

        t1_star = full_params[t1s_idx, :]  # (n_voxels,)
        b = full_params[b_idx, :]  # (n_voxels,)

        t1_star_safe = xp.clip(t1_star, 1.0, 50000.0)

        ti = self._ti_times[:, xp.newaxis]  # (n_ti, 1)
        exp_term = xp.exp(-ti / t1_star_safe[xp.newaxis, :])  # (n_ti, n_voxels)

        # dS/dA = 1
        n_ti = self._ti_times.shape[0]
        n_voxels = params_batch.shape[1]
        dS_dA = xp.ones((n_ti, n_voxels), dtype=params_batch.dtype)

        # dS/dB = -exp(-TI / T1*)
        dS_dB = -exp_term

        # dS/dT1* = -B * TI / T1*^2 * exp(-TI / T1*)
        t1_star_sq = t1_star_safe**2
        dS_dT1star = -b[xp.newaxis, :] * ti / t1_star_sq[xp.newaxis, :] * exp_term

        # Build Jacobian: select only free parameter columns
        all_cols = {
            "T1_star": dS_dT1star,
            "A": dS_dA,
            "B": dS_dB,
        }
        return xp.stack([all_cols[p] for p in self._free_params])


class BoundHIFIModel(BaseBoundModel):
    """DESPOT1-HIFI model with the per-volume acquisition bound.

    Wraps a ``HIFISignalModel`` so the fitter only sees the free parameters
    [T1, M0, k_fa]. Every volume is described by one entry in each
    per-volume array; a volume with ``ti = NaN`` is a plain SPGR volume, any
    other volume is IR-SPGR.

    With ``beta = k_fa * alpha`` and ``E = exp(-TR / T1)``:

    SPGR (steady state)::

        S = M0 * sin(beta) * (1 - E) / (1 - E * cos(beta))

    IR-SPGR (ideal inversion, ideal spoiling). During the readout train the
    longitudinal magnetization relaxes towards ``M0* = M0 * (1 - E) /
    (1 - E * cos(beta))`` with rate ``1 / T1* = 1 / T1 - ln(cos(beta)) / TR``.
    Requiring the magnetization to repeat from one inversion to the next
    (inversion, delay ``ti``, ``n_readout`` excitations, delay
    ``recovery_delay``)
    gives the magnetization at the start of the train::

        E1 = exp(-n_readout * TR / T1*)
        E2 = exp(-recovery_delay / T1)
        E3 = exp(-ti / T1)
        M1 = (M0 * (1 - 2 * E3 + E2 * E3) - M0* * (1 - E1) * E2 * E3)
             / (1 + E1 * E2 * E3)

    and the magnitude signal when the centre of k-space is sampled::

        S = |M0* + (M1 - M0*) * exp(-kspace_centre * n_readout * TR / T1*)|
            * sin(beta)

    This class is a derivative work of SEPAL 1.3.2 (M. Thrippleton,
    Apache-2.0, https://github.com/mjt320/SEPAL, ``src/sepal/t1_fit.py``;
    see ``NOTICE``). The IR-SPGR expression is adapted from
    ``sepal.t1_fit.irspgr_signal``, and the starting values and the ``k_fa``
    upper bound from ``sepal.t1_fit.HIFI``. Changed here: batched execution on
    the array-module abstraction, milliseconds instead of seconds, flip
    angles in radians, an analytical Jacobian and finite parameter bounds.

    The SPGR expression is the CAPLEX SPGR model (OSIPI: M.SM2.002) with
    ``M0`` as the signal scaling factor S0 (OSIPI: Q.MS1.010). The IR-SPGR
    expression is not a listed CAPLEX model (OSIPI: M.SM2.999), and ``k_fa``
    has no CAPLEX entry.

    SEPAL attributes the readout-train treatment (``T1*``, ``M0*``) to
    Deichmann et al. [2]_. DESPOT1-HIFI itself is from Deoni [1]_; the
    IR-SPGR expression used here is SEPAL's, which describes the readout
    train explicitly, and is not taken from [1]_.

    Parameters
    ----------
    model : HIFISignalModel
        DESPOT1-HIFI signal model.
    flip_angles_rad : NDArray
        Nominal excitation flip angle of each volume in radians.
    tr : NDArray | list[float] | float
        Per volume, in milliseconds: the SPGR repetition time (OSIPI:
        Q.MS1.006), or for IR-SPGR the spacing between readout excitations
        (echo spacing).
    ti : NDArray | None
        Per volume, in milliseconds: delay between the inversion pulse and
        the first readout excitation. ``NaN`` marks an SPGR volume. ``None``
        means all volumes are SPGR. Not the CAPLEX prepulse delay time
        (OSIPI: Q.MS1.008), which runs to the pulse that reads the centre of
        k-space.
    n_readout : NDArray | None
        Per volume: number of readout excitations per inversion. Ignored for
        SPGR volumes.
    recovery_delay : NDArray | None
        Per volume, in milliseconds: delay between the end of the readout
        train and the next inversion pulse. Ignored for SPGR volumes.
    kspace_centre : NDArray | None
        Per volume: position in the readout train at which the centre of
        k-space is sampled, as a fraction of the train (0 for centric,
        0.5 for linear ordering). Ignored for SPGR volumes.
    fixed : dict[str, float] | None
        Parameters to fix at constant values during fitting, e.g.
        ``{"k_fa": 1.0}``.

    Raises
    ------
    DataValidationError
        If the acquisition description is inconsistent.

    References
    ----------
    .. [1] Deoni SCL. J Magn Reson Imaging 2007;26(4):1106-1111.
       doi:10.1002/jmri.21130
    .. [2] Deichmann R et al. NeuroImage 2000;12(1):112-127.
       doi:10.1006/nimg.2000.0601
    .. [3] SEPAL 1.3.2, https://github.com/mjt320/SEPAL
    """

    def __init__(
        self,
        model: HIFISignalModel,
        flip_angles_rad: NDArray[np.floating[Any]],
        tr: NDArray[np.floating[Any]] | list[float] | float,
        ti: NDArray[np.floating[Any]] | list[float] | None = None,
        n_readout: NDArray[np.floating[Any]] | list[float] | None = None,
        recovery_delay: NDArray[np.floating[Any]] | list[float] | None = None,
        kspace_centre: NDArray[np.floating[Any]] | list[float] | None = None,
        fixed: dict[str, float] | None = None,
    ) -> None:
        super().__init__(model, fixed)

        fa = np.atleast_1d(np.asarray(to_numpy(flip_angles_rad), dtype=np.float64))
        if fa.ndim != 1 or fa.size == 0:
            msg = "flip_angles_rad must be a non-empty 1D array (one per volume)"
            raise DataValidationError(msg)
        n_volumes = fa.size

        def per_volume(value: Any, name: str) -> NDArray[np.floating[Any]]:
            if value is None:
                return np.full(n_volumes, np.nan)
            arr = np.atleast_1d(np.asarray(to_numpy(value), dtype=np.float64))
            if arr.size == 1:
                arr = np.full(n_volumes, arr.item())
            if arr.shape != (n_volumes,):
                msg = (
                    f"{name} must have one value per volume "
                    f"({n_volumes}), got shape {arr.shape}"
                )
                raise DataValidationError(msg)
            return arr

        tr_np = per_volume(tr, "tr")
        ti_np = per_volume(ti, "ti")
        n_np = per_volume(n_readout, "n_readout")
        td_np = per_volume(recovery_delay, "recovery_delay")
        cf_np = per_volume(kspace_centre, "kspace_centre")

        is_ir = ~np.isnan(ti_np)
        idx_ir = np.flatnonzero(is_ir)
        idx_spgr = np.flatnonzero(~is_ir)

        if not (np.all(np.isfinite(fa)) and np.all(fa > 0) and np.all(fa < np.pi)):
            msg = "flip angles must be finite, positive and below 180 degrees"
            raise DataValidationError(msg)
        if not (np.all(np.isfinite(tr_np)) and np.all(tr_np > 0)):
            msg = "tr must be finite and positive for every volume"
            raise DataValidationError(msg)
        if idx_ir.size:
            ir_ok = (
                np.all(np.isfinite(ti_np[idx_ir]))
                and np.all(ti_np[idx_ir] >= 0)
                and np.all(np.isfinite(n_np[idx_ir]))
                and np.all(n_np[idx_ir] >= 1)
                and np.all(n_np[idx_ir] == np.round(n_np[idx_ir]))
                and np.all(np.isfinite(td_np[idx_ir]))
                and np.all(td_np[idx_ir] >= 0)
                and np.all(np.isfinite(cf_np[idx_ir]))
                and np.all((cf_np[idx_ir] >= 0) & (cf_np[idx_ir] <= 1))
            )
            if not ir_ok:
                msg = (
                    "IR-SPGR volumes need finite ti >= 0, integer n_readout >= 1, "
                    "recovery_delay >= 0 and 0 <= kspace_centre <= 1"
                )
                raise DataValidationError(msg)
            if np.any(fa[idx_ir] >= np.pi / 2):
                msg = "IR-SPGR readout flip angles must be below 90 degrees"
                raise DataValidationError(msg)

        self._n_volumes = n_volumes
        self._n_spgr = int(idx_spgr.size)
        self._n_ir = int(idx_ir.size)
        # The linear VFA starting estimate needs >= 2 SPGR volumes at one TR.
        self._linear_start = bool(
            idx_spgr.size >= 2 and np.allclose(tr_np[idx_spgr], tr_np[idx_spgr][0])
        )
        self._tr_spgr_first = float(tr_np[idx_spgr][0]) if idx_spgr.size else 0.0
        # Volume used to scale the starting M0: first SPGR, else first volume.
        self._ref_volume = int(idx_spgr[0]) if idx_spgr.size else 0
        # Host-side copies drive the control flow; ``_arrays`` holds the
        # same data on the device of the observed data (see ensure_device).
        self._host: dict[str, NDArray[Any]] = {
            "idx_spgr": idx_spgr,
            "idx_ir": idx_ir,
            "fa_spgr": fa[idx_spgr],
            "tr_spgr": tr_np[idx_spgr],
            "fa_ir": fa[idx_ir],
            "tr_ir": tr_np[idx_ir],
            "ti": ti_np[idx_ir],
            "n": n_np[idx_ir],
            "td": td_np[idx_ir],
            "cf": cf_np[idx_ir],
        }
        self._arrays: dict[str, Any] = dict(self._host)

        # Keep cos(k_fa * alpha) > 0 on every IR-SPGR readout (log argument).
        self._k_fa_max = (
            float(0.999 * (np.pi / 2) / fa[idx_ir].max()) if idx_ir.size else np.inf
        )

        if "k_fa" in self._fixed:
            k_fixed = float(self._fixed["k_fa"])
            k_lower, k_upper = model.get_bounds()["k_fa"]
            k_upper = min(k_upper, self._k_fa_max)
            if not (np.isfinite(k_fixed) and k_lower <= k_fixed <= k_upper):
                msg = (
                    f"fixed k_fa must lie within [{k_lower:g}, {k_upper:g}] "
                    f"for this protocol, got {k_fixed:g}"
                )
                raise DataValidationError(msg)

    @property
    def n_volumes(self) -> int:
        """Number of volumes (observations per voxel)."""
        return self._n_volumes

    @property
    def n_ir_volumes(self) -> int:
        """Number of IR-SPGR volumes."""
        return self._n_ir

    def ensure_device(self, xp: Any) -> None:
        """Transfer the per-volume acquisition arrays to the target device."""
        super().ensure_device(xp)
        self._arrays = {key: xp.asarray(value) for key, value in self._host.items()}

    def get_bounds(self) -> dict[str, tuple[float, float]]:
        """Return bounds for free parameters, capping ``k_fa`` for IR-SPGR."""
        bounds = super().get_bounds()
        if "k_fa" in bounds:
            lower, upper = bounds["k_fa"]
            bounds["k_fa"] = (lower, min(upper, self._k_fa_max))
        return bounds

    def _unpack(
        self, free_params_batch: NDArray[np.floating[Any]], xp: Any
    ) -> tuple[Any, Any, Any]:
        full_params = self._expand_params(free_params_batch, xp)
        all_params = self._model.parameters
        t1 = xp.clip(full_params[all_params.index("T1"), :], 1.0, 50000.0)
        m0 = full_params[all_params.index("M0"), :]
        k_fa = full_params[all_params.index("k_fa"), :]
        return t1, m0, k_fa

    def _unit_signal(
        self, t1: Any, k_fa: Any, xp: Any, derivatives: bool
    ) -> tuple[Any, Any, Any]:
        """Signed signal for M0 = 1 and its T1 and k_fa derivatives.

        Parameters
        ----------
        t1, k_fa : NDArray
            Shape ``(n_voxels,)``.
        xp : module
            Array module.
        derivatives : bool
            Also return ``dg/dT1`` and ``dg/dk_fa``.

        Returns
        -------
        tuple
            ``(g, dg_dt1, dg_dk)``, each of shape ``(n_volumes, n_voxels)``;
            the derivatives are ``None`` when not requested.
        """
        dtype = t1.dtype
        shape = (self._n_volumes, t1.shape[0])
        g = xp.zeros(shape, dtype=dtype)
        g_t: Any = xp.zeros(shape, dtype=dtype) if derivatives else None
        g_k: Any = xp.zeros(shape, dtype=dtype) if derivatives else None

        arrays = self._arrays
        t = t1[xp.newaxis, :]

        def col(key: str) -> Any:
            return xp.asarray(arrays[key]).astype(dtype, copy=False)[:, xp.newaxis]

        if self._n_spgr:
            idx = arrays["idx_spgr"]
            fa, tr = col("fa_spgr"), col("tr_spgr")
            beta = k_fa[xp.newaxis, :] * fa
            sin_b, cos_b = xp.sin(beta), xp.cos(beta)
            e = xp.exp(-tr / t)
            denom = 1.0 - e * cos_b
            denom = xp.where(xp.abs(denom) < 1e-10, 1e-10, denom)
            g[idx, :] = sin_b * (1.0 - e) / denom
            if derivatives:
                e_t = e * tr / t**2
                g_t[idx, :] = sin_b * e_t * (cos_b - 1.0) / denom**2
                g_k[idx, :] = fa * (1.0 - e) * (cos_b - e) / denom**2

        if self._n_ir:
            idx = arrays["idx_ir"]
            fa, tr = col("fa_ir"), col("tr_ir")
            ti, n, td, cf = col("ti"), col("n"), col("td"), col("cf")
            k = xp.minimum(k_fa, self._k_fa_max)[xp.newaxis, :]
            beta = k * fa
            sin_b, cos_b = xp.sin(beta), xp.cos(beta)
            e = xp.exp(-tr / t)
            denom = 1.0 - e * cos_b
            # Driven equilibrium M0* (for M0 = 1) and apparent rate 1/T1*
            m0s = (1.0 - e) / denom
            r = -tr * n * (1.0 / t - xp.log(cos_b) / tr)  # -(train duration)/T1*
            e1 = xp.exp(r)
            e2 = xp.exp(-td / t)
            e3 = xp.exp(-ti / t)
            e23 = e2 * e3
            a = 1.0 - 2.0 * e3 + e23 - m0s * (1.0 - e1) * e23
            den = 1.0 + e1 * e23
            m1 = a / den
            q = xp.exp(cf * r)
            mz = m0s + (m1 - m0s) * q
            g[idx, :] = mz * sin_b

            if derivatives:
                tan_b = sin_b / cos_b
                e_t = e * tr / t**2
                m0s_t = e_t * (cos_b - 1.0) / denom**2
                m0s_k = -(1.0 - e) * e * fa * sin_b / denom**2
                r_t = tr * n / t**2
                r_k = -n * fa * tan_b
                e1_t, e1_k = e1 * r_t, e1 * r_k
                e23_t = e23 * (td + ti) / t**2
                e3_t = e3 * ti / t**2
                a_t = (
                    -2.0 * e3_t
                    + e23_t
                    - m0s_t * (1.0 - e1) * e23
                    + m0s * e1_t * e23
                    - m0s * (1.0 - e1) * e23_t
                )
                a_k = -m0s_k * (1.0 - e1) * e23 + m0s * e1_k * e23
                den_t = e1_t * e23 + e1 * e23_t
                den_k = e1_k * e23
                m1_t = (a_t - m1 * den_t) / den
                m1_k = (a_k - m1 * den_k) / den
                q_t, q_k = q * cf * r_t, q * cf * r_k
                mz_t = m0s_t + (m1_t - m0s_t) * q + (m1 - m0s) * q_t
                mz_k = m0s_k + (m1_k - m0s_k) * q + (m1 - m0s) * q_k
                g_t[idx, :] = mz_t * sin_b
                g_k[idx, :] = mz_k * sin_b + mz * fa * cos_b

        return g, g_t, g_k

    def predict_array_batch(
        self,
        free_params_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Predict the magnitude signal of every volume for a batch of voxels.

        Parameters
        ----------
        free_params_batch : NDArray
            Free parameter values, shape ``(n_free, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Predicted signal, shape ``(n_volumes, n_voxels)``.
        """
        t1, m0, k_fa = self._unpack(free_params_batch, xp)
        g, _, _ = self._unit_signal(t1, k_fa, xp, derivatives=False)
        signal: NDArray[np.floating[Any]] = m0[xp.newaxis, :] * xp.abs(g)
        return signal

    def get_initial_guess_batch(
        self,
        observed_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Get initial parameter guesses from data.

        T1 and M0 come from the linear VFA estimate on the SPGR volumes when
        at least two share a TR; otherwise T1 = 1000 ms and M0 is scaled to
        the first SPGR (or first) volume. ``k_fa`` starts at 1.

        Parameters
        ----------
        observed_batch : NDArray
            Observed data, shape ``(n_volumes, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Initial guesses, shape ``(n_free, n_voxels)``.
        """
        n_voxels = observed_batch.shape[1]
        dtype = observed_batch.dtype
        all_params = self._model.parameters

        k_fa = xp.full(n_voxels, float(self._fixed.get("k_fa", 1.0)), dtype=dtype)
        t1 = xp.full(n_voxels, 1000.0, dtype=dtype)
        m0_linear = None
        linear_ok = xp.zeros(n_voxels, dtype=bool)

        if self._linear_start:
            signal = observed_batch[self._arrays["idx_spgr"], :]
            fa = xp.asarray(self._arrays["fa_spgr"]).astype(dtype, copy=False)
            beta = k_fa[xp.newaxis, :] * fa[:, xp.newaxis]
            x = signal / xp.tan(beta)
            y = signal / xp.sin(beta)
            n = float(self._n_spgr)
            sum_x, sum_y = xp.sum(x, axis=0), xp.sum(y, axis=0)
            denom = n * xp.sum(x * x, axis=0) - sum_x * sum_x
            valid = xp.abs(denom) > 1e-10
            denom = xp.where(valid, denom, 1.0)
            slope = (n * xp.sum(x * y, axis=0) - sum_x * sum_y) / denom
            intercept = (sum_y - slope * sum_x) / n
            linear_ok = valid & (slope > 0) & (slope < 1) & (intercept > 0)
            slope_safe = xp.where(linear_ok, slope, 0.5)
            t1 = xp.where(linear_ok, -self._tr_spgr_first / xp.log(slope_safe), t1)
            m0_linear = intercept / (1.0 - slope_safe)
        t1 = xp.clip(t1, 50.0, 8000.0)

        # Scale M0 to the reference volume; prefer the linear estimate.
        ref = self._ref_volume
        g, _, _ = self._unit_signal(t1, k_fa, xp, derivatives=False)
        m0 = observed_batch[ref, :] / xp.maximum(xp.abs(g[ref, :]), 1e-12)
        if m0_linear is not None:
            m0 = xp.where(linear_ok, m0_linear, m0)

        full_guess = xp.zeros((len(all_params), n_voxels), dtype=dtype)
        full_guess[all_params.index("T1"), :] = t1
        full_guess[all_params.index("M0"), :] = m0
        full_guess[all_params.index("k_fa"), :] = k_fa

        if not self._fixed:
            guess: NDArray[np.floating[Any]] = full_guess
            return guess

        free_guess: NDArray[np.floating[Any]] = xp.zeros(
            (self._n_free, n_voxels), dtype=dtype
        )
        for free_idx, all_idx in enumerate(self._free_indices):
            free_guess[free_idx, :] = full_guess[all_idx, :]
        return free_guess

    def compute_jacobian_batch(
        self,
        params_batch: NDArray[np.floating[Any]],
        _predicted: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Compute the analytical Jacobian of the magnitude signal.

        With ``S = M0 * |g(T1, k_fa)|``: ``dS/dM0 = |g|`` and
        ``dS/dp = M0 * sign(g) * dg/dp`` for ``p`` in (T1, k_fa).

        Parameters
        ----------
        params_batch : NDArray
            Free parameter values, shape ``(n_free, n_voxels)``.
        _predicted : NDArray
            Predicted signal (unused, Jacobian computed from params).
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Jacobian, shape ``(n_free, n_volumes, n_voxels)``.
        """
        t1, m0, k_fa = self._unpack(params_batch, xp)
        g, g_t, g_k = self._unit_signal(t1, k_fa, xp, derivatives=True)
        sign = xp.sign(g)
        m0_row = m0[xp.newaxis, :]
        all_cols = {
            "T1": m0_row * sign * g_t,
            "M0": xp.abs(g),
            "k_fa": m0_row * sign * g_k,
        }
        jacobian: NDArray[np.floating[Any]] = xp.stack(
            [all_cols[p] for p in self._free_params]
        )
        return jacobian
