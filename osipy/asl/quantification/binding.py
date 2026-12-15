"""ASL binding adapter for the shared fitting infrastructure.

``BoundASLModel`` wraps the Buxton multi-PLD model, which holds the PLDs
and the labeling parameters, and produces a ``FittableModel`` that the
shared fitter can use without knowing about ASL-specific context.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

from osipy.common.models.fittable import BaseBoundModel

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.asl.quantification.multi_pld import BuxtonMultiPLDModel


class BoundASLModel(BaseBoundModel):
    """ASL model with PLDs and labeling parameters bound.

    Wraps the Buxton pCASL model so the fitter only sees
    ``predict_array_batch(free_params) -> output``.

    The model always predicts with unit M0 (M0=1). Callers must
    normalize observed delta-M by M0 before fitting so that the
    fitter works on M0-normalized data. This avoids per-voxel
    side-channels that are incompatible with active-voxel tracking
    in the LM fitter.

    Parameters
    ----------
    model : BuxtonMultiPLDModel
        Buxton multi-PLD model. It supplies the PLDs, the labeling duration,
        the T1 values, the labeling efficiency and the partition
        coefficient.
    fixed : dict[str, float] | None
        Parameters to fix at constant values during fitting.
    """

    def __init__(
        self,
        model: BuxtonMultiPLDModel,
        fixed: dict[str, float] | None = None,
    ) -> None:
        super().__init__(model, fixed)

        # Convert PLDs and timing to seconds
        self._plds_s = model.plds / 1000.0
        self._tau_s = model.labeling_duration / 1000.0
        self._t1b_s = model.t1_blood / 1000.0
        self._t1t_s = model.t1_tissue / 1000.0
        self._alpha = model.labeling_efficiency
        self._lam = model.partition_coefficient

    @override
    def ensure_device(self, xp: Any) -> None:
        super().ensure_device(xp)
        self._plds_s = xp.asarray(self._plds_s)

    def predict_array_batch(
        self, free_params_batch: NDArray[np.floating[Any]], xp: Any
    ) -> NDArray[np.floating[Any]]:
        """Predict M0-normalized delta-M for a batch of voxels.

        Parameters
        ----------
        free_params_batch : NDArray
            Free parameter values, shape ``(n_free, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Predicted delta-M/M0, shape ``(n_plds, n_voxels)``.
        """
        full_params = self._expand_params(free_params_batch, xp)
        all_names = self._model.parameters

        cbf_idx = all_names.index("CBF")
        att_idx = all_names.index("ATT")
        cbf = full_params[cbf_idx, :]
        att = full_params[att_idx, :]

        return _buxton_model_pcasl_batch(
            xp.asarray(self._plds_s),
            cbf,
            att,
            self._tau_s,
            self._t1b_s,
            self._t1t_s,
            self._alpha,
            self._lam,
            xp,
        )

    def get_initial_guess_batch(
        self, observed_batch: NDArray[np.floating[Any]], xp: Any
    ) -> NDArray[np.floating[Any]]:
        """Get initial parameter guesses from signal shape.

        Parameters
        ----------
        observed_batch : NDArray
            Observed data, shape ``(n_plds, n_voxels)``.
        xp : module
            Array module.

        Returns
        -------
        NDArray
            Initial guesses, shape ``(n_free, n_voxels)``.
        """
        _n_plds, n_voxels = observed_batch.shape
        all_names = self._model.parameters

        full_guess: NDArray[np.floating[Any]] = xp.zeros(
            (len(all_names), n_voxels), dtype=observed_batch.dtype
        )

        # CBF initial: 60 mL/100g/min (typical gray matter)
        cbf_idx = all_names.index("CBF")
        full_guess[cbf_idx, :] = 60.0

        # ATT initial: estimate from signal peak timing
        att_idx = all_names.index("ATT")
        peak_idx = xp.argmax(observed_batch, axis=0)  # (n_voxels,)
        plds_s = xp.asarray(self._plds_s)
        att_init = plds_s[peak_idx]
        att_init = xp.clip(att_init, 0.3, 3.0)
        full_guess[att_idx, :] = att_init

        return self._select_free(full_guess, xp)


def _buxton_model_pcasl_batch(
    plds: NDArray[np.floating[Any]],
    cbf: NDArray[np.floating[Any]],
    att: NDArray[np.floating[Any]],
    tau: float,
    t1_blood: float,
    t1_tissue: float,
    alpha: float,
    lam: float,
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Vectorized Buxton model (pCASL form) for multiple voxels, with M0 = 1.

    ``plds`` (n_plds,), ``att`` (n_voxels,), ``tau`` (labeling duration) and
    the T1 values are in seconds. ``cbf`` (n_voxels,) is in ml/100g/min.
    ``alpha`` is the labeling efficiency and ``lam`` the partition
    coefficient. Returns the predicted delta-M/M0, shape (n_plds, n_voxels).
    """
    # Convert CBF to SI: ml/100g/min -> ml/g/s
    f = cbf / 6000.0  # (n_voxels,)

    # T1 apparent
    t1_app = 1.0 / (1.0 / t1_tissue + f / lam)  # (n_voxels,)

    # Broadcast: plds (n_plds, 1), att (1, n_voxels)
    pld_2d = plds[:, xp.newaxis]  # (n_plds, 1)
    att_2d = att[xp.newaxis, :]  # (1, n_voxels)
    f_2d = f[xp.newaxis, :]  # (1, n_voxels)
    t1_app_2d = t1_app[xp.newaxis, :]  # (1, n_voxels)

    # Three regions: pld < att, att <= pld < att+tau, pld >= att+tau
    region1 = pld_2d < att_2d
    region2 = (pld_2d >= att_2d) & (pld_2d < att_2d + tau)
    # Region 2: during labeling
    q2 = 1.0 - xp.exp(-(pld_2d - att_2d) / (t1_app_2d + 1e-10))
    dm2 = 2.0 * f_2d * t1_app_2d * alpha * xp.exp(-att_2d / t1_blood) * q2

    # Region 3: after labeling
    q3 = 1.0 - xp.exp(-tau / (t1_app_2d + 1e-10))
    dm3 = (
        2.0
        * f_2d
        * t1_app_2d
        * alpha
        * xp.exp(-att_2d / t1_blood)
        * xp.exp(-(pld_2d - tau - att_2d) / (t1_app_2d + 1e-10))
        * q3
    )

    # Combine regions
    delta_m: NDArray[np.floating[Any]] = xp.where(
        region1, 0.0, xp.where(region2, dm2, dm3)
    )

    return delta_m
