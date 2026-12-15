"""Base class for pharmacokinetic perfusion models.

This module provides the abstract base class for all DCE
pharmacokinetic models following the OSIPI CAPLEX lexicon, and the
initial-guess and integral helpers that several models share.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Tofts PS et al. J Magn Reson Imaging 1999;10(3):223-232.
.. [3] Sourbron SP, Buckley DL. MRM 2011;66(3):735-745.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.models.base import BaseSignalModel

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass
class ModelParameters:
    """Base class for model parameter dataclasses."""


class BasePerfusionModel[P: ModelParameters](BaseSignalModel):
    """Abstract base class for perfusion pharmacokinetic models.

    All DCE models must inherit from this class and implement
    the required methods.

    A subclass implements ``get_initial_guess_batch``,
    ``get_initial_guess``, or both. Each default calls the other one. If a
    subclass implements neither, the defaults raise ``NotImplementedError``.

    Attributes
    ----------
    params_class : type[ModelParameters]
        Dataclass of the model parameters, with one field for each name in
        ``parameters``. The default ``get_initial_guess`` returns an
        instance of it.

    Notes
    -----
    Type parameter ``P`` is a ``ModelParameters`` dataclass
    type for model-specific parameters.

    Examples
    --------
    >>> class ToftsParams(ModelParameters):
    ...     Ktrans: float
    ...     ve: float
    >>> class ToftsModel(BasePerfusionModel[ToftsParams]):
    ...     params_class = ToftsParams
    ...     # Implementation

    References
    ----------
    All implementations MUST include primary literature reference.
    """

    params_class: ClassVar[type[ModelParameters]]
    time_unit = "seconds"
    """Time unit that the model uses internally: ``"seconds"`` or ``"minutes"``."""

    def _convert_time(
        self,
        t: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Convert time in seconds to the ``time_unit`` of the model."""
        if self.time_unit == "minutes":
            return t / 60.0
        return t

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model name.

        Returns
        -------
        str
            Model name for display and logging.
        """
        ...

    @property
    @abstractmethod
    def parameters(self) -> list[str]:
        """List of parameter names following OSIPI terminology.

        Returns
        -------
        list[str]
            Parameter names (e.g., ['Ktrans', 've', 'vp']).
        """
        ...

    # parameter_units and reference are inherited from BaseSignalModel

    def predict(
        self,
        t: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        params: "Any",
        xp: Any = None,
    ) -> "NDArray[np.floating[Any]]":
        """Predict tissue concentration given parameters.

        Accepts both dict/dataclass and array parameters transparently.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds.
        aif : NDArray[np.floating]
            Arterial input function concentration.
        params : NDArray or dict or ModelParameters
            Parameter array ``(n_params,)`` / ``(n_params, n_voxels)``,
            or a dict / dataclass that will be converted automatically.
        xp : module, optional
            Array module (numpy or cupy). Inferred from *t* when omitted.

        Returns
        -------
        NDArray[np.floating]
            Predicted tissue concentration.
        """
        if xp is None:
            xp = get_array_module(t, aif)
        if not hasattr(params, "ndim"):
            params = xp.asarray(self.params_to_array(params), dtype=xp.float64)
        return self._predict(t, aif, params, xp)

    @abstractmethod
    def _predict(
        self,
        t: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        params: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Core prediction — model implementers override this.

        Uses ``xp`` operations for both single-voxel and batch prediction via
        broadcasting. ``t`` (seconds) and ``aif`` have the shape
        ``(n_timepoints,)`` for a single voxel and ``(n_timepoints, 1)`` for a
        batch (set up by ``predict_batch``). ``params`` has the shape
        ``(n_params,)`` or ``(n_params, n_voxels)``.
        """
        ...

    @abstractmethod
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        """Return physiological parameter bounds.

        Returns
        -------
        dict[str, tuple[float, float]]
            Mapping of parameter names to (lower, upper) bounds.
        """
        ...

    def get_initial_guess(
        self,
        ct: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        t: "NDArray[np.floating[Any]]",
    ) -> P:
        """Compute initial parameter guess from data.

        The default runs ``get_initial_guess_batch`` on the one curve.

        Parameters
        ----------
        ct : NDArray[np.floating]
            Tissue concentration curve.
        aif : NDArray[np.floating]
            Arterial input function.
        t : NDArray[np.floating]
            Time points.

        Returns
        -------
        P
            Initial parameter estimates.
        """
        xp = get_array_module(ct, aif)
        guess = to_numpy(self.get_initial_guess_batch(ct[:, xp.newaxis], aif, t, xp))
        values = {name: float(guess[i, 0]) for i, name in enumerate(self.parameters)}
        # params_class is the dataclass of P (a class variable cannot be typed
        # with the type parameter).
        return cast("P", self.params_class(**values))

    def get_initial_guess_batch(
        self,
        ct_batch: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        t: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Compute initial parameter guesses for a batch of voxels.

        The default loops over the voxels with ``get_initial_guess``.
        Subclasses should override with vectorized implementations.

        Parameters
        ----------
        ct_batch : NDArray[np.floating]
            Tissue concentration curves, shape (n_timepoints, n_voxels).
        aif : NDArray[np.floating]
            Arterial input function, shape (n_timepoints,).
        t : NDArray[np.floating]
            Time points in seconds, shape (n_timepoints,).
        xp : module
            Array module (numpy or cupy).

        Returns
        -------
        NDArray[np.floating]
            Initial parameter guesses, shape (n_params, n_voxels).

        Raises
        ------
        NotImplementedError
            If the subclass overrides neither ``get_initial_guess`` nor
            ``get_initial_guess_batch``.
        """
        model_class = type(self)
        if (
            model_class.get_initial_guess is BasePerfusionModel.get_initial_guess
            and model_class.get_initial_guess_batch
            is BasePerfusionModel.get_initial_guess_batch
        ):
            # Each default calls the other one: stop the loop here.
            msg = (
                f"{model_class.__name__} must implement get_initial_guess or "
                "get_initial_guess_batch"
            )
            raise NotImplementedError(msg)
        n_voxels = ct_batch.shape[1]
        n_params = len(self.parameters)
        params_batch = xp.zeros((n_params, n_voxels), dtype=ct_batch.dtype)
        aif_np = to_numpy(aif)
        t_np = to_numpy(t)
        for v in range(n_voxels):
            guess = self.get_initial_guess(to_numpy(ct_batch[:, v]), aif_np, t_np)
            params_batch[:, v] = xp.asarray(self.params_to_array(guess))
        return params_batch

    # params_to_array inherited from BaseSignalModel

    def predict_batch(
        self,
        t: "NDArray[np.floating[Any]]",
        aif: "NDArray[np.floating[Any]]",
        params_batch: "NDArray[np.floating[Any]]",
        xp: Any,
    ) -> "NDArray[np.floating[Any]]":
        """Predict tissue concentration for multiple voxels simultaneously.

        Reshapes *t* and *aif* to column vectors and delegates to
        :meth:`predict`, which uses broadcasting to handle the batch
        dimension automatically.  No per-voxel loop is needed.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds, shape (n_timepoints,).
        aif : NDArray[np.floating]
            Arterial input function, shape ``(n_timepoints,)`` or
            ``(n_timepoints, n_voxels)`` for per-voxel shifted AIFs.
        params_batch : NDArray[np.floating]
            Parameter values for all voxels, shape (n_params, n_voxels).
            Row order must match self.parameters.
        xp : module
            Array module to use (numpy or cupy).

        Returns
        -------
        NDArray[np.floating]
            Predicted tissue concentrations, shape (n_timepoints, n_voxels).
        """
        t_col = t[:, xp.newaxis]  # (n_time, 1)
        aif_col = (
            aif[:, xp.newaxis] if aif.ndim == 1 else aif
        )  # (n_time, 1) or (n_time, n_voxels)
        return self._predict(t_col, aif_col, params_batch, xp)


def _vp_at_aif_peak(
    ct_batch: "NDArray[np.floating[Any]]",
    aif: "NDArray[np.floating[Any]]",
    vp_min: float,
    vp_max: float,
    xp: Any,
) -> "NDArray[np.floating[Any]]":
    """Estimate vp as the ratio of tissue to AIF concentration at the AIF peak.

    At the AIF peak, the plasma term ``vp * Cp`` is the largest part of the
    tissue concentration. ``ct_batch`` has the shape (n_timepoints, n_voxels)
    and ``aif`` the shape (n_timepoints,).

    Returns the plasma volume fraction (OSIPI: Q.PH1.001), shape (n_voxels,),
    clipped to [``vp_min``, ``vp_max``]. The value is 0.02 (before the clip)
    if the AIF peak is not positive.
    """
    n_voxels = ct_batch.shape[1]
    aif_peak_idx = xp.argmax(aif)
    aif_peak_val = aif[aif_peak_idx]
    ct_at_peak = ct_batch[aif_peak_idx, :]  # (n_voxels,)
    safe_aif_peak = xp.where(
        aif_peak_val > 0,
        aif_peak_val,
        xp.ones_like(aif_peak_val),
    )
    vp_batch = xp.where(
        aif_peak_val > 0,
        ct_at_peak / safe_aif_peak,
        xp.full(n_voxels, 0.02, dtype=ct_batch.dtype),
    )
    return xp.clip(vp_batch, vp_min, vp_max)


def _ktrans_from_peak_ratio(
    ct_batch: "NDArray[np.floating[Any]]",
    aif: "NDArray[np.floating[Any]]",
    xp: Any,
) -> "NDArray[np.floating[Any]]":
    """Estimate Ktrans as 0.1 times the ratio of the tissue and AIF maxima.

    ``ct_batch`` has the shape (n_timepoints, n_voxels) and ``aif`` the shape
    (n_timepoints,). Returns Ktrans (OSIPI: Q.PH1.008) in 1/min, clipped to
    [0, 5], shape (n_voxels,). The value is 0.1 if the AIF maximum is not
    positive.
    """
    n_voxels = ct_batch.shape[1]
    aif_max = xp.max(aif)
    ct_max = xp.max(ct_batch, axis=0)  # (n_voxels,)
    safe_aif_max = xp.where(aif_max > 0, aif_max, xp.ones_like(aif_max))
    ktrans_batch = xp.where(
        aif_max > 0,
        0.1 * ct_max / safe_aif_max,
        xp.full(n_voxels, 0.1, dtype=ct_batch.dtype),
    )
    return xp.clip(ktrans_batch, 0.0, 5.0)


def _cumulative_aif_integral(
    aif: "NDArray[np.floating[Any]]",
    t_min: "NDArray[np.floating[Any]]",
    xp: Any,
) -> "NDArray[np.floating[Any]]":
    """Compute cumulative integral of AIF using trapezoidal rule.

    Uses O(n) cumsum instead of O(n²) per-timepoint integration. ``t_min`` is
    the time in minutes; the result has the shape of ``aif``.
    """
    t_flat = t_min.ravel()  # time is always 1D logically
    dt = t_flat[1:] - t_flat[:-1]
    avg_aif = (aif[:-1] + aif[1:]) / 2.0
    # dt is 1D; if aif is 2D (n_time, n_voxels), reshape dt for broadcasting
    if aif.ndim > 1:
        dt = dt[:, xp.newaxis]
    aif_integral = xp.zeros_like(aif)
    aif_integral[1:] = xp.cumsum(avg_aif * dt, axis=0)
    return aif_integral
