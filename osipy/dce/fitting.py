"""High-level fitting functions for DCE-MRI analysis.

This module fits pharmacokinetic models to DCE-MRI data, with parameter
estimation, uncertainty quantification, and quality assessment.

Fits OSIPI CAPLEX quantities including:

- Ktrans (OSIPI: Q.PH1.008): Volume transfer constant, 1/min
- ve (OSIPI: Q.PH1.001): Extravascular extracellular volume fraction, unitless fraction [0, 1]
- vp (OSIPI: Q.PH1.001): Plasma volume fraction, unitless fraction [0, 1]
- Fp (OSIPI: Q.PH1.002): Plasma flow, mL/min/100mL
- PS (OSIPI: Q.PH1.004): Permeability-surface area product, mL/min/100mL

GPU Acceleration Note:
    This module accepts GPU arrays (CuPy) as input. The fitters of the
    ``FITTERS`` registry use the GPU when it is available, and the CPU
    otherwise. No scipy dependency.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Tofts PS et al. J Magn Reson Imaging 1999;10(3):223-232.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from osipy.common.aif.base import ArterialInputFunction
from osipy.common.aif.delay import shift_aif
from osipy.common.backend.array_module import get_array_module, to_gpu, to_numpy
from osipy.common.backend.config import use_gpu
from osipy.common.checks import check_parameter_names
from osipy.common.exceptions import FittingError
from osipy.common.fitting import FITTERS, BaseFitter, fitting_statistics
from osipy.common.parameter_map import ParameterMap
from osipy.dce.models.binding import BoundDCEModel
from osipy.dce.models.registry import DCE_MODELS

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig


# Name of the arterial delay parameter that ``fit_delay=True`` adds.
DELAY_PARAMETER = "delay"

# Bounds of the arterial delay parameter, in seconds.
_DELAY_BOUNDS = (0.0, 60.0)


@dataclass
class DCEFitResult:
    """Result container for DCE model fitting.

    Attributes
    ----------
    parameter_maps : dict[str, ParameterMap]
        Parameter maps with uncertainty and quality information.
    quality_mask : NDArray[np.bool_]
        Boolean mask indicating successfully fitted voxels.
    model_name : str
        Name of the fitted model.
    r_squared_map : NDArray[np.floating] | None
        R-squared goodness-of-fit map.
    fitting_stats : dict[str, Any]
        Summary statistics from the fitting process.
    """

    parameter_maps: dict[str, ParameterMap]
    quality_mask: NDArray[np.bool_]
    model_name: str
    r_squared_map: NDArray[np.floating[Any]] | None = None
    fitting_stats: dict[str, Any] = field(default_factory=dict)


def fit_model(
    model: str | MethodConfig,
    concentration: NDArray[np.floating[Any]],
    aif: ArterialInputFunction | NDArray[np.floating[Any]],
    time: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_] | None = None,
    fitter: str | MethodConfig | BaseFitter = "lm",
    progress_callback: Callable[[float], None] | None = None,
    bounds_override: dict[str, tuple[float, float]] | None = None,
    fit_delay: bool = False,
    initial_guess: dict[str, float] | None = None,
) -> DCEFitResult:
    """Fit a DCE pharmacokinetic model to concentration data.

    This is the unified fitting entry point. It builds the model and the
    fitter from their registries and delegates to the shared fitting
    implementation.

    Parameters
    ----------
    model : str | MethodConfig
        Pharmacokinetic model: a name in the ``DCE_MODELS`` registry
        (``"tofts"``, ``"extended_tofts"``, ``"patlak"``, ``"2cxm"``,
        ``"2cum"``, or a name added with ``DCE_MODELS.register()``), or the
        config of a model.
    concentration : NDArray[np.floating]
        Concentration data, shape (x, y, z, t) or (x, y, t) or (n_voxels, t).
    aif : ArterialInputFunction or NDArray[np.floating]
        Arterial input function. Can be an ArterialInputFunction object
        or a 1D array of concentration values.
    time : NDArray[np.floating]
        Time points in seconds.
    mask : NDArray[np.bool_] | None
        Optional mask of voxels to fit. If None, fits all voxels.
    fitter : str | MethodConfig | BaseFitter
        Fitter: a name in the ``FITTERS`` registry (``"lm"``,
        ``"bayesian"``), the config of a fitter with its options, or a fitter
        instance. A name selects the default options. Use an instance to set
        a constructor argument that has no config field (for example
        ``prior_std`` of the Bayesian fitter). The default is ``"lm"``.
    progress_callback : Callable[[float], None] | None
        Optional callback for progress updates.
    bounds_override : dict[str, tuple[float, float]] | None
        Optional per-parameter bound overrides.
    fit_delay : bool
        If True, adds an arterial delay parameter (``"delay"``,
        OSIPI: Q.PH1.007, seconds) to the model and fits it jointly with
        the other parameters. Default False.
    initial_guess : dict[str, float] | None
        Optional per-parameter start values for the fit, in the units of
        the model parameters (for example ``{"Ktrans": 0.1, "ve": 0.2}``).
        A parameter named here starts at the given value in all voxels. A
        parameter that is not named keeps its data-driven estimate. If
        None, all parameters keep their data-driven estimates.

    Returns
    -------
    DCEFitResult
        Fitting result with parameter maps, quality mask, and statistics.

    Raises
    ------
    FittingError
        If fitting fails or data is invalid.
    DataValidationError
        If ``model`` or ``fitter`` does not select a registered component,
        or if ``initial_guess`` names a parameter that the model does not
        have.
    TypeError
        If ``model`` is not a name or a ``MethodConfig``, or if ``fitter``
        is not a name, a ``MethodConfig`` or a ``BaseFitter`` instance (for
        example ``fitter=None``).

    Examples
    --------
    The concentration ``(4, 4, 2, 60)`` holds one curve of the model with
    Ktrans = 0.2 1/min in each voxel. The fit recovers the value.

    >>> import numpy as np
    >>> from osipy.common.aif import ParkerAIF
    >>> from osipy.common.fitting import LMFitterConfig
    >>> from osipy.dce import DCE_MODELS, fit_model
    >>>
    >>> t = np.linspace(0, 300, 60)
    >>> aif = ParkerAIF()(t)
    >>> truth = {"Ktrans": 0.2, "ve": 0.3, "vp": 0.05}
    >>> curve = DCE_MODELS.create("extended_tofts").predict(
    ...     t, aif.concentration, truth
    ... )
    >>> concentration = np.tile(curve, (4, 4, 2, 1))
    >>>
    >>> result = fit_model("extended_tofts", concentration, aif, t)
    >>> result = fit_model(
    ...     "extended_tofts",
    ...     concentration,
    ...     aif,
    ...     t,
    ...     fitter=LMFitterConfig(max_iterations=200),
    ... )
    >>> ktrans_map = result.parameter_maps["Ktrans"]
    >>> print(round(float(ktrans_map.values.mean()), 3))
    0.2
    """
    pk_model: Any = DCE_MODELS.create(model)
    if fit_delay:
        pk_model = _DelayAwareModel(pk_model)
    check_parameter_names("initial_guess", initial_guess, pk_model.parameters)

    aif_conc = aif.concentration if isinstance(aif, ArterialInputFunction) else aif

    # Move all data to GPU once if available. It stays there until export.
    if use_gpu():
        concentration = to_gpu(concentration)
        aif_conc = to_gpu(aif_conc)
        time = to_gpu(time)
        if mask is not None:
            mask = to_gpu(mask)

    xp = get_array_module(concentration, aif_conc, time)

    if len(time) != aif_conc.shape[0]:
        msg = (
            f"Time array length ({len(time)}) does not match "
            f"AIF length ({aif_conc.shape[0]})"
        )
        raise FittingError(msg)

    if concentration.shape[-1] != len(time):
        msg = (
            f"Concentration time dimension ({concentration.shape[-1]}) "
            f"does not match time array length ({len(time)})"
        )
        raise FittingError(msg)

    # Build the fitter from a name or a config. An instance is used as it is.
    if not isinstance(fitter, BaseFitter):
        fitter = FITTERS.create(fitter)

    # The fitter takes (x, y, z, t) data: give (n_voxels, t) and (x, y, t)
    # input axes of size 1.
    original_shape = concentration.shape[:-1]
    ndim = len(original_shape)

    if ndim == 1:
        ct_4d = concentration.reshape(original_shape[0], 1, 1, len(time))
        spatial_shape = (original_shape[0], 1, 1)
    elif ndim == 2:
        ct_4d = concentration[:, :, xp.newaxis, :]
        spatial_shape = (original_shape[0], original_shape[1], 1)
    elif ndim == 3:
        ct_4d = concentration
        spatial_shape = original_shape
    else:
        msg = f"Invalid concentration shape: {concentration.shape}"
        raise FittingError(msg)

    if mask is None:
        fit_mask = xp.ones(spatial_shape, dtype=bool)
    elif mask.ndim == 2 and ndim >= 2:
        fit_mask = mask[:, :, xp.newaxis]
        fit_mask = xp.broadcast_to(fit_mask, spatial_shape).copy()
    else:
        fit_mask = mask

    # Create bound model (fixes time and AIF so fitter only sees free params).
    # _DelayAwareModel is not a BasePerfusionModel, but it has every member
    # that BoundDCEModel uses.
    bound_model = BoundDCEModel(
        pk_model,  # ty: ignore[invalid-argument-type]
        time,
        aif_conc,
        initial_guess=initial_guess,
    )

    try:
        param_maps = fitter.fit_image(
            model=bound_model,
            data=ct_4d,
            mask=fit_mask,
            bounds_override=bounds_override,
            progress_callback=progress_callback,
        )
    except Exception as e:
        msg = f"Fitting failed: {e}"
        raise FittingError(msg) from e

    # Quality mask marks which voxels were fit. No r²/positivity gate.
    # Callers filter on r_squared_map or parameter values themselves.
    first_param_name = next(name for name in param_maps if name != "r_squared")
    first_map = param_maps[first_param_name]
    quality_mask = (
        xp.asarray(first_map.quality_mask)
        if first_map.quality_mask is not None
        else xp.zeros(spatial_shape, dtype=bool)
    )

    if "r_squared" not in param_maps:
        msg = f"Fitter '{type(fitter).__name__}' returned no r_squared map"
        raise FittingError(msg)
    r_squared_map = xp.asarray(param_maps.pop("r_squared").values)

    # Remove the axes that were added to 1D and 2D input.
    if ndim < 3:
        keep = (slice(None),) * ndim + (0,) * (3 - ndim)
        for name, pmap in param_maps.items():
            unc = pmap.uncertainty[keep] if pmap.uncertainty is not None else None
            param_maps[name] = ParameterMap(
                values=pmap.values[keep],
                name=pmap.name,
                symbol=pmap.symbol,
                units=pmap.units,
                affine=pmap.affine,
                uncertainty=unc,
                quality_mask=pmap.quality_mask[keep],
            )
        quality_mask = quality_mask[keep]
        r_squared_map = r_squared_map[keep]

    # Outputs are numpy for downstream compatibility (saves, stats)
    quality_mask = to_numpy(quality_mask)
    r_squared_map = to_numpy(r_squared_map)

    fitting_stats = fitting_statistics(
        {name: pmap.values for name, pmap in param_maps.items()}, quality_mask
    )

    return DCEFitResult(
        parameter_maps=param_maps,
        quality_mask=quality_mask,
        model_name=pk_model.name,
        r_squared_map=r_squared_map,
        fitting_stats=fitting_stats,
    )


class _DelayAwareModel:
    """Internal wrapper that adds arterial delay fitting to any model.

    The emitted parameter key is ``"delay"``, in DCE and in DSC. It is the
    CAPLEX quantity ``Q.PH1.007`` (arterial arrival time, units seconds)
    per Dickie et al. MRM 2024. The ``ParameterMap`` symbol is ``Ta``.

    ``BoundDCEModel`` uses only the members below. Not exported, not
    registered. Private to fitting.py.
    """

    def __init__(self, base_model: Any) -> None:
        self._base = base_model

    @property
    def name(self) -> str:
        """Return the name of the base model with a delay note."""
        return f"{self._base.name} (with delay)"

    @property
    def parameters(self) -> list[str]:
        """Return the parameters of the base model and the delay."""
        return [*self._base.parameters, DELAY_PARAMETER]

    @property
    def parameter_units(self) -> dict[str, str]:
        """Return the units of the base model and of the delay."""
        return {**self._base.parameter_units, DELAY_PARAMETER: "s"}

    @property
    def reference(self) -> str:
        """Return the reference of the base model."""
        return self._base.reference

    def predict_batch(
        self,
        t: NDArray[np.floating[Any]],
        aif: NDArray[np.floating[Any]],
        params_batch: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Predict with the AIF of each voxel shifted by its delay."""
        n_base = len(self._base.parameters)
        base_params = params_batch[:n_base, :]
        delays = params_batch[n_base, :]

        # Batch-shift AIF: (n_time, n_voxels), one shifted AIF per voxel
        shifted_aifs = shift_aif(aif, t, delays, xp)

        # Base model handles 2D AIF via updated convolution functions
        return self._base.predict_batch(t, shifted_aifs, base_params, xp)

    def get_bounds(self) -> dict[str, tuple[float, float]]:
        """Return the bounds of the base model and of the delay."""
        bounds = self._base.get_bounds().copy()
        bounds[DELAY_PARAMETER] = _DELAY_BOUNDS
        return bounds

    def get_initial_guess_batch(
        self,
        ct_batch: NDArray[np.floating[Any]],
        aif: NDArray[np.floating[Any]],
        t: NDArray[np.floating[Any]],
        xp: Any,
    ) -> NDArray[np.floating[Any]]:
        """Return the guesses of the base model and a zero delay."""
        base_guess = self._base.get_initial_guess_batch(ct_batch, aif, t, xp)
        n_voxels = ct_batch.shape[1]
        delay_row = xp.zeros((1, n_voxels), dtype=ct_batch.dtype)
        return xp.concatenate([base_guess, delay_row], axis=0)
