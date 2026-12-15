"""Base class and shared helpers for IVIM fitting methods.

An IVIM fitting method is an algorithm that estimates the parameters of an
IVIM signal model from the diffusion-weighted signal. The b-values come from
the data. A method holds only its tunable options.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sized
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from pydantic import AfterValidator, BeforeValidator, Field

from osipy.common.backend.array_module import get_array_module, to_gpu
from osipy.common.backend.config import use_gpu
from osipy.common.checks import (
    check_in_validator,
    check_lower_upper,
    check_parameter_names,
    is_finite_number,
)
from osipy.common.exceptions import DataValidationError
from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from osipy.common.parameter_map import ParameterMap
    from osipy.ivim.models.base import IVIMModel

# Limits of the IVIM quality mask in ``apply_ivim_quality_and_swap``. They
# are fixed values, separate from the bounds of the signal models.
_QUALITY_D_MAX = 5e-3  # mm^2/s
_QUALITY_D_STAR_MAX = 100e-3  # mm^2/s
_QUALITY_F_MAX = 0.7


def checked_bounds(
    bounds: Mapping[str, tuple[float, float]] | None,
) -> dict[str, tuple[float, float]] | None:
    """Return a checked copy of ``bounds`` with a tuple for each pair, or None.

    Parameters
    ----------
    bounds : Mapping[str, tuple[float, float]] | None
        Mapping from parameter name to ``(lower, upper)``, or None.

    Returns
    -------
    dict[str, tuple[float, float]] | None
        The bounds, or None.

    Raises
    ------
    DataValidationError
        If ``bounds`` is not a mapping, if a bound is not a pair of finite
        numbers, or if a lower bound is above its upper bound.
    """
    if bounds is None:
        return None
    if not isinstance(bounds, Mapping):
        msg = f"bounds must be a mapping from parameter name to [lower, upper], got {bounds!r}"
        raise DataValidationError(msg)
    for name, pair in bounds.items():
        check_lower_upper(name, pair)
    return {name: (pair[0], pair[1]) for name, pair in bounds.items()}


def checked_initial_guess(
    initial_guess: Mapping[str, float] | None,
) -> dict[str, float] | None:
    """Return a checked copy of ``initial_guess``, or None.

    Parameters
    ----------
    initial_guess : Mapping[str, float] | None
        Mapping from parameter name to start value, or None.

    Returns
    -------
    dict[str, float] | None
        The start values, or None.

    Raises
    ------
    DataValidationError
        If ``initial_guess`` is not a mapping, or if a value is not a finite
        number.
    """
    if initial_guess is None:
        return None
    if not isinstance(initial_guess, Mapping):
        msg = f"initial_guess must be a mapping from parameter name to value, got {initial_guess!r}"
        raise DataValidationError(msg)
    for name, value in initial_guess.items():
        if not is_finite_number(value):
            msg = f"initial_guess for '{name}' must be a finite number, got {value!r}"
            raise DataValidationError(msg)
    return dict(initial_guess)


def _check_pair_length(bounds: object) -> object:
    """Check that each bound of a raw mapping is a ``[lower, upper]`` pair."""
    if isinstance(bounds, Mapping):
        for name, pair in bounds.items():
            if isinstance(pair, Sized) and len(pair) != 2:
                msg = f"Bounds for '{name}' must be [lower, upper], got {pair}"
                raise ValueError(msg)
    return bounds


def _validate_bounds(
    bounds: dict[str, tuple[float, float]] | None,
) -> dict[str, tuple[float, float]] | None:
    """Apply ``checked_bounds`` in a pydantic validator."""
    return check_in_validator(checked_bounds, bounds)


def _validate_initial_guess(
    initial_guess: dict[str, float] | None,
) -> dict[str, float] | None:
    """Apply ``checked_initial_guess`` in a pydantic validator."""
    return check_in_validator(checked_initial_guess, initial_guess)


#: Example block of the ``bounds`` field in the YAML template.
BOUNDS_YAML_EXAMPLE = (
    "S0: [0.0, 1.0e+10]        # signal units\n"
    "D: [1.0e-4, 5.0e-3]       # mm^2/s\n"
    "D*: [2.0e-3, 0.1]         # mm^2/s\n"
    "f: [0.0, 0.7]             # dimensionless"
)

#: Example block of the ``initial_guess`` field in the YAML template.
INITIAL_GUESS_YAML_EXAMPLE = (
    "D: 1.0e-3                 # mm^2/s\n"
    "D*: 0.01                  # mm^2/s\n"
    "f: 0.1                    # dimensionless"
)

#: Type of the ``bounds`` field of an IVIM fitting config: parameter name to
#: ``(lower, upper)``, or None. The type holds the field description.
ParameterBounds = Annotated[
    dict[str, tuple[float, float]] | None,
    BeforeValidator(_check_pair_length),
    AfterValidator(_validate_bounds),
    Field(
        description="override model defaults (omit to use model defaults)",
        json_schema_extra={"yaml_example": BOUNDS_YAML_EXAMPLE},
    ),
]

#: Type of the ``initial_guess`` field of an IVIM fitting config: parameter
#: name to start value, or None. The type holds the field description.
ParameterGuess = Annotated[
    dict[str, float] | None,
    AfterValidator(_validate_initial_guess),
    Field(
        description="override data-driven initial estimates",
        json_schema_extra={"yaml_example": INITIAL_GUESS_YAML_EXAMPLE},
    ),
]

#: Type of the ``b_threshold`` field of an IVIM fitting config. The type
#: holds the field description.
SplitBThreshold = Annotated[
    float,
    Field(
        gt=0.0,
        description=(
            "s/mm^2, b-value that separates the D and D* regimes in the "
            "initial estimates"
        ),
    ),
]


class BaseIVIMFittingMethod(BaseComponent):
    """Abstract base class for IVIM fitting methods.

    A method holds its options as constructor parameters. A subclass
    implements ``fit()``.

    A method that has per-parameter options stores them in the attributes
    ``bounds`` and ``initial_guess`` (a mapping from parameter name to value,
    or None). ``check_model()`` reads these attributes.
    """

    bounds: dict[str, tuple[float, float]] | None = None
    initial_guess: dict[str, float] | None = None

    @abstractmethod
    def fit(
        self,
        signal: NDArray[np.floating[Any]],
        b_values: NDArray[np.floating[Any]],
        model: IVIMModel,
        mask: NDArray[np.bool_] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, ParameterMap]:
        """Fit the signal model to the data.

        Parameters
        ----------
        signal : NDArray[np.floating]
            DWI signal, shape (x, y, z, n_b), (x, y, n_b) or
            (n_voxels, n_b). The last axis holds one value for each b-value.
        b_values : NDArray[np.floating]
            b-values in s/mm^2, shape (n_b,).
        model : IVIMModel
            Signal model to fit.
        mask : NDArray[np.bool_] | None
            Mask of the voxels to fit, with the spatial shape of ``signal``.
            If None, the method fits all voxels.
        progress_callback : Callable[[float], None] | None
            Progress callback (0.0 to 1.0).

        Returns
        -------
        dict[str, ParameterMap]
            One 3D map for each model parameter, with the parameter name as
            the key. The maps ``"D"`` and ``"f"`` are necessary. The key
            ``"r_squared"`` holds the goodness of fit, if the method
            computes it.
        """
        ...

    def check_model(self, model: IVIMModel) -> None:
        """Check that the options of the method agree with the signal model.

        Parameters
        ----------
        model : IVIMModel
            Signal model that the method fits.

        Raises
        ------
        DataValidationError
            If ``bounds`` or ``initial_guess`` names a parameter that the
            model does not have.
        """
        parameters = list(model.parameters)
        check_parameter_names("bounds", self.bounds, parameters)
        check_parameter_names("initial_guess", self.initial_guess, parameters)


def prepare_fit_data(
    signal: NDArray[np.floating[Any]],
    b_values: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_] | None,
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]], NDArray[np.bool_]]:
    """Return the data in the shape and on the device that a fitter needs.

    The signal becomes 4D (x, y, z, n_b) and the mask becomes 3D. If the
    GPU is available and the backend does not force the CPU, the arrays
    move to the GPU.

    Parameters
    ----------
    signal : NDArray[np.floating]
        DWI signal, shape (x, y, z, n_b), (x, y, n_b) or (n_voxels, n_b).
    b_values : NDArray[np.floating]
        b-values in s/mm^2.
    mask : NDArray[np.bool_] | None
        Mask with the spatial shape of ``signal``. If None, the mask selects
        all voxels.

    Returns
    -------
    signal_4d : NDArray[np.floating]
        Signal, shape (x, y, z, n_b).
    b_values : NDArray[np.floating]
        b-values on the device of ``signal_4d``.
    mask_3d : NDArray[np.bool_]
        Mask, shape (x, y, z).
    """
    if mask is None:
        xp = get_array_module(signal)
        mask = xp.ones(signal.shape[:-1], dtype=bool)

    # Ensure 3D spatial shape for fit_image
    if signal.ndim == 3:
        # (x, y, n_b) -> (x, y, 1, n_b)
        signal_4d = signal[:, :, np.newaxis, :]
        mask_3d = mask[:, :, np.newaxis]
    elif signal.ndim == 4:
        signal_4d = signal
        mask_3d = mask
    else:
        # (n_voxels, n_b) -> (n_voxels, 1, 1, n_b)
        signal_4d = signal[:, np.newaxis, np.newaxis, :]
        mask_3d = mask[:, np.newaxis, np.newaxis]

    # Move all data to GPU once if available. It stays there until export.
    if use_gpu():
        signal_4d = to_gpu(signal_4d)
        b_values = to_gpu(b_values)
        mask_3d = to_gpu(mask_3d)

    return signal_4d, b_values, mask_3d


def apply_ivim_quality_and_swap(param_maps: dict[str, ParameterMap]) -> None:
    """Apply IVIM domain constraints and D*/D swap in-place.

    Refines the fitter's quality mask with physiological bounds and
    ensures D* > D by swapping values where needed.

    Parameters
    ----------
    param_maps : dict[str, ParameterMap]
        Parameter maps to modify in-place.
    """
    d_map = param_maps["D"]
    d_vals = d_map.values
    xp = get_array_module(d_vals)
    f_vals = param_maps["f"].values

    # Domain quality mask
    quality = (
        d_map.quality_mask
        & (d_vals > 0)
        & (d_vals < _QUALITY_D_MAX)
        & (f_vals >= 0)
        & (f_vals <= _QUALITY_F_MAX)
    )

    if "D*" in param_maps:
        ds_vals = param_maps["D*"].values
        quality &= (ds_vals > d_vals) & (ds_vals < _QUALITY_D_STAR_MAX)

        # Ensure D* > D (swap if needed)
        swap = d_vals > ds_vals
        d_swapped = xp.where(swap, ds_vals, d_vals)
        ds_swapped = xp.where(swap, d_vals, ds_vals)

        # Update values in-place via array views
        d_map.values[...] = d_swapped
        param_maps["D*"].values[...] = ds_swapped

    # Update quality mask on all parameter maps
    for pmap in param_maps.values():
        pmap.quality_mask[...] = quality


__all__ = [
    "BaseIVIMFittingMethod",
    "ParameterBounds",
    "ParameterGuess",
    "SplitBThreshold",
    "apply_ivim_quality_and_swap",
    "checked_bounds",
    "checked_initial_guess",
    "prepare_fit_data",
]
