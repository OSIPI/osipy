"""Summary statistics of fitted parameter maps.

``fitting_statistics`` gives the voxel counts of a fit and, for each
parameter, summary statistics of the values in the quality mask. The
result holds Python ``int`` and ``float`` values, thus it can go to JSON.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.exceptions import DataValidationError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray


# Reduction of each statistic. The median runs in NumPy on the host, thus the
# CPU and the GPU fits report the median of the same implementation.
_STATISTICS: dict[str, Callable[[Any, NDArray[Any]], Any]] = {
    "mean": lambda xp, values: xp.mean(values),
    "std": lambda xp, values: xp.std(values),
    "median": lambda _xp, values: np.median(to_numpy(values)),
    "min": lambda xp, values: xp.min(values),
    "max": lambda xp, values: xp.max(values),
}


def fitting_statistics(
    values: Mapping[str, NDArray[np.floating[Any]]],
    quality_mask: NDArray[np.bool_],
    statistics: Sequence[str] = ("mean", "std", "median", "min", "max"),
) -> dict[str, Any]:
    """Return the voxel counts and the per-parameter statistics of a fit.

    Parameters
    ----------
    values : Mapping[str, NDArray[np.floating]]
        Parameter values, one array for each parameter name, with the shape
        of ``quality_mask``.
    quality_mask : NDArray[np.bool_]
        Mask of the voxels with a valid fit.
    statistics : Sequence[str]
        Statistics to compute for each parameter, in the order of the
        output keys. Each item is one of ``"mean"``, ``"std"``,
        ``"median"``, ``"min"`` and ``"max"``.

    Returns
    -------
    dict[str, Any]
        ``n_voxels_total``, ``n_voxels_fitted`` and ``fit_success_rate``,
        then ``"<name>_<statistic>"`` for each parameter and statistic. A
        parameter without a voxel in the mask has no statistics. If
        ``quality_mask`` is empty, ``fit_success_rate`` is NaN.

    Raises
    ------
    DataValidationError
        If ``statistics`` names an unknown statistic.
    """
    unknown = [name for name in statistics if name not in _STATISTICS]
    if unknown:
        msg = f"Unknown statistics {unknown}. Use {list(_STATISTICS)}."
        raise DataValidationError(msg)

    xp = get_array_module(quality_mask)
    n_fitted = int(to_numpy(xp.sum(quality_mask)))
    n_total = int(quality_mask.size)
    stats: dict[str, Any] = {
        "n_voxels_total": n_total,
        "n_voxels_fitted": n_fitted,
        "fit_success_rate": n_fitted / n_total if n_total > 0 else float("nan"),
    }
    for name, parameter_values in values.items():
        valid = parameter_values[quality_mask]
        if len(valid) == 0:
            continue
        xp = get_array_module(valid)
        for statistic in statistics:
            reduced = _STATISTICS[statistic](xp, valid)
            stats[f"{name}_{statistic}"] = float(to_numpy(reduced))
    return stats


__all__ = ["fitting_statistics"]
