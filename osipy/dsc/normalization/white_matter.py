"""DSC normalization to a reference region.

This module provides functions for normalizing DSC perfusion parameters
to reference regions, particularly white matter normalization. Produces
relative perfusion measures (e.g. rCBV, rCBF) by dividing by a reference
tissue value.

Each method that reduces the reference region to one value is a
``BaseNormalizer`` subclass in the ``NORMALIZATION_METHODS`` registry.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Boxerman JL et al. (2006). Relative cerebral blood volume maps corrected
   for contrast agent extravasation significantly correlate with glioma tumor
   grade, whereas uncorrected maps do not. AJNR 27(4):859-867.
.. [3] Dickie BR et al. (2024). A community-endorsed open-source lexicon for
   contrast agent-based perfusion MRI: A consensus guidelines report from the
   ISMRM Open Science Initiative for Perfusion Imaging (OSIPI). MRM
   91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, override

import numpy as np
from pydantic import Field, field_validator

from osipy.common.backend.array_module import (
    get_array_module,
    ignore_fp_errors,
    to_numpy,
)
from osipy.common.checks import check_in_validator, is_finite_number
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.dsc.normalization.base import BaseNormalizer
from osipy.dsc.normalization.registry import (
    NORMALIZATION_METHODS,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


class RobustMeanNormalizerConfig(MethodConfig):
    """Configuration of the robust mean normalization (``"robust_mean"``)."""

    method: Literal["robust_mean"] = "robust_mean"
    percentile_range: tuple[float, float] = Field(
        default=(25.0, 75.0),
        description="[low, high] percentiles; the mean uses the values between them",
    )

    @field_validator("percentile_range")
    @classmethod
    def validate_percentile_range(cls, v: tuple[float, float]) -> tuple[float, float]:
        """Validate that the range obeys ``0 <= low < high <= 100``."""
        return check_in_validator(_check_percentile_range, v)


@NORMALIZATION_METHODS.register("mean")
class MeanNormalizer(BaseNormalizer):
    """Reference value is the mean of the reference region."""

    name = "Mean"
    reference = "No literature reference"

    @override
    def reference_value(self, values: NDArray[np.floating[Any]]) -> float:
        xp = get_array_module(values)
        return float(xp.mean(values))


@NORMALIZATION_METHODS.register("median")
class MedianNormalizer(BaseNormalizer):
    """Reference value is the median of the reference region."""

    name = "Median"
    reference = "No literature reference"

    @override
    def reference_value(self, values: NDArray[np.floating[Any]]) -> float:
        xp = get_array_module(values)
        return float(xp.median(values))


@NORMALIZATION_METHODS.register("robust_mean", config=RobustMeanNormalizerConfig)
class RobustMeanNormalizer(BaseNormalizer):
    """Reference value is the mean of the values in a percentile range.

    Parameters
    ----------
    percentile_range : tuple[float, float]
        Low and high percentile. The mean uses the values between the two
        percentiles (inclusive).

    Raises
    ------
    DataValidationError
        If ``percentile_range`` is not a pair with
        ``0 <= low < high <= 100``.
    """

    name = "Robust mean"
    reference = "No literature reference"

    def __init__(self, percentile_range: tuple[float, float] = (25.0, 75.0)) -> None:
        self.percentile_range = _check_percentile_range(percentile_range)

    def reference_value(self, values: NDArray[np.floating[Any]]) -> float:
        """Return the mean of the values in the percentile range.

        Parameters
        ----------
        values : NDArray[np.floating]
            Values of the reference region, shape ``(n_voxels,)``.

        Returns
        -------
        float
            Mean of the values between the two percentiles. If no value is
            in the range, the mean of all values.
        """
        xp = get_array_module(values)
        low_p, high_p = self.percentile_range
        low_val = xp.percentile(values, low_p)
        high_val = xp.percentile(values, high_p)
        robust_values = values[(values >= low_val) & (values <= high_val)]
        return (
            float(xp.mean(robust_values))
            if len(robust_values) > 0
            else float(xp.mean(values))
        )


@dataclass
class NormalizationResult:
    """Result of perfusion map normalization.

    Attributes
    ----------
    normalized_map : ParameterMap
        Normalized parameter map (relative values).
    reference_value : float
        Reference value of the reference region (mean, median or robust
        mean, as the method gives it).
    reference_std : float
        Standard deviation in reference region.
    reference_mask : NDArray[np.bool_]
        Mask of reference region voxels used.
    """

    normalized_map: ParameterMap
    reference_value: float
    reference_std: float
    reference_mask: NDArray[np.bool_]


def normalize_to_white_matter(
    parameter_map: ParameterMap,
    white_matter_mask: NDArray[np.bool_],
    method: str | MethodConfig = "mean",
) -> NormalizationResult:
    """Normalize perfusion parameter map to white matter reference.

    Divides parameter values by the reference value of the white matter
    region to produce relative perfusion measurements. This is particularly
    important for rCBV in tumor imaging.

    Parameters
    ----------
    parameter_map : ParameterMap
        Parameter map to normalize (e.g., CBV, CBF).
    white_matter_mask : NDArray[np.bool_]
        Binary mask defining white matter reference region.
        Ideally contralateral normal-appearing white matter.
    method : str | MethodConfig
        Normalization method from the ``NORMALIZATION_METHODS`` registry
        (``"mean"``, ``"median"``, ``"robust_mean"``): a name (default
        settings) or the config of a method, for example
        ``RobustMeanNormalizerConfig(percentile_range=(10.0, 90.0))``.

    Returns
    -------
    NormalizationResult
        Normalized map and reference statistics.

    Raises
    ------
    DataValidationError
        If ``method`` does not select a registered method, or if
        white_matter_mask is empty or shapes don't match.

    Notes
    -----
    For rCBV, typical normal white matter values are used as reference,
    making the normalized rCBV = 1.0 in normal white matter and elevated
    (>1.5-2.0) in high-grade tumors.

    References
    ----------
    Wetzel SG et al. (2002). Relative cerebral blood volume measurements
    in intracranial mass lesions: interobserver and intraobserver
    reproducibility study. Radiology 224(3):797-803.
    doi:10.1148/radiol.2243011014.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.common.parameter_map import ParameterMap
    >>> from osipy.dsc.normalization import normalize_to_white_matter
    >>> cbv_values = np.random.rand(64, 64, 20) * 5
    >>> cbv_map = ParameterMap(
    ...     name="CBV", symbol="CBV", units="ml/100g",
    ...     values=cbv_values, affine=np.eye(4)
    ... )
    >>> wm_mask = np.zeros((64, 64, 20), dtype=bool)
    >>> wm_mask[10:20, 10:20, 5:15] = True
    >>> result = normalize_to_white_matter(cbv_map, wm_mask)
    """
    normalizer = NORMALIZATION_METHODS.create(method)

    values = parameter_map.values
    xp = get_array_module(values, white_matter_mask)

    # Validate shapes
    if white_matter_mask.shape != values.shape[:3]:
        # Try to broadcast mask to 3D portion
        if white_matter_mask.ndim == 2 and values.ndim == 3:
            # Expand 2D mask to 3D
            white_matter_mask = xp.broadcast_to(
                white_matter_mask[..., np.newaxis],
                values.shape,
            ).copy()
        else:
            msg = (
                f"White matter mask shape {white_matter_mask.shape} "
                f"doesn't match parameter map shape {values.shape}"
            )
            raise DataValidationError(msg)

    # Ensure mask is boolean
    white_matter_mask = white_matter_mask.astype(bool)

    if not xp.any(white_matter_mask):
        msg = "White matter mask is empty"
        raise DataValidationError(msg)

    # Get values in reference region
    wm_values = values[white_matter_mask]

    # Remove any invalid values
    wm_values = wm_values[xp.isfinite(wm_values)]
    wm_values = wm_values[wm_values > 0]

    if len(wm_values) == 0:
        msg = "No valid values in white matter region"
        raise DataValidationError(msg)

    ref_value = normalizer.reference_value(wm_values)
    ref_std = float(xp.std(wm_values))

    # Normalize the map
    with ignore_fp_errors(xp):
        normalized_values = values / ref_value

    normalized_values = xp.nan_to_num(
        normalized_values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # Create normalized parameter map
    normalized_map = ParameterMap(
        name=f"r{parameter_map.name}",
        symbol=f"r{parameter_map.symbol}",
        units="relative",
        values=to_numpy(normalized_values),
        affine=parameter_map.affine,
        quality_mask=parameter_map.quality_mask,
        model_name=parameter_map.model_name,
        fitting_method=parameter_map.fitting_method,
        literature_reference=parameter_map.literature_reference,
    )

    return NormalizationResult(
        normalized_map=normalized_map,
        reference_value=ref_value,
        reference_std=ref_std,
        reference_mask=to_numpy(white_matter_mask),
    )


def compute_relative_cbv(
    cbv_map: ParameterMap,
    white_matter_mask: NDArray[np.bool_],
) -> ParameterMap:
    """Compute relative CBV (rCBV) normalized to white matter.

    Convenience function for the most common normalization use case. It
    uses the ``robust_mean`` method with its default percentile range.

    Parameters
    ----------
    cbv_map : ParameterMap
        Absolute CBV map.
    white_matter_mask : NDArray[np.bool_]
        White matter reference region mask.

    Returns
    -------
    ParameterMap
        Relative CBV map (rCBV).

    Examples
    --------
    >>> rcbv = compute_relative_cbv(cbv_map, wm_mask)
    """
    result = normalize_to_white_matter(cbv_map, white_matter_mask, method="robust_mean")
    return result.normalized_map


def _check_percentile_range(value: object) -> tuple[float, float]:
    """Return ``value`` as a ``(low, high)`` pair of percentiles."""
    bounds: list[float] = []
    if isinstance(value, (tuple, list)) and len(value) == 2:
        bounds = [float(p) for p in value if is_finite_number(p)]
    if len(bounds) != 2 or not 0.0 <= bounds[0] < bounds[1] <= 100.0:
        msg = f"percentile_range must be a pair with 0 <= low < high <= 100, got {value!r}"
        raise DataValidationError(msg)
    return (bounds[0], bounds[1])


__all__ = [
    "MeanNormalizer",
    "MedianNormalizer",
    "NormalizationResult",
    "RobustMeanNormalizer",
    "RobustMeanNormalizerConfig",
    "compute_relative_cbv",
    "normalize_to_white_matter",
]
