"""DSC normalization module.

This module normalizes DSC perfusion parameter maps to a reference region
(for example normal-appearing white matter) to give relative maps (rCBV,
rCBF). Each method that reduces the reference region to one value is a
``BaseNormalizer`` subclass in the ``NORMALIZATION_METHODS`` registry.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
"""

from osipy.dsc.normalization.base import BaseNormalizer
from osipy.dsc.normalization.registry import (
    NORMALIZATION_METHODS,
)
from osipy.dsc.normalization.white_matter import (
    MeanNormalizer,
    MedianNormalizer,
    NormalizationResult,
    RobustMeanNormalizer,
    RobustMeanNormalizerConfig,
    compute_relative_cbv,
    normalize_to_white_matter,
)

__all__ = [
    "NORMALIZATION_METHODS",
    "BaseNormalizer",
    "MeanNormalizer",
    "MedianNormalizer",
    "NormalizationResult",
    "RobustMeanNormalizer",
    "RobustMeanNormalizerConfig",
    "compute_relative_cbv",
    "normalize_to_white_matter",
]
