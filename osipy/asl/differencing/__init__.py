"""ASL control-label differencing module.

This module provides the methods that compute the difference magnetization
(ΔM = control - label) from raw ASL volumes.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
"""

from osipy.asl.differencing.base import BaseDifferenceMethod
from osipy.asl.differencing.methods import (
    MeanDifference,
    PairwiseDifference,
    SurroundDifference,
    compute_control_label_difference,
    compute_pcasl_difference,
)
from osipy.asl.differencing.registry import (
    DIFFERENCE_METHODS,
)

__all__ = [
    "DIFFERENCE_METHODS",
    "BaseDifferenceMethod",
    "MeanDifference",
    "PairwiseDifference",
    "SurroundDifference",
    "compute_control_label_difference",
    "compute_pcasl_difference",
]
