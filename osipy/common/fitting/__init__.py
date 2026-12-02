"""Model fitting infrastructure for osipy.

This module provides the abstract base class for fitters and
concrete implementations for Levenberg-Marquardt (non-linear least
squares), linear weighted least squares, and Bayesian (MAP) fitting.
concrete implementations for Levenberg-Marquardt (non-linear least
squares), linear weighted least squares, and Bayesian (MAP) fitting.

``FITTERS`` is the registry of the fitters for parametric signal models
(``lm``, ``wls``, ``bayesian``). The DSC deconvolution methods are in a registry of
their own (``osipy.dsc.deconvolution.DECONVOLUTION_METHODS``). Use
``FITTERS.register`` to add a fitter, ``FITTERS.create`` to make one, and
``FITTERS.names`` to list the names.
"""

from osipy.common.config import MethodConfig
from osipy.common.fitting.base import BaseFitter
from osipy.common.fitting.batch import create_empty_maps, create_parameter_maps
from osipy.common.fitting.bayesian import BayesianFitter, BayesianFitterConfig
from osipy.common.fitting.least_squares import (
    LevenbergMarquardtFitter,
    LMFitterConfig,
    WeightedLeastSquaresFitter,
    WLSFitterConfig,
)
from osipy.common.fitting.registry import FITTERS
from osipy.common.fitting.stats import fitting_statistics

DEFAULT_FITTER: MethodConfig = FITTERS.to_config("lm")
"""Config of the default fitter (``"lm"`` with its default options)."""

__all__ = [
    "DEFAULT_FITTER",
    "FITTERS",
    "BaseFitter",
    "BayesianFitter",
    "BayesianFitterConfig",
    "LMFitterConfig",
    "LevenbergMarquardtFitter",
    "WLSFitterConfig",
    "WeightedLeastSquaresFitter",
    "create_empty_maps",
    "create_parameter_maps",
    "fitting_statistics",
]
