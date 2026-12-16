"""IVIM fitting methods.

This module provides the algorithms that estimate the IVIM parameters.

``IVIM_FITTING_METHODS`` is the registry of the fitting methods
(``segmented``, ``full``, ``bayesian``). Use
``IVIM_FITTING_METHODS.register`` to add a method, ``IVIM_FITTING_METHODS.create`` to make
one, and ``IVIM_FITTING_METHODS.names`` to list the names. ``fit_ivim`` builds a
signal model and a fitting method from their registries and runs the fit.
"""

from osipy.ivim.fitting.base import (
    BaseIVIMFittingMethod,
    apply_ivim_quality_and_swap,
    check_parameter_names,
    prepare_fit_data,
)
from osipy.ivim.fitting.bayesian_ivim import (
    BayesianFittingConfig,
    BayesianIVIMFitting,
)
from osipy.ivim.fitting.estimators import (
    FullFittingConfig,
    FullIVIMFitting,
    IVIMFitResult,
    SegmentedFittingConfig,
    SegmentedIVIMFitting,
    fit_ivim,
)
from osipy.ivim.fitting.registry import (
    IVIM_FITTING_METHODS,
)

__all__ = [
    "IVIM_FITTING_METHODS",
    "BaseIVIMFittingMethod",
    "BayesianFittingConfig",
    "BayesianIVIMFitting",
    "FullFittingConfig",
    "FullIVIMFitting",
    "IVIMFitResult",
    "SegmentedFittingConfig",
    "SegmentedIVIMFitting",
    "apply_ivim_quality_and_swap",
    "check_parameter_names",
    "fit_ivim",
    "prepare_fit_data",
]
