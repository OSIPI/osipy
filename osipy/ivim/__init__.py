"""IVIM (Intravoxel Incoherent Motion) analysis module.

This module provides tools for IVIM-DWI analysis. It fits a signal model
to multi-b-value data to separate the diffusion and the perfusion
contributions.

IVIM has two component types. Each one has a registry, a base class and
config models:

- Signal model: ``IVIM_MODELS``, ``IVIMModel``
- Fitting method: ``IVIM_FITTING_METHODS``, ``BaseIVIMFittingMethod``

The b-values come from the data.

Functions
---------
fit_ivim
    Fit an IVIM signal model to DWI data.

References
----------
Le Bihan D et al. (1988). Separation of diffusion and perfusion in intravoxel
incoherent motion MR imaging. Radiology 168(2):497-505.

Federau C (2017). Intravoxel incoherent motion MRI as a means to measure
in vivo perfusion: A review of the evidence. NMR Biomed 30(11):e3780.
"""

# Fitting methods
from osipy.ivim.fitting import (
    IVIM_FITTING_METHODS,
    BaseIVIMFittingMethod,
    BayesianFittingConfig,
    FullFittingConfig,
    IVIMFitResult,
    SegmentedFittingConfig,
    fit_ivim,
)

# Signal models
from osipy.ivim.models import (
    IVIM_MODELS,
    IVIMBiexponentialModel,
    IVIMModel,
    IVIMParams,
    IVIMSimplifiedModel,
    SimplifiedModelConfig,
)

__all__ = [
    "IVIM_FITTING_METHODS",
    "IVIM_MODELS",
    "BaseIVIMFittingMethod",
    "BayesianFittingConfig",
    "FullFittingConfig",
    "IVIMBiexponentialModel",
    "IVIMFitResult",
    "IVIMModel",
    "IVIMParams",
    "IVIMSimplifiedModel",
    "SegmentedFittingConfig",
    "SimplifiedModelConfig",
    "fit_ivim",
]
