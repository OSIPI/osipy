"""IVIM signal models.

This module defines the IVIM signal models for DWI analysis: the
bi-exponential model and the simplified model. The models separate the
diffusion and the perfusion contributions to the signal.

``IVIM_MODELS`` is the registry of the signal models. Use
``IVIM_MODELS.register`` to add a model, ``IVIM_MODELS.create`` to make
one, and ``IVIM_MODELS.names`` to list the names.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Le Bihan D et al. (1988). Radiology 168(2):497-505.
"""

from osipy.ivim.models.base import IVIMModel, IVIMParams
from osipy.ivim.models.biexponential import (
    IVIMBiexponentialModel,
    IVIMSimplifiedModel,
    SimplifiedModelConfig,
)
from osipy.ivim.models.registry import (
    IVIM_MODELS,
)

__all__ = [
    "IVIM_MODELS",
    "IVIMBiexponentialModel",
    "IVIMModel",
    "IVIMParams",
    "IVIMSimplifiedModel",
    "SimplifiedModelConfig",
]
