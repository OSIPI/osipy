"""Signal-to-concentration conversion for DCE-MRI (OSIPI: P.SC1.001).

This module converts signal intensity to indicator concentration
(OSIPI: Q.IC1.001).

``CONCENTRATION_MODELS`` is the registry of the conversion models. Use
``CONCENTRATION_MODELS.register`` to add a model, ``CONCENTRATION_MODELS.create`` to make
one, and ``CONCENTRATION_MODELS.names`` to list the names.
``signal_to_concentration`` runs the selected model.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
"""

from osipy.common.types import DCEAcquisitionParams
from osipy.dce.concentration.base import BaseConcentrationModel
from osipy.dce.concentration.registry import (
    CONCENTRATION_MODELS,
)
from osipy.dce.concentration.signal_to_conc import (
    LinearConcentrationModel,
    SPGRConcentrationModel,
    signal_to_concentration,
)

__all__ = [
    "CONCENTRATION_MODELS",
    "BaseConcentrationModel",
    "DCEAcquisitionParams",
    "LinearConcentrationModel",
    "SPGRConcentrationModel",
    "signal_to_concentration",
]
