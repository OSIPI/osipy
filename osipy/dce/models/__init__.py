"""Pharmacokinetic models for DCE-MRI.

This module provides implementations of standard tracer kinetic
models for DCE-MRI analysis following the OSIPI CAPLEX lexicon.

Available models:

- Tofts (OSIPI: M.IC1.004)
- Extended Tofts (OSIPI: M.IC1.005)
- Patlak (OSIPI: M.IC1.006)
- Two-Compartment Exchange Model (OSIPI: M.IC1.009)
- Two-Compartment Uptake Model (OSIPI: M.IC1.007)

``DCE_MODELS`` is the registry of the models. Use
``DCE_MODELS.register`` to add a model, ``DCE_MODELS.create`` to make
one, and ``DCE_MODELS.names`` to list the names.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for contrast
       agent-based perfusion MRI: A consensus guidelines report from the ISMRM
       Open Science Initiative for Perfusion Imaging (OSIPI). MRM
       2024;91(5):1761-1773. doi:10.1002/mrm.29840
.. [3] Sourbron SP, Buckley DL. MRM 2011;66(3):735-745.
.. [4] Sourbron SP, Buckley DL. NMR Biomed 2013;26(8):1004-1027.
"""

from osipy.dce.models.base import BasePerfusionModel, ModelParameters
from osipy.dce.models.extended_tofts import ExtendedToftsModel, ExtendedToftsParams
from osipy.dce.models.patlak import PatlakModel, PatlakParams
from osipy.dce.models.registry import (
    DCE_MODELS,
)
from osipy.dce.models.tofts import ToftsModel, ToftsParams
from osipy.dce.models.two_compartment import TwoCompartmentModel, TwoCompartmentParams
from osipy.dce.models.two_compartment_uptake import (
    TwoCompartmentUptakeModel,
    TwoCompartmentUptakeParams,
)

__all__ = [
    "DCE_MODELS",
    "BasePerfusionModel",
    "ExtendedToftsModel",
    "ExtendedToftsParams",
    "ModelParameters",
    "PatlakModel",
    "PatlakParams",
    "ToftsModel",
    "ToftsParams",
    "TwoCompartmentModel",
    "TwoCompartmentParams",
    "TwoCompartmentUptakeModel",
    "TwoCompartmentUptakeParams",
]
