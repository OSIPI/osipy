"""DCE-MRI perfusion analysis module.

This module provides tools for Dynamic Contrast-Enhanced MRI analysis,
including T1 mapping, signal-to-concentration conversion, and
pharmacokinetic model fitting following the OSIPI CAPLEX lexicon.

Available models:
    - Tofts (OSIPI: M.IC1.004)
    - Extended Tofts (OSIPI: M.IC1.005)
    - Patlak (OSIPI: M.IC1.006)
    - Two-Compartment Exchange Model (OSIPI: M.IC1.009)
    - Two-Compartment Uptake Model (OSIPI: M.IC1.007)

Key quantities:
    - Ktrans: Volume transfer constant (OSIPI: Q.PH1.008), 1/min
    - ve: Extravascular extracellular volume fraction (OSIPI: Q.PH1.001), unitless fraction [0, 1]
    - vp: Plasma volume fraction (OSIPI: Q.PH1.001), unitless fraction [0, 1]
    - Fp: Plasma flow (OSIPI: Q.PH1.002), mL/min/100mL
    - PS: Permeability-surface area product (OSIPI: Q.PH1.004), mL/min/100mL

DCE has three component types. Each one has a registry and a base class.
Use ``REGISTRY.register`` to add a component, ``REGISTRY.create`` to make
one, and ``REGISTRY.names`` to list the names:

- Pharmacokinetic model: ``DCE_MODELS``, ``BasePerfusionModel``
- T1 mapping method: ``T1_METHODS``, ``BaseT1Method``
- Signal-to-concentration model: ``CONCENTRATION_MODELS``,
  ``BaseConcentrationModel``

The AIF component types (population AIF model, AIF detector, AIF source)
are in ``osipy.common.aif``. The fitter registry is in
``osipy.common.fitting``.

``DCEAcquisitionParams`` (from ``osipy.common.types``) holds the values
that the acquisition fixes (TR, flip angles, baseline frames, relaxivity).

GPU Acceleration
----------------
This module supports GPU acceleration via CuPy when available.
Input arrays can be NumPy (CPU) or CuPy (GPU) arrays. When GPU is
available, operations are automatically accelerated.

Functions
---------
compute_t1_map
    Compute T1 map from multi-flip-angle or Look-Locker data.
signal_to_concentration
    Convert signal intensity to indicator concentration (OSIPI: Q.IC1.001).
fit_model
    Fit a registered DCE model, selected by name or by config.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for contrast agent-based perfusion MRI: A consensus guidelines report from the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI). MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
.. [3] Tofts PS et al. J Magn Reson Imaging 1999;10(3):223-232.
"""

# Signal to concentration
from osipy.dce.concentration import (
    CONCENTRATION_MODELS,
    BaseConcentrationModel,
    DCEAcquisitionParams,
    signal_to_concentration,
)

# High-level fitting
from osipy.dce.fitting import (
    DCEFitResult,
    fit_model,
)

# Pharmacokinetic models
from osipy.dce.models import (
    DCE_MODELS,
    BasePerfusionModel,
    ExtendedToftsModel,
    ExtendedToftsParams,
    ModelParameters,
    PatlakModel,
    PatlakParams,
    ToftsModel,
    ToftsParams,
    TwoCompartmentModel,
    TwoCompartmentParams,
    TwoCompartmentUptakeModel,
    TwoCompartmentUptakeParams,
)

# T1 mapping
from osipy.dce.t1_mapping import (
    T1_METHODS,
    BaseT1Method,
    LookLockerConfig,
    T1MappingResult,
    VFAConfig,
    compute_t1_map,
)

__all__ = [
    "CONCENTRATION_MODELS",
    "DCE_MODELS",
    "T1_METHODS",
    "BaseConcentrationModel",
    "BasePerfusionModel",
    "BaseT1Method",
    "DCEAcquisitionParams",
    "DCEFitResult",
    "ExtendedToftsModel",
    "ExtendedToftsParams",
    "LookLockerConfig",
    "ModelParameters",
    "PatlakModel",
    "PatlakParams",
    "T1MappingResult",
    "ToftsModel",
    "ToftsParams",
    "TwoCompartmentModel",
    "TwoCompartmentParams",
    "TwoCompartmentUptakeModel",
    "TwoCompartmentUptakeParams",
    "VFAConfig",
    "compute_t1_map",
    "fit_model",
    "signal_to_concentration",
]
