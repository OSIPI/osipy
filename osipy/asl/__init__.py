"""ASL perfusion analysis module.

This module provides tools for Arterial Spin Labeling MRI analysis,
including CBF quantification for different labeling schemes (PASL, CASL,
pCASL). Parameter naming and units follow the OSIPI ASL Lexicon:

- CBF (cerebral blood flow): mL/100g/min
- ATT (arterial transit time): ms
- M0 (equilibrium magnetization): a.u.

ASL has three component types. Each one has a registry, a base class and
config models:

- M0 calibration: ``M0_CALIBRATIONS``, ``BaseM0Calibration``
- Difference method: ``DIFFERENCE_METHODS``, ``BaseDifferenceMethod``
- Quantification method: ``QUANTIFICATION_METHODS``,
  ``BaseQuantificationMethod``

``ASLAcquisitionParams`` (from ``osipy.common.types``) holds the values
that the acquisition fixes (labeling type, PLD, labeling duration, bolus
duration, volume order). A method holds only its assumed constants.

Functions
---------
quantify_cbf
    Compute absolute CBF (and ATT for the multi-PLD method) from ASL
    difference images.
apply_m0_calibration
    Apply M0 calibration to ASL data.
compute_control_label_difference
    Compute the difference image from control and label volumes.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Alsop DC et al. (2015). Recommended implementation of arterial
   spin-labeled perfusion MRI for clinical applications: A consensus of
   the ISMRM Perfusion Study Group and the European Consortium for ASL
   in Dementia. Magn Reson Med 73(1):102-116.
.. [3] Suzuki Y et al. (2024). ASL lexicon and reporting
   recommendations: A consensus report from the ISMRM Open Science
   Initiative for Perfusion Imaging (OSIPI). MRM 91(5):1743-1760.
"""

# Calibration
from osipy.asl.calibration import (
    M0_CALIBRATIONS,
    BaseM0Calibration,
    ReferenceRegionM0Config,
    SingleM0Config,
    VoxelwiseM0Config,
    apply_m0_calibration,
)

# Differencing
from osipy.asl.differencing import (
    DIFFERENCE_METHODS,
    BaseDifferenceMethod,
    compute_control_label_difference,
    compute_pcasl_difference,
)

# Quantification
from osipy.asl.quantification import (
    QUANTIFICATION_METHODS,
    ASLQuantificationResult,
    BaseQuantificationMethod,
    MultiPLDConfig,
    SinglePLDConfig,
    quantify_cbf,
)

# Acquisition: the class and the enum of osipy.common.types
from osipy.common.types import ASLAcquisitionParams, LabelingType

__all__ = [
    "DIFFERENCE_METHODS",
    "M0_CALIBRATIONS",
    "QUANTIFICATION_METHODS",
    "ASLAcquisitionParams",
    "ASLQuantificationResult",
    "BaseDifferenceMethod",
    "BaseM0Calibration",
    "BaseQuantificationMethod",
    "LabelingType",
    "MultiPLDConfig",
    "ReferenceRegionM0Config",
    "SingleM0Config",
    "SinglePLDConfig",
    "VoxelwiseM0Config",
    "apply_m0_calibration",
    "compute_control_label_difference",
    "compute_pcasl_difference",
    "quantify_cbf",
]
