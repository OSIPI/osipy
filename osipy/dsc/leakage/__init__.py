"""DSC leakage correction module (OSIPI: P.LC1.001).

This module implements contrast agent leakage correction for DSC-MRI,
addressing T1 and T2* effects from extravasation in tumors with
blood-brain barrier breakdown. Estimates leakage coefficients K1
(OSIPI: Q.LC1.001) and K2 (OSIPI: Q.LC1.002).

Each method is a ``BaseLeakageCorrector`` subclass in the
``LEAKAGE_METHODS`` registry.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for contrast
       agent-based perfusion MRI: A consensus guidelines report from the ISMRM
       Open Science Initiative for Perfusion Imaging (OSIPI). MRM
       2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from osipy.dsc.leakage.base import BaseLeakageCorrector, LeakageCorrectionResult
from osipy.dsc.leakage.correction import (
    BSWConfig,
    BSWCorrector,
    NoLeakageCorrection,
    correct_leakage,
)
from osipy.dsc.leakage.registry import (
    LEAKAGE_METHODS,
)

__all__ = [
    "LEAKAGE_METHODS",
    "BSWConfig",
    "BSWCorrector",
    "BaseLeakageCorrector",
    "LeakageCorrectionResult",
    "NoLeakageCorrection",
    "correct_leakage",
]
