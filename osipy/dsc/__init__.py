"""DSC-MRI perfusion analysis module.

This module provides tools for Dynamic Susceptibility Contrast MRI (DSC-MRI)
analysis following OSIPI CAPLEX naming conventions, including:

- Signal-to-concentration conversion via delta-R2* (OSIPI: Q.EL1.009)
- Leakage correction (OSIPI: P.LC1.001) with K1/K2 estimation
- SVD deconvolution (sSVD, cSVD, oSVD, Tikhonov) for residue function recovery
- Perfusion parameter maps: CBF (Q.PH1.003), MTT (Q.PH1.006),
  TTP (Q.CD1.010), and arterial delay Ta (Q.PH1.007)
- Normalization to a reference region (rCBV, rCBF)

Each component type has one registry: ``DECONVOLUTION_METHODS``,
``LEAKAGE_METHODS`` and ``NORMALIZATION_METHODS``.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Ostergaard L et al. (1996). High resolution measurement of cerebral blood
   flow using intravascular tracer bolus passages. Part I: Mathematical
   approach and statistical analysis. Magn Reson Med 36(5):715-725.
.. [3] Dickie BR et al. A community-endorsed open-source lexicon for contrast
   agent-based perfusion MRI: A consensus guidelines report from the ISMRM Open
   Science Initiative for Perfusion Imaging (OSIPI). MRM 2024;91(5):1761-1773.
   doi:10.1002/mrm.29840
"""

# Signal to concentration
from osipy.dsc.concentration import (
    delta_r2_to_concentration,
    gamma_variate_fit,
    signal_to_delta_r2,
)

# Deconvolution
from osipy.dsc.deconvolution import (
    DECONVOLUTION_METHODS,
    BaseDeconvolver,
    CSVDConfig,
    DeconvolutionResult,
    OSVDConfig,
    SSVDConfig,
    TikhonovConfig,
)

# Leakage correction
from osipy.dsc.leakage import (
    LEAKAGE_METHODS,
    BaseLeakageCorrector,
    BSWConfig,
    LeakageCorrectionResult,
    correct_leakage,
)

# Normalization
from osipy.dsc.normalization import (
    NORMALIZATION_METHODS,
    BaseNormalizer,
    NormalizationResult,
    RobustMeanNormalizerConfig,
    compute_relative_cbv,
    normalize_to_white_matter,
)

# Perfusion parameters
from osipy.dsc.parameters import (
    DSCPerfusionMaps,
    compute_cbv,
    compute_mtt,
    compute_perfusion_maps,
)

__all__ = [
    "DECONVOLUTION_METHODS",
    "LEAKAGE_METHODS",
    "NORMALIZATION_METHODS",
    "BSWConfig",
    "BaseDeconvolver",
    "BaseLeakageCorrector",
    "BaseNormalizer",
    "CSVDConfig",
    "DSCPerfusionMaps",
    "DeconvolutionResult",
    "LeakageCorrectionResult",
    "NormalizationResult",
    "OSVDConfig",
    "RobustMeanNormalizerConfig",
    "SSVDConfig",
    "TikhonovConfig",
    "compute_cbv",
    "compute_mtt",
    "compute_perfusion_maps",
    "compute_relative_cbv",
    "correct_leakage",
    "delta_r2_to_concentration",
    "gamma_variate_fit",
    "normalize_to_white_matter",
    "signal_to_delta_r2",
]
