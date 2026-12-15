"""DSC deconvolution module.

This module implements SVD-based deconvolution methods for estimating
the residue function and perfusion parameters including CBF
(OSIPI: Q.PH1.003), MTT (OSIPI: Q.PH1.006), and arterial delay Ta
(OSIPI: Q.PH1.007) from DSC-MRI data.

Each method is a ``BaseDeconvolver`` subclass in the
``DECONVOLUTION_METHODS`` registry. Build a method with
``DECONVOLUTION_METHODS.create(name_or_config)``. A deconvolver has two entry points:

- ``fit_image(deconvolver.bind(aif, time), data, mask)`` returns the CBF,
  MTT and ``delay`` parameter maps. ``compute_perfusion_maps`` uses it.
- ``deconvolve(concentration, aif, time, mask)`` also returns the residue
  function.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. A community-endorsed open-source lexicon for
       contrast agent-based perfusion MRI: A consensus guidelines report
       from the ISMRM Open Science Initiative for Perfusion Imaging
       (OSIPI). MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from osipy.dsc.deconvolution.base import BaseDeconvolver, DeconvolutionResult
from osipy.dsc.deconvolution.registry import (
    DECONVOLUTION_METHODS,
)
from osipy.dsc.deconvolution.signal_model import BoundDSCModel, DSCConvolutionModel
from osipy.dsc.deconvolution.svd_fitters import (
    CSVDConfig,
    CSVDFitter,
    OSVDConfig,
    OSVDFitter,
    SSVDConfig,
    SSVDFitter,
    TikhonovConfig,
    TikhonovFitter,
)

__all__ = [
    "DECONVOLUTION_METHODS",
    "BaseDeconvolver",
    "BoundDSCModel",
    "CSVDConfig",
    "CSVDFitter",
    "DSCConvolutionModel",
    "DeconvolutionResult",
    "OSVDConfig",
    "OSVDFitter",
    "SSVDConfig",
    "SSVDFitter",
    "TikhonovConfig",
    "TikhonovFitter",
]
