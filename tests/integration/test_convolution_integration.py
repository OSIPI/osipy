"""Integration tests for convolution module with DCE/DSC models.

This test verifies that the new dcmri-style convolution functions integrate
correctly with the existing pharmacokinetic models and produce accurate
results.
"""

import numpy as np

from osipy.dsc.deconvolution import get_deconvolver


class TestDeconvolutionWithDSCModels:
    """Test deconvolution with DSC perfusion models."""

    def test_svd_deconvolution_produces_valid_cbf(self):
        """Test SVD deconvolution produces valid CBF estimates."""
        # Create synthetic DSC data
        n_time = 60
        t = np.linspace(0, 60, n_time)  # 60 seconds

        # Gamma variate AIF
        alpha, beta = 3.0, 0.5
        aif = (t**alpha) * np.exp(-t / beta)
        aif = aif / np.max(aif)

        # Exponential residue function with known CBF
        true_cbf = 60.0  # ml/100g/min
        mtt = 5.0  # seconds
        residue = true_cbf * np.exp(-t / mtt)

        # Create tissue concentration: C(t) = CBF * AIF ⊗ R(t)
        dt = t[1] - t[0]
        tissue = np.convolve(aif, residue / true_cbf)[:n_time] * dt
        tissue = tissue.reshape(1, 1, 1, n_time)  # 4D shape

        # Run SVD deconvolution via registry
        deconvolver = get_deconvolver("oSVD")
        result = deconvolver.deconvolve(tissue, aif, t)

        # Check result structure
        assert result.cbf.shape == (1, 1, 1)
        assert result.mtt.shape == (1, 1, 1)
        assert result.residue_function.shape == tissue.shape

        # CBF should be positive
        assert result.cbf[0, 0, 0] > 0
