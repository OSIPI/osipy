"""Choosing a DSC deconvolution method by name or by config object."""

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.fitting.registry import FITTER_REGISTRY
from osipy.dsc.deconvolution.config import (
    DECONVOLVER_CONFIGS,
    DECONVOLVER_REGISTRY,
    CSVDConfig,
    OSVDConfig,
    make_deconvolver,
)
from osipy.dsc.parameters import compute_perfusion_maps


@pytest.fixture(scope="module")
def data():
    """Gamma-variate AIF convolved with exponential residues of different MTT."""
    t = np.arange(60) * 1.5
    aif = np.where(t > 6, (t - 6) ** 3 * np.exp(-(t - 6) / 1.5), 0.0)
    aif = 20 * aif / aif.max()
    mtt = np.linspace(2.0, 8.0, 8)
    R = np.exp(-t[None, :] / mtt[:, None])
    conc = np.stack([0.01 * np.convolve(aif, r)[: t.size] * 1.5 for r in R])
    conc += np.random.default_rng(0).normal(0, 0.01 * conc.max(), conc.shape)
    return conc.reshape(2, 4, 1, t.size), aif, t


class TestMakeDeconvolver:
    def test_name_uses_defaults(self):
        fitter = make_deconvolver("cSVD")
        assert fitter.threshold == CSVDConfig().threshold

    def test_config_params_reach_fitter(self):
        fitter = make_deconvolver(OSVDConfig(oscillation_index=0.05))
        assert fitter.oscillation_index == 0.05

    def test_unknown_name_raises(self):
        with pytest.raises(DataValidationError, match="Unknown deconvolution"):
            make_deconvolver("tikhonov")

    def test_registry_is_the_fitter_registry(self):
        for name, cls in DECONVOLVER_REGISTRY.items():
            assert FITTER_REGISTRY[name] is cls
            assert cls.fitting_method_name == name
            assert cls.matrix_type in ("toeplitz", "circulant")


class TestComputePerfusionMaps:
    @pytest.mark.parametrize("method", sorted(DECONVOLVER_CONFIGS))
    def test_every_method_runs(self, data, method):
        conc, aif, t = data
        maps = compute_perfusion_maps(conc, aif, t, deconvolution=method)
        assert np.all(np.isfinite(maps.cbf.values))
        assert np.all(maps.cbf.values > 0)

    def test_threshold_is_used(self, data):
        conc, aif, t = data
        low = compute_perfusion_maps(
            conc, aif, t, deconvolution=CSVDConfig(threshold=0.05)
        )
        high = compute_perfusion_maps(
            conc, aif, t, deconvolution=CSVDConfig(threshold=0.5)
        )
        assert not np.allclose(low.cbf.values, high.cbf.values)

    def test_name_equals_default_config(self, data):
        conc, aif, t = data
        by_name = compute_perfusion_maps(conc, aif, t, deconvolution="cSVD")
        by_cfg = compute_perfusion_maps(conc, aif, t, deconvolution=CSVDConfig())
        assert np.array_equal(by_name.cbf.values, by_cfg.cbf.values)
