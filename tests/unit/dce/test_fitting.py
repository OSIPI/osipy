"""Unit tests for DCE high-level fitting functions.

Tests for fit_model and DCEFitResult.
"""

import numpy as np
import pytest

from osipy.common.exceptions import FittingError
from osipy.common.parameter_map import ParameterMap
from osipy.dce.fitting import (
    DCEFitResult,
    fit_model,
)


class TestFitModelBasic:
    """Basic tests for fit_model function."""

    def test_fit_shape_mismatch_raises(self) -> None:
        """Test that shape mismatch raises error."""
        time = np.linspace(0, 300, 60)
        aif = np.random.rand(50)  # Wrong length
        concentration = np.random.rand(4, 4, 60)

        with pytest.raises(FittingError, match="does not match"):
            fit_model("tofts", concentration, aif, time)


class TestDCEFitResult:
    """Tests for DCEFitResult dataclass."""

    def test_result_structure(self) -> None:
        """Test result structure and defaults."""
        values = np.ones((2, 2, 1))
        affine = np.eye(4)

        param_maps = {
            "Ktrans": ParameterMap(
                name="Ktrans",
                symbol="Ktrans",
                units="1/min",
                values=values,
                affine=affine,
            ),
        }
        quality_mask = np.ones((2, 2, 1), dtype=bool)

        result = DCEFitResult(
            parameter_maps=param_maps,
            quality_mask=quality_mask,
            model_name="Test Model",
        )

        assert result.parameter_maps == param_maps
        assert np.array_equal(result.quality_mask, quality_mask)
        assert result.model_name == "Test Model"
        assert result.r_squared_map is None
        assert result.residual_map is None
        assert result.fitting_stats == {}


class TestPatlakIntegration:
    """Integration tests for Patlak model."""

    def test_patlak_model_basic(self) -> None:
        """Test Patlak model characteristics."""
        from osipy.dce.models import PatlakModel, PatlakParams

        model = PatlakModel()
        t = np.linspace(0, 300, 60)

        aif = 5.0 * np.exp(-t / 30.0) + 1.0 * np.exp(-t / 300.0)

        params = PatlakParams(ktrans=0.1, vp=0.02)
        ct = model.predict(t, aif, params)

        assert ct.shape == t.shape
        assert np.all(np.isfinite(ct))


class TestTwoCompartmentIntegration:
    """Integration tests for 2CXM."""

    def test_2cxm_model_basic(self) -> None:
        """Test 2CXM model characteristics."""
        from osipy.dce.models import TwoCompartmentModel, TwoCompartmentParams

        model = TwoCompartmentModel()
        t = np.linspace(0, 300, 60)

        aif = 5.0 * np.exp(-t / 30.0) + 1.0 * np.exp(-t / 300.0)

        params = TwoCompartmentParams(fp=40.0, ps=4.0, ve=0.2, vp=0.02)
        ct = model.predict(t, aif, params)

        assert ct.shape == t.shape
        assert np.all(np.isfinite(ct))
