"""Unit tests for DCE signal-to-concentration conversion.

Tests for signal intensity to contrast agent concentration conversion.
"""

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import DCEAcquisitionParams


class TestDCEAcquisitionParams:
    """Tests for DCE acquisition parameters."""

    def test_default_values(self) -> None:
        """Test default parameter values."""
        params = DCEAcquisitionParams()
        assert params.tr is None  # TR is optional
        assert params.flip_angles == []
        assert params.relaxivity == 4.5

    def test_custom_values(self) -> None:
        """Test custom parameter values."""
        params = DCEAcquisitionParams(
            tr=3.5,
            flip_angles=[10.0],
            relaxivity=3.9,
            te=1.5,
        )
        assert params.tr == 3.5
        assert params.flip_angles == [10.0]
        assert params.relaxivity == 3.9
        assert params.te == 1.5


class TestParameterMapUsage:
    """Tests for ParameterMap usage in DCE context."""

    def test_create_t1_map(self) -> None:
        """Test creating a T1 parameter map."""
        values = np.full((4, 4, 2), 1000.0)
        affine = np.eye(4)

        t1_map = ParameterMap(
            name="T1",
            symbol="T1",
            units="ms",
            values=values,
            affine=affine,
            model_name="VFA",
            fitting_method="linear",
        )

        assert t1_map.name == "T1"
        assert t1_map.units == "ms"
        assert t1_map.shape == (4, 4, 2)
        assert np.all(t1_map.values == 1000.0)

    def test_parameter_map_statistics(self) -> None:
        """Test ParameterMap statistics computation."""
        rng = np.random.default_rng(42)
        values = rng.uniform(0.1, 0.5, size=(8, 8, 4))
        affine = np.eye(4)

        ktrans_map = ParameterMap(
            name="Ktrans",
            symbol="Ktrans",
            units="1/min",
            values=values,
            affine=affine,
        )

        stats = ktrans_map.statistics()
        assert "mean" in stats
        assert "std" in stats
        assert "min" in stats
        assert "max" in stats
        assert "median" in stats
        assert 0.1 < stats["mean"] < 0.5

    def test_parameter_map_validation(self) -> None:
        """Test ParameterMap validation."""
        # Should fail with non-3D values
        with pytest.raises(DataValidationError, match="Values must be 3D"):
            ParameterMap(
                name="Test",
                symbol="T",
                units="",
                values=np.ones((4, 4)),  # 2D instead of 3D
                affine=np.eye(4),
            )

        # Should fail with wrong affine shape
        with pytest.raises(DataValidationError, match="Affine must be 4x4"):
            ParameterMap(
                name="Test",
                symbol="T",
                units="",
                values=np.ones((4, 4, 2)),
                affine=np.eye(3),  # Wrong shape
            )


class TestFlipAngleScale:
    """signal_to_concentration with a per-voxel flip angle scale (b1_map)."""

    TR = 4.0
    FLIP_ANGLE = 12.0
    RELAXIVITY = 4.5

    @pytest.fixture
    def data(self) -> dict:
        """SPGR dynamic acquired at an actual flip angle of k_fa * nominal."""
        shape = (3, 2, 1)
        t1 = np.linspace(800.0, 1600.0, 6).reshape(shape)
        k_fa = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 0.85]).reshape(shape)
        conc = np.zeros((*shape, 8))
        conc[..., 3:] = np.linspace(0.2, 2.0, 5)
        r1 = 1000.0 / t1[..., None] + self.RELAXIVITY * conc  # 1/s
        e1 = np.exp(-self.TR * r1 / 1000.0)
        alpha = np.deg2rad(self.FLIP_ANGLE) * k_fa[..., None]
        signal = 100.0 * np.sin(alpha) * (1 - e1) / (1 - e1 * np.cos(alpha))
        return {
            "signal": signal,
            "conc": conc,
            "k_fa": k_fa,
            "t1_map": ParameterMap(
                name="T1", symbol="T1", units="ms", values=t1, affine=np.eye(4)
            ),
            "params": DCEAcquisitionParams(
                tr=self.TR,
                flip_angles=[self.FLIP_ANGLE],
                relaxivity=self.RELAXIVITY,
                baseline_frames=3,
            ),
        }

    @staticmethod
    def _within_tolerance(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
        from osipy.common.validation.comparison import DEFAULT_TOLERANCES

        tol = DEFAULT_TOLERANCES["concentration"]
        return np.abs(estimate - truth) <= tol["absolute"] + tol["relative"] * np.abs(
            truth
        )

    def _convert(self, data: dict, **kwargs) -> np.ndarray:
        from osipy.dce.concentration import signal_to_concentration

        return signal_to_concentration(
            signal=data["signal"],
            t1_map=data["t1_map"],
            acquisition_params=data["params"],
            **kwargs,
        )

    def test_recovers_concentration_with_flip_angle_scale(self, data: dict) -> None:
        conc = self._convert(data, b1_map=data["k_fa"])
        assert self._within_tolerance(conc, data["conc"]).all()
        np.testing.assert_allclose(conc, data["conc"], atol=1e-6)

    def test_nominal_flip_angle_is_biased(self, data: dict) -> None:
        """Without the scale, voxels with k_fa != 1 miss the tolerance."""
        conc = self._convert(data)
        within = self._within_tolerance(conc, data["conc"]).all(axis=-1)
        off_nominal = data["k_fa"] != 1.0
        assert within[~off_nominal].all()
        assert not within[off_nominal].any()

    def test_parameter_map_and_array_are_equivalent(self, data: dict) -> None:
        as_map = ParameterMap(
            name="k_fa", symbol="k_fa", units="1", values=data["k_fa"], affine=np.eye(4)
        )
        np.testing.assert_array_equal(
            self._convert(data, b1_map=as_map), self._convert(data, b1_map=data["k_fa"])
        )

    def test_unit_scale_matches_no_scale(self, data: dict) -> None:
        np.testing.assert_allclose(
            self._convert(data, b1_map=np.ones_like(data["k_fa"])),
            self._convert(data),
            rtol=1e-12,
            atol=1e-12,
        )

    @pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, -1.0])
    def test_invalid_scale_gives_zero_concentration(
        self, data: dict, bad: float
    ) -> None:
        k_fa = data["k_fa"].copy()
        k_fa[0, 0, 0] = bad
        conc = self._convert(data, b1_map=k_fa)
        np.testing.assert_array_equal(conc[0, 0, 0], 0.0)
        assert self._within_tolerance(conc[1:], data["conc"][1:]).all()

    def test_shape_mismatch_raises(self, data: dict) -> None:
        with pytest.raises(DataValidationError, match="b1_map shape"):
            self._convert(data, b1_map=np.ones((2, 2, 1)))

    def test_linear_model_ignores_scale(self, data: dict) -> None:
        np.testing.assert_array_equal(
            self._convert(data, method="linear", b1_map=data["k_fa"]),
            self._convert(data, method="linear"),
        )
