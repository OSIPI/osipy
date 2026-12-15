"""Unit tests for M0 calibration.

Tests for osipy/asl/calibration/.
"""

from __future__ import annotations

import numpy as np
import pytest

from osipy.asl import (
    M0_CALIBRATIONS,
    BaseM0Calibration,
    ReferenceRegionM0Config,
    SingleM0Config,
    VoxelwiseM0Config,
)
from osipy.asl.calibration.m0 import (
    ReferenceRegionM0Calibration,
    apply_m0_calibration,
)
from osipy.common.exceptions import DataValidationError

M0_CONFIG_CLASSES = [SingleM0Config, VoxelwiseM0Config, ReferenceRegionM0Config]


def _synthetic_data() -> dict:
    """Create synthetic ASL and M0 data."""
    rng = np.random.default_rng(42)
    nx, ny, nz = 16, 16, 4

    # M0 image (equilibrium magnetization)
    m0_image = rng.uniform(800, 1200, (nx, ny, nz))

    # ASL difference image
    asl_data = rng.uniform(5, 20, (nx, ny, nz))

    mask = np.ones((nx, ny, nz), dtype=bool)
    mask[:2, :, :] = False

    return {
        "asl_data": asl_data,
        "m0_image": m0_image,
        "mask": mask,
        "shape": (nx, ny, nz),
    }


class TestM0Configs:
    """Tests for the M0 calibration config models."""

    @pytest.mark.parametrize("config_cls", M0_CONFIG_CLASSES)
    def test_default_options(self, config_cls) -> None:
        """Test default option values."""
        config = config_cls()
        assert config.t1_tissue == 1330.0  # ms
        assert config.t2_star_tissue is None
        assert config.tr_m0 == 6000.0  # ms
        assert config.te_m0 == 13.0  # ms

    def test_reference_region_default(self) -> None:
        assert ReferenceRegionM0Config().reference_region == "csf"

    def test_custom_options(self) -> None:
        """Test custom option values."""
        config = ReferenceRegionM0Config(
            reference_region="white_matter",
            t1_tissue=1400.0,
            t2_star_tissue=50.0,
            tr_m0=8000.0,
            te_m0=10.0,
        )
        assert config.method == "reference_region"
        assert config.reference_region == "white_matter"
        assert config.t2_star_tissue == 50.0

    def test_unknown_key_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="reference_region"):
            SingleM0Config(reference_region="csf")

    def test_unknown_reference_region_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="reference_region"):
            ReferenceRegionM0Config(reference_region="gray_matter")


class TestM0CalibrationRegistry:
    """Tests for the M0 calibration registry."""

    def test_list(self) -> None:
        assert M0_CALIBRATIONS.names() == ["reference_region", "single", "voxelwise"]

    @pytest.mark.parametrize("name", ["reference_region", "single", "voxelwise"])
    def test_get_returns_component(self, name: str) -> None:
        calibration = M0_CALIBRATIONS.create(name)
        assert isinstance(calibration, BaseM0Calibration)
        assert isinstance(calibration, M0_CALIBRATIONS.component_class(name))
        assert calibration.name == name

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown M0 calibration"):
            M0_CALIBRATIONS.create("no_such_method")

    def test_apply_unknown_name_raises(self) -> None:
        data = _synthetic_data()
        with pytest.raises(DataValidationError, match="Unknown M0 calibration"):
            apply_m0_calibration(data["asl_data"], data["m0_image"], "no_such_method")

    @pytest.mark.parametrize("config_cls", M0_CONFIG_CLASSES)
    def test_config_constructs_component_with_options(self, config_cls) -> None:
        config = config_cls(
            t1_tissue=1200.0, tr_m0=4000.0, te_m0=20.0, t2_star_tissue=45.0
        )
        calibration = M0_CALIBRATIONS.create(config)
        assert isinstance(calibration, M0_CALIBRATIONS.component_class(config.method))
        assert calibration.t1_tissue == 1200.0
        assert calibration.tr_m0 == 4000.0
        assert calibration.te_m0 == 20.0
        assert calibration.t2_star_tissue == 45.0

    def test_reference_region_option_reaches_component(self) -> None:
        calibration = M0_CALIBRATIONS.create(
            ReferenceRegionM0Config(reference_region="white_matter")
        )
        assert isinstance(calibration, ReferenceRegionM0Calibration)
        assert calibration.reference_region == "white_matter"

    def test_constructor_rejects_unknown_reference_region(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown reference region"):
            ReferenceRegionM0Calibration(reference_region="gray_matter")


class TestM0OptionsChangeOutput:
    """Each option, set through the config, changes the output of the method."""

    @staticmethod
    def _run(config) -> tuple[np.ndarray, np.ndarray]:
        data = _synthetic_data()
        return apply_m0_calibration(
            data["asl_data"], data["m0_image"], config, data["mask"]
        )

    @pytest.mark.parametrize("config_cls", M0_CONFIG_CLASSES)
    @pytest.mark.parametrize(
        ("reference", "changed"),
        [
            # t1_tissue is tested at a short TR, where the recovery factor
            # is sensitive to T1.
            ({"tr_m0": 2000.0}, {"tr_m0": 2000.0, "t1_tissue": 1600.0}),
            ({}, {"tr_m0": 2000.0}),
            ({}, {"t2_star_tissue": 50.0}),
        ],
        ids=["t1_tissue", "tr_m0", "t2_star_tissue"],
    )
    def test_option_changes_output(self, config_cls, reference, changed) -> None:
        base_cal, base_m0 = self._run(config_cls(**reference))
        new_cal, new_m0 = self._run(config_cls(**changed))
        assert not np.allclose(new_m0, base_m0)
        assert not np.allclose(new_cal, base_cal)

    @pytest.mark.parametrize("config_cls", M0_CONFIG_CLASSES)
    def test_te_m0_changes_output_with_t2_star(self, config_cls) -> None:
        base_cal, base_m0 = self._run(config_cls(t2_star_tissue=50.0, te_m0=13.0))
        new_cal, new_m0 = self._run(config_cls(t2_star_tissue=50.0, te_m0=30.0))
        assert not np.allclose(new_m0, base_m0)
        assert not np.allclose(new_cal, base_cal)

    @pytest.mark.parametrize("config_cls", M0_CONFIG_CLASSES)
    def test_te_m0_has_no_effect_without_t2_star(self, config_cls) -> None:
        """Without t2_star_tissue there is no T2* correction, thus no TE term."""
        base_cal, base_m0 = self._run(config_cls(te_m0=13.0))
        new_cal, new_m0 = self._run(config_cls(te_m0=30.0))
        np.testing.assert_array_equal(new_m0, base_m0)
        np.testing.assert_array_equal(new_cal, base_cal)

    def test_default_t2_star_is_no_correction(self) -> None:
        """The default (None) gives the T1-recovery correction only."""
        data = _synthetic_data()
        _, m0_corrected = self._run(SingleM0Config())
        expected = data["m0_image"] / (1.0 - np.exp(-6.0 / 1.33))
        np.testing.assert_allclose(m0_corrected, expected, rtol=1e-12)

    def test_reference_region_changes_output(self) -> None:
        results = {
            region: self._run(ReferenceRegionM0Config(reference_region=region))[0]
            for region in ("csf", "white_matter", "custom")
        }
        assert not np.allclose(results["csf"], results["white_matter"])
        assert not np.allclose(results["csf"], results["custom"])
        assert not np.allclose(results["white_matter"], results["custom"])

    def test_reference_region_custom_uses_whole_mask(self) -> None:
        """Known limitation: ``custom`` has no mask input and uses the whole mask."""
        data = _synthetic_data()
        calibrated, m0_corrected = self._run(
            ReferenceRegionM0Config(reference_region="custom")
        )
        expected = data["asl_data"] / np.mean(m0_corrected[data["mask"]])
        np.testing.assert_allclose(calibrated, expected, rtol=1e-12)

    def test_method_changes_calibrated_data(self) -> None:
        single = self._run("single")[0]
        voxelwise = self._run("voxelwise")[0]
        reference = self._run("reference_region")[0]
        assert not np.allclose(single, voxelwise)
        assert not np.allclose(single, reference)


class TestApplyM0Calibration:
    """Tests for apply_m0_calibration function."""

    @pytest.fixture
    def synthetic_data(self) -> dict:
        """Create synthetic ASL and M0 data."""
        return _synthetic_data()

    def test_apply_m0_calibration_single(self, synthetic_data: dict) -> None:
        """Test M0 calibration with single (mean) method."""
        calibrated, m0_corrected = apply_m0_calibration(
            asl_data=synthetic_data["asl_data"],
            m0_image=synthetic_data["m0_image"],
            method="single",
            mask=synthetic_data["mask"],
        )

        assert calibrated.shape == synthetic_data["shape"]
        assert m0_corrected.shape == synthetic_data["shape"]
        # Calibrated values should be much smaller (divided by M0)
        assert np.mean(calibrated) < np.mean(synthetic_data["asl_data"])

    def test_apply_m0_calibration_voxelwise(self, synthetic_data: dict) -> None:
        """Test M0 calibration with voxelwise method."""
        calibrated, m0_corrected = apply_m0_calibration(
            asl_data=synthetic_data["asl_data"],
            m0_image=synthetic_data["m0_image"],
            method="voxelwise",
            mask=synthetic_data["mask"],
        )

        assert calibrated.shape == synthetic_data["shape"]

        # Check that division was voxelwise
        expected = synthetic_data["asl_data"] / m0_corrected
        expected = np.where(synthetic_data["mask"] & (m0_corrected > 0), expected, 0)
        np.testing.assert_array_almost_equal(
            calibrated[synthetic_data["mask"]],
            expected[synthetic_data["mask"]],
            decimal=5,
        )

    def test_apply_m0_calibration_without_mask(self, synthetic_data: dict) -> None:
        """Test M0 calibration without mask."""
        calibrated, _m0_corrected = apply_m0_calibration(
            asl_data=synthetic_data["asl_data"],
            m0_image=synthetic_data["m0_image"],
        )

        assert calibrated.shape == synthetic_data["shape"]

    def test_apply_m0_calibration_t1_correction(self, synthetic_data: dict) -> None:
        """Test that T1 recovery correction is applied."""
        # Short TR should have larger correction factor
        _, m0_short = apply_m0_calibration(
            asl_data=synthetic_data["asl_data"],
            m0_image=synthetic_data["m0_image"],
            method=SingleM0Config(tr_m0=2000.0, t1_tissue=1330.0),
        )

        # Long TR (full recovery)
        _, m0_long = apply_m0_calibration(
            asl_data=synthetic_data["asl_data"],
            m0_image=synthetic_data["m0_image"],
            method=SingleM0Config(tr_m0=10000.0, t1_tissue=1330.0),
        )

        # Short TR should have higher corrected M0 (compensating for less recovery)
        assert np.mean(m0_short) > np.mean(m0_long)

    def test_apply_m0_calibration_t2_star_correction(
        self, synthetic_data: dict
    ) -> None:
        """Test that T2* correction is applied when specified."""
        _, m0_no_t2 = apply_m0_calibration(
            asl_data=synthetic_data["asl_data"],
            m0_image=synthetic_data["m0_image"],
            method=SingleM0Config(t2_star_tissue=None, te_m0=20.0),
        )

        _, m0_with_t2 = apply_m0_calibration(
            asl_data=synthetic_data["asl_data"],
            m0_image=synthetic_data["m0_image"],
            method=SingleM0Config(t2_star_tissue=50.0, te_m0=20.0),
        )

        # With T2* correction, M0 should be higher (compensating for decay)
        assert np.mean(m0_with_t2) > np.mean(m0_no_t2)

    def test_apply_m0_calibration_shape_mismatch(self, synthetic_data: dict) -> None:
        """Test that shape mismatch raises error."""
        wrong_m0 = np.ones((8, 8, 2)) * 1000

        with pytest.raises(DataValidationError, match="Shape mismatch"):
            apply_m0_calibration(
                asl_data=synthetic_data["asl_data"],
                m0_image=wrong_m0,
            )

    def test_wrong_config_type_is_rejected(self, synthetic_data: dict) -> None:
        """A config of another registry does not select an M0 calibration."""
        from osipy.asl import DIFFERENCE_METHODS

        with pytest.raises(DataValidationError):
            apply_m0_calibration(
                synthetic_data["asl_data"],
                synthetic_data["m0_image"],
                DIFFERENCE_METHODS.to_config("pairwise"),
            )

    def test_calibrated_removes_nan_inf(self, synthetic_data: dict) -> None:
        """Test that NaN and Inf values are handled."""
        # Create M0 with zero value
        m0_with_zero = synthetic_data["m0_image"].copy()
        m0_with_zero[5, 5, 2] = 0

        calibrated, _ = apply_m0_calibration(
            asl_data=synthetic_data["asl_data"],
            m0_image=m0_with_zero,
            method="voxelwise",
            mask=synthetic_data["mask"],
        )

        # Should have no NaN or Inf
        assert not np.any(np.isnan(calibrated))
        assert not np.any(np.isinf(calibrated))
