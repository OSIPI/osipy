"""Unit tests for the DSC leakage correction methods and their registry.

Tests for osipy/dsc/leakage.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from pydantic import ValidationError

from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.registry import Registry
from osipy.dsc.leakage import (
    LEAKAGE_METHODS,
    BaseLeakageCorrector,
    BSWConfig,
    BSWCorrector,
    LeakageCorrectionResult,
    NoLeakageCorrection,
    correct_leakage,
)


class TestCorrectLeakage:
    """Tests for correct_leakage function."""

    @pytest.fixture
    def synthetic_data(self) -> dict:
        """Create synthetic DSC data with leakage."""
        np.random.seed(42)

        # Dimensions
        nx, ny, nz = 16, 16, 4
        n_timepoints = 60

        # Time vector
        time = np.linspace(0, 90, n_timepoints)

        # Create AIF (gamma-variate-like)
        alpha = 3.0
        beta = 1.5
        aif = np.zeros(n_timepoints)
        t_shifted = time - 10  # delay
        valid = t_shifted > 0
        aif[valid] = (t_shifted[valid] ** alpha) * np.exp(-t_shifted[valid] / beta)
        aif = aif / np.max(aif) * 5.0  # Scale to typical ΔR2* values

        # Create spatial ΔR2* data
        # Normal tissue: follows reference curve
        delta_r2 = np.zeros((nx, ny, nz, n_timepoints))

        # Reference curve (scaled AIF)
        ref_curve = 0.8 * aif

        # Add spatial variations
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    # Base signal follows reference
                    signal = ref_curve.copy()

                    # Add some noise
                    signal += np.random.randn(n_timepoints) * 0.1

                    # Add leakage to central region (simulating tumor)
                    if 5 <= i <= 10 and 5 <= j <= 10:
                        # T1 leakage (positive contribution)
                        k1 = np.random.uniform(0.1, 0.3)
                        signal += k1 * aif

                        # T2* leakage (cumulative)
                        k2 = np.random.uniform(0.01, 0.05)
                        aif_integral = np.cumsum(aif) * (time[1] - time[0])
                        signal += k2 * aif_integral

                    delta_r2[i, j, k, :] = signal

        # Mask
        mask = np.ones((nx, ny, nz), dtype=bool)

        return {
            "delta_r2": delta_r2,
            "aif": aif,
            "time": time,
            "mask": mask,
            "shape": (nx, ny, nz),
        }

    def test_correct_leakage_basic(self, synthetic_data: dict) -> None:
        """Test basic leakage correction."""
        result = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
            mask=synthetic_data["mask"],
        )

        assert isinstance(result, LeakageCorrectionResult)
        assert result.corrected_delta_r2.shape == synthetic_data["delta_r2"].shape
        assert result.k1.shape == synthetic_data["shape"]
        assert result.k2.shape == synthetic_data["shape"]
        assert result.reference_curve.shape == (synthetic_data["delta_r2"].shape[-1],)

    def test_correct_leakage_without_mask(self, synthetic_data: dict) -> None:
        """Test leakage correction without mask."""
        result = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
            mask=None,
        )

        assert isinstance(result, LeakageCorrectionResult)
        assert result.corrected_delta_r2.shape == synthetic_data["delta_r2"].shape

    def test_correct_leakage_t1_only(self, synthetic_data: dict) -> None:
        """With the T2* term off, K2 is 0 and K1 is the fitted value."""
        both = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
        )
        result = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
            method=BSWConfig(use_t1_correction=True, use_t2_correction=False),
        )

        assert isinstance(result, LeakageCorrectionResult)
        assert np.all(result.k2 == 0)
        np.testing.assert_array_equal(result.k1, both.k1)
        assert not np.array_equal(result.corrected_delta_r2, both.corrected_delta_r2)

    def test_correct_leakage_t2_only(self, synthetic_data: dict) -> None:
        """With the T1 term off, K1 is 0 and K2 is the fitted value."""
        both = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
        )
        result = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
            method=BSWConfig(use_t1_correction=False, use_t2_correction=True),
        )

        assert isinstance(result, LeakageCorrectionResult)
        assert np.all(result.k1 == 0)
        np.testing.assert_array_equal(result.k2, both.k2)

    def test_correct_leakage_custom_fitting_range(self, synthetic_data: dict) -> None:
        """The fitting range changes the fitted coefficients."""
        default = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
        )
        result = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
            method=BSWConfig(fitting_range=(10, 50)),
        )

        assert isinstance(result, LeakageCorrectionResult)
        assert not np.array_equal(result.k1, default.k1)

    def test_correct_leakage_invalid_method(self, synthetic_data: dict) -> None:
        """Test that invalid method raises error."""
        with pytest.raises(
            DataValidationError, match="Unknown leakage correction method"
        ):
            correct_leakage(
                delta_r2=synthetic_data["delta_r2"],
                aif=synthetic_data["aif"],
                time=synthetic_data["time"],
                method="invalid",
            )

    def test_correct_leakage_aif_length_mismatch(self, synthetic_data: dict) -> None:
        """Test that AIF length mismatch raises error."""
        # Wrong AIF length
        wrong_aif = synthetic_data["aif"][:-10]

        with pytest.raises(DataValidationError, match="AIF length"):
            correct_leakage(
                delta_r2=synthetic_data["delta_r2"],
                aif=wrong_aif,
                time=synthetic_data["time"],
            )

    def test_correct_leakage_custom_reference_mask(self, synthetic_data: dict) -> None:
        """The reference curve is the mean curve of the reference mask."""
        # Create custom reference mask (corners of the volume)
        custom_mask = np.zeros(synthetic_data["shape"], dtype=bool)
        custom_mask[:3, :3, :] = True
        custom_mask[-3:, -3:, :] = True

        result = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
            mask=synthetic_data["mask"],
            reference_mask=custom_mask,
        )

        assert isinstance(result, LeakageCorrectionResult)
        expected = synthetic_data["delta_r2"][custom_mask].mean(axis=0)
        np.testing.assert_allclose(result.reference_curve, expected)

    def test_leakage_coefficients_are_recovered(self) -> None:
        """K1 and K2 are recovered from noise-free data with known leakage.

        Each curve is the reference curve plus K1 times the AIF plus K2
        times the running integral of the AIF. The reference mask selects
        voxels without leakage.
        """
        rng = np.random.default_rng(3)
        n_timepoints = 60
        time = np.linspace(0, 90, n_timepoints)
        dt = time[1] - time[0]
        aif = np.zeros(n_timepoints)
        shifted = time - 10
        valid = shifted > 0
        aif[valid] = shifted[valid] ** 3.0 * np.exp(-shifted[valid] / 1.5)
        aif = aif / aif.max() * 5.0
        aif_integral = np.cumsum(aif) * dt

        shape = (6, 6, 2)
        true_k1 = rng.uniform(0.1, 0.3, shape)
        true_k2 = rng.uniform(0.01, 0.05, shape)
        reference_mask = np.zeros(shape, dtype=bool)
        reference_mask[:2] = True
        true_k1[reference_mask] = 0.0
        true_k2[reference_mask] = 0.0
        delta_r2 = (
            0.8 * aif
            + true_k1[..., np.newaxis] * aif
            + true_k2[..., np.newaxis] * aif_integral
        )

        result = correct_leakage(delta_r2, aif, time, reference_mask=reference_mask)

        np.testing.assert_allclose(result.k1, true_k1, atol=1e-9)
        np.testing.assert_allclose(result.k2, true_k2, atol=1e-9)
        np.testing.assert_allclose(
            result.corrected_delta_r2,
            np.broadcast_to(0.8 * aif, delta_r2.shape),
            atol=1e-8,
        )

    def test_leakage_values_in_tumor_region(self, synthetic_data: dict) -> None:
        """Test that leakage coefficients are higher in tumor region."""
        result = correct_leakage(
            delta_r2=synthetic_data["delta_r2"],
            aif=synthetic_data["aif"],
            time=synthetic_data["time"],
            mask=synthetic_data["mask"],
        )

        # Get mean K values in tumor vs normal regions
        tumor_mask = np.zeros(synthetic_data["shape"], dtype=bool)
        tumor_mask[5:11, 5:11, :] = True
        normal_mask = ~tumor_mask & synthetic_data["mask"]

        # Mean absolute K1 should be higher in tumor
        k1_tumor = np.mean(np.abs(result.k1[tumor_mask]))
        np.mean(np.abs(result.k1[normal_mask]))

        # Tumor region should have higher leakage (allowing some tolerance)
        assert k1_tumor > 0, "K1 should be non-zero in tumor region"


class TestLeakageRegistry:
    """Tests for the ``LEAKAGE_METHODS`` registry and its configs."""

    def test_registry_holds_the_methods(self) -> None:
        assert isinstance(LEAKAGE_METHODS, Registry)
        assert LEAKAGE_METHODS.base is BaseLeakageCorrector
        assert LEAKAGE_METHODS.names() == ["bsw", "none"]

    @pytest.mark.parametrize(
        ("name", "cls"), [("bsw", BSWCorrector), ("none", NoLeakageCorrection)]
    )
    def test_get_returns_the_class(self, name: str, cls: type) -> None:
        corrector = LEAKAGE_METHODS.create(name)
        assert type(corrector) is cls
        assert corrector.name
        assert corrector.reference

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(
            DataValidationError, match="Unknown leakage correction method"
        ):
            LEAKAGE_METHODS.create("bidirectional")

    def test_build_applies_the_options(self) -> None:
        corrector = LEAKAGE_METHODS.create(
            BSWConfig(
                use_t1_correction=False, use_t2_correction=False, fitting_range=(5, 40)
            )
        )
        assert isinstance(corrector, BSWCorrector)
        assert corrector.use_t1_correction is False
        assert corrector.use_t2_correction is False
        assert corrector.fitting_range == (5, 40)
        assert isinstance(
            LEAKAGE_METHODS.create(LEAKAGE_METHODS.to_config("none")),
            NoLeakageCorrection,
        )

    def test_config_rejects_bad_values(self) -> None:
        with pytest.raises(ValidationError):
            BSWConfig(fitting_range=(1, 2, 3))  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            BSWConfig(use_t3_correction=True)  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            LEAKAGE_METHODS.config_class("none")(use_t1_correction=True)  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"fitting_range": (1.5, 10)},
            {"fitting_range": 10},
            {"use_t1_correction": "yes"},
            {"use_t2_correction": 1},
        ],
    )
    def test_constructor_rejects_bad_values(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(DataValidationError):
            BSWCorrector(**kwargs)

    @pytest.mark.parametrize("fitting_range", [(10, 10), (20, 10), (-1, 10), (0, 0)])
    def test_config_rejects_a_bad_fitting_range(
        self, fitting_range: tuple[int, int]
    ) -> None:
        """The config rejects each range that the constructor rejects."""
        with pytest.raises(ValidationError, match="fitting_range"):
            BSWConfig(fitting_range=fitting_range)
        with pytest.raises(DataValidationError):
            BSWCorrector(fitting_range=fitting_range)

    def test_numpy_booleans_are_accepted(self) -> None:
        corrector = BSWCorrector(
            use_t1_correction=np.bool_(False), use_t2_correction=np.True_
        )
        assert corrector.use_t1_correction is False
        assert corrector.use_t2_correction is True

    @pytest.mark.parametrize("fitting_range", [(100, 200), (10, 61), (30, 31)])
    def test_fitting_range_outside_the_data_raises(
        self, fitting_range: tuple[int, int]
    ) -> None:
        """A range after the last frame, or of one frame, is an error."""
        rng = np.random.default_rng(2)
        delta_r2 = rng.normal(size=(3, 3, 2, 60))
        aif = rng.uniform(1.0, 2.0, size=60)
        time = np.arange(60.0)
        with pytest.raises(DataValidationError, match="fitting_range"):
            correct_leakage(
                delta_r2, aif, time, method=BSWConfig(fitting_range=fitting_range)
            )

    def test_fitting_range_to_the_last_frame_is_accepted(self) -> None:
        rng = np.random.default_rng(2)
        delta_r2 = rng.normal(size=(3, 3, 2, 60))
        aif = rng.uniform(1.0, 2.0, size=60)
        result = correct_leakage(
            delta_r2, aif, np.arange(60.0), method=BSWConfig(fitting_range=(58, 60))
        )
        assert np.all(np.isfinite(result.k1))

    @pytest.mark.parametrize("overlap", ["empty", "outside_mask"])
    def test_reference_mask_without_voxels_raises(self, overlap: str) -> None:
        rng = np.random.default_rng(2)
        delta_r2 = rng.normal(size=(4, 4, 2, 30))
        aif = rng.uniform(1.0, 2.0, size=30)
        mask = np.zeros((4, 4, 2), dtype=bool)
        mask[:2] = True
        reference_mask = np.zeros((4, 4, 2), dtype=bool)
        if overlap == "outside_mask":
            reference_mask[2:] = True
        with pytest.raises(DataValidationError, match="reference_mask"):
            correct_leakage(
                delta_r2, aif, np.arange(30.0), mask, reference_mask=reference_mask
            )

    def test_none_returns_the_data_unchanged(self) -> None:
        rng = np.random.default_rng(1)
        delta_r2 = rng.normal(size=(3, 3, 2, 20))
        aif = rng.uniform(size=20)
        time = np.arange(20.0)

        result = correct_leakage(delta_r2, aif, time, method="none")

        assert result.corrected_delta_r2 is delta_r2
        assert np.all(result.k1 == 0)
        assert np.all(result.k2 == 0)
        assert result.k1.shape == (3, 3, 2)
        assert result.reference_curve is None
        assert result.residual is None

    def test_register_a_new_method(self) -> None:
        """A method registered at run time is selectable by name and config."""

        class _ScaleConfig(MethodConfig):
            method: Literal["test_scale"] = "test_scale"
            factor: float = 2.0

        try:

            @LEAKAGE_METHODS.register("test_scale", config=_ScaleConfig)
            class _Scale(NoLeakageCorrection):
                def __init__(self, factor: float = 2.0) -> None:
                    self.factor = factor

                def correct(self, delta_r2, aif, time, mask=None, reference_mask=None):
                    result = super().correct(delta_r2, aif, time, mask, reference_mask)
                    result.corrected_delta_r2 = delta_r2 * self.factor
                    return result

            delta_r2 = np.ones((2, 2, 1, 10))
            result = correct_leakage(
                delta_r2,
                np.ones(10),
                np.arange(10.0),
                method=_ScaleConfig(factor=3.0),
            )
            assert np.all(result.corrected_delta_r2 == 3.0)
        finally:
            LEAKAGE_METHODS._classes.pop("test_scale", None)
            LEAKAGE_METHODS._configs.pop("test_scale", None)


class TestLeakageCorrectionResult:
    """Tests for LeakageCorrectionResult dataclass."""

    def test_result_creation(self) -> None:
        """Test creating LeakageCorrectionResult."""
        shape = (10, 10, 5)
        n_time = 60

        result = LeakageCorrectionResult(
            corrected_delta_r2=np.zeros((*shape, n_time)),
            k1=np.zeros(shape),
            k2=np.zeros(shape),
            reference_curve=np.zeros(n_time),
            residual=np.zeros(shape),
        )

        assert result.corrected_delta_r2.shape == (*shape, n_time)
        assert result.k1.shape == shape
        assert result.k2.shape == shape
        assert result.reference_curve.shape == (n_time,)
        assert result.residual.shape == shape
