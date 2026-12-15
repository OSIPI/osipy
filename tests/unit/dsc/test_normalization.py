"""Unit tests for the DSC normalization methods and their registry."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from pydantic import ValidationError

from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.common.registry import Registry
from osipy.dsc.normalization import (
    NORMALIZATION_METHODS,
    BaseNormalizer,
    MeanNormalizer,
    MedianNormalizer,
    NormalizationResult,
    RobustMeanNormalizer,
    RobustMeanNormalizerConfig,
    compute_relative_cbv,
    normalize_to_white_matter,
)


@pytest.fixture
def cbv_case() -> dict[str, Any]:
    """CBV map with a white matter region of known values."""
    rng = np.random.default_rng(7)
    values = rng.uniform(3.0, 6.0, size=(8, 8, 4))
    wm_mask = np.zeros((8, 8, 4), dtype=bool)
    wm_mask[2:6, 2:6, :] = True
    # Skewed reference values, so that the three methods give different results.
    values[wm_mask] = rng.lognormal(mean=0.5, sigma=0.6, size=int(wm_mask.sum()))
    cbv_map = ParameterMap(
        name="CBV", symbol="CBV", units="mL/100g", values=values, affine=np.eye(4)
    )
    return {"map": cbv_map, "wm_mask": wm_mask, "wm_values": values[wm_mask]}


class TestNormalizerRegistry:
    """Tests for the ``NORMALIZATION_METHODS`` registry and its configs."""

    def test_registry_holds_the_methods(self) -> None:
        assert isinstance(NORMALIZATION_METHODS, Registry)
        assert NORMALIZATION_METHODS.base is BaseNormalizer
        assert NORMALIZATION_METHODS.names() == ["mean", "median", "robust_mean"]

    @pytest.mark.parametrize(
        ("name", "cls"),
        [
            ("mean", MeanNormalizer),
            ("median", MedianNormalizer),
            ("robust_mean", RobustMeanNormalizer),
        ],
    )
    def test_get_returns_the_class(self, name: str, cls: type) -> None:
        normalizer = NORMALIZATION_METHODS.create(name)
        assert type(normalizer) is cls
        assert normalizer.name
        assert normalizer.reference

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown normalization method"):
            NORMALIZATION_METHODS.create("no_such_method")

    def test_build_applies_the_options(self) -> None:
        normalizer = NORMALIZATION_METHODS.create(
            RobustMeanNormalizerConfig(percentile_range=(10.0, 90.0))
        )
        assert isinstance(normalizer, RobustMeanNormalizer)
        assert normalizer.percentile_range == (10.0, 90.0)
        assert isinstance(
            NORMALIZATION_METHODS.create(NORMALIZATION_METHODS.to_config("mean")),
            MeanNormalizer,
        )
        assert isinstance(
            NORMALIZATION_METHODS.create(NORMALIZATION_METHODS.to_config("median")),
            MedianNormalizer,
        )

    def test_config_rejects_bad_values(self) -> None:
        with pytest.raises(ValidationError):
            RobustMeanNormalizerConfig(percentile_range=(10.0,))  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            NORMALIZATION_METHODS.config_class("mean")(percentile_range=(10.0, 90.0))  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        "percentile_range",
        [(75.0, 25.0), (50.0, 50.0), (-1.0, 50.0), (10.0, 101.0), (10.0,), 25.0],
    )
    def test_constructor_rejects_bad_values(self, percentile_range: Any) -> None:
        with pytest.raises(DataValidationError, match="percentile_range"):
            RobustMeanNormalizer(percentile_range=percentile_range)

    @pytest.mark.parametrize(
        "percentile_range",
        [
            (75.0, 25.0),
            (50.0, 50.0),
            (-1.0, 50.0),
            (10.0, 101.0),
            (float("nan"), 50.0),
        ],
    )
    def test_config_rejects_a_bad_percentile_range(
        self, percentile_range: tuple[float, float]
    ) -> None:
        """The config rejects each range that the constructor rejects."""
        with pytest.raises(ValidationError, match="percentile_range"):
            RobustMeanNormalizerConfig(percentile_range=percentile_range)
        with pytest.raises(DataValidationError):
            RobustMeanNormalizer(percentile_range=percentile_range)

    def test_register_a_new_method(self, cbv_case: dict[str, Any]) -> None:
        """A method registered at run time is selectable by name and config."""

        class _MaxConfig(MethodConfig):
            method: Literal["test_max"] = "test_max"

        try:

            @NORMALIZATION_METHODS.register("test_max", config=_MaxConfig)
            class _Max(BaseNormalizer):
                @property
                def name(self) -> str:
                    return "Max"

                @property
                def reference(self) -> str:
                    return "No literature reference"

                def reference_value(self, values: Any) -> float:
                    return float(values.max())

            result = normalize_to_white_matter(
                cbv_case["map"], cbv_case["wm_mask"], method="test_max"
            )
            assert result.reference_value == cbv_case["wm_values"].max()
        finally:
            NORMALIZATION_METHODS._classes.pop("test_max", None)
            NORMALIZATION_METHODS._configs.pop("test_max", None)


class TestNormalizeToWhiteMatter:
    """Tests for ``normalize_to_white_matter``."""

    @pytest.mark.parametrize(
        ("method", "expected"),
        [("mean", np.mean), ("median", np.median)],
    )
    def test_reference_value_is_recovered(
        self, cbv_case: dict[str, Any], method: str, expected: Any
    ) -> None:
        """The reference value is the known statistic of the region."""
        result = normalize_to_white_matter(
            cbv_case["map"], cbv_case["wm_mask"], method=method
        )

        assert isinstance(result, NormalizationResult)
        truth = float(expected(cbv_case["wm_values"]))
        assert result.reference_value == pytest.approx(truth, rel=1e-12)
        np.testing.assert_allclose(
            result.normalized_map.values, cbv_case["map"].values / truth, rtol=1e-12
        )
        assert result.normalized_map.name == "rCBV"
        assert result.normalized_map.units == "relative"
        np.testing.assert_array_equal(result.reference_mask, cbv_case["wm_mask"])

    def test_robust_mean_reference_value(self, cbv_case: dict[str, Any]) -> None:
        values = cbv_case["wm_values"]
        low, high = np.percentile(values, 25.0), np.percentile(values, 75.0)
        truth = float(values[(values >= low) & (values <= high)].mean())

        result = normalize_to_white_matter(
            cbv_case["map"], cbv_case["wm_mask"], method="robust_mean"
        )

        assert result.reference_value == pytest.approx(truth, rel=1e-12)

    def test_percentile_range_changes_the_result(
        self, cbv_case: dict[str, Any]
    ) -> None:
        default = normalize_to_white_matter(
            cbv_case["map"], cbv_case["wm_mask"], method="robust_mean"
        )
        wide = normalize_to_white_matter(
            cbv_case["map"],
            cbv_case["wm_mask"],
            method=RobustMeanNormalizerConfig(percentile_range=(0.0, 100.0)),
        )

        assert wide.reference_value != default.reference_value
        assert wide.reference_value == pytest.approx(
            float(cbv_case["wm_values"].mean()), rel=1e-12
        )

    def test_white_matter_is_one_after_mean_normalization(
        self, cbv_case: dict[str, Any]
    ) -> None:
        result = normalize_to_white_matter(cbv_case["map"], cbv_case["wm_mask"])
        wm = result.normalized_map.values[cbv_case["wm_mask"]]
        assert float(wm.mean()) == pytest.approx(1.0, rel=1e-12)

    def test_unknown_method_raises(self, cbv_case: dict[str, Any]) -> None:
        with pytest.raises(DataValidationError, match="Unknown normalization method"):
            normalize_to_white_matter(
                cbv_case["map"], cbv_case["wm_mask"], method="no_such_method"
            )

    def test_empty_mask_raises(self, cbv_case: dict[str, Any]) -> None:
        with pytest.raises(DataValidationError, match="empty"):
            normalize_to_white_matter(cbv_case["map"], np.zeros((8, 8, 4), dtype=bool))

    def test_shape_mismatch_raises(self, cbv_case: dict[str, Any]) -> None:
        with pytest.raises(DataValidationError, match="doesn't match"):
            normalize_to_white_matter(cbv_case["map"], np.ones((4, 4, 4), dtype=bool))

    def test_compute_relative_cbv_uses_robust_mean(
        self, cbv_case: dict[str, Any]
    ) -> None:
        rcbv = compute_relative_cbv(cbv_case["map"], cbv_case["wm_mask"])
        expected = normalize_to_white_matter(
            cbv_case["map"], cbv_case["wm_mask"], method="robust_mean"
        )
        np.testing.assert_array_equal(rcbv.values, expected.normalized_map.values)
