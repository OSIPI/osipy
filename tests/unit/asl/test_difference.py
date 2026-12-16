"""Unit tests for ASL difference methods.

Tests for osipy/asl/differencing/.
"""

from __future__ import annotations

import numpy as np
import pytest

from osipy.asl import (
    DIFFERENCE_METHODS,
    BaseDifferenceMethod,
    SingleM0Config,
    compute_control_label_difference,
    compute_pcasl_difference,
)
from osipy.common.exceptions import DataValidationError

NAMES = ["mean", "pairwise", "surround"]
CONFIGS = {
    "mean": DIFFERENCE_METHODS.config_class("mean"),
    "pairwise": DIFFERENCE_METHODS.config_class("pairwise"),
    "surround": DIFFERENCE_METHODS.config_class("surround"),
}


def _series(n_pairs: int = 4, drift: float = 5.0) -> dict:
    """Interleaved control/label series with a known difference and a drift.

    Volume ``k`` has the baseline ``1000 + drift * k**2``. A label volume is
    lower than its baseline by ``delta``. The quadratic drift gives each
    difference method a different result.
    """
    rng = np.random.default_rng(3)
    shape = (4, 4, 2)
    delta = rng.uniform(5.0, 15.0, shape)
    data = np.empty((*shape, 2 * n_pairs))
    for k in range(2 * n_pairs):
        baseline = 1000.0 + drift * k**2
        data[..., k] = baseline - (delta if k % 2 else 0.0)
    return {
        "data": data,
        "context": ["control", "label"] * n_pairs,
        "delta": delta,
        "n_pairs": n_pairs,
        "drift": drift,
    }


class TestDifferenceRegistry:
    """Tests for the difference method registry."""

    def test_list(self) -> None:
        assert DIFFERENCE_METHODS.names() == NAMES

    @pytest.mark.parametrize("name", NAMES)
    def test_get_returns_component(self, name: str) -> None:
        method = DIFFERENCE_METHODS.create(name)
        assert isinstance(method, BaseDifferenceMethod)
        assert isinstance(method, DIFFERENCE_METHODS.component_class(name))
        assert method.name == name

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown difference method"):
            DIFFERENCE_METHODS.create("no_such_method")

    @pytest.mark.parametrize("name", NAMES)
    def test_config_constructs_component(self, name: str) -> None:
        assert DIFFERENCE_METHODS.config_class(name) is CONFIGS[name]
        method = DIFFERENCE_METHODS.create(CONFIGS[name]())
        assert isinstance(method, DIFFERENCE_METHODS.component_class(name))

    def test_config_rejects_unknown_key(self) -> None:
        with pytest.raises(ValueError, match="window"):
            DIFFERENCE_METHODS.config_class("surround")(window=3)


class TestDifferenceMethods:
    """Each method gives its known result on a series with a drift."""

    def test_pairwise_result(self) -> None:
        s = _series()
        delta_m = compute_control_label_difference(s["data"], s["context"], "pairwise")
        # control k=2i, label k=2i+1: baseline step is drift * (1 - (4i + 1) - 1)
        steps = [s["drift"] * ((2 * i) ** 2 - (2 * i + 1) ** 2) for i in range(4)]
        np.testing.assert_allclose(delta_m, s["delta"] + np.mean(steps), rtol=1e-12)

    def test_mean_equals_pairwise_for_equal_counts(self) -> None:
        s = _series()
        pairwise = compute_control_label_difference(s["data"], s["context"], "pairwise")
        mean = compute_control_label_difference(s["data"], s["context"], "mean")
        np.testing.assert_allclose(mean, pairwise, rtol=1e-12)

    def test_surround_result(self) -> None:
        s = _series()
        delta_m = compute_control_label_difference(s["data"], s["context"], "surround")
        d = s["drift"]
        offsets = []
        for label in (1, 3, 5, 7):
            adjacent = [label - 1] + ([label + 1] if label + 1 < 8 else [])
            control = np.mean([d * k**2 for k in adjacent])
            offsets.append(control - d * label**2)
        np.testing.assert_allclose(delta_m, s["delta"] + np.mean(offsets), rtol=1e-12)

    def test_selection_changes_output(self) -> None:
        s = _series()
        pairwise = compute_control_label_difference(s["data"], s["context"], "pairwise")
        surround = compute_control_label_difference(s["data"], s["context"], "surround")
        assert not np.allclose(pairwise, surround)

    def test_mean_differs_from_pairwise_for_unequal_counts(self) -> None:
        s = _series()
        data = s["data"][..., :-1]  # drop the last label
        context = s["context"][:-1]
        pairwise = compute_control_label_difference(data, context, "pairwise")
        mean = compute_control_label_difference(data, context, "mean")
        assert not np.allclose(pairwise, mean)

    @pytest.mark.parametrize("name", NAMES)
    def test_config_and_name_give_equal_output(self, name: str) -> None:
        s = _series()
        by_name = compute_control_label_difference(s["data"], s["context"], name)
        by_config = compute_control_label_difference(
            s["data"], s["context"], CONFIGS[name]()
        )
        np.testing.assert_array_equal(by_name, by_config)

    def test_pairwise_bitwise_equal_to_stacked_mean(self) -> None:
        # With 8 or more pairs, the summation order of the mean depends on
        # the memory layout. The reference is the mean over the stacked
        # per-pair differences. Values over six decades make a change in the
        # summation order visible in the last bits.
        rng = np.random.default_rng(11)
        shape = (8, 8, 4, 32)
        data = rng.standard_normal(shape) * 10.0 ** rng.uniform(-3.0, 3.0, shape)
        control_indices = list(range(0, 32, 2))
        label_indices = list(range(1, 32, 2))
        method = DIFFERENCE_METHODS.create("pairwise")
        result = method.compute_difference(data, control_indices, label_indices)
        differences = [
            data[..., c] - data[..., lbl]
            for c, lbl in zip(control_indices, label_indices, strict=True)
        ]
        expected = np.mean(np.stack(differences, axis=-1), axis=-1)
        assert np.array_equal(result, expected)

    @pytest.mark.parametrize("name", NAMES)
    def test_component_call_method(self, name: str) -> None:
        s = _series()
        control_indices = [0, 2, 4, 6]
        label_indices = [1, 3, 5, 7]
        method = DIFFERENCE_METHODS.create(name)
        direct = method.compute_difference(s["data"], control_indices, label_indices)
        via_function = compute_control_label_difference(s["data"], s["context"], name)
        np.testing.assert_array_equal(direct, via_function)


class TestComputeControlLabelDifference:
    """Tests for the public function."""

    def test_default_is_pairwise(self) -> None:
        s = _series()
        default = compute_control_label_difference(s["data"], s["context"])
        pairwise = compute_control_label_difference(s["data"], s["context"], "pairwise")
        np.testing.assert_array_equal(default, pairwise)

    def test_unknown_name_raises(self) -> None:
        s = _series()
        with pytest.raises(DataValidationError, match="Unknown difference method"):
            compute_control_label_difference(s["data"], s["context"], "no_such_method")

    def test_wrong_config_type_raises(self) -> None:
        s = _series()
        with pytest.raises(DataValidationError):
            compute_control_label_difference(s["data"], s["context"], SingleM0Config())

    def test_mask_zeros_outside(self) -> None:
        s = _series()
        mask = np.zeros(s["delta"].shape, dtype=bool)
        mask[1:3, 1:3, :] = True
        delta_m = compute_control_label_difference(
            s["data"], s["context"], "mean", mask=mask
        )
        assert np.all(delta_m[~mask] == 0)
        assert np.all(delta_m[mask] != 0)

    def test_context_length_mismatch_raises(self) -> None:
        s = _series()
        with pytest.raises(DataValidationError, match="Context length"):
            compute_control_label_difference(s["data"], s["context"][:-1])

    def test_no_label_raises(self) -> None:
        s = _series()
        with pytest.raises(DataValidationError, match="No 'label'"):
            compute_control_label_difference(s["data"], ["control"] * 8)

    def test_m0scan_is_excluded(self) -> None:
        s = _series()
        m0scan = np.full((*s["delta"].shape, 1), 5000.0)
        data = np.concatenate([m0scan, s["data"]], axis=-1)
        with_m0 = compute_control_label_difference(
            data, ["m0scan", *s["context"]], "mean"
        )
        without = compute_control_label_difference(s["data"], s["context"], "mean")
        np.testing.assert_allclose(with_m0, without, rtol=1e-12)

    def test_deltam_context_is_returned(self) -> None:
        rng = np.random.default_rng(0)
        data = rng.uniform(1.0, 2.0, (3, 3, 2, 2))
        delta_m = compute_control_label_difference(data, ["deltam", "deltam"])
        np.testing.assert_allclose(delta_m, data.mean(axis=-1))


class TestComputePcaslDifference:
    """Tests for compute_pcasl_difference."""

    def test_mean_of_pairs(self) -> None:
        rng = np.random.default_rng(1)
        control = rng.uniform(900, 1100, (4, 4, 2, 6))
        label = control - 10.0
        delta_m = compute_pcasl_difference(label, control)
        np.testing.assert_allclose(delta_m, 10.0)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(DataValidationError, match="must match"):
            compute_pcasl_difference(np.ones((2, 2, 2)), np.ones((2, 2, 3)))
