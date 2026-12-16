"""Unit tests for the summary statistics of fitted parameter maps."""

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import fitting_statistics


def test_counts_and_statistics() -> None:
    """The result has the voxel counts and each statistic of each parameter."""
    values = {"a": np.array([[1.0, 2.0], [3.0, 10.0]]), "b": np.full((2, 2), 4.0)}
    mask = np.array([[True, True], [True, False]])

    stats = fitting_statistics(values, mask)

    assert list(stats) == [
        "n_voxels_total",
        "n_voxels_fitted",
        "fit_success_rate",
        "a_mean",
        "a_std",
        "a_median",
        "a_min",
        "a_max",
        "b_mean",
        "b_std",
        "b_median",
        "b_min",
        "b_max",
    ]
    assert stats["n_voxels_total"] == 4
    assert stats["n_voxels_fitted"] == 3
    assert stats["fit_success_rate"] == 0.75
    assert stats["a_mean"] == 2.0
    assert stats["a_std"] == pytest.approx(np.std([1.0, 2.0, 3.0]))
    assert stats["a_median"] == 2.0
    assert stats["a_min"] == 1.0
    assert stats["a_max"] == 3.0
    assert all(type(v) in (int, float) for v in stats.values())


def test_selected_statistics() -> None:
    """Only the selected statistics are computed, in the given order."""
    stats = fitting_statistics(
        {"D": np.array([1.0, 3.0])}, np.array([True, True]), ("median", "mean")
    )

    assert list(stats)[3:] == ["D_median", "D_mean"]


def test_empty_mask_has_no_parameter_statistics() -> None:
    """A parameter without a voxel in the mask has no statistics."""
    stats = fitting_statistics({"D": np.ones(3)}, np.zeros(3, dtype=bool))

    assert stats == {"n_voxels_total": 3, "n_voxels_fitted": 0, "fit_success_rate": 0.0}


def test_size_zero_mask_has_nan_success_rate() -> None:
    """An empty quality mask gives a NaN success rate, not a division error."""
    stats = fitting_statistics({"D": np.ones(0)}, np.zeros(0, dtype=bool))

    assert stats["n_voxels_total"] == 0
    assert stats["n_voxels_fitted"] == 0
    assert np.isnan(stats["fit_success_rate"])
    assert len(stats) == 3


def test_unknown_statistic_raises() -> None:
    """An unknown statistic name raises DataValidationError."""
    with pytest.raises(DataValidationError, match="mode"):
        fitting_statistics({"D": np.ones(3)}, np.ones(3, dtype=bool), ("mode",))
