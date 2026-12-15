"""Unit tests for map visualization.

Tests for osipy/common/visualization/maps.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from osipy.common.parameter_map import ParameterMap


def _make_single_map(name="Ktrans", symbol="K^{trans}", units="min-1"):
    """Create a single ParameterMap for testing."""
    values = np.random.rand(64, 64, 20)
    return ParameterMap(
        name=name,
        symbol=symbol,
        units=units,
        values=values,
        affine=np.eye(4),
    )


def _make_map_with_mask():
    """ParameterMap with quality mask, calling plot_parameter_map with show_mask."""
    values = np.random.rand(64, 64, 20)
    mask = np.zeros((64, 64, 20), dtype=bool)
    mask[20:40, 20:40, :] = True
    param_map = ParameterMap(
        name="Ktrans",
        symbol="K^{trans}",
        units="min-1",
        values=values,
        affine=np.eye(4),
        quality_mask=mask,
    )
    return param_map


def _call_plot_parameter_map_basic():
    """Basic plot_parameter_map call."""
    from osipy.common.visualization.maps import plot_parameter_map

    return plot_parameter_map(_make_single_map())


def _call_plot_parameter_map_with_mask():
    """plot_parameter_map with mask overlay."""
    from osipy.common.visualization.maps import plot_parameter_map

    return plot_parameter_map(_make_map_with_mask(), show_mask=True)


@pytest.mark.parametrize(
    "call_factory",
    [
        pytest.param(_call_plot_parameter_map_basic, id="parameter_map_basic"),
        pytest.param(_call_plot_parameter_map_with_mask, id="parameter_map_with_mask"),
    ],
)
def test_map_visualization(call_factory) -> None:
    """Smoke test for map visualization functions."""
    fig = call_factory()
    assert fig is not None
