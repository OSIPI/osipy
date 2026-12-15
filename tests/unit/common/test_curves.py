"""Unit tests for curve visualization.

Tests for osipy/common/visualization/curves.py.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest


def _make_residue():
    """Residue function args."""
    time = np.linspace(0, 30, 60)
    residue = np.exp(-time / 5)
    return {"time": time, "residue": residue}


def _make_aif():
    """Basic AIF args."""
    time = np.linspace(0, 60, 120)
    aif = np.exp(-((time - 15) ** 2) / 50) * 50
    return {"time": time, "aif": aif}


@pytest.mark.parametrize(
    "import_name, kwargs_factory",
    [
        pytest.param(
            "plot_residue_function",
            _make_residue,
            id="residue_function",
        ),
        pytest.param(
            "plot_aif",
            _make_aif,
            id="aif_basic",
        ),
    ],
)
def test_curve_plotting(import_name: str, kwargs_factory) -> None:
    """Smoke test for curve visualization functions."""
    from osipy.common.visualization import curves

    plot_fn = getattr(curves, import_name)
    fig = plot_fn(**kwargs_factory())
    assert fig is not None


def test_plot_aif_accepts_an_aif_object() -> None:
    """A population AIF object gives a title with the name of its model."""
    import matplotlib.pyplot as plt

    from osipy.common.aif import ArterialInputFunction, ParkerAIF
    from osipy.common.types import AIFType
    from osipy.common.visualization.curves import plot_aif

    time = np.linspace(0, 120, 60)
    fig = plot_aif(ParkerAIF()(time))
    assert "parker" in fig.axes[0].get_title().lower()
    plt.close(fig)

    measured = ArterialInputFunction(
        time=time, concentration=np.ones_like(time), aif_type=AIFType.MEASURED
    )
    fig = plot_aif(measured, title="Measured")
    assert fig.axes[0].get_title() == "Measured"
    plt.close(fig)
