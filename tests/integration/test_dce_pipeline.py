"""Integration tests for DCE-MRI pipeline.

Tests the complete DCE-MRI analysis workflow from data loading
through T1 mapping, signal-to-concentration conversion, model fitting,
and parameter map generation.

User Story 1: Clinical researcher loads DCE-MRI dataset, computes T1 maps
from VFA acquisitions, converts signal to contrast agent concentration,
fits Extended Tofts model using population AIF, and exports quantitative
parameter maps (Ktrans, ve, vp).
"""

from __future__ import annotations

import numpy as np

from osipy.common.parameter_map import ParameterMap


class TestDCEOutputValidation:
    """Test DCE output format and units."""

    def test_parameter_maps_have_affine(self) -> None:
        """Test that parameter maps include affine transformation."""
        # ParameterMap requires affine
        pm = ParameterMap(
            name="test",
            symbol="t",
            units="au",
            values=np.zeros((5, 5, 3)),
            affine=np.eye(4),
        )

        assert pm.affine is not None
        assert pm.affine.shape == (4, 4)
