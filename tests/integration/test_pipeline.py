"""Integration tests for automated perfusion analysis pipeline.

Tests for osipy/pipeline/ module.
"""

from __future__ import annotations

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.types import Modality
from osipy.pipeline import PipelineResult, run_analysis


class TestRunAnalysis:
    """Tests for unified run_analysis function."""

    def test_run_analysis_returns_pipeline_result(self) -> None:
        """Test that run_analysis returns PipelineResult."""
        # Create minimal IVIM data (simplest case)
        data = np.random.rand(8, 8, 4, 6)
        b_values = np.array([0, 50, 100, 200, 400, 800])

        result = run_analysis(
            data,
            modality=Modality.IVIM,
            b_values=b_values,
        )

        assert isinstance(result, PipelineResult)
        assert result.modality == Modality.IVIM

    def test_run_analysis_string_modality(self) -> None:
        """Test run_analysis accepts string modality."""
        data = np.random.rand(8, 8, 4, 6)
        b_values = np.array([0, 50, 100, 200, 400, 800])

        result = run_analysis(
            data,
            modality="ivim",
            b_values=b_values,
        )

        assert result.modality == Modality.IVIM


class TestUnknownModality:
    """A modality string that is not a modality is an error."""

    def test_unknown_modality_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unsupported modality: 'pet'"):
            run_analysis(np.zeros((2, 2, 1, 4)), modality="pet")


class TestAutomatedPipelineHeadless:
    """Tests for headless/automated pipeline execution."""

    def test_pipeline_deterministic_results(self) -> None:
        """Test pipeline produces deterministic results."""
        np.random.seed(42)
        data = np.random.rand(4, 4, 2, 4)
        b_values = np.array([0, 100, 400, 800])

        # Run twice with same seed
        np.random.seed(42)
        result1 = run_analysis(data.copy(), modality="ivim", b_values=b_values)

        np.random.seed(42)
        result2 = run_analysis(data.copy(), modality="ivim", b_values=b_values)

        # Results should be identical
        for key in result1.parameter_maps:
            if key in result2.parameter_maps:
                np.testing.assert_array_almost_equal(
                    result1.parameter_maps[key].values,
                    result2.parameter_maps[key].values,
                )
