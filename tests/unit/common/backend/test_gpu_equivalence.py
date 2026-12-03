"""GPU equivalence tests for osipy.

Tests to verify that GPU computations produce numerically equivalent
results to CPU implementations. Parameter values must be identical to
4 significant figures.
"""

from __future__ import annotations

import numpy as np
import pytest


class TestModelPredictionEquivalence:
    """Test GPU model predictions match CPU."""

    def test_ivim_biexponential_equivalence(self) -> None:
        """GPU IVIM prediction should match CPU."""
        cp = pytest.importorskip("cupy")
        from osipy.ivim.models.biexponential import IVIMBiexponentialModel

        model = IVIMBiexponentialModel()
        b_values = np.array([0, 50, 100, 200, 400, 600, 800, 1000], dtype=np.float64)
        params_arr = np.array([1.0, 1e-3, 10e-3, 0.1])  # [S0, D, D*, f]

        cpu_result = model.predict(b_values, params_arr, np)
        gpu_result = model.predict(cp.asarray(b_values), cp.asarray(params_arr), cp)

        np.testing.assert_array_almost_equal(
            cpu_result, cp.asnumpy(gpu_result), decimal=4
        )


class TestASLQuantificationEquivalence:
    """Test GPU ASL quantification matches CPU."""

    def test_pcasl_quantification_equivalence(self) -> None:
        """GPU pCASL CBF quantification should match CPU."""
        cp = pytest.importorskip("cupy")
        from osipy.asl.quantification.cbf import (
            ASLQuantificationParams,
            _quantify_pcasl,
        )

        delta_m = np.random.rand(8, 8, 4) * 100
        m0 = np.full((8, 8, 4), 1000.0)
        params = ASLQuantificationParams()

        cpu_result = _quantify_pcasl(delta_m, m0, params)
        gpu_result = _quantify_pcasl(cp.asarray(delta_m), cp.asarray(m0), params)

        np.testing.assert_array_almost_equal(
            cpu_result, cp.asnumpy(gpu_result), decimal=4
        )

    def test_pasl_quantification_equivalence(self) -> None:
        """GPU PASL CBF quantification should match CPU."""
        cp = pytest.importorskip("cupy")
        from osipy.asl.labeling import LabelingScheme
        from osipy.asl.quantification.cbf import ASLQuantificationParams, _quantify_pasl

        delta_m = np.random.rand(8, 8, 4) * 100
        m0 = np.full((8, 8, 4), 1000.0)
        params = ASLQuantificationParams(labeling_scheme=LabelingScheme.PASL)

        cpu_result = _quantify_pasl(delta_m, m0, params)
        gpu_result = _quantify_pasl(cp.asarray(delta_m), cp.asarray(m0), params)

        np.testing.assert_array_almost_equal(
            cpu_result, cp.asnumpy(gpu_result), decimal=4
        )


class TestBatchProcessorEquivalence:
    """Test GPU batch processing matches CPU."""

    def test_batch_processor_equivalence(self) -> None:
        """GPU batch processing should match CPU results."""
        cp = pytest.importorskip("cupy")
        from osipy.common.backend.batch import BatchProcessor

        data = np.random.randn(1000, 10).astype(np.float64)

        def compute(x: np.ndarray) -> np.ndarray:
            xp = cp.get_array_module(x) if hasattr(cp, "get_array_module") else np
            return xp.sin(x) + xp.cos(x) * 2

        # CPU processing
        cpu_processor = BatchProcessor(batch_size=100, use_gpu=False)
        cpu_result = cpu_processor.map(data, compute)

        # GPU processing
        gpu_processor = BatchProcessor(batch_size=100, use_gpu=True)
        gpu_result = gpu_processor.map(data, compute)

        np.testing.assert_array_almost_equal(
            cpu_result.data, gpu_result.data, decimal=10
        )
