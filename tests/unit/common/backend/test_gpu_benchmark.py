"""GPU benchmark tests for osipy.

Tests to verify GPU performance meets requirements. GPU-accelerated fitting
should be 10x faster than CPU for >10000 voxels, and all voxel-wise fitting
operations should be vectorized to leverage GPU.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from typing import TYPE_CHECKING

from osipy.common.backend.config import is_gpu_available

if TYPE_CHECKING:
    from collections.abc import Callable

if not is_gpu_available():
    pytest.skip("GPU not available for benchmark", allow_module_level=True)


def benchmark(
    func: Callable[[], None],
    n_iterations: int = 3,
    warmup: int = 1,
) -> float:
    """Benchmark a function and return average execution time.

    Parameters
    ----------
    func : Callable
        Function to benchmark.
    n_iterations : int
        Number of iterations to average.
    warmup : int
        Number of warmup iterations to discard.

    Returns
    -------
    float
        Average execution time in seconds.
    """
    # Warmup
    for _ in range(warmup):
        func()

    # Benchmark
    times = []
    for _ in range(n_iterations):
        start = time.perf_counter()
        func()
        end = time.perf_counter()
        times.append(end - start)

    return sum(times) / len(times)


class TestBatchProcessorBenchmark:
    """Benchmark GPU batch processing performance."""

    def test_batch_processor_speedup(self) -> None:
        """GPU batch processing should be faster than CPU."""
        from osipy.common.backend.batch import BatchProcessor

        n_samples = 100000
        data = np.random.randn(n_samples, 50).astype(np.float64)

        def heavy_compute(x: np.ndarray) -> np.ndarray:
            xp = (
                cp.get_array_module(x) if hasattr(x, "__cuda_array_interface__") else np
            )
            return xp.sin(x) * xp.exp(-(x**2) / 10) + xp.cos(x * 2)

        cpu_processor = BatchProcessor(batch_size=10000, use_gpu=False)
        gpu_processor = BatchProcessor(batch_size=10000, use_gpu=True)

        def cpu_compute() -> None:
            cpu_processor.map(data, heavy_compute)

        def gpu_compute() -> None:
            gpu_processor.map(data, heavy_compute)
            cp.cuda.Stream.null.synchronize()

        cpu_time = benchmark(cpu_compute, n_iterations=3)
        gpu_time = benchmark(gpu_compute, n_iterations=3)

        speedup = cpu_time / gpu_time

        print(f"\nBatch processing ({n_samples} samples):")
        print(f"  CPU time: {cpu_time * 1000:.2f} ms")
        print(f"  GPU time: {gpu_time * 1000:.2f} ms")
        print(f"  Speedup: {speedup:.1f}x")

        assert gpu_time < cpu_time


class TestASLQuantificationBenchmark:
    """Benchmark GPU ASL quantification performance."""

    def test_cbf_quantification_speedup(self) -> None:
        """GPU CBF quantification should be faster than CPU for large volumes."""
        from osipy.asl.quantification.cbf import (
            ASLQuantificationParams,
            _quantify_pcasl,
        )

        # Large brain volume for meaningful GPU speedup
        nx, ny, nz = 128, 128, 64
        n_voxels = nx * ny * nz

        delta_m_np = np.random.rand(nx, ny, nz).astype(np.float64) * 100
        m0_np = np.full((nx, ny, nz), 1000.0, dtype=np.float64)
        params = ASLQuantificationParams()

        delta_m_gpu = cp.asarray(delta_m_np)
        m0_gpu = cp.asarray(m0_np)

        def cpu_compute() -> None:
            _quantify_pcasl(delta_m_np, m0_np, params)

        def gpu_compute() -> None:
            _quantify_pcasl(delta_m_gpu, m0_gpu, params)
            cp.cuda.Stream.null.synchronize()

        cpu_time = benchmark(cpu_compute, n_iterations=5)
        gpu_time = benchmark(gpu_compute, n_iterations=5)

        speedup = cpu_time / gpu_time

        print(f"\nCBF quantification ({n_voxels} voxels):")
        print(f"  CPU time: {cpu_time * 1000:.2f} ms")
        print(f"  GPU time: {gpu_time * 1000:.2f} ms")
        print(f"  Speedup: {speedup:.1f}x")

        assert gpu_time < cpu_time, "GPU should be faster for large volumes"
