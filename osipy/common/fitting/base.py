"""Base classes for model fitting algorithms.

This module provides the abstract base class for all fitting algorithms.
Fitters operate on ``FittableModel`` instances — models with all
independent variables already bound so only free parameters remain.

The ``BaseFitter.fit_image()`` concrete method handles mask extraction,
chunking, GPU transfer, and ParameterMap assembly. Subclasses only need
to implement ``fit_batch()``.
"""

from __future__ import annotations

import contextlib
import logging
import os
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.backend.array_module import get_array_module, to_gpu, to_numpy
from osipy.common.backend.config import (
    get_backend,
    get_gpu_batch_size,
    use_gpu,
    working_dtype,
)
from osipy.common.fitting.batch import create_empty_maps, create_parameter_maps
from osipy.common.models.base import BaseComponent
from osipy.common.models.fittable import _move_to_device

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from osipy.common.models.fittable import FittableModel

logger = logging.getLogger(__name__)


class BaseFitter(BaseComponent):
    """Abstract base class for model fitting algorithms.

    Subclasses implement ``fit_batch()`` for the core optimization, and
    the ``name`` and ``reference`` properties of ``BaseComponent``.
    ``fit_image()`` is a concrete method that handles image-level
    boilerplate (masking, chunking, GPU, ParameterMap assembly).
    """

    r2_threshold: float = 0.5
    chunk_size: int = 10000
    fitting_method_name: str = "unknown"

    @staticmethod
    def _merge_bounds(
        model_bounds: dict[str, tuple[float, float]],
        overrides: dict[str, tuple[float, float]] | None,
    ) -> dict[str, tuple[float, float]]:
        """Merge user bound overrides with model defaults."""
        if overrides is None:
            return model_bounds
        merged = dict(model_bounds)
        merged.update(overrides)
        return merged

    @abstractmethod
    def fit_batch(
        self,
        model: FittableModel,
        observed_batch: NDArray[np.floating[Any]],
        bounds_override: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Core fitting algorithm for a batch of voxels.

        Parameters
        ----------
        model : FittableModel
            Model with all independent variables bound.
        observed_batch : NDArray
            Observed data, shape ``(n_observations, n_voxels)``.
        bounds_override : dict, optional
            Per-parameter bound overrides.

        Returns
        -------
        params : NDArray
            Fitted parameters, shape ``(n_params, n_voxels)``.
        r2 : NDArray
            R-squared values, shape ``(n_voxels,)``.
        converged : NDArray
            Convergence flags, shape ``(n_voxels,)``.
        """
        ...

    def fit_image(
        self,
        model: FittableModel,
        data: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
        bounds_override: dict[str, tuple[float, float]] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        """Fit model to entire image volume.

        Concrete method that handles mask extraction, chunking,
        GPU transfer, and ParameterMap assembly. Calls ``fit_batch()``
        per chunk.

        Parameters
        ----------
        model : FittableModel
            Model with all independent variables bound.
        data : NDArray
            Image data, shape ``(x, y, z, n_observations)``.
        mask : NDArray[np.bool_] | None
            Boolean mask of voxels to fit, shape ``(x, y, z)``.
        bounds_override : dict, optional
            Per-parameter bound overrides.
        progress_callback : Callable[[float], None] | None
            Progress callback (0.0 to 1.0).

        Returns
        -------
        dict[str, ParameterMap]
            Mapping of parameter names to ParameterMap objects. The mapping
            also contains the key ``"r_squared"`` with the R² map. A subclass
            that overrides this method must keep that key: ``dce.fit_model``
            raises ``FittingError`` if it is absent.
        """
        nx, ny, nz, _nt = data.shape

        if mask is None:
            mask = np.ones((nx, ny, nz), dtype=bool)

        # Get masked voxel indices (numpy for scatter indexing)
        voxel_indices = np.argwhere(to_numpy(mask))
        n_voxels = len(voxel_indices)

        if n_voxels == 0:
            logger.warning("No voxels in mask to fit")
            return create_empty_maps(
                model, (nx, ny, nz), fitting_method=self.fitting_method_name
            )

        on_gpu = use_gpu()
        logger.info(
            "Fitting %d voxels using %s (%s)",
            n_voxels,
            "GPU" if on_gpu else "CPU",
            self.fitting_method_name,
        )

        observed_masked = self._prepare_observed(model, data, mask, on_gpu)
        fitted_params, r2_values, converged = self._run_chunks(
            model, observed_masked, bounds_override, progress_callback, on_gpu
        )

        # Transfer results back to CPU for parameter map creation
        return create_parameter_maps(
            model,
            to_numpy(fitted_params),
            to_numpy(r2_values),
            to_numpy(converged),
            voxel_indices,
            (nx, ny, nz),
            r2_threshold=self.r2_threshold,
            fitting_method=self.fitting_method_name,
        )

    @staticmethod
    def _prepare_observed(
        model: FittableModel,
        data: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_],
        on_gpu: bool,
    ) -> NDArray[Any]:
        """Return the masked voxels as ``(n_observations, n_voxels)``.

        The array is on the GPU if ``on_gpu`` is True, in the working
        dtype. The arrays of ``model`` are moved to the same device.
        """
        observed_masked = data[mask].T

        # Transfer to GPU once (not per-chunk)
        if on_gpu:
            observed_masked = to_gpu(observed_masked)

        xp = get_array_module(observed_masked)
        observed_masked = observed_masked.astype(working_dtype(xp))
        _move_to_device(model, xp)
        return observed_masked

    def _chunk_bounds(self, n_voxels: int, on_gpu: bool) -> list[tuple[int, int]]:
        """Return the ``(start, end)`` voxel range of each chunk.

        On the GPU, a chunk holds as many voxels as the GPU has threads.
        """
        chunk_size = self.chunk_size
        if on_gpu:
            gpu_threads = get_gpu_batch_size()
            if gpu_threads > 0:
                chunk_size = gpu_threads
        return [
            (start, min(start + chunk_size, n_voxels))
            for start in range(0, n_voxels, chunk_size)
        ]

    def _run_chunks(
        self,
        model: FittableModel,
        observed_masked: NDArray[Any],
        bounds_override: dict[str, tuple[float, float]] | None,
        progress_callback: Callable[[float], None] | None,
        on_gpu: bool,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Fit each chunk with ``fit_batch`` and collect the results.

        On the CPU, the chunks are fitted in a thread pool if
        ``GPUConfig.n_workers`` permits more than one thread.

        Returns
        -------
        tuple[NDArray, NDArray, NDArray]
            Parameters ``(n_params, n_voxels)``, R-squared ``(n_voxels,)``
            and convergence flags ``(n_voxels,)``, on the device of
            ``observed_masked``.
        """
        xp = get_array_module(observed_masked)
        n_voxels = observed_masked.shape[1]
        dtype = observed_masked.dtype
        fitted_params = xp.zeros((len(model.parameters), n_voxels), dtype=dtype)
        r2_values = xp.zeros(n_voxels, dtype=dtype)
        converged = xp.zeros(n_voxels, dtype=bool)

        chunks = self._chunk_bounds(n_voxels, on_gpu)

        def fit_chunk(
            chunk: tuple[int, int],
        ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
            start, end = chunk
            return self.fit_batch(model, observed_masked[:, start:end], bounds_override)

        n_workers = get_backend().n_workers or os.cpu_count() or 1
        use_threading = not on_gpu and n_workers > 1 and len(chunks) > 1
        if use_threading:
            logger.info("Using %d threads for %d chunks", n_workers, len(chunks))

        with (
            ThreadPoolExecutor(max_workers=n_workers)
            if use_threading
            else contextlib.nullcontext()
        ) as pool:
            results = (
                pool.map(fit_chunk, chunks)
                if pool is not None
                else map(fit_chunk, chunks)
            )
            # Each chunk writes its own voxel range, so the values do not
            # depend on the order in which the threads finish.
            for done, (
                (start, end),
                (batch_params, batch_r2, batch_converged),
            ) in enumerate(zip(chunks, results, strict=True), start=1):
                fitted_params[:, start:end] = batch_params
                r2_values[start:end] = batch_r2
                converged[start:end] = batch_converged
                if progress_callback is not None:
                    progress_callback(done / len(chunks))

        return fitted_params, r2_values, converged
