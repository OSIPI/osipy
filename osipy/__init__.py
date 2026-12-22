"""osipy: OSIPI-compliant MRI perfusion analysis library.

A Python library for MRI perfusion data analysis for researchers,
clinicians, and medical imaging software developers.

GPU Acceleration
----------------
osipy supports optional GPU acceleration via CuPy. When CuPy is installed
and a CUDA-capable GPU is available, many operations run on the GPU.

GPU acceleration is available for:

- DCE T1 mapping (VFA, Look-Locker)
- DCE pharmacokinetic model fitting (Tofts, Extended Tofts, Patlak, 2CXM, 2CUM)
- DSC signal processing and concentration conversion
- ASL CBF quantification
- IVIM bi-exponential fitting
- Convolution and deconvolution operations

SVD-based deconvolution computes one SVD of the AIF matrix with
xp.linalg.svd and applies it to all voxels with matrix products.

To check GPU availability:

    from osipy.common.backend import is_gpu_available, get_backend
    print(f"GPU available: {is_gpu_available()}")
    print(f"Current backend: {get_backend()}")

To force CPU execution even when GPU is available:

    from osipy.common.backend import set_backend, GPUConfig
    set_backend(GPUConfig(force_cpu=True))

Modules
-------
common
    Shared utilities for I/O, fitting, AIF, and visualization.
dce
    Dynamic Contrast-Enhanced MRI analysis (T1 mapping, Tofts models).
dsc
    Dynamic Susceptibility Contrast MRI analysis (deconvolution, leakage correction).
asl
    Arterial Spin Labeling quantification (CBF, ATT estimation).
ivim
    Intravoxel Incoherent Motion analysis (diffusion-perfusion separation).
pipeline
    End-to-end processing pipelines for each modality.

References
----------
OSIPI (Open Science Initiative for Perfusion Imaging):
    https://www.osipi.org/
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from osipy._version import __version__, __version_info__

if TYPE_CHECKING:
    from osipy.common.backend import (
        GPU_AVAILABLE,
        GPUConfig,
        get_array_module,
        get_backend,
        is_gpu_available,
        set_backend,
        to_gpu,
        to_numpy,
    )
    from osipy.common.dataset import PerfusionDataset
    from osipy.common.io import (
        SeriesInfo,
        discover_dicom,
        export_bids,
        load_dicom_series,
        load_nifti,
    )
    from osipy.common.parameter_map import ParameterMap
    from osipy.common.types import AIFType, LabelingType, Modality
    from osipy.pipeline import (
        ASLPipeline,
        DCEPipeline,
        DCEPipelineConfig,
        DSCPipeline,
        IVIMPipeline,
        run_analysis,
    )

__all__ = [
    "GPU_AVAILABLE",
    "AIFType",
    "ASLPipeline",
    "DCEPipeline",
    "DCEPipelineConfig",
    "DSCPipeline",
    "GPUConfig",
    "IVIMPipeline",
    "LabelingType",
    "Modality",
    "ParameterMap",
    "PerfusionDataset",
    "SeriesInfo",
    "__version__",
    "__version_info__",
    "discover_dicom",
    "export_bids",
    "get_array_module",
    "get_backend",
    "is_gpu_available",
    "load_dicom_series",
    "load_nifti",
    "run_analysis",
    "set_backend",
    "to_gpu",
    "to_numpy",
]

# Lazy import mapping: attribute name -> (module, name)
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    # Backend
    "GPU_AVAILABLE": ("osipy.common.backend", "GPU_AVAILABLE"),
    "GPUConfig": ("osipy.common.backend", "GPUConfig"),
    "get_array_module": ("osipy.common.backend", "get_array_module"),
    "get_backend": ("osipy.common.backend", "get_backend"),
    "is_gpu_available": ("osipy.common.backend", "is_gpu_available"),
    "set_backend": ("osipy.common.backend", "set_backend"),
    "to_gpu": ("osipy.common.backend", "to_gpu"),
    "to_numpy": ("osipy.common.backend", "to_numpy"),
    # Dataset
    "PerfusionDataset": ("osipy.common.dataset", "PerfusionDataset"),
    # I/O
    "SeriesInfo": ("osipy.common.io", "SeriesInfo"),
    "discover_dicom": ("osipy.common.io", "discover_dicom"),
    "export_bids": ("osipy.common.io", "export_bids"),
    "load_dicom_series": ("osipy.common.io", "load_dicom_series"),
    "load_nifti": ("osipy.common.io", "load_nifti"),
    # Parameter map
    "ParameterMap": ("osipy.common.parameter_map", "ParameterMap"),
    # Types
    "AIFType": ("osipy.common.types", "AIFType"),
    "LabelingType": ("osipy.common.types", "LabelingType"),
    "Modality": ("osipy.common.types", "Modality"),
    # Pipelines
    "ASLPipeline": ("osipy.pipeline", "ASLPipeline"),
    "DCEPipeline": ("osipy.pipeline", "DCEPipeline"),
    "DCEPipelineConfig": ("osipy.pipeline", "DCEPipelineConfig"),
    "DSCPipeline": ("osipy.pipeline", "DSCPipeline"),
    "IVIMPipeline": ("osipy.pipeline", "IVIMPipeline"),
    "run_analysis": ("osipy.pipeline", "run_analysis"),
}


def __getattr__(name: str) -> object:
    """Lazy import public API symbols on first access."""
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        import importlib

        module = importlib.import_module(module_path)
        val = getattr(module, attr_name)
        # Cache on the module to avoid repeated lookups
        globals()[name] = val
        return val
    msg = f"module 'osipy' has no attribute {name!r}"
    raise AttributeError(msg)
