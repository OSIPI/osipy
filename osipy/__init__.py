"""osipy: OSIPI-compliant MRI perfusion analysis library.

A comprehensive, modular Python library for MRI perfusion data analysis
serving researchers, clinicians, and medical imaging software developers.

GPU Acceleration
----------------
osipy supports optional GPU acceleration via CuPy. When CuPy is installed
and a CUDA-capable GPU is available, many operations are automatically
GPU-accelerated for improved performance on large datasets.

GPU acceleration is available for:
- DCE T1 mapping (VFA, Look-Locker)
- DCE pharmacokinetic model fitting (Tofts, Extended Tofts, Patlak, 2CXM, 2CUM)
- DSC signal processing and concentration conversion
- ASL CBF quantification
- IVIM bi-exponential fitting
- Convolution and deconvolution operations

Note: SVD-based deconvolution computes one SVD of the AIF matrix with
xp.linalg.svd and applies it to all voxels with matrix products.

To check GPU availability::

    from osipy.common.backend import is_gpu_available, get_backend
    print(f"GPU available: {is_gpu_available()}")
    print(f"Current backend: {get_backend()}")

To force CPU execution even when GPU is available::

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
    from osipy.asl import apply_m0_calibration, quantify_cbf
    from osipy.common.aif import (
        POPULATION_AIFS,
        ArterialInputFunction,
        FritzHansenAIF,
        GeorgiouAIF,
        ParkerAIF,
        detect_aif,
    )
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
    from osipy.dce import (
        DCE_MODELS,
        ExtendedToftsModel,
        PatlakModel,
        ToftsModel,
        TwoCompartmentModel,
        TwoCompartmentUptakeModel,
        compute_t1_map,
        fit_model,
    )
    from osipy.dce import (
        signal_to_concentration as dce_signal_to_concentration,
    )
    from osipy.dsc import (
        DECONVOLUTION_METHODS,
        compute_perfusion_maps,
        correct_leakage,
        signal_to_delta_r2,
    )
    from osipy.ivim import (
        IVIMBiexponentialModel,
        fit_ivim,
    )
    from osipy.pipeline import (
        ASLPipeline,
        DCEPipeline,
        DCEPipelineConfig,
        DSCPipeline,
        IVIMPipeline,
        run_analysis,
    )

__all__ = [
    "DCE_MODELS",
    "DECONVOLUTION_METHODS",
    "GPU_AVAILABLE",
    "POPULATION_AIFS",
    "AIFType",
    "ASLPipeline",
    "ArterialInputFunction",
    "DCEPipeline",
    "DCEPipelineConfig",
    "DSCPipeline",
    "ExtendedToftsModel",
    "FritzHansenAIF",
    "GPUConfig",
    "GeorgiouAIF",
    "IVIMBiexponentialModel",
    "IVIMPipeline",
    "LabelingType",
    "Modality",
    "ParameterMap",
    "ParkerAIF",
    "PatlakModel",
    "PerfusionDataset",
    "SeriesInfo",
    "ToftsModel",
    "TwoCompartmentModel",
    "TwoCompartmentUptakeModel",
    "__version__",
    "__version_info__",
    "apply_m0_calibration",
    "compute_perfusion_maps",
    "compute_t1_map",
    "correct_leakage",
    "dce_signal_to_concentration",
    "detect_aif",
    "discover_dicom",
    "export_bids",
    "fit_ivim",
    "fit_model",
    "get_array_module",
    "get_backend",
    "is_gpu_available",
    "load_dicom_series",
    "load_nifti",
    "quantify_cbf",
    "run_analysis",
    "set_backend",
    "signal_to_delta_r2",
    "to_gpu",
    "to_numpy",
]

# Lazy import mapping: attribute name -> (module, name)
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    # ASL
    "apply_m0_calibration": ("osipy.asl", "apply_m0_calibration"),
    "quantify_cbf": ("osipy.asl", "quantify_cbf"),
    # AIF
    "ArterialInputFunction": ("osipy.common.aif", "ArterialInputFunction"),
    "FritzHansenAIF": ("osipy.common.aif", "FritzHansenAIF"),
    "GeorgiouAIF": ("osipy.common.aif", "GeorgiouAIF"),
    "ParkerAIF": ("osipy.common.aif", "ParkerAIF"),
    "detect_aif": ("osipy.common.aif", "detect_aif"),
    "POPULATION_AIFS": ("osipy.common.aif", "POPULATION_AIFS"),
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
    # DCE
    "ExtendedToftsModel": ("osipy.dce", "ExtendedToftsModel"),
    "PatlakModel": ("osipy.dce", "PatlakModel"),
    "ToftsModel": ("osipy.dce", "ToftsModel"),
    "TwoCompartmentModel": ("osipy.dce", "TwoCompartmentModel"),
    "TwoCompartmentUptakeModel": ("osipy.dce", "TwoCompartmentUptakeModel"),
    "compute_t1_map": ("osipy.dce", "compute_t1_map"),
    "fit_model": ("osipy.dce", "fit_model"),
    "DCE_MODELS": ("osipy.dce", "DCE_MODELS"),
    "dce_signal_to_concentration": ("osipy.dce", "signal_to_concentration"),
    # DSC
    "compute_perfusion_maps": ("osipy.dsc", "compute_perfusion_maps"),
    "correct_leakage": ("osipy.dsc", "correct_leakage"),
    "DECONVOLUTION_METHODS": ("osipy.dsc", "DECONVOLUTION_METHODS"),
    "signal_to_delta_r2": ("osipy.dsc", "signal_to_delta_r2"),
    # IVIM
    "IVIMBiexponentialModel": ("osipy.ivim", "IVIMBiexponentialModel"),
    "fit_ivim": ("osipy.ivim", "fit_ivim"),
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
