# osipy: Product Requirements Document

**Version**: 0.0.1
**Date**: 2026-03-02
**Status**: Active
**License**: Apache-2.0

---

## 1. Executive Summary

osipy is an OSIPI-compliant MRI perfusion imaging analysis library that handles GPU/CPU-agnostic quantification across four modalities: DCE-MRI, DSC-MRI, ASL, and IVIM. The library handles data loading, signal processing, pharmacokinetic model fitting, and BIDS-compliant export using a custom numerical stack with optional CuPy GPU acceleration.

osipy is a single library that covers the perfusion imaging analysis workflow from raw data to quantitative parameter maps, following OSIPI standards and producing reproducible results across platforms. It provides consistent APIs, standardized terminology, and validated implementations for all four perfusion modalities. Without osipy, a user needs a different tool for each modality.

The MVP goal is a working library that processes DCE-MRI, DSC-MRI, ASL, and IVIM data end-to-end with OSIPI-validated accuracy, GPU/CPU transparency, and enough documentation that a new user can run an analysis without outside help.

## 2. Mission

Build a validated, standards-compliant Python library for MRI perfusion analysis with optional GPU acceleration. The focus areas are correctness against published references, reproducible results, and usable API design.

### Core Principles

1. Scientific rigor: all algorithms refer to peer-reviewed literature or OSIPI consensus guidelines. Implementations are validated against OSIPI Digital Reference Objects (DROs) where available.

2. Standardized terminology: osipy uses the OSIPI CAPLEX lexicon for DCE/DSC parameters (Ktrans, ve, vp, kep, CBV, CBF, MTT), the OSIPI ASL lexicon for ASL parameters (CBF, ATT), and the established IVIM terminology (D, D*, f).

3. Modularity and extensibility: each perfusion modality is an independent module with shared infrastructure in `common/`. Each type of component that a user can select has one `Registry` (`osipy/common/registry.py`). A registry has five operations: `REGISTRY.register()`, `REGISTRY.names()`, `REGISTRY.create()`, `REGISTRY.to_config()`, and `REGISTRY.choice()`. To add a model or a method, write one file with one `@REGISTRY.register("name")` decorator. No change to the core is necessary. There are 15 registries: `DCE_MODELS`, `T1_METHODS`, `CONCENTRATION_MODELS`, `DECONVOLUTION_METHODS`, `LEAKAGE_METHODS`, `NORMALIZATION_METHODS`, `QUANTIFICATION_METHODS`, `DIFFERENCE_METHODS`, `M0_CALIBRATIONS`, `IVIM_MODELS`, `IVIM_FITTING_METHODS`, `POPULATION_AIFS`, `AIF_DETECTORS`, `AIF_SOURCES`, and `FITTERS`.

4. Hardware abstraction: all numerical code uses the `xp = get_array_module()` pattern, thus the same code runs on the CPU and on the GPU. GPU acceleration with CuPy is optional. The library operates fully on the CPU when CuPy is not installed.

5. No scipy: all numerical operations use `xp`-compatible code (vectorized Levenberg-Marquardt, FFT convolution, `xp.linalg`) to keep GPU compatibility.

## 3. Target Users

### Primary Personas

**Clinical Researcher** (P1)

- Runs perfusion analyses on patient datasets for oncology, neurology, or other clinical research
- Comfortable with Python scripting but not a software engineer
- Needs validated, reproducible results with OSIPI-standard parameter naming
- Problem: Existing tools produce inconsistent results across software packages (28-78% accuracy scores per OSIPI-DCE challenge)

**MRI Physicist** (P2)

- Develops and validates new acquisition protocols
- Deep understanding of MRI physics and quantification models
- Needs access to multiple models, detailed fitting diagnostics, and multi-PLD/multi-b-value support
- Problem: No single library covers all four perfusion modalities with consistent APIs

**Software Developer / Pipeline Engineer** (P3)

- Integrates perfusion analysis into automated imaging pipelines
- Needs programmatic APIs, BIDS-compliant I/O, and headless operation
- Problem: Existing tools require manual intervention and produce non-standard output formats

**Research Team Lead** (P4)

- Processes large multi-center studies (hundreds of subjects)
- Needs GPU acceleration to reduce processing time from hours to minutes
- Problem: CPU-only tools are impractical for population-scale datasets

## 4. MVP Scope

### In Scope: Core Functionality

- DCE-MRI: T1 mapping (VFA, Look-Locker), signal-to-concentration, 5 PK models (Tofts, Extended Tofts, Patlak, 2CXM, 2CUM)
- DSC-MRI: Signal-to-deltaR2*, 3 SVD deconvolution variants (sSVD, cSVD, oSVD), Tikhonov regularization, BSW leakage correction, CBV/CBF/MTT maps
- ASL: pCASL/PASL/CASL quantification, multi-PLD with ATT estimation, M0 calibration
- IVIM: Bi-exponential and simplified models. The fitting methods are `segmented`, `full`, and `bayesian`
- AIF: 5 population models (Parker, Georgiou, Fritz-Hansen, Weinmann, McGrath) + automatic detection
- I/O: NIfTI, DICOM, and BIDS loading, and BIDS derivative export
- Fitting: Custom vectorized Levenberg-Marquardt optimizer
- Convolution: FFT convolution (`convolve_aif`) and recursive exponential convolution (`expconv`, Flouri et al.)
- CLI: `osipy` command for running pipelines from YAML configuration files with Pydantic v2 validation

### In Scope: Technical

- GPU/CPU agnostic code via `xp = get_array_module()` pattern
- Python 3.12+ with type hints throughout
- Test suite with synthetic DRO fixtures
- Documentation following Diataxis framework (tutorials, how-to, reference, explanation)
- Custom exception hierarchy (OsipyError, DataValidationError, FittingError, AIFError, IOError)
- Quality masks for all fitting outputs. The DCE mask shows the fitted voxels. The DSC, ASL and IVIM masks also remove voxels with values out of range. R² is a different map
- End-to-end pipeline wrappers per modality
- CLI entry point (`osipy`) with YAML config validation, template generation, and verbose logging

### Out of Scope: Deferred to Future Phases

- Preprocessing (motion correction, skull stripping, registration, distortion correction). Use FSL, ANTs or SPM for these steps
- Model selection framework (AIC/BIC for choosing between DCE models)
- Hematocrit correction for AIF
- PSR/SR clinical metrics for DSC
- Tri-exponential or kurtosis-IVIM models
- Partial volume correction
- Bayesian spatial priors
- Deep learning fitting (IVIM-NET, adds PyTorch dependency)
- SNR estimation and outlier detection
- Spatial regularization
- Monte Carlo uncertainty tools
- Interactive visualization (Plotly)

## 5. User Stories

### US-1: DCE-MRI Analysis Workflow (P1, MVP)

> As a clinical researcher, I want to load a DCE-MRI dataset, compute T1 maps, fit pharmacokinetic models, and export quantitative parameter maps, so that I can compare tumor perfusion across patients using validated, OSIPI-standard parameters.

**Acceptance Criteria**:

1. Given a 4D NIfTI DCE-MRI dataset with multiple flip angles, when the user runs T1 mapping followed by Tofts model fitting, then Ktrans, ve, and vp maps are produced within OSIPI-published tolerance ranges.
2. Given a dataset without a measured AIF, when the user selects a Parker population AIF, then the system applies the published model and produces valid parameter estimates.
3. Given fitting fails for some voxels, when the computation completes, then those voxels are flagged in an output quality mask.

### US-2: DSC-MRI Cerebral Perfusion (P2)

> As a neuroradiologist, I want to generate leakage-corrected rCBV maps from DSC-MRI data normalized to contralateral white matter, so that I can accurately assess brain tumor perfusion.

**Acceptance Criteria**:

1. Given 4D DSC-MRI data, when signal-to-concentration conversion and deconvolution are run, then rCBV, CBF, and MTT maps are produced.
2. Given DSC data from a tumor with contrast leakage, when BSW correction is applied, then corrected rCBV more accurately reflects true blood volume.

### US-3: ASL CBF Quantification (P3)

> As an MRI physicist, I want to process multi-PLD pCASL data to generate CBF maps in physiological units with arterial transit time estimates, so that I can validate new ASL acquisition protocols.

**Acceptance Criteria**:

1. Given multi-PLD pCASL data with M0 calibration, when ASL quantification is run, then CBF maps in ml/100g/min match OSIPI reference values.
2. Given multi-PLD data with ATT estimation enabled, then voxel-wise ATT maps are produced alongside CBF.

### US-4: IVIM Diffusion-Perfusion Analysis (P4)

> As a researcher, I want to separate true diffusion from pseudo-diffusion in multi-b-value data using validated fitting methods, so that I can quantify tissue microperfusion without contrast agents.

**Acceptance Criteria**:

1. Given multi-b-value diffusion data, when segmented IVIM fitting is run, then D, D*, and f parameter maps are produced with physiological bounds enforced.
2. Given a choice of Bayesian fitting, then uncertainty estimates are provided for each parameter.

### US-5: Automated Pipeline Integration (P5)

> As a pipeline engineer, I want to integrate osipy into an automated workflow that processes incoming studies and exports BIDS-compliant results, so that large-scale studies can run without manual intervention.

**Acceptance Criteria**:

1. Given DICOM input, when the pipeline runs automatically, then data is loaded, processed, and results exported as BIDS derivatives.
2. Given parallel processing, then results are identical to serial processing (deterministic behavior).

### US-6: GPU-Accelerated Processing (P2)

> As a research team lead, I want GPU acceleration to reduce per-subject processing time by 10x+ while maintaining identical numerical results, so that population-scale studies are practical.

**Acceptance Criteria**:

1. Given a GPU workstation with CuPy, when DCE analysis runs, then fitting completes at least 10x faster than single-threaded CPU.
2. Given the same input data, then GPU and CPU results are numerically identical within floating-point tolerance (relative error < 1e-6).
3. Given CuPy is not installed, then the library loads and operates fully on CPU without errors.

### US-7: Command-Line Pipeline Execution (P3)

> As a pipeline engineer, I want to run osipy analyses from the command line using YAML configuration files, so that I can integrate perfusion analysis into automated workflows without writing Python scripts.

**Acceptance Criteria**:

1. Given a YAML config file specifying modality and pipeline parameters, when `osipy config.yaml /path/to/data` is executed, then the correct modality pipeline runs and results are saved to the output directory.
2. Given `osipy --dump-defaults dce`, then a commented YAML template for DCE pipeline configuration is printed to stdout.
3. Given `osipy --validate config.yaml`, then the config file is validated against Pydantic models and errors are reported without running the pipeline.

## 6. Core Architecture & Patterns

### High-Level Architecture

```
Input Files (NIfTI/DICOM/BIDS)
        |
        v
   PerfusionDataset (data container + metadata)
        |
        +-- AcquisitionParams (modality-specific)
        +-- ArterialInputFunction (population or detected)
        |
        v
   Model Fitting (vectorized LM, Bayesian)
        |
        v
   FittingResult (per-voxel) --> ParameterMap (aggregated)
        |
        +-- ValidationReport (optional DRO comparison)
        v
   Output Files (BIDS derivatives)
```

### Directory Structure

```
osipy/
├── common/             # Shared infrastructure
│   ├── aif/            # Arterial input function (population models, detection, delay, sources)
│   ├── backend/        # GPU/CPU abstraction (get_array_module, to_gpu, to_numpy, GPUConfig)
│   ├── config/         # MethodConfig base class for component options
│   ├── convolution/    # FFT convolution (convolve_aif), exponential convolution (expconv)
│   ├── fitting/        # Fitters (Levenberg-Marquardt, Bayesian), batch fitting, fit statistics
│   ├── io/             # File I/O (NIfTI, DICOM discovery and loading, BIDS)
│   │   └── metadata/   # Sidecar mapping, defaults, validation, prompts
│   ├── models/         # BaseComponent, BaseSignalModel, FittableModel
│   ├── validation/     # DRO comparison and validation report
│   ├── visualization/  # Plots (matplotlib)
│   ├── checks.py       # Shared option checks
│   ├── dataset.py      # PerfusionDataset container
│   ├── exceptions.py   # Custom exceptions
│   ├── parameter_map.py # ParameterMap container
│   ├── registry.py     # Registry class
│   ├── registry_choice.py # Config field that selects a component
│   └── types.py        # Enums (Modality, LabelingType, AIFType), AcquisitionParams classes
├── dce/                # DCE-MRI
│   ├── t1_mapping/     # VFA and Look-Locker T1 estimation
│   ├── concentration/  # Signal-to-concentration conversion
│   ├── models/         # PK models (Tofts, Extended Tofts, Patlak, 2CXM, 2CUM)
│   └── fitting.py      # fit_model()
├── dsc/                # DSC-MRI
│   ├── concentration/  # Signal-to-deltaR2* conversion, gamma-variate model
│   ├── deconvolution/  # sSVD, cSVD, oSVD, Tikhonov
│   ├── leakage/        # BSW leakage correction
│   ├── normalization/  # White matter normalization
│   └── parameters/     # Perfusion maps (CBV, CBF, MTT, TTP, Tmax)
├── asl/                # ASL
│   ├── calibration/    # M0 calibration
│   ├── differencing/   # Label-control difference methods
│   ├── quantification/ # Single-PLD and multi-PLD CBF quantification
│   └── acquisition.py  # Check of the ASL acquisition parameters
├── ivim/               # IVIM
│   ├── models/         # Bi-exponential and simplified models
│   └── fitting/        # Segmented, full, and Bayesian methods
├── cli/                # CLI entry point
│   ├── main.py         # argparse CLI (osipy)
│   ├── config.py       # Pydantic v2 config models, load_config(), dump_defaults()
│   ├── runner.py       # Pipeline orchestration from config
│   └── wizard.py       # Interactive config wizard (--help-me-pls)
└── pipeline/           # End-to-end workflows
    ├── dce_pipeline.py
    ├── dsc_pipeline.py
    ├── asl_pipeline.py
    ├── ivim_pipeline.py
    └── runner.py       # run_analysis() dispatcher
```

### Key Design Patterns

The array module pattern gives the GPU/CPU abstraction:
```python
from osipy.common.backend.array_module import get_array_module

def my_numerical_function(data, aif):
    xp = get_array_module(data, aif)  # Returns numpy or cupy
    result = xp.exp(-data / time)     # Same code, CPU or GPU
    return result
```

`BaseComponent(ABC)` is the root for all registered components, with the class attributes `name` and `reference`. `BaseSignalModel(BaseComponent)` adds `parameters`, `parameter_units`, and `get_bounds()` for all signal models. Modality-specific ABCs inherit from these: `BasePerfusionModel[P]` (DCE), `IVIMModel` (IVIM), `DSCConvolutionModel` (DSC). Non-model ABCs (`BaseDeconvolver`, `BaseLeakageCorrector`, `BaseM0Calibration`, `BaseDifferenceMethod`, `BaseQuantificationMethod`, `BaseAIFDetector`, `BaseAIF`, `BaseFitter`) also inherit from `BaseComponent`.

All four modalities use a shared `LevenbergMarquardtFitter` via the `FittableModel` protocol. Each modality wraps its signal model in a binding adapter (`BoundDCEModel`, `BoundIVIMModel`, `BoundASLModel`, `BoundGammaVariateModel`, `BoundDSCModel`) that fixes independent variables so the fitter only sees free parameters. `BaseBoundModel` provides shared fixed-parameter logic.

The custom Levenberg-Marquardt optimizer fits N voxels at the same time with batched xp operations. It has no Python loops over voxels.

Each pharmacokinetic model has one convolution method. The Tofts and Extended Tofts models use FFT convolution (`convolve_aif`). The 2CXM and 2CUM models use recursive exponential convolution (`expconv`). The Patlak model uses the cumulative integral of the AIF.

## 7. Features

### Data Loading

| Feature | Description |
|---------|-------------|
| NIfTI loading | Load 3D/4D NIfTI files via nibabel |
| DICOM loading | Find and load DICOM series from standard tags (`discover_dicom`, `load_dicom_series`). Philips private scale tags scale the pixel values |
| BIDS loading | Load BIDS-formatted datasets (hand-rolled parser over nibabel + JSON sidecars) |
| BIDS export | Export parameter maps as BIDS derivatives (NIfTI + sidecar JSON + dataset_description.json) |

### DCE-MRI

| Feature | Description |
|---------|-------------|
| T1 mapping (VFA) | Variable Flip Angle T1 estimation |
| T1 mapping (Look-Locker) | Look-Locker T1 estimation |
| Signal-to-concentration | Convert signal intensity to contrast agent concentration |
| Standard Tofts model | Ktrans, ve fitting |
| Extended Tofts model | Ktrans, ve, vp fitting |
| Patlak model | Ktrans, vp fitting (linear graphical analysis) |
| Two-Compartment Exchange | Fp, PS, ve, vp fitting (2CXM) |
| Two-Compartment Uptake | Fp, PS, vp fitting (2CUM) |
| Arterial delay fitting | Optional delay parameter via `fit_model(..., fit_delay=True)` |

### DSC-MRI

| Feature | Description |
|---------|-------------|
| Signal-to-deltaR2* | Convert T2*-weighted signal to concentration proxy |
| SVD deconvolution | Standard SVD with truncation threshold |
| cSVD deconvolution | Block-circulant SVD (delay-insensitive) |
| oSVD deconvolution | Oscillation-index regularized SVD |
| Tikhonov regularization | Tikhonov-regularized deconvolution |
| Convolution matrices | Toeplitz matrix (sSVD) and block-circulant matrix (cSVD, oSVD, Tikhonov) of the AIF |
| BSW leakage correction | Boxerman-Schmainda-Weisskoff T1/T2* leakage correction |
| White matter normalization | Normalize perfusion maps to contralateral white matter |
| Perfusion maps | rCBV, CBF, MTT, Tmax, TTP computation |

### ASL

| Feature | Description |
|---------|-------------|
| pCASL quantification | Pseudo-continuous ASL CBF estimation |
| PASL quantification | Pulsed ASL (FAIR, EPISTAR, PICORE) |
| CASL quantification | Continuous ASL |
| Multi-PLD fitting | ATT estimation from multiple post-labeling delays |
| M0 calibration | Absolute CBF quantification via M0 reference |

### IVIM

| Feature | Description |
|---------|-------------|
| Segmented fitting (`segmented`) | Initial estimates from two b-value segments, then a fit of all parameters to all b-values |
| Full fitting (`full`) | Least-squares fit of all parameters to all b-values |
| Bayesian fitting (`bayesian`) | Two-stage MAP fit with empirical priors. A Laplace approximation gives the uncertainty estimates |
| Signal models | Bi-exponential (`biexponential`) and simplified (`simplified`) |
| Physiological bounds | Enforced parameter bounds (D, D*, f) |

### AIF (Arterial Input Function)

| Feature | Description |
|---------|-------------|
| Parker AIF | Population model (Parker et al., 2006) |
| Georgiou AIF | Population model |
| Fritz-Hansen AIF | Population model |
| Weinmann AIF | Population model (Weinmann et al., 1984) |
| McGrath AIF | Preclinical population model |
| Automatic detection | Peak-based AIF detection from image data |
| Arterial delay | `shift_aif()` utility for delay fitting |

### Convolution/Deconvolution Core

| Feature | Description |
|---------|-------------|
| Exponential convolution | Recursive `expconv` using Flouri et al. (2016) formulation. The 2CXM and 2CUM models use it |
| FFT convolution | `convolve_aif`. The Tofts and Extended Tofts models use it |

### CLI

| Feature | Description |
|---------|-------------|
| YAML pipeline execution | Run any modality pipeline from a YAML config file via `osipy` |
| Config template generation | `--dump-defaults {dce\|dsc\|asl\|ivim}` prints commented YAML template |
| Config validation | `--validate` checks YAML against Pydantic models without running |
| Config wizard | `--help-me-pls` asks questions and writes a YAML config file |
| Output override | `-o DIR` overrides the output directory |
| Verbose logging | `-v` enables DEBUG-level logging |

## 8. Technology Stack

### Core Dependencies (Required)

| Package | Version | Purpose |
|---------|---------|---------|
| Python | >= 3.12 | Runtime |
| numpy | >= 2.0.0 | Array operations via xp abstraction |
| nibabel | >= 5.2.0 | NIfTI I/O |
| pydicom | >= 2.4.0 | DICOM I/O |
| matplotlib | >= 3.8.0 | Visualization |
| pydantic | >= 2.5.0 | YAML config validation |
| pyyaml | >= 6.0 | YAML parsing |

### Optional Dependencies

| Package | Version | Install Extra | Purpose |
|---------|---------|---------------|---------|
| cupy-cuda12x | >= 13.0.0 | `[gpu]` | GPU acceleration |

### Development Dependencies

| Package | Purpose |
|---------|---------|
| pytest >= 8.0 | Test runner |
| ruff | Linting (pycodestyle, pyflakes, isort, flake8-bugbear, pydocstyle NumPy convention) |
| ty | Type checking |
| mkdocs + mkdocstrings | Documentation build |
| mkdocs-material | Documentation theme |

### Banned Dependencies

| Package | Reason | Replacement |
|---------|--------|-------------|
| scipy | Not GPU-compatible via `xp` abstraction | `LevenbergMarquardtFitter` (`common/fitting/`), `xp.linalg.*`, `xp.trapezoid()`, `xp.interp()` |

## 9. Security & Configuration

### Configuration Management

- Backend selection: automatic detection with `is_gpu_available()`. `set_backend(GPUConfig(force_cpu=True))` selects the CPU
- GPU config: the `GPUConfig` dataclass, with the fields `force_cpu`, `default_batch_size`, `device_id`, `n_workers`, and `gpu_dtype`
- Pipeline config: one configuration for each modality (model selection, fitting method, parameter bounds, baseline frames)
- Logging: Python stdlib logging with configurable verbosity (DEBUG, INFO, WARNING, ERROR)

### Data Safety

- osipy does not change input data in place. All operations make new arrays
- Each parameter map has a quality mask. Invalid voxels contain NaN or 0
- BIDS export records the provenance of each map (model name, fitting method, literature reference, software version). It does not record the analysis options

### Deployment

- Pure Python package installable via pip: `pip install osipy` or `pip install osipy[gpu]`
- Build system: hatchling
- No network access required at runtime
- No authentication or secrets management needed
- Cross-platform: Linux, macOS, Windows

## 10. API Specification

### Public API Summary

```python
# GPU/CPU Backend
get_array_module(*arrays)        # Returns numpy or cupy
to_gpu(array) / to_numpy(array)  # Transfer between CPU/GPU
is_gpu_available() -> bool
get_backend() -> GPUConfig / set_backend(config: GPUConfig)

# I/O
load_nifti(path, modality=None, acquisition_params=None, sidecar_json=None, interactive=False) -> PerfusionDataset
load_bids(bids_dir, subject, modality=Modality.ASL, session=None, run=None, interactive=True) -> PerfusionDataset
discover_dicom(path, modality=None, recursive=True) -> list[SeriesInfo]
load_dicom_series(series, modality=None) -> PerfusionDataset
export_bids(parameter_maps, output_dir, subject_id, session_id=None, metadata=None) -> Path

# DCE-MRI
compute_t1_map(dataset=None, method="vfa", *, signal=None, flip_angles=None, tr=None, mask=None, ti_times=None) -> T1MappingResult
dce_signal_to_concentration(signal, t1_map, acquisition_params, method="spgr") -> ndarray
fit_model(model, concentration, aif, time, mask=None, fitter="lm", ..., fit_delay=False, initial_guess=None) -> DCEFitResult
DCE_MODELS.names() -> list[str]
DCE_MODELS.create(name_or_config) -> BasePerfusionModel

# DSC-MRI
signal_to_delta_r2(signal, te, baseline_frames=10, ...) -> ndarray
correct_leakage(delta_r2, aif, time, mask=None, method="bsw", reference_mask=None) -> LeakageCorrectionResult
compute_perfusion_maps(delta_r2, aif, time, mask=None, deconvolve=True, deconvolution="oSVD", density=1.04, hematocrit_ratio=0.73) -> DSCPerfusionMaps
DECONVOLUTION_METHODS.create(name_or_config).deconvolve(concentration, aif, time, mask=None) -> DeconvolutionResult

# ASL
quantify_cbf(delta_m, m0, acquisition, method="single_pld", mask=None) -> ASLQuantificationResult
apply_m0_calibration(asl_data, m0_image, method="single", mask=None) -> tuple[ndarray, ndarray]

# IVIM
fit_ivim(signal, b_values, mask=None, model="biexponential", fitting="segmented", progress_callback=None) -> IVIMFitResult

# Pipelines
run_analysis(data, modality, **kwargs) -> PipelineResult
DCEPipeline / DSCPipeline / ASLPipeline / IVIMPipeline
```

### CLI Command Reference

```
osipy [options] [config] [data_path]

Positional arguments:
  config                    Path to YAML config file
  data_path                 Path to input data directory or file

Options:
  -h, --help                Show the help message and exit
  --version                 Show version and exit
  --validate CONFIG         Validate a YAML config file and exit
  --dump-defaults MODALITY  Print default YAML template for modality (dce|dsc|asl|ivim)
  --help-me-pls             Interactive wizard to create a YAML config file
  --output DIR, -o DIR      Override output directory
  --verbose, -v             Enable DEBUG logging
```

### Core Data Entities

`PerfusionDataset` is the input container. It holds image data (3D/4D ndarray), affine matrix, modality enum, time points, modality-specific acquisition parameters, source provenance, and quality mask.

`ParameterMap` is the output container. It holds parameter values (3D ndarray), OSIPI-standard name/symbol/units, uncertainty estimates, quality mask with failure reasons, and model/fitting provenance.

`ArterialInputFunction` is the AIF container. It holds time/concentration arrays, type (measured/population/automatic), model parameters, and literature reference.

`FittingResult` holds the results for each voxel: fitted parameters, uncertainties, residuals, R², convergence status, and iteration count.

### Error Handling

```python
class OsipyError(Exception): ...              # Base
class DataValidationError(OsipyError): ...    # Invalid input shapes/types/registry lookups
class FittingError(OsipyError): ...           # Model fitting failures
class AIFError(OsipyError): ...               # AIF-related errors
class IOError(OsipyError): ...                # File I/O errors
```

Functions raise exceptions for structural errors. Individual voxel fitting failures are captured in quality masks, not raised as exceptions.

## 11. Success Criteria

### Accuracy

- SC-001 (met): DCE Ktrans values match OSIPI DRO reference within 5% relative error
- SC-002 (met): DSC rCBV values match reference implementations within 10% relative error
- SC-003 (met): ASL CBF matches OSIPI DRO values within published tolerance ranges
- SC-004 (met): IVIM parameters (D, D*, f) match synthetic ground truth within 15% relative error at clinical SNR

### Performance

- SC-005 (met): End-to-end DCE analysis completes in <10 min (CPU) or <1 min (GPU) for 64x64x40x80 voxel dataset
- SC-007 (met): Memory usage stays below 16GB for 128x128x30x60 voxel clinical datasets
- SC-010 (met): GPU fitting achieves at least 10x speedup over single-threaded CPU for >10,000 voxels

### Reproducibility

- SC-008 (met): Bit-for-bit reproducible results across Linux, macOS, and Windows
- SC-011 (met): GPU and CPU produce identical parameter values within floating-point tolerance (relative error < 1e-6)
- SC-012 (met): Library operates correctly on CPU when CuPy is not installed

### Usability

- SC-006 (met): 95% of first-time users can run a sample analysis from documentation alone
- SC-009 (met): All public functions include documented references to source literature

### Validation Tolerances

`DEFAULT_TOLERANCES` in `osipy/common/validation/comparison.py` holds the tolerance of each parameter. A voxel passes if its absolute error or its relative error is in the tolerance. The absolute tolerance is in the unit of the parameter map. The code identifies the DCE values as the values of the OSIPI DCE-DSC-MRI CodeCollection.

| Parameter | Key | Absolute Tolerance | Relative Tolerance |
|-----------|-----|-------------------|-------------------|
| Ktrans | `Ktrans` | 0.005 | 10% |
| ve | `ve` | 0.05 | 0% |
| vp | `vp` | 0.025 | 0% |
| kep | `kep` | 0.05 | 10% |
| Fp | `Fp` | 5.0 | 10% |
| PS | `PS` | 0.005 | 10% |
| Arterial delay | `delay` | 1.0 | 0% |
| CBV (DSC) | `CBV` | 1.0 | 10% |
| CBF (DSC) | `CBF` | 15.0 | 10% |
| MTT (DSC) | `MTT` | 0.5 | 15% |
| CBF (ASL) | `CBF_ASL` | 10.0 | 10% |
| ATT (ASL) | `ATT` | 200.0 | 15% |
| D (IVIM) | `D` | 0.2e-3 | 15% |
| D* (IVIM) | `D*` | 5.0e-3 | 20% |
| f (IVIM) | `f` | 0.02 | 15% |

## 12. Implementation Phases

### Phase 1: Core Infrastructure (Complete)

Goal: establish shared utilities, data containers, and I/O.

- Data containers (PerfusionDataset, ParameterMap, AcquisitionParams)
- NIfTI, DICOM, BIDS loading
- Custom exception hierarchy
- GPU/CPU backend abstraction (get_array_module)
- Population AIF models (Parker, Georgiou, Fritz-Hansen, Weinmann, McGrath)
- Automatic AIF detection
- Convolution core (FFT convolution, exponential convolution)

### Phase 2: Modality Implementations (Complete)

Goal: implement all four modality analysis pipelines.

- DCE: T1 mapping (VFA, Look-Locker), signal-to-concentration, 5 PK models (incl. 2CUM), arterial delay fitting
- DSC: Signal-to-deltaR2*, 3 SVD variants + Tikhonov, BSW leakage correction, perfusion maps, normalization
- ASL: pCASL/PASL/CASL quantification, multi-PLD, M0 calibration
- IVIM: Segmented, full, and Bayesian fitting
- End-to-end pipeline wrappers per modality
- BIDS derivative export

### Phase 3: XP Compliance & Optimization (In Progress)

Goal: get full GPU/CPU agnostic compliance and vectorize remaining sequential code.

- Done: DCE models (Tofts, Extended Tofts, Patlak) xp-compliant
- Done: DSC normalization, maps, leakage correction xp-compliant
- Done: ASL CBF/multi-PLD quantification xp-compliant
- Done: IVIM biexponential/Bayesian fitting xp-compliant
- Done: FFT convolution and custom vectorized LM optimizer
- Not done: Remaining direct NumPy calls on arrays: DCE `t1_mapping/vfa.py`, ASL `calibration/m0.py` (percentiles), common `fitting/bayesian.py` (result arrays)
- Done: DSC SVD deconvolution solves all voxels with batched matrix operations

Validation: all refactored files must pass GPU equivalence tests (relative error < 1e-6).

### Phase 4: Quality & Release Readiness (Planned)

Goal: testing completeness, CI/CD, and release preparation.

- Not done: Achieve 95% test coverage (100% for numerical algorithms)
- Done: GitHub Actions CI pipeline on push and pull request: pytest, and pre-commit with ruff and ty
- Not done: Coverage reporting integration
- Not done: MkDocs build verification in CI
- Not done: Optional GPU test runner
- Not done: Package publication to PyPI
- Not done: API freeze and versioning policy

## 13. Future Considerations

### Post-MVP Enhancements (P2)

- Model selection: AIC/BIC framework for automated DCE model comparison
- Hematocrit correction: Adjust AIF for hematocrit (~42% underestimation without)
- DSC clinical metrics: PSR (percent signal recovery), rCBV normalization
- DICOM 4D sorting: temporal sorting that tolerates missing metadata tags
- B1 map correction: Improve VFA T1 mapping accuracy

### Advanced Features (P3)

- Preprocessing integration: Motion correction, skull stripping, registration (via FSL/ANTs wrappers)
- Partial volume correction: For ASL and DSC
- Clustering AIF: Data-driven AIF selection
- Tri-exponential IVIM: For liver applications
- Kurtosis-IVIM: Non-Gaussian diffusion component

### Research Extensions (P4)

- Bayesian spatial priors: Spatially-regularized fitting
- Deep learning fitting: IVIM-NET and similar approaches (optional PyTorch dependency)
- Monte Carlo uncertainty: Full uncertainty propagation
- Spatial regularization: TV/MRF-based regularization of parameter maps
- SNR estimation: Automated signal quality assessment

## 14. Risks & Mitigations

### Risk 1: XP Compliance Gaps Block GPU Users

- Impact: high. GPU acceleration is a major feature.
- Likelihood: medium. Known gaps exist in several modules.
- Mitigation: the remaining xp gaps are documented with specific file locations. The CPU fallback keeps the functions available until the gaps are closed.

### Risk 2: OSIPI Validation Data Availability

- Impact: high. Validation against DROs is a core requirement.
- Likelihood: low. Synthetic DRO fixtures are already implemented in conftest.py.
- Mitigation: built-in synthetic DROs for all modalities. External OSIPI challenge data is skipped if it is not available. Consider bundling minimal DRO data with the package.

### Risk 3: Cross-Platform Reproducibility

- Impact: medium. Research reproducibility is a stated goal.
- Likelihood: medium. Floating-point behavior can vary across platforms.
- Mitigation: deterministic parallelism with fixed chunking. Bit-for-bit reproducibility tests in CI across Linux/macOS/Windows. Fixed random seeds for stochastic operations.

### Risk 4: Scope Creep into Preprocessing

- Impact: medium. Preprocessing is the most common user request.
- Likelihood: high. Users will expect motion correction, registration, etc.
- Mitigation: the documentation gives the scope: osipy does analysis, not preprocessing. The documentation refers users to FSL, ANTs, SPM and dcm2niix. Consider thin wrapper functions in a future `osipy[preproc]` extra.

### Risk 5: API Stability Before 1.0

- Impact: medium. Breaking changes frustrate early adopters.
- Likelihood: medium. The API is documented but not formally frozen.
- Mitigation: the tutorials and the reference docs document the current API. Phase 4 includes API freeze. Semantic versioning from 1.0 onward. Deprecation warnings for at least one minor version before removal.

## 15. Appendix

### Key Literature References

**DCE-MRI**:

- Tofts PS, Kermode AG (1991). Measurement of the blood-brain barrier permeability and leakage space using dynamic MR imaging. 1. Fundamental concepts. *Magn Reson Med*. 17(2):357-367.
- Tofts PS et al. (1999). Estimating kinetic parameters from dynamic contrast-enhanced T1-weighted MRI of a diffusable tracer: standardized quantities and symbols. *J Magn Reson Imaging*. 10(3):223-232.
- Parker GJM et al. (2006). Experimentally-derived functional form for a population-averaged high-temporal-resolution arterial input function for dynamic contrast-enhanced MRI. *Magn Reson Med*. 56(5):993-1000.
- Weinmann HJ, Laniado M, Mützel W (1984). Pharmacokinetics of GdDTPA/dimeglumine after intravenous injection into healthy volunteers. *Physiol Chem Phys Med NMR*. 16:167-172.

**DSC-MRI**:

- Ostergaard L et al. (1996). High resolution measurement of cerebral blood flow using intravascular tracer bolus passages. Part I: Mathematical approach and statistical analysis. *Magn Reson Med*. 36(5):715-725.
- Boxerman JL, Schmainda KM, Weisskoff RM (2006). Relative cerebral blood volume maps corrected for contrast agent extravasation significantly correlate with glioma tumor grade, whereas uncorrected maps do not. *AJNR Am J Neuroradiol*. 27(4):859-867.
- Wu O et al. (2003). Tracer arrival timing-insensitive technique for estimating flow in MR perfusion-weighted imaging using singular value decomposition with a block-circulant deconvolution matrix. *Magn Reson Med*. 50(1):164-174.

**ASL**:

- Buxton RB et al. (1998). A general kinetic model for quantitative perfusion imaging with arterial spin labeling. *Magn Reson Med*. 40(3):383-396.
- Alsop DC et al. (2015). Recommended implementation of arterial spin-labeled perfusion MRI for clinical applications: a consensus of the ISMRM Perfusion Study Group and the European Consortium for ASL in Dementia. *Magn Reson Med*. 73(1):102-116.

**IVIM**:

- Le Bihan D et al. (1988). Separation of diffusion and perfusion in intravoxel incoherent motion MR imaging. *Radiology*. 168(2):497-505.
- Federau C (2017). Intravoxel incoherent motion MRI as a means to measure in vivo perfusion: a review of the evidence. *NMR Biomed*. 30(11):e3780.

**Convolution**:

- Flouri D, Lesnic D, Sourbron SP (2016). Fitting the two-compartment model in DCE-MRI by linear inversion. *Magn Reson Med*. 76(3):998-1006.
- Sourbron & Buckley (2013). Classic models for dynamic contrast-enhanced MRI. *NMR Biomed*. 26(8):1004-1027.

### Key Conventions

| Convention | Details |
|------------|---------|
| Time units | Seconds in public API, minutes internally for DCE models |
| Quality masks | Always check. Invalid voxels contain NaN/0 |
| R² | `r_squared_map` holds R² for each voxel. The quality mask does not apply an R² limit. A usual limit for reliable voxels is 0.5 |
| Error handling | Custom exceptions from `osipy.common.exceptions` |
| Naming | OSIPI CAPLEX (Ktrans, ve, vp, CBF, CBV, MTT, D, D*, f) |
| Docstrings | NumPy-style with OSIPI codes where applicable |
| Type hints | Python 3.12+ style with NDArray from numpy.typing |
| xp pattern | `xp = get_array_module(data, aif)` as first line of all numerical functions |