# Architecture Overview

This page explains the layers of osipy, and which modality uses which part of the common layer.
It also shows the default data flow of each pipeline, and the registries where you add a method.

## System Architecture

```mermaid
graph TD
    UI["<b>Public API</b><br/>fit_model(), quantify_cbf(), run_analysis()"]
    PL["<b>Pipeline Layer</b><br/>DCEPipeline · DSCPipeline · ASLPipeline · IVIMPipeline"]

    DCE["<b>DCE</b><br/>T1 Mapping · Signal-to-Conc<br/>PK Models · Fitting"]
    DSC["<b>DSC</b><br/>Signal-to-DR2 · SVD Deconv<br/>Leakage · Perfusion Maps"]
    ASL["<b>ASL</b><br/>M0 Calibration<br/>CBF Quantification"]
    IVIM["<b>IVIM</b><br/>Bi-exponential<br/>Segmented / Bayesian"]

    FIT["Fitting<br/>(LM Optimizer)"]
    AIF["AIF<br/>(Population, Detection)"]
    CONV["Convolution<br/>(Exp, FFT)"]
    MOD["Base Models"]

    IO["I/O<br/>(NIfTI, DICOM, BIDS)"]
    VAL["Validation<br/>(DRO)"]
    VIZ["Visualization<br/>(matplotlib)"]

    INFRA["ParameterMap · Exceptions · Types · Dataset"]
    BE["<b>Backend Layer</b><br/>xp = get_array_module() &rarr; numpy / cupy"]

    UI --> PL
    PL --> DCE & DSC & ASL & IVIM
    PL -.-> IO & VAL & VIZ

    DCE & DSC & ASL & IVIM --> FIT
    DCE --> AIF
    DCE --> CONV
    DCE & DSC & ASL & IVIM --> MOD

    DCE & DSC & ASL & IVIM --> INFRA
    INFRA --> BE
    FIT & AIF & CONV & MOD --> BE
    IO --> BE

    subgraph Modality Modules
        DCE
        DSC
        ASL
        IVIM
    end
    subgraph "Common Layer (Core)"
        FIT
        AIF
        CONV
        MOD
    end
    subgraph "Common Layer (Shared Infrastructure)"
        IO
        VAL
        VIZ
        INFRA
    end
```

Not every modality depends on every common submodule. The diagram shows the dependency edges:

- All four modalities use the shared Fitting engine (`LevenbergMarquardtFitter`) via the `FittableModel` protocol, plus Backend (array module), ParameterMap, Exceptions, and Types. Each modality wraps its signal model in a binding adapter (`BoundDCEModel`, `BoundIVIMModel`, `BoundASLModel`, `BoundDSCModel`, `BoundGammaVariateModel`) that fixes independent variables so the fitter only sees free parameters.
- All four modalities share the `BaseSignalModel` base class from common/models (`BasePerfusionModel` for DCE, `IVIMModel` for IVIM, `BuxtonMultiPLDModel` for ASL, `DSCConvolutionModel` for DSC).
- Only DCE uses the AIF utilities (population AIFs and automatic detection) and the Convolution functions (recursive exponential and FFT). DSC takes the AIF as an array from the caller.
- The pipelines and end users use I/O, Validation, and Visualization. The modality modules do not use them directly.

## Module Structure

### Overview

```text
osipy/
├── __init__.py           # Public API exports
├── _version.py           # Version management
│
├── common/               # Shared infrastructure
│   ├── backend/          # Array module abstraction (CPU/GPU)
│   ├── aif/              # Arterial input functions (DCE)
│   ├── config/           # MethodConfig base class
│   ├── convolution/      # AIF convolution methods (DCE)
│   ├── fitting/          # Model fitting algorithms (all modalities)
│   ├── io/               # File I/O (NIfTI, DICOM, BIDS)
│   ├── models/           # Base model classes + FittableModel protocol
│   ├── validation/       # DRO comparison
│   ├── visualization/    # Plotting utilities
│   ├── checks.py         # Shared checks for option values
│   ├── dataset.py        # PerfusionDataset container
│   ├── exceptions.py     # Custom exception hierarchy
│   ├── parameter_map.py  # ParameterMap container
│   ├── registry.py       # Registry class for the components
│   ├── registry_choice.py  # Config field that selects a component
│   └── types.py          # Enums and acquisition parameter classes
│
├── dce/                  # DCE-MRI analysis
│   ├── t1_mapping/       # T1 estimation methods
│   ├── concentration/    # Signal → concentration
│   ├── models/           # PK models (Tofts, etc.)
│   └── fitting.py        # fit_model() entry point
│
├── dsc/                  # DSC-MRI analysis
│   ├── concentration/    # Signal → ΔR2*
│   ├── deconvolution/    # Deconvolution methods + signal model
│   ├── leakage/          # Leakage correction methods (BSW, none)
│   ├── parameters/       # CBV, CBF, MTT
│   └── normalization/    # Normalization to a reference region
│
├── asl/                  # ASL analysis
│   ├── differencing/     # Control-label difference methods
│   ├── calibration/      # M0 calibration
│   ├── quantification/   # CBF calculation
│   └── acquisition.py    # Check of the acquisition parameters
│
├── ivim/                 # IVIM analysis
│   ├── models/           # Bi-exponential model
│   └── fitting/          # Segmented/full fitting
│
├── pipeline/             # End-to-end workflows
│   ├── runner.py         # Unified entry point
│   └── *_pipeline.py     # Modality-specific pipelines
│
└── cli/                  # Command-line interface
    ├── main.py           # argparse CLI (osipy)
    ├── config.py         # Pydantic v2 config models
    ├── runner.py         # Pipeline orchestration from config
    └── wizard.py         # Interactive configuration wizard
```

The signatures, parameters and defaults of each module are in the [API reference](../reference/index.md), which is generated from the docstrings. This page gives only the role of each layer.

### Backend Layer

The backend layer selects the array library. `get_array_module()` returns NumPy or CuPy for the arrays that it gets, `to_numpy()` and `to_gpu()` move an array between the two, and `is_gpu_available()` reports GPU support.
See [The xp Abstraction Pattern](xp-abstraction.md) for the selection rule, and the reference page of [`array_module`](../reference/common/backend/array_module.md) for the functions.

### Common Layer

#### I/O (`common/io/`)

The pipelines and end users use this module to load and export data. The modality modules do not import I/O directly. They operate on in-memory arrays.

`load_nifti()` loads a NIfTI file into a `PerfusionDataset` and reads the adjacent BIDS sidecar. For DICOM, `discover_dicom()` first lists the series of a directory, and `load_dicom_series()` then loads one series. `export_bids()` writes the parameter maps as BIDS derivatives.
Reference: [`nifti`](../reference/common/io/nifti.md), [`discovery`](../reference/common/io/discovery.md), [`bids`](../reference/common/io/bids.md).

#### Fitting (`common/fitting/`)

The shared `LevenbergMarquardtFitter` is a generic, GPU-accelerated non-linear optimizer used by all four modalities. It works with any model implementing the `FittableModel` protocol (`predict_array_batch()`, `get_bounds()`, `parameters`). Each modality wraps its signal model in a binding adapter that fixes independent variables (time+AIF for DCE, b-values for IVIM, PLDs for ASL, time for DSC gamma-variate), so the fitter only sees free parameters.

A fitter implements `fit_batch()` for a batch of voxels. `BaseFitter.fit_image()` does the work that is the same for each fitter: the mask, the chunks, the GPU transfer and the `ParameterMap` output.
Reference: [`base`](../reference/common/fitting/base.md), [`least_squares`](../reference/common/fitting/least_squares.md), [`bayesian`](../reference/common/fitting/bayesian.md).

The `FittableModel` protocol and `BaseBoundModel` base class ([`common/models/fittable`](../reference/common/models/fittable.md)) handle the binding pattern. `BaseBoundModel` provides shared fixed-parameter logic: any parameter can be pinned to a constant value, which removes it from the optimization. The [class hierarchy](#class-hierarchy) lists the binding adapter of each modality.

#### AIF (`common/aif/`)

DCE uses this module to select and detect the arterial input function.

The module has three registries in `osipy/common/aif/registry.py`: `POPULATION_AIFS` (population AIF models), `AIF_DETECTORS` (automatic detectors) and `AIF_SOURCES` (the ways a pipeline gets its AIF: `population`, `detected`, `provided`). The `population` source has a nested population AIF model. The `detected` source has a nested detector. An AIF that the caller passes to the pipeline has precedence over each source.

`detect_aif()` runs a detector on a dataset, and `shift_aif()` shifts an AIF by a delay in seconds for the delay fit.
Reference: [`population`](../reference/common/aif/population.md), [`detection`](../reference/common/aif/detection.md), [`sources`](../reference/common/aif/sources.md), [`delay`](../reference/common/aif/delay.md).

#### Convolution (`common/convolution/`)

The DCE pharmacokinetic models use this module to convolve the AIF with tissue response functions.

`convolve_aif()` convolves the AIF with a model kernel, and `expconv()` is the recursive convolution with an exponential function for the compartment models.
Reference: [`fft`](../reference/common/convolution/fft.md), [`expconv`](../reference/common/convolution/expconv.md).

### Modality Modules

#### DCE Module

The steps are `compute_t1_map()` (T1 mapping), `signal_to_concentration()` (signal conversion) and `fit_model()` (pharmacokinetic fit). Each step selects its method from a registry: `T1_METHODS`, `CONCENTRATION_MODELS` and `DCE_MODELS`.
Reference: [`t1_mapping/vfa`](../reference/dce/t1_mapping/vfa.md), [`t1_mapping/look_locker`](../reference/dce/t1_mapping/look_locker.md), [`concentration/signal_to_conc`](../reference/dce/concentration/signal_to_conc.md), [`fitting`](../reference/dce/fitting.md), [`models/base`](../reference/dce/models/base.md).

#### DSC Module

DSC deconvolution has one implementation path. `DSCConvolutionModel(BaseSignalModel)` defines the forward model C(t) = CBF * AIF ⊛ R(t). `BoundDSCModel(BaseBoundModel)` fixes the AIF and the time points, and pre-computes the SVD of the AIF convolution matrix. Each deconvolution method (`SSVDFitter`, `CSVDFitter`, `OSVDFitter`, `TikhonovFitter`) inherits `BaseDeconvolver`, which inherits `BaseFitter`, and is registered in the `DECONVOLUTION_METHODS` registry. A method implements `solve_residue()`. The base class gives the two entry points: `fit_image()` returns the CBF, MTT and `delay` (symbol Ta) parameter maps through the shared fitting infrastructure, and `deconvolve()` also returns the residue function.

Gamma-variate fitting for recirculation removal uses the shared `LevenbergMarquardtFitter` via `BoundGammaVariateModel`. The `LEAKAGE_METHODS` registry holds the BSW correction and the pass-through method `none`. The `NORMALIZATION_METHODS` registry holds the methods that reduce a reference region to one value (`mean`, `median`, `robust_mean`).

The public functions are `signal_to_delta_r2()`, `correct_leakage()`, `compute_perfusion_maps()` and `normalize_to_white_matter()`.
Reference: [`concentration/signal_to_conc`](../reference/dsc/concentration/signal_to_conc.md), [`leakage/correction`](../reference/dsc/leakage/correction.md), [`deconvolution/base`](../reference/dsc/deconvolution/base.md), [`parameters/maps`](../reference/dsc/parameters/maps.md), [`normalization/white_matter`](../reference/dsc/normalization/white_matter.md).

### Pipeline Layer

The pipeline classes (`DCEPipeline`, `DSCPipeline`, `ASLPipeline`, `IVIMPipeline`) run the steps of one modality in order. Each class has a config dataclass that holds the selection of each component.
`run_analysis()` is the common entry point. It makes the pipeline config of the modality from its keyword arguments, runs the pipeline, and returns a `PipelineResult`.
Reference: [`runner`](../reference/pipeline/runner.md), [`dce_pipeline`](../reference/pipeline/dce_pipeline.md), [`dsc_pipeline`](../reference/pipeline/dsc_pipeline.md), [`asl_pipeline`](../reference/pipeline/asl_pipeline.md), [`ivim_pipeline`](../reference/pipeline/ivim_pipeline.md).

## Data Flow

Each diagram shows the default path of a pipeline. The [how-to guides](../how-to/index.md) give the other options (AIF sources, fitting methods).

### DCE-MRI

```mermaid
graph LR
    VFA["VFA Images"] --> T1["compute_t1_map()"]
    T1 --> STC["signal_to_concentration()"]
    DCE["DCE Signal"] --> STC
    STC --> FIT["fit_model('extended_tofts')"]
    AIF["ParkerAIF"] --> FIT
    FIT --> PM["Ktrans · ve · vp"]
```

### DSC-MRI

```mermaid
graph LR
    DSC["DSC Signal"] --> S2R["signal_to_delta_r2()"]
    S2R --> LC["correct_leakage()"]
    LC --> PERF["compute_perfusion_maps()<br/>oSVD deconvolution"]
    AIF["AIF"] --> PERF
    PERF --> PM["CBV · CBF · MTT · Tmax"]
```

### ASL

```mermaid
graph LR
    CL["Control / Label"] --> DIFF["compute_control_label_difference()<br/>pairwise"]
    DIFF --> Q
    M0["M0 Image"] --> CAL["M0 correction<br/>correct_m0()"]
    ACQ["ASLAcquisitionParams"] --> Q
    CAL --> Q["quantify_cbf()<br/>single_pld or multi_pld"]
    Q --> PM["CBF"]
```

The ASL pipeline applies only the T1 recovery correction and the T2* correction of the selected M0 calibration method to the M0 image (`correct_m0()`). It does not call `calibrate()`.

### IVIM

```mermaid
graph LR
    DWI["DWI Signal"] --> FIT["fit_ivim()<br/>segmented"]
    BV["b-values"] --> FIT
    FIT --> PM["D · D* · f"]
```

### Key Data Structures

`PerfusionDataset` is the container for the input data: the image array, the affine, the time points, the modality and the acquisition parameters.
`ParameterMap` is the container for one output map: the values, the name, the symbol and the units of the quantity, the quality mask, and the model and the fitting method that made it.
The fields of the two classes are in the reference pages of [`dataset`](../reference/common/dataset.md) and [`parameter_map`](../reference/common/parameter_map.md).

## Class Hierarchy

All registered components inherit from `BaseComponent(ABC)`, which requires the `name` and `reference` attributes. The full hierarchy:

```text
BaseComponent (osipy.common.models.base) — name + reference
├── BaseSignalModel — + parameters, parameter_units, get_bounds()
│   ├── BasePerfusionModel[P] (dce/models/base) — DCE pharmacokinetic models
│   │   ├── ToftsModel, ExtendedToftsModel, PatlakModel
│   │   ├── TwoCompartmentModel (2CXM)
│   │   └── TwoCompartmentUptakeModel (2CUM)
│   ├── IVIMModel (ivim/models/base) — IVIM signal models
│   │   ├── IVIMBiexponentialModel
│   │   └── IVIMSimplifiedModel
│   ├── BuxtonMultiPLDModel (asl/quantification/multi_pld) — ASL kinetic model
│   └── DSCConvolutionModel (dsc/deconvolution/signal_model) — DSC forward model
├── BaseFitter (common/fitting/base) — + fit_batch(), fit_image()
│   ├── LevenbergMarquardtFitter — iterative parametric (all modalities)
│   ├── BayesianFitter — MAP estimation
│   └── BaseDeconvolver (dsc/deconvolution/base) — + solve_residue(), deconvolve()
│       ├── SSVDFitter — standard SVD truncation
│       ├── CSVDFitter — circular SVD truncation
│       ├── OSVDFitter — oscillation-index SVD
│       └── TikhonovFitter — Tikhonov regularization
├── BaseT1Method (dce/t1_mapping/base) — DCE T1 mapping
│   ├── VFAT1Mapping, LookLockerT1Mapping
├── BaseConcentrationModel (dce/concentration/base) — DCE signal to concentration
│   ├── SPGRConcentrationModel, LinearConcentrationModel
├── BaseLeakageCorrector — DSC leakage correction
│   ├── BSWCorrector — Boxerman-Schmainda-Weisskoff
│   └── NoLeakageCorrection — pass-through
├── BaseNormalizer — DSC normalization to a reference region
│   ├── MeanNormalizer, MedianNormalizer, RobustMeanNormalizer
├── BaseM0Calibration — ASL M0 calibration
│   ├── SingleM0Calibration, VoxelwiseM0Calibration, ReferenceRegionM0Calibration
├── BaseDifferenceMethod — ASL control-label difference
│   ├── PairwiseDifference, SurroundDifference, MeanDifference
├── BaseQuantificationMethod — ASL CBF quantification
│   ├── SinglePLDQuantification (equation per labeling type of the acquisition)
│   └── MultiPLDQuantification (Buxton fit, CBF and ATT)
├── BaseIVIMFittingMethod (ivim/fitting/base) — IVIM fitting methods
│   ├── SegmentedIVIMFitting, FullIVIMFitting, BayesianIVIMFitting
├── BaseAIFSource (common/aif/base_source) — the way a pipeline gets its AIF
│   ├── PopulationAIFSource, DetectedAIFSource, ProvidedAIFSource
├── BaseAIFDetector — AIF detection from image data
│   └── MultiCriteriaAIFDetector
└── BaseAIF — population AIF models
    ├── ParkerAIF, GeorgiouAIF, FritzHansenAIF, WeinmannAIF, McGrathAIF

FittableModel protocol (common/models/fittable)
└── BaseBoundModel — shared fixed-param logic
    ├── BoundDCEModel (dce/models/binding) — fixes time + AIF
    ├── BoundSPGRModel (dce/t1_mapping/binding) — fixes flip angles + TR (VFA T1 mapping)
    ├── BoundLookLockerModel (dce/t1_mapping/binding) — fixes inversion times (Look-Locker T1 mapping)
    ├── BoundIVIMModel (ivim/models/binding) — fixes b-values, analytical Jacobian
    ├── BoundASLModel (asl/quantification/binding) — fixes PLDs + labeling params
    ├── BoundDSCModel (dsc/deconvolution/signal_model) — fixes AIF + time, pre-computes SVD
    └── BoundGammaVariateModel (dsc/concentration/gamma_model) — fixes time
```

## Extension Points

All extension points use the registry pattern: one file, one decorator. There are 15 registries:

| Component type | Registry | Import from | Package of the components |
|----------------|----------|-------------|---------------------------|
| DCE PK model | `DCE_MODELS` | `osipy.dce` | `osipy/dce/models/` |
| T1 mapping method | `T1_METHODS` | `osipy.dce` | `osipy/dce/t1_mapping/` |
| Concentration model | `CONCENTRATION_MODELS` | `osipy.dce` | `osipy/dce/concentration/` |
| DSC deconvolution method | `DECONVOLUTION_METHODS` | `osipy.dsc` | `osipy/dsc/deconvolution/` |
| DSC leakage correction method | `LEAKAGE_METHODS` | `osipy.dsc` | `osipy/dsc/leakage/` |
| DSC normalization method | `NORMALIZATION_METHODS` | `osipy.dsc` | `osipy/dsc/normalization/` |
| ASL quantification method | `QUANTIFICATION_METHODS` | `osipy.asl` | `osipy/asl/quantification/` |
| ASL difference method | `DIFFERENCE_METHODS` | `osipy.asl` | `osipy/asl/differencing/` |
| M0 calibration method | `M0_CALIBRATIONS` | `osipy.asl` | `osipy/asl/calibration/` |
| IVIM signal model | `IVIM_MODELS` | `osipy.ivim` | `osipy/ivim/models/` |
| IVIM fitting method | `IVIM_FITTING_METHODS` | `osipy.ivim` | `osipy/ivim/fitting/` |
| Population AIF | `POPULATION_AIFS` | `osipy.common.aif` | `osipy/common/aif/` |
| AIF detector | `AIF_DETECTORS` | `osipy.common.aif` | `osipy/common/aif/` |
| AIF source | `AIF_SOURCES` | `osipy.common.aif` | `osipy/common/aif/` |
| Fitter | `FITTERS` | `osipy.common.fitting` | `osipy/common/fitting/` |

Each registry has the same operations:

| Operation | Use |
|-----------|-----|
| `@REGISTRY.register("name", config=XConfig)` | Add a component. Omit `config` for a component without options. |
| `REGISTRY.names()` | List the registered names. |
| `REGISTRY.create(name_or_config)` | Make the component. |
| `REGISTRY.to_config(name_or_config)` | Get the config instance of a selection. |
| `REGISTRY.choice(default=...)` | Declare a config field that selects a component. |

Each registry is an instance of the generic `Registry` class ([`common/registry`](../reference/common/registry.md)). `Registry` stores each class together with its config model, checks that the config fields agree with the constructor parameters, and makes a component from a name or a config with `create()`. A registry raises `DataValidationError` for an unknown name and logs a warning when a name is registered a second time.

Each selectable component also declares a pydantic `MethodConfig`, so the CLI
config, interactive wizard, and `--dump-defaults` templates are generated
from `registry × schema`. See
[Registry-Driven Configuration](configuration.md) for how a decorator
and a config model make a component a validated option of the CLI config.

To add a component, read [Rules for every component](../contributing.md#rules-for-every-component) and the how-to page of the component type:

- [How to add a DCE component](../how-to/add-pharmacokinetic-model.md) (also the population AIF, the AIF detector and the AIF source)
- [How to add a DSC component](../how-to/add-dsc-component.md)
- [How to add an ASL component](../how-to/add-asl-quantification-model.md)
- [How to add an IVIM component](../how-to/add-ivim-component.md)
- [How to add a fitter](../how-to/add-fitter.md)

## Testing Architecture

```text
tests/unit/<area>/     # Unit tests, one directory for each package (asl, cli, common, dce, docs, dsc, ivim)
tests/integration/     # Pipeline, CLI, reproducibility, GPU equivalence
tests/regression/      # Golden-output comparison with a captured baseline
tests/fixtures/        # OSIPI DRO and CodeCollection reference data
tests/conftest.py      # Shared fixtures and synthetic data helpers
```

The tests that a new component needs are in [Tests for a component](../contributing.md#tests-for-a-component).

## Performance Considerations

`BaseFitter.fit_image()` fits the voxels in chunks, which limits the memory that one step of the fit uses. The attribute `chunk_size` of the fitter gives the number of voxels in one chunk.
See [How to Enable GPU Acceleration](../how-to/enable-gpu-acceleration.md) for the GPU setup and the GPU memory.

## Dependencies

The dependencies are declared in `pyproject.toml`.
The extra `gpu` has CuPy for GPU acceleration. The extra `dev` has the tools for tests, lint and type checks (pytest, pytest-cov, ruff, ty, pre-commit). The extra `docs` has MkDocs and its plugins.

## See Also

- [The xp Abstraction Pattern](xp-abstraction.md)
- [OSIPI Standards](osipi-standards.md)
- [Contributing Guide](../contributing.md)
