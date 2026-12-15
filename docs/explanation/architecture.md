# Architecture Overview

High-level overview of osipy's architecture, design principles, and code organization.

## Design Philosophy

osipy is built on four core principles:

1. **GPU/CPU Agnostic**: All numerical code works on both
2. **OSIPI Compliant**: Standard parameter names and validation
3. **Modular Design**: Independent, composable components
4. **Extensible**: Supports adding new methods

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
    CONV["Convolution<br/>(Piecewise, Exp, FFT)"]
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
    DCE & DSC --> AIF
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

Not every modality depends on every common submodule. The diagram above shows the actual dependency edges:

- **All four modalities** use the shared Fitting engine (`LevenbergMarquardtFitter`) via the `FittableModel` protocol, plus Backend (array module), ParameterMap, Exceptions, and Types. Each modality wraps its signal model in a binding adapter (`BoundDCEModel`, `BoundIVIMModel`, `BoundASLModel`, `BoundDSCModel`, `BoundGammaVariateModel`) that fixes independent variables so the fitter only sees free parameters.
- **All four modalities** share the `BaseSignalModel` base class from common/models (`BasePerfusionModel` for DCE, `IVIMModel` for IVIM, `BuxtonMultiPLDModel` for ASL, `DSCConvolutionModel` for DSC).
- **DCE and DSC** use AIF utilities (population AIFs and automatic detection). DCE additionally uses Convolution functions (piecewise-linear, exponential, FFT).
- **I/O, Validation, and Visualization** are used at the pipeline level and by end users, not by the modality internals directly.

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
│   ├── convolution/      # AIF convolution methods (DCE)
│   ├── fitting/          # Model fitting algorithms (all modalities)
│   ├── io/               # File I/O (NIfTI, DICOM, BIDS)
│   ├── models/           # Base model classes + FittableModel protocol
│   ├── validation/       # DRO comparison
│   ├── visualization/    # Plotting utilities
│   ├── dataset.py        # PerfusionDataset container
│   ├── parameter_map.py  # ParameterMap container
│   ├── types.py          # Enums and type definitions
│   ├── exceptions.py     # Custom exception hierarchy
│   └── logging.py        # Logging configuration
│
├── dce/                  # DCE-MRI analysis
│   ├── t1_mapping/       # T1 estimation methods
│   ├── concentration/    # Signal → concentration
│   └── models/           # PK models (Tofts, etc.)
│
├── dsc/                  # DSC-MRI analysis
│   ├── concentration/    # Signal → ΔR2*
│   ├── deconvolution/    # Deconvolution methods + signal model
│   ├── leakage/          # Leakage correction methods (BSW, none)
│   ├── parameters/       # CBV, CBF, MTT
│   └── normalization/    # Normalization to a reference region
│
├── asl/                  # ASL analysis
│   ├── calibration/      # M0 calibration
│   └── quantification/   # CBF calculation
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

### Backend Layer

The backend layer provides GPU/CPU abstraction:

!!! example "Backend layer implementation"

    ```python
    # osipy/common/backend/array_module.py

    def get_array_module(*arrays):
        """Return numpy or cupy based on input arrays."""
        for arr in arrays:
            if hasattr(arr, '__cuda_array_interface__'):
                import cupy
                return cupy
        return numpy
    ```

**Key exports**:

- `get_array_module()` - Returns appropriate array library
- `to_numpy()` - Convert to numpy (for I/O)
- `to_gpu()` - Convert to cupy (for acceleration)
- `is_gpu_available()` - Check GPU support

### Common Layer

Shared infrastructure with varying usage across modalities. Backend, ParameterMap, Exceptions, Base Models, and Fitting are used by all four modalities. AIF is used by DCE and DSC. Convolution is specific to DCE:

#### I/O (`common/io/`)

Used at the pipeline level and by end users for data loading and export. The modality modules themselves do not import I/O directly — they operate on in-memory arrays.

!!! example "I/O function signatures"

    ```python
    # NIfTI loading (auto-reads adjacent BIDS sidecar)
    def load_nifti(path, modality=None, acquisition_params=None,
                   sidecar_json=None, interactive=False):
        """Load NIfTI file into PerfusionDataset."""

    # DICOM — observe first, then load
    def discover_dicom(path) -> list[SeriesInfo]:
        """Walk a directory, group files by SeriesInstanceUID,
        and annotate each series with a best-effort role_hint
        (dynamic, dynamic_frame, vfa, t1_look_locker, unknown)."""

    def load_dicom_series(series, modality=None) -> PerfusionDataset:
        """Load one SeriesInfo (3D/4D) or a list of per-timepoint
        frames (stacked into 4D) into a PerfusionDataset."""

    # BIDS export
    def export_bids(output_dir, subject, parameters, ...):
        """Export results in BIDS derivatives format."""
    ```

#### Fitting (`common/fitting/`)

The shared `LevenbergMarquardtFitter` is a generic, GPU-accelerated non-linear optimizer used by all four modalities. It works with any model implementing the `FittableModel` protocol (`predict_array_batch()`, `get_bounds()`, `parameters`). Each modality wraps its signal model in a binding adapter that fixes independent variables (time+AIF for DCE, b-values for IVIM, PLDs for ASL, time for DSC gamma-variate), so the fitter only sees free parameters.

!!! example "Levenberg-Marquardt fitter interface"

    ```python
    # Levenberg-Marquardt optimizer (registered as "lm")
    class LevenbergMarquardtFitter(BaseFitter):
        """GPU-accelerated optimizer for per-voxel fitting."""

        def fit_batch(self, model, observed_batch, ...):
            """Fit model to a batch of voxels."""

        def fit_image(self, model, data_4d, mask=None, ...):
            """Fit model to all voxels (handles chunking, GPU)."""
    ```

The `FittableModel` protocol and `BaseBoundModel` base class (`common/models/fittable.py`) handle the binding pattern. `BaseBoundModel` provides shared fixed-parameter logic — any parameter can be pinned to a constant value, removing it from the optimization.

Binding adapters per modality:

| Adapter | Module | Fixes |
|---------|--------|-------|
| `BoundDCEModel` | `dce/models/binding.py` | time, AIF |
| `BoundIVIMModel` | `ivim/models/binding.py` | b-values (+ analytical Jacobian) |
| `BoundASLModel` | `asl/quantification/binding.py` | PLDs, labeling params |
| `BoundGammaVariateModel` | `dsc/concentration/gamma_model.py` | time |
| `BoundDSCModel` | `dsc/deconvolution/signal_model.py` | AIF, time (pre-computes SVD) |

#### AIF (`common/aif/`)

Used by DCE for arterial input function selection and detection. Not used by DSC, ASL, or IVIM.

The module has three registries in `osipy/common/aif/registry.py`: `POPULATION_AIFS` (population AIF models), `AIF_DETECTORS` (automatic detectors) and `AIF_SOURCES` (the ways a pipeline gets its AIF: `population`, `detected`, `provided`). The `population` source has a nested population AIF model. The `detected` source has a nested detector. An AIF that the caller passes to the pipeline has precedence over each source.

!!! example "Population AIF classes and automatic detection"

    ```python
    # Population AIFs (all extend BaseAIF)
    class ParkerAIF(BaseAIF): ...
    class GeorgiouAIF(BaseAIF): ...
    class FritzHansenAIF(BaseAIF): ...
    class WeinmannAIF(BaseAIF): ...
    class McGrathAIF(BaseAIF): ...  # Preclinical

    # Automatic detection
    def detect_aif(dataset, detector="multi_criteria", roi_mask=None):
        """Automatically detect AIF from data."""

    # Arterial delay
    def shift_aif(aif, time, delay):
        """Shift AIF by a delay (seconds) for delay fitting."""
    ```

#### Convolution (`common/convolution/`)

Used by DCE pharmacokinetic models for convolving the AIF with tissue response functions. Not used by DSC, ASL, or IVIM.

!!! example "Convolution functions"

    ```python
    # Discrete AIF convolution with a tissue residue/response function
    def convolve_aif(aif, residue, dt):
        """Convolve the AIF with a model kernel."""

    # Recursive exponential convolution (Flouri et al. 2016)
    def expconv(time_constant, time, input_function):
        """Fast exponential convolution for compartment models."""
    ```

### Modality Modules

All four modalities use the shared `LevenbergMarquardtFitter` via binding adapters, plus the Backend abstraction, ParameterMap output, and exception types. DCE and DSC additionally use AIF from common. DCE additionally uses Convolution from common.

#### DCE Module

The most coupled modality — uses shared Fitting (LM optimizer), AIF (population models and detection), and Convolution (`convolve_aif`, `expconv`) from common.

!!! example "DCE module key functions and classes"

    ```python
    # osipy/dce/

    # T1 mapping
    def compute_t1_map(dataset, method="vfa"):
        """Compute T1 map from VFA or Look-Locker data."""

    # Signal conversion
    def signal_to_concentration(signal, t1_map, acquisition_params, t1_blood=1440.0, method="spgr"):
        """Convert DCE signal to Gd concentration."""

    # Models
    class ToftsModel(BasePerfusionModel):
        """Standard Tofts pharmacokinetic model."""

    class ExtendedToftsModel(BasePerfusionModel):
        """Extended Tofts with plasma term."""

    # Fitting
    def fit_model(model_name, concentration, aif, time):
        """Fit a pharmacokinetic model to concentration data."""
    ```

#### DSC Module

DSC deconvolution has one implementation path. `DSCConvolutionModel(BaseSignalModel)` defines the forward model C(t) = CBF * AIF ⊛ R(t). `BoundDSCModel(BaseBoundModel)` fixes the AIF and the time points, and pre-computes the SVD of the AIF convolution matrix. Each deconvolution method (`SSVDFitter`, `CSVDFitter`, `OSVDFitter`, `TikhonovFitter`) inherits `BaseDeconvolver`, which inherits `BaseFitter`, and is registered in the `DECONVOLUTION_METHODS` registry. A method implements `solve_residue()`. The base class gives the two entry points: `fit_image()` returns the CBF, MTT and `delay` (symbol Ta) parameter maps through the shared fitting infrastructure, and `deconvolve()` also returns the residue function.

Gamma-variate fitting for recirculation removal uses the shared `LevenbergMarquardtFitter` via `BoundGammaVariateModel`. The `LEAKAGE_METHODS` registry holds the BSW correction and the pass-through method `none`. The `NORMALIZATION_METHODS` registry holds the methods that reduce a reference region to one value (`mean`, `median`, `robust_mean`).

!!! example "DSC module key functions"

    ```python
    # osipy/dsc/

    # Signal conversion
    def signal_to_delta_r2(signal, te, baseline_end):
        """Convert DSC signal to ΔR2*."""

    # Deconvolution
    DECONVOLUTION_METHODS.create(name)
    # Make a deconvolution method from its name ('oSVD', 'cSVD', ...).

    class DSCConvolutionModel(BaseSignalModel):
        """Forward model C(t) = CBF * AIF ⊛ R(t)."""

    # Leakage correction
    def correct_leakage(delta_r2, aif, time, mask=None, method='bsw'):
        """Leakage correction with a method of LEAKAGE_METHODS."""

    # Parameters
    def compute_perfusion_maps(delta_r2, aif, time, mask=None, deconvolution='oSVD'):
        """Calculate CBV, CBF, MTT, TTP, Tmax."""

    # Normalization
    def normalize_to_white_matter(parameter_map, white_matter_mask, method='mean'):
        """Relative map with a method of NORMALIZATION_METHODS."""
    ```

### Pipeline Layer

End-to-end workflows that orchestrate the modality modules:

!!! example "Unified pipeline runner entry point"

    ```python
    # osipy/pipeline/runner.py

    def run_analysis(data, modality, **kwargs):
        """Unified analysis entry point.

        Automatically selects appropriate pipeline
        based on modality.
        """
        pipelines = {
            'dce': DCEPipeline,
            'dsc': DSCPipeline,
            'asl': ASLPipeline,
            'ivim': IVIMPipeline,
        }
        pipeline = pipelines[modality](**kwargs)
        return pipeline.run()
    ```

## Data Flow

Default pipeline paths. Each modality supports additional options (AIF sources, fitting methods, etc.) — see the how-to guides for alternatives.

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
    CL["Control / Label"] --> DIFF["Control − Label"]
    DIFF --> CAL["M0 correction<br/>correct_m0()"]
    M0["M0 Image"] --> CAL
    ACQ["ASLAcquisitionParams"] --> Q
    CAL --> Q["quantify_cbf()<br/>single_pld or multi_pld"]
    Q --> PM["CBF"]
```

### IVIM

```mermaid
graph LR
    DWI["DWI Signal"] --> FIT["fit_ivim()<br/>segmented"]
    BV["b-values"] --> FIT
    FIT --> PM["D · D* · f"]
```

### Key Data Structures

!!! example "Core data container dataclasses"

    ```python
    # PerfusionDataset: Input data container
    @dataclass
    class PerfusionDataset:
        data: NDArray           # 3D or 4D image data
        affine: NDArray         # Spatial transformation
        time_points: NDArray    # Time array (for 4D)
        modality: Modality      # DCE, DSC, ASL, IVIM
        acquisition_params: AcquisitionParams  # Typed dataclass (e.g., DCEAcquisitionParams)

    # ParameterMap: Output parameter container
    @dataclass
    class ParameterMap:
        values: NDArray         # 3D parameter values
        name: str               # CAPLEX name (e.g., "Ktrans")
        units: str              # Standard units
        quality_mask: NDArray   # Valid voxel mask
        provenance: dict        # Analysis metadata
    ```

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
├── BaseAIFDetector — AIF detection from image data
│   └── MultiCriteriaAIFDetector
└── BaseAIF — population AIF models
    ├── ParkerAIF, GeorgiouAIF, FritzHansenAIF, WeinmannAIF, McGrathAIF

FittableModel protocol (common/models/fittable)
└── BaseBoundModel — shared fixed-param logic
    ├── BoundDCEModel — fixes time + AIF
    ├── BoundSPGRModel — fixes flip angles + TR (VFA T1 mapping)
    ├── BoundLookLockerModel — fixes inversion times (Look-Locker T1 mapping)
    ├── BoundIVIMModel — fixes b-values, analytical Jacobian
    ├── BoundASLModel — fixes PLDs + labeling params
    ├── BoundDSCModel — fixes AIF + time, pre-computes SVD
    └── BoundGammaVariateModel — fixes time
```

## Extension Points

All extension points use the registry pattern: one file, one decorator. There are 15 registries:

| Component type | Registry | Import from |
|----------------|----------|-------------|
| DCE PK model | `DCE_MODELS` | `osipy.dce` |
| IVIM signal model | `IVIM_MODELS` | `osipy.ivim` |
| DSC deconvolution method | `DECONVOLUTION_METHODS` | `osipy.dsc` |
| DSC leakage correction method | `LEAKAGE_METHODS` | `osipy.dsc` |
| DSC normalization method | `NORMALIZATION_METHODS` | `osipy.dsc` |
| ASL quantification method | `QUANTIFICATION_METHODS` | `osipy.asl` |
| ASL difference method | `DIFFERENCE_METHODS` | `osipy.asl` |
| M0 calibration method | `M0_CALIBRATIONS` | `osipy.asl` |
| Population AIF | `POPULATION_AIFS` | `osipy.common.aif` |
| AIF detector | `AIF_DETECTORS` | `osipy.common.aif` |
| AIF source | `AIF_SOURCES` | `osipy.common.aif` |
| Fitter | `FITTERS` | `osipy.common.fitting` |
| T1 mapping method | `T1_METHODS` | `osipy.dce` |
| Concentration model | `CONCENTRATION_MODELS` | `osipy.dce` |
| IVIM fitting method | `IVIM_FITTING_METHODS` | `osipy.ivim` |

Each registry has the same operations:

| Operation | Use |
|-----------|-----|
| `@REGISTRY.register("name", config=XConfig)` | Add a component. Omit `config` for a component without options. |
| `REGISTRY.names()` | List the registered names. |
| `REGISTRY.create(name_or_config)` | Make the component. |
| `REGISTRY.to_config(name_or_config)` | Get the config instance of a selection. |
| `REGISTRY.choice(default=...)` | Declare a config field that selects a component. |

All registries, the population AIF registry included, use `DataValidationError` for unknown names and `logging.getLogger(__name__)` with warnings for overwrites.

All registries are instances of the generic `Registry` class (`osipy/common/registry.py`): the fitter registry, the three ASL registries (M0 calibration, difference method, quantification method), the three DCE registries (pharmacokinetic model, T1 mapping method, concentration model), the three AIF registries (population AIF model, AIF detector, AIF source), the three DSC registries (deconvolution method, leakage correction method, normalization method) and the two IVIM registries (signal model, fitting method). `Registry` stores each class together with its config model, checks that the config fields agree with the constructor parameters, and makes a component from a name or a config with `create()`. Each component inherits `BaseComponent` through the base class of its registry (for example `BaseFitter`, `BaseM0Calibration`, `BasePerfusionModel`, `BaseT1Method`, `BaseConcentrationModel`, `BaseAIF`, `BaseAIFDetector`, `BaseAIFSource`, `BaseDeconvolver`, `BaseLeakageCorrector`, `BaseNormalizer`, `IVIMModel`, `BaseIVIMFittingMethod`), and thus has the `name` and `reference` attributes. See [How to add a fitter](../how-to/add-fitter.md), [How to add an ASL component](../how-to/add-asl-quantification-model.md), [How to add a DCE component](../how-to/add-pharmacokinetic-model.md), [How to add a DSC component](../how-to/add-dsc-component.md) and [How to add an IVIM component](../how-to/add-ivim-component.md).

Each selectable component also declares a pydantic `MethodConfig`, so the CLI
config, interactive wizard, and `--dump-defaults` templates are generated
directly from `registry × schema`. See
[Registry-Driven Configuration](configuration.md) for how a single decorator
plus a config model turns a component into a validated, wired CLI toggle.

### Adding a New Model

1. Create class inheriting from `BasePerfusionModel`
2. Implement `_predict()` using xp pattern
3. Decorate with `@DCE_MODELS.register("name")`

See [How to Add a New Model](../how-to/add-pharmacokinetic-model.md).

### Adding a New AIF

1. Create class inheriting from `BaseAIF`
2. Decorate with `@POPULATION_AIFS.register("name")`

See [How to add a DCE component](../how-to/add-pharmacokinetic-model.md#add-a-population-aif).

### Adding a New Pipeline

1. Create `NewPipeline` class
2. Implement required steps
3. Add dispatch in `runner.py`

## Testing Architecture

```text
tests/
├── unit/              # Unit tests (isolated)
│   ├── common/        # Common module tests
│   ├── dce/           # DCE module tests
│   ├── dsc/           # DSC module tests
│   ├── asl/           # ASL module tests
│   └── ivim/          # IVIM module tests
│
├── integration/       # End-to-end tests
│   └── test_pipeline.py
│
└── conftest.py        # Shared fixtures (synthetic DROs)
```

### Fixture Strategy

!!! example "Test fixtures for synthetic data and dual backends"

    ```python
    # conftest.py

    @pytest.fixture
    def dce_dro():
        """Synthetic DCE-MRI data with known ground truth."""
        return generate_dce_synthetic(
            shape=(32, 32, 8, 50),
            ktrans_true=0.1,
            ve_true=0.2,
            vp_true=0.02
        )

    @pytest.fixture(params=['numpy', 'cupy'])
    def xp(request):
        """Parametrize tests for both backends."""
        if request.param == 'cupy':
            pytest.importorskip('cupy')
        return request.param
    ```

## Performance Considerations

### Memory Management

!!! example "Chunked processing for large datasets"

    ```python
    # Large dataset handling
    def fit_large_dataset(data, chunk_size=10000):
        """Process in memory-efficient chunks."""
        n_voxels = data.reshape(-1, data.shape[-1]).shape[0]

        for start in range(0, n_voxels, chunk_size):
            chunk = data_chunk(start, chunk_size)
            result_chunk = fit(chunk)
            store_result(result_chunk, start)
    ```

### GPU Memory

!!! example "Monitor and free GPU memory"

    ```python
    # Monitor GPU memory
    import cupy as cp

    mempool = cp.get_default_memory_pool()
    print(f"Used: {mempool.used_bytes() / 1e9:.2f} GB")

    # Free memory when needed
    mempool.free_all_blocks()
    ```

## Dependencies

### Core Dependencies

| Package | Purpose | Required |
|---------|---------|----------|
| numpy | Array operations | Yes |
| nibabel | NIfTI I/O | Yes |
| pydicom | DICOM I/O | Yes |
| matplotlib | Visualization | Yes |

### Optional Dependencies

| Package | Purpose | Required |
|---------|---------|----------|
| cupy | GPU acceleration | No |

### Development Dependencies

| Package | Purpose |
|---------|---------|
| pytest | Testing |
| ruff | Linting |
| ty | Type checking |
| mkdocs | Documentation |

## See Also

- [The xp Abstraction Pattern](xp-abstraction.md)
- [OSIPI Standards](osipi-standards.md)
- [Contributing Guide](../contributing.md)
