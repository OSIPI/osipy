# osipy

OSIPI-compliant MRI perfusion analysis library.

> [!CAUTION]
> ### GSoC Contributors: Read This First
>
> **Do not open issues or pull requests before reaching out.** Join the [OSIPI Slack workspace](https://osipi.slack.com/) and introduce yourself in the project channel. Discuss your proposed contribution with a maintainer **before** writing any code or filing issues.
>
> **Issues and PRs containing AI-generated content (ChatGPT, Copilot, etc.) will be closed without review.** We want to see *your* understanding of the problem, not a language model's. Come talk to us first so we can help you make a meaningful contribution.

> [!WARNING]
> osipy is under active development and has **not** been validated for clinical, research, or any other use. Do not use in professional imaging pipelines. APIs may change between releases.

A Python library implementing [OSIPI](https://www.osipi.org/) standards for MRI perfusion data analysis across four modalities: DCE-MRI, DSC-MRI, ASL, and IVIM. It supports DICOM, NIfTI, and BIDS data formats, with optional GPU acceleration.

## Features

- DCE-MRI: T1 mapping (VFA, Look-Locker), signal-to-concentration conversion, pharmacokinetic modeling (Tofts, Extended Tofts, Patlak, 2CXM, 2CUM), arterial delay fitting
- DSC-MRI: Delta-R2* conversion, SVD deconvolution (sSVD/cSVD/oSVD/Tikhonov), leakage correction, CBV/CBF/MTT/Tmax maps
- ASL: PCASL/PASL/CASL labeling schemes, M0 calibration, CBF quantification
- IVIM: bi-exponential diffusion-perfusion fitting with the segmented, full, and Bayesian methods
- Parameter names, units, and symbols follow [CAPLEX](https://osipi.github.io/OSIPI_CAPLEX/) (DCE/DSC) and the [ASL Lexicon](https://osipi.github.io/ASL-Lexicon/)
- Each type of component has a registry. To add a model, a fitter, or a method, write one class with one decorator
- The numerical code runs on the CPU (NumPy) or the GPU (CuPy) through an array module abstraction

## Installation

```bash
pip install osipy
```

For GPU acceleration (CUDA 12.x):

```bash
pip install osipy[gpu]
```

**Requires Python 3.12+.**

## Quick Start

### CLI

```bash
# Write a default config template (or let the wizard ask for each option: osipy --help-me-pls)
osipy --dump-defaults dce > config.yaml

# Validate the config file after you edit it
osipy --validate config.yaml

# Run the pipeline
osipy config.yaml /path/to/data --output results/
```

For DCE on a NIfTI file of signal, set `acquisition.t1_assumed` (or `data.t1_map`), `acquisition.tr` and `acquisition.flip_angles` (one value: the flip angle of the dynamic series) in `config.yaml` before the run. Without a T1 value, the CLI fits the signal as concentration and gives no message. The CLI takes the time between frames from the JSON sidecar or the header of the NIfTI file, not from the config: see [Run from the Command Line](docs/tutorials/getting-started.md#run-from-the-command-line).

### Python API

The Python examples use arrays that you load first. Image arrays have the shape `(x, y, z)` or `(x, y, z, t)`. Time is in seconds.

<details>
<summary>Make example data</summary>

This script makes small synthetic arrays (4 x 4 x 2 voxels) with the names that the examples use, and the file `dce.nii.gz`.

```python
import numpy as np
import osipy
from osipy.common.io import save_nifti

shape = (4, 4, 2)
mask = np.ones(shape, dtype=bool)

# DCE: concentration (mM) for Ktrans = 0.1 /min, ve = 0.2, vp = 0.02
time = np.arange(40) * 5.0  # seconds
aif = osipy.ParkerAIF()(time)
model = osipy.ExtendedToftsModel()
params = model.params_to_array({"Ktrans": 0.1, "ve": 0.2, "vp": 0.02})
conc = np.tile(model.predict(time, aif.concentration, params), (*shape, 1))
save_nifti(conc, "dce.nii.gz", affine=np.eye(4))

# DCE: variable flip angle signal for T1 = 1200 ms
tr, flip_angles = 5.0, [2, 5, 10, 15]  # ms, degrees
alpha = np.deg2rad(flip_angles)
e1 = np.exp(-tr / 1200.0)
signal = np.tile(1000 * np.sin(alpha) * (1 - e1) / (1 - np.cos(alpha) * e1), (*shape, 1))

# DSC: delta-R2* curves (1/s) for an exponential residue function
dsc_time = np.arange(60) * 1.5  # seconds
t = np.clip(dsc_time - 10, 0, None)
dsc_aif = 10 * t**3 * np.exp(-t / 1.5) / (t**3 * np.exp(-t / 1.5)).max()
tissue = 0.015 * np.convolve(dsc_aif, np.exp(-dsc_time / 4.0))[:60]
delta_r2 = np.tile(tissue, (*shape, 1))

# ASL: control-label difference and M0, in the same arbitrary units
difference_image = np.full(shape, 10.0)
m0_data = np.full(shape, 1000.0)

# IVIM: signal for D = 0.001 mm^2/s, D* = 0.02 mm^2/s, f = 0.1
b_values = np.array([0, 10, 20, 40, 80, 150, 300, 500, 800.0])  # s/mm^2
decay = 0.1 * np.exp(-b_values * 0.02) + 0.9 * np.exp(-b_values * 0.001)
dwi_data = np.tile(1000 * decay, (*shape, 1))
```

</details>

**Data loading:**

```python
from osipy.common.io import load_nifti
from osipy.common.types import Modality

# NIfTI (auto-reads an adjacent BIDS sidecar when present)
dataset = load_nifti("dce.nii.gz", modality=Modality.DCE)
print(dataset.shape)  # (4, 4, 2, 40): (x, y, z, t)
```

For DICOM, give the path of your DICOM folder. Look at the series that `discover_dicom` finds, then load one:

<!-- no-run: needs a DICOM folder -->
```python
from osipy.common.io import discover_dicom, load_dicom_series

series = discover_dicom("/path/to/dicom_dir")
dataset = load_dicom_series(
    next(s for s in series if s.role_hint == "dynamic"),
    modality="dce",
)
```

**One entry point for each modality:**

```python
from osipy.pipeline import run_analysis

# conc: concentration in mM, (x, y, z, t); aif: sampled at time; time: seconds, (t,)
result = run_analysis(conc, modality="dce", model="extended_tofts", aif=aif, time=time)

# Access parameter maps
ktrans = result.parameter_maps["Ktrans"]
print(ktrans.statistics())  # the mean is 0.1 for the example data
```

**DCE-MRI:**

```python
from osipy.dce import fit_model, compute_t1_map, DCE_MODELS

# Available models
print(DCE_MODELS.names())  # ['2cum', '2cxm', 'extended_tofts', 'patlak', 'tofts']

# T1 mapping. signal: (x, y, z, n_flip_angles); flip_angles: degrees; tr: ms
t1_map = compute_t1_map(signal=signal, flip_angles=flip_angles, tr=tr, method="vfa")

# Pharmacokinetic fitting. conc: mM, (x, y, z, t); mask: (x, y, z)
result = fit_model("extended_tofts", concentration=conc, aif=aif, time=time, mask=mask)
```

**DSC-MRI:**

```python
from osipy.dsc import compute_perfusion_maps

# delta_r2: (x, y, z, t); dsc_aif: (t,), same unit as delta_r2; dsc_time: seconds, (t,)
maps = compute_perfusion_maps(delta_r2, dsc_aif, dsc_time, mask=mask, deconvolution="oSVD")
# maps.cbv, maps.cbf, maps.mtt, maps.ttp, maps.tmax
```

**ASL:**

```python
from osipy.asl import ASLAcquisitionParams, quantify_cbf

acquisition = ASLAcquisitionParams(
    labeling_type="pcasl", pld=1800.0, labeling_duration=1800.0
)
# difference_image, m0_data: (x, y, z), same signal units
result = quantify_cbf(difference_image, m0_data, acquisition)
cbf = result.cbf_map  # mL/100g/min
```

**IVIM:**

```python
from osipy.ivim import fit_ivim

# dwi_data: (x, y, z, n_b); b_values: s/mm^2, (n_b,)
result = fit_ivim(dwi_data, b_values, model="biexponential", fitting="segmented")
# result.d_map, result.d_star_map, result.f_map
```

## Extending osipy

All components use a registry pattern. To add a custom model, write one file with one decorator:

```python
from osipy.dce.models.registry import DCE_MODELS
from osipy.dce.models.base import BasePerfusionModel

@DCE_MODELS.register("my_model")
class MyModel(BasePerfusionModel):
    ...
```

The class body gives `name`, `reference`, `parameters`, `parameter_units`, `get_bounds` and `_predict`: see [How to add a DCE component](docs/how-to/add-pharmacokinetic-model.md). `fit_model("my_model", ...)` and the YAML config then accept the name.

Registries exist for models, fitters, deconvolvers, AIF detectors, leakage correctors, T1 methods, and more. See the [extension points](docs/explanation/architecture.md#extension-points) for the full list.

## Population AIFs

```python
from osipy.common.aif import POPULATION_AIFS

print(POPULATION_AIFS.names())  # ['fritz_hansen', 'georgiou', 'mcgrath', 'parker', 'weinmann']
aif = POPULATION_AIFS.create("parker")(time)  # ArterialInputFunction sampled at time (seconds)
```

## GPU Acceleration

```python
from osipy.common.backend import is_gpu_available, set_backend, GPUConfig

if is_gpu_available():
    set_backend(GPUConfig(force_cpu=False))
# All numerical code automatically uses GPU when available
```

## Development

```bash
pytest                    # Run all tests
pytest tests/unit/        # Unit tests only
pytest tests/integration/ # Integration tests
ruff check .              # Lint
ty check                  # Type check
mkdocs serve              # Local docs at http://127.0.0.1:8000
```

## License

This project is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions.

## References

- [OSIPI (Open Science Initiative for Perfusion Imaging)](https://www.osipi.org/)
- Dickie BR et al. A community-endorsed open-source lexicon for contrast agent-based perfusion MRI: A consensus guidelines report from the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI). *MRM* 2024;91(5):1761-1773. [doi:10.1002/mrm.29840](https://doi.org/10.1002/mrm.29840)
- Suzuki Y et al. OSIPI ASL Lexicon. *MRM* 2024;91(5):1743-1760. [doi:10.1002/mrm.29815](https://doi.org/10.1002/mrm.29815)
