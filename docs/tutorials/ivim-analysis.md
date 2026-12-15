# IVIM Analysis Tutorial

Separate diffusion and perfusion components from multi-b-value DWI data using bi-exponential IVIM fitting.

## Prerequisites

- Completed [Getting Started](getting-started.md) tutorial
- A 4D multi-b-value DWI NIfTI file, or the synthetic file of Step 1
- Understanding of basic diffusion MRI concepts

## Background

IVIM analysis separates two signal decay components in DWI:

1. Tissue diffusion (D): true water diffusion in tissue
2. Pseudo-diffusion (D*): fast signal decay from blood microcirculation

The bi-exponential signal model is:

$$
S(b) = S_0 \left[ f \cdot e^{-b \cdot D^*} + (1-f) \cdot e^{-b \cdot D} \right]
$$

Where:

| Parameter | Symbol | Units | Typical Range |
|-----------|--------|-------|---------------|
| Diffusion coefficient | D | mm²/s | 0.5-2.0 × 10⁻³ |
| Pseudo-diffusion | D* | mm²/s | 5-100 × 10⁻³ |
| Perfusion fraction | f | fraction | 0.05-0.30 |

For theory details, see [Understanding IVIM](../explanation/ivim-theory.md).

## Step 1: Load Multi-b-value Data

You need one 4D NIfTI file with the diffusion-weighted signal: shape `(x, y, z, n_b)`, arbitrary signal units, one volume for each b-value. You also need the b-values in s/mm², in the order of the volumes. The first volume must be the b = 0 image, because Step 2 makes the mask from it.

??? example "Make example data"

    This script writes `dwi_multi_b.nii.gz` into the current directory: shape `(12, 12, 4, 8)`, b-values 0 to 800 s/mm². The signal follows the bi-exponential model with D near 1.0 × 10⁻³ mm²/s, D* near 20 × 10⁻³ mm²/s and f near 0.1.

    ```python
    import numpy as np
    from osipy.common.io import save_nifti

    rng = np.random.default_rng(3)
    shape = (12, 12, 4, 1)
    b = np.array([0, 10, 20, 50, 100, 200, 400, 800])  # s/mm²

    s0_true = 1000.0 * (0.8 + 0.4 * rng.random(shape))
    d_true = 1.0e-3 * (0.8 + 0.4 * rng.random(shape))       # mm²/s
    d_star_true = 20.0e-3 * (0.8 + 0.4 * rng.random(shape))  # mm²/s
    f_true = 0.1 * (0.8 + 0.4 * rng.random(shape))

    dwi = s0_true * (f_true * np.exp(-b * d_star_true) + (1 - f_true) * np.exp(-b * d_true))
    dwi += rng.normal(0, 5.0, dwi.shape)
    save_nifti(dwi, "dwi_multi_b.nii.gz", affine=np.eye(4))
    ```

```python
import numpy as np
import osipy

dwi_dataset = osipy.load_nifti("dwi_multi_b.nii.gz")
b_values = np.array([0, 10, 20, 50, 100, 200, 400, 800])  # s/mm², in the order of the volumes
assert dwi_dataset.shape[-1] == len(b_values)
```

!!! info "B-value Recommendations"

    For reliable IVIM fitting:

    - Minimum: 4 b-values (but results may be unstable)
    - Recommended: 8+ b-values
    - Low b-values (0-100): capture perfusion effects
    - High b-values (200-800): capture diffusion

    Example optimal sampling: 0, 10, 20, 40, 80, 110, 140, 200, 400, 800 s/mm²

## Step 2: Make a Tissue Mask

A threshold on the b = 0 image is a stand-in for a tissue mask. Use your own mask if you have one.

```python
b0_image = dwi_dataset.data[..., 0]
mask = b0_image > np.percentile(b0_image[b0_image > 0], 5)
```

## Step 3: Examine Signal Decay

Before the fit, plot the signal of one voxel against the b-value on a log scale. A straight line shows diffusion only. A curve at the low b-values shows the perfusion component, which the IVIM model needs.

```python
import matplotlib.pyplot as plt

x, y, z = np.argwhere(mask)[mask.sum() // 2]
plt.semilogy(b_values, dwi_dataset.data[x, y, z] / dwi_dataset.data[x, y, z, 0], "ko-")
plt.xlabel("b-value (s/mm²)")
plt.ylabel("S/S₀")
plt.show()
```

## Step 4: Fit the IVIM Model

`fit_ivim` takes the signal array and returns an `IVIMFitResult` object. Each map is a `ParameterMap` with the array in `.values`.

```python
result = osipy.fit_ivim(
    signal=dwi_dataset.data,
    b_values=b_values,
    mask=mask,
    model="biexponential",  # the default; or "simplified"
    fitting="segmented",  # the default; or "full", "bayesian"
)
D = result.d_map.values  # mm²/s
D_star = result.d_star_map.values  # mm²/s
f = result.f_map.values

valid = result.quality_mask
print(f"D {D[valid].mean() * 1e3:.3f}, D* {D_star[valid].mean() * 1e3:.1f} × 10⁻³ mm²/s, f {f[valid].mean():.3f}")
```

```text
D 0.998, D* 20.4 × 10⁻³ mm²/s, f 0.101
```

The true values of the example data are near 1.0, 20 and 0.1. `quality_mask` holds the fitted voxels with values in range, for example a D* that is larger than D. It is not an R² filter. If a fit gives a D that is larger than D*, osipy exchanges the two values and removes the voxel from the quality mask.

### Fitting Methods

| Method | Description | Best For |
|--------|-------------|----------|
| `segmented` | Initial estimates in two segments (D and f from high b, D* from low b), then a fit of all parameters | Noisy data |
| `full` | Initial estimates from all b-values, then a fit of all parameters | High SNR data |
| `bayesian` | Least-squares fit, then a MAP fit with priors from the first fit | Noisy data |

To select a method, give `fitting="full"` or `fitting="bayesian"` to `fit_ivim`. The `bayesian` method computes uncertainty maps, but `fit_ivim()`, the pipeline and the CLI do not return them today. Only `BayesianIVIMFitting.fit()` returns the `{param}_std` maps.

## Step 5: Set Parameter Bounds (Optional)

The fit keeps each parameter between two bounds. The defaults come from the model:

| Parameter | Lower bound | Upper bound |
|-----------|-------------|-------------|
| `S0` | 0 | none |
| `D` | 0.1 × 10⁻³ mm²/s | 5.0 × 10⁻³ mm²/s |
| `D*` | 2 × 10⁻³ mm²/s | 100 × 10⁻³ mm²/s |
| `f` | 0 | 0.7 |

To change bounds, give a config with `bounds` in mm²/s. The keys are the parameter names of the model: `"S0"`, `"D"`, `"D*"` and `"f"`. A different key is an error. A parameter without a key keeps its default bounds.

```python
from osipy.ivim import SegmentedFittingConfig

custom_result = osipy.fit_ivim(
    signal=dwi_dataset.data,
    b_values=b_values,
    mask=mask,
    fitting=SegmentedFittingConfig(bounds={"D*": (0.01, 0.05)}),  # mm²/s
)
custom_d_star = custom_result.d_star_map.values[valid] * 1e3
print(f"D* range: {custom_d_star.min():.1f} to {custom_d_star.max():.1f} × 10⁻³ mm²/s")
```

For the example data, the output is `D* range: 10.0 to 41.8 × 10⁻³ mm²/s`. With the default bounds, the smallest D* is 9.4 × 10⁻³ mm²/s.

## Step 6: Visualize Parameter Maps

```python
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
maps = {"D (×10⁻³ mm²/s)": D * 1e3, "D* (×10⁻³ mm²/s)": D_star * 1e3, "f": f}
for ax, (title, values) in zip(axes, maps.items()):
    fig.colorbar(ax.imshow(values[:, :, dwi_dataset.shape[2] // 2]), ax=ax)
    ax.set_title(title)
plt.show()
```

For more plots, see [How to Visualize Parameter Maps](../how-to/visualize-parameter-maps.md).

## Step 7: Export Results

!!! warning

    BIDS derivative export is experimental. It is possible that the output is not fully BIDS compliant.

```python
osipy.export_bids(
    parameter_maps={"D": result.d_map, "D_star": result.d_star_map, "f": result.f_map},
    output_dir="derivatives/osipy",
    subject_id="01",
    session_id="01",
)
```

The call writes `derivatives/osipy/sub-01/ses-01/perf/sub-01_ses-01_<name>.nii.gz` for each map, one sidecar `sub-01_ses-01_perf.json`, and `derivatives/osipy/dataset_description.json`.

## Run the Same Analysis from the Command Line

`osipy --dump-defaults ivim > config.yaml` writes a config template, and `osipy config.yaml dwi_multi_b.nii.gz` runs it. A NIfTI file needs one change before the run: remove the `#` from the `data.b_values` line and give your b-values, or set `data.b_values_file`. The b-values in the template are the b-values of the example data. Without this change, the CLI stops with an error.

For the example data, the log then shows a mean D of 0.001 mm²/s, a mean D* of 0.02034 mm²/s and a mean f of 0.1008. The CLI uses all voxels unless you set `data.mask`. For the other options, see [How to Run a Pipeline from YAML](../how-to/run-pipeline-cli.md).

## Next Steps

- [Understanding IVIM](../explanation/ivim-theory.md) for deeper theory
- [How to Export Results in BIDS Format](../how-to/export-bids.md) for the export options
- [DCE-MRI Tutorial](dce-analysis.md) for contrast-based perfusion
