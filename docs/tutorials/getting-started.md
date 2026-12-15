# Getting Started with osipy

Install osipy, verify your setup, and fit a DCE-MRI model to example data in Python.

## Prerequisites

- Python 3.12 or later
- Basic familiarity with Python and NumPy

## Step 1: Install osipy

=== "pip"

    ```bash
    pip install osipy
    ```

=== "uv"

    ```bash
    uv add osipy
    ```

=== "GPU (CUDA 12)"

    ```bash
    pip install osipy[gpu]
    ```

## Step 2: Verify Your Installation

```python
import osipy
print(f"osipy version: {osipy.__version__}")
print(f"GPU available: {osipy.is_gpu_available()}")
```

## Step 3: Run Your First Analysis

`fit_model` needs three inputs:

- `concentration`: contrast agent concentration in mM, shape `(x, y, z, t)`.
- `time`: the time of each frame in seconds, shape `(t,)`.
- `aif`: the arterial input function, sampled at `time`.

??? example "No data? Make example concentration data"

    This script makes `time`, `aif` (the Parker population AIF) and `concentration` (8 x 8 x 4 voxels, 60 frames). The curves follow the Extended Tofts model with Ktrans near 0.1 min⁻¹, ve near 0.2 and vp near 0.02, plus noise. The script also writes the concentration to `concentration.nii.gz`.

    ```python
    import numpy as np
    import osipy
    from osipy.common.io import save_nifti

    rng = np.random.default_rng(42)
    time = np.linspace(0, 300, 60)  # seconds
    aif = osipy.ParkerAIF()(time)

    # Extended Tofts curves near Ktrans=0.1 /min, ve=0.2, vp=0.02, with noise
    model = osipy.ExtendedToftsModel()
    concentration = np.zeros((8, 8, 4, time.size))  # mM
    for index in np.ndindex(8, 8, 4):
        params = model.params_to_array({
            "Ktrans": 0.1 * (0.8 + 0.4 * rng.random()),
            "ve": 0.2 * (0.8 + 0.4 * rng.random()),
            "vp": 0.02 * (0.8 + 0.4 * rng.random()),
        })
        ct = model.predict(time, aif.concentration, params)
        concentration[index] = ct + rng.normal(0, 0.005, time.size)

    save_nifti(concentration, "concentration.nii.gz", affine=np.eye(4))
    # The sidecar gives the time between frames in seconds.
    with open("concentration.json", "w") as sidecar:
        sidecar.write('{"RepetitionTimePreparation": %.4f}' % (time[1] - time[0]))
    ```

### Fit the Model

```python
import osipy

result = osipy.fit_model(
    "extended_tofts",
    concentration=concentration,
    aif=aif,
    time=time,
)

print(f"Model: {result.model_name}")
print(f"Parameters: {list(result.parameter_maps)}")
```

The result is a `DCEFitResult` object that contains the parameter maps:

```text
Model: Extended Tofts
Parameters: ['Ktrans', 've', 'vp']
```

### Examine the Results

The `quality_mask` is a boolean array. `True` marks a voxel that osipy fitted. The mask does not apply an R² threshold, thus a fitted voxel can have a poor fit. Voxels outside the quality mask can contain NaN or zero values. Select the fitted voxels that also have R² >= 0.5 before you calculate statistics on a parameter map.

```python
ktrans_map = result.parameter_maps["Ktrans"].values
ve_map = result.parameter_maps["ve"].values
vp_map = result.parameter_maps["vp"].values
r_squared = result.r_squared_map

# Fitted voxels that also have R² >= 0.5
valid = result.quality_mask & (r_squared >= 0.5)

print(f"Ktrans: mean={ktrans_map[valid].mean():.4f}, std={ktrans_map[valid].std():.4f}")
print(f"ve:     mean={ve_map[valid].mean():.4f}, std={ve_map[valid].std():.4f}")
print(f"vp:     mean={vp_map[valid].mean():.4f}, std={vp_map[valid].std():.4f}")
print(f"R²:     mean={r_squared[valid].mean():.4f}")
print(f"Valid voxels: {valid.sum()} / {valid.size}")
```

Output:

```text
Ktrans: mean=0.0992, std=0.0121
ve:     mean=0.1972, std=0.0233
vp:     mean=0.0198, std=0.0026
R²:     mean=0.9610
Valid voxels: 256 / 256
```

The fitted values are close to the values of the example data (Ktrans=0.1, ve=0.2, vp=0.02).

### Visualize Results

This block shows slice 2 of each map. For color maps and layouts, see [How to Visualize Parameter Maps](../how-to/visualize-parameter-maps.md).

```python
import matplotlib.pyplot as plt

maps = {"Ktrans (min⁻¹)": ktrans_map, "ve": ve_map, "vp": vp_map, "R²": r_squared}
fig, axes = plt.subplots(1, 4, figsize=(14, 3))
for ax, (title, values) in zip(axes, maps.items()):
    fig.colorbar(ax.imshow(values[:, :, 2]), ax=ax)
    ax.set_title(title)
fig.savefig("dce_results.png")
```

### Use Your Own Data

`fit_model` takes concentration in mM. A DCE-MRI file from the scanner holds signal, not concentration. Convert the signal to concentration before the fit: see Steps 2 to 4 of the [DCE-MRI Analysis Tutorial](dce-analysis.md).

`load_nifti` reads a file and returns a `PerfusionDataset`. The `data` attribute of the dataset is the array. You must also supply `time` and `aif`.

```python
dataset = osipy.load_nifti("concentration.nii.gz")
concentration = dataset.data  # shape (x, y, z, t)
```

See [How to Load Perfusion Data](../how-to/load-perfusion-data.md) for DICOM and BIDS data.

## Run from the Command Line

The `osipy` command runs a full pipeline from a YAML config file, without Python code:

```bash
osipy --dump-defaults dce > config.yaml
osipy config.yaml /path/to/dce_data.nii.gz
```

The first command writes a config template. `osipy --help-me-pls` is an alternative: it asks for each option and writes the config file.

For a NIfTI file of signal, set these keys in `config.yaml` before the run:

- `acquisition.t1_assumed`: the T1 of the tissue in ms. As an alternative, set `data.t1_map` to the file of a T1 map. Without a T1 value, the CLI fits the signal as concentration and gives no message.
- `acquisition.tr`: the repetition time in ms.
- `acquisition.flip_angles`: a list with one value, the flip angle of the dynamic series in degrees. For a NIfTI file, the CLI uses only the first value of the list.
- `fitting.fit_delay: true`, if the series has frames before the contrast agent arrives.

!!! warning "The config has no key for the time between frames"

    The CLI takes the time between frames from the JSON sidecar of the file (`RepetitionTimePreparation`, or `RepetitionTime` if that key is absent). Without a sidecar, it takes the time step of the NIfTI header. If the value is not the time between two frames in seconds, the parameter maps are wrong and the CLI gives no message. To see the time axis that the CLI uses, print `osipy.load_nifti("dce_data.nii.gz").time_points`.

To try the command on the example file `concentration.nii.gz`, use the template as it is. The file holds concentration, thus it needs no T1 value, and its sidecar `concentration.json` gives the time between frames.

With these values, the CLI writes the parameter maps (Ktrans, ve, vp), a quality mask, and a metadata file to the output directory. See [How to Run Pipeline from YAML](../how-to/run-pipeline-cli.md) for the config structure, and [How to Load Perfusion Data](../how-to/load-perfusion-data.md) for the sidecar keys.

## Next Steps

- [DCE-MRI Analysis Tutorial](dce-analysis.md): the full workflow from signal to parameter maps
- [ASL Tutorial](asl-analysis.md): CBF quantification
- [IVIM Tutorial](ivim-analysis.md): diffusion-perfusion separation
- [DSC Tutorial](dsc-analysis.md): perfusion maps from DSC-MRI

## Troubleshooting

### Import Error

If you see `ModuleNotFoundError: No module named 'osipy'`:

1. Make sure that the correct virtual environment is active
2. Reinstall: `pip install --force-reinstall osipy`

### GPU Not Detected

If `is_gpu_available()` returns `False` but you have a GPU:

1. Install the GPU extra: `pip install osipy[gpu]` (CUDA 12)
2. Verify CUDA is installed: `nvidia-smi`

### Poor Fitting Results

If R² values are consistently low:

1. Check your time points match the acquisition
2. Verify the AIF is appropriate for your data
3. Consider using a simpler model (Standard Tofts instead of Extended)
