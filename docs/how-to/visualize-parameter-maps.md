# How to Visualize Parameter Maps

Plot parameter maps, arterial input functions (AIF) and time courses with the functions of `osipy.common.visualization`.

`plot_parameter_map()`, `plot_aif()` and `plot_residue_function()` return a matplotlib `Figure`. `plot_time_course()` and `plot_multi_curves()` return the `Axes`.
Each function has the argument `ax`, thus you can draw on your own axes.
To save a figure, use `fig.savefig("map.png", dpi=300)`. For the functions that return the axes, use `ax.figure.savefig(...)`.

The examples use `concentration`, a float array of shape `(x, y, z, t)` in mM, `time`, a float array of shape `(t,)` in seconds, and `aif`, an `osipy.common.aif.ArterialInputFunction` sampled at `time`.
They also use `result = osipy.dce.fit_model("extended_tofts", concentration, aif, time)`. The voxel indices of the examples need 7 x 7 x 4 voxels or more.

??? example "Make example data"

    ```python
    import numpy as np

    import osipy
    import osipy.common.aif
    import osipy.dce

    rng = np.random.default_rng(0)
    time = np.arange(60) * 2.0  # seconds
    artery = osipy.common.aif.ParkerAIF()(np.clip(time - 10, 0, None)).concentration  # mM, bolus at 10 s
    truth = np.stack([rng.uniform(0.05, 0.4, 256), rng.uniform(0.1, 0.5, 256), rng.uniform(0.01, 0.1, 256)])
    model = osipy.dce.DCE_MODELS.create("extended_tofts")  # parameters: Ktrans, ve, vp
    concentration = model.predict_batch(time, artery, truth, np).T.reshape(8, 8, 4, 60)  # mM, (x, y, z, t)
    concentration[3:5, 3:5, 1:3] = artery  # 8 arterial voxels
    truth_ktrans = truth[0].reshape(8, 8, 4)

    aif = osipy.common.aif.ArterialInputFunction(time=time, concentration=artery, aif_type=osipy.AIFType.MEASURED)
    result = osipy.dce.fit_model("extended_tofts", concentration, aif, time)
    ```

## Plot One Parameter Map

`plot_parameter_map()` shows one slice of a `ParameterMap` or of a 3D array.
Without `slice_idx`, it shows the middle slice. The default title is the name and the units of the map, here `Ktrans (1/min)`.

```python
from osipy.common.visualization import plot_parameter_map

fig = plot_parameter_map(result.parameter_maps["Ktrans"], cmap="hot", vmin=0, vmax=0.5)
```

To select a different slice or plane, use `slice_idx` and `orientation` (`"axial"`, `"coronal"` or `"sagittal"`).

## Plot Several Maps

Make the axes with matplotlib and pass one axes object to each call:

```python
import matplotlib.pyplot as plt

# name: (colormap, vmin, vmax)
settings = {
    "Ktrans": ("hot", 0, 0.5),
    "ve": ("viridis", 0, 1),
    "vp": ("plasma", 0, 0.2),
}

fig, axes = plt.subplots(2, 2, figsize=(10, 10))
for ax, (name, (cmap, vmin, vmax)) in zip(axes.flat, settings.items()):
    plot_parameter_map(result.parameter_maps[name], cmap=cmap, vmin=vmin, vmax=vmax, ax=ax)

# The R² map is an array, thus give the title
plot_parameter_map(result.r_squared_map, title="R²", cmap="gray", vmin=0, vmax=1, ax=axes[1, 1])
fig.tight_layout()
```

## Overlay a Map on Anatomy

Pass the anatomical image as `underlay` and the voxels to show as `mask`.
`quality_mask` marks the voxels that the fitter fitted. It is not an R² filter, thus add an R² threshold to show only the reliable fits.
The underlay is a 3D image with the same shape as the map. Use your anatomical image. The example uses the mean of the series.

```python
anatomy = concentration.mean(axis=-1)
reliable = result.quality_mask & (result.r_squared_map >= 0.5)

fig = plot_parameter_map(
    result.parameter_maps["Ktrans"],
    cmap="hot",
    vmin=0,
    vmax=0.5,
    underlay=anatomy,
    mask=reliable,
    alpha=0.7,
)
```

## Plot the AIF

`plot_aif()` takes an `ArterialInputFunction`, or an array and the `time` argument.
To compare the AIF with a population AIF, pass the concentration array of the population AIF as `population_aif`.

```python
import osipy.common.aif
from osipy.common.visualization import plot_aif

parker = osipy.common.aif.ParkerAIF()(aif.time)
fig = plot_aif(aif, population_aif=parker.concentration)
```

## Plot a Time Course with Its Fit

`plot_time_course()` shows the measured curve of one voxel and, with `fitted`, the model curve.
Calculate the model curve from the fitted parameters with the `predict()` method of the model:

```python
from osipy.common.visualization import plot_time_course

x, y, z = 5, 5, 2  # voxel index

model = osipy.dce.DCE_MODELS.create("extended_tofts")
params = {name: result.parameter_maps[name].values[x, y, z] for name in model.parameters}
fitted = model.predict(time, aif.concentration, params)

ax = plot_time_course(
    time,
    concentration[x, y, z, :],
    fitted=fitted,
    title=f"Voxel ({x}, {y}, {z})",
    ylabel="Concentration (mM)",
)
```

To show the curves of several voxels on one plot, use `plot_multi_curves()`:

```python
from osipy.common.visualization import plot_multi_curves

voxels = [(2, 2, 1), (5, 5, 2), (6, 6, 3)]

ax = plot_multi_curves(
    time,
    [concentration[x, y, z, :] for x, y, z in voxels],
    labels=[f"Voxel {v}" for v in voxels],
    title="Tissue Curves",
    ylabel="Concentration (mM)",
)
```

For DSC, `plot_residue_function()` shows a residue function from the deconvolution.
A circulant method (cSVD, oSVD, Tikhonov) returns `2 * len(time)` points, and the last half holds negative times. Pass the first `len(time)` points:

```python
from osipy.common.visualization import plot_residue_function
from osipy.dsc import DECONVOLUTION_METHODS

dsc = DECONVOLUTION_METHODS.create("cSVD").deconvolve(concentration, artery, time)
fig = plot_residue_function(time, dsc.residue_function[5, 5, 2, : time.size])
```

## Colormaps for Perfusion

Recommended colormaps:

| Parameter | Colormap | Range |
|-----------|----------|-------|
| Ktrans | `hot` | 0-0.5 1/min |
| ve | `viridis` | 0-1 |
| vp | `plasma` | 0-0.2 |
| CBV | `hot` | 0-10 mL/100g |
| CBF | `jet` | 0-100 mL/100g/min |
| MTT | `viridis` | 0-10 s |
| R² | `gray` | 0-1 |

## See Also

- API reference: [`osipy.common.visualization.maps`](../reference/common/visualization/maps.md) and [`osipy.common.visualization.curves`](../reference/common/visualization/curves.md)
- [DCE-MRI Tutorial](../tutorials/dce-analysis.md)
- [How to Export BIDS Results](export-bids.md)
