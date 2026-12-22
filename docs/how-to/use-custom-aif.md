# How to Use a Custom AIF

Give osipy your own arterial input function (AIF) in place of a population AIF.

## In a YAML Config (CLI, DCE Only)

The CLI takes a custom AIF for DCE only. Select the `provided` AIF source in the config:

```yaml
modality: dce
pipeline:
  model:
    method: extended_tofts
  aif:
    method: provided
data:
  aif_file: /path/to/aif.npy  # 1-D array with shape (n_timepoints,)
```

The AIF file must contain concentration values in mM, sampled at the same time points as your data.
A `.npy` file is read with `numpy.load`. Each other file is read as text with `numpy.loadtxt` (one value on each line).
A relative path starts at the directory of the data.
The config shows only the AIF keys. For a NIfTI file of signal, also set `t1_assumed`, `tr` and `flip_angles` in `pipeline.acquisition` (see [How to Run a Pipeline from YAML (CLI)](run-pipeline-cli.md)).

The CLI stops with an error if `data.aif_file` is set and the AIF source is not `provided`.
The CLI reads `data.aif_file` for DCE.
To use your own AIF for DSC, see [Use the AIF for DSC](#use-the-aif-for-dsc).

## In Python

The examples use `concentration`, a float array of shape `(x, y, z, t)` in mM, and `time`, a float array of shape `(t,)` in seconds.
The AIF is a 1-D curve in mM at the time points of `time`.

??? example "Make example data"

    ```python
    import numpy as np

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
    ```

### Make the AIF

=== "From measured values"

    If the AIF has its own time points, interpolate it to the time points of the data.

    ```python
    import numpy as np

    import osipy
    import osipy.common.aif

    aif_time = np.array([0, 10, 20, 30, 40, 120])  # seconds
    aif_conc = np.array([0, 3.0, 5.0, 2.0, 1.0, 0.5])  # mM

    aif = osipy.common.aif.ArterialInputFunction(
        time=time,
        concentration=np.interp(time, aif_time, aif_conc),
        aif_type=osipy.AIFType.MEASURED,
    )
    ```

    After the last measured point, `np.interp()` keeps the last value. Thus measure the AIF for the full acquisition time.

=== "From an arterial ROI"

    Average the curves of the arterial voxels. `artery_mask` is a bool array of shape `(x, y, z)`.

    ```python
    import numpy as np

    import osipy
    import osipy.common.aif

    artery_mask = np.zeros(concentration.shape[:3], dtype=bool)
    artery_mask[3:5, 3:5, 1:3] = True  # the voxels of your arterial ROI

    aif = osipy.common.aif.ArterialInputFunction(
        time=time,
        concentration=concentration[artery_mask].mean(axis=0),
        aif_type=osipy.AIFType.MEASURED,
    )
    print(f"AIF peak: {aif.peak_concentration:.2f} mM at {aif.peak_time:.0f} s")
    ```

    On the example data, the output is `AIF peak: 6.04 mM at 20 s`.

### Fit with the AIF

```python
result = osipy.dce.fit_model("extended_tofts", concentration, aif, time)
print(f"Median Ktrans: {np.median(result.parameter_maps['Ktrans'].values):.3f} 1/min")
```

On the example data, the output is `Median Ktrans: 0.235 1/min`.

The AIF must be sampled at `time`.
If the AIF and `time` have different lengths, `fit_model()` raises a `FittingError`.

Plot the AIF before you use it (see [Plot the AIF](visualize-parameter-maps.md#plot-the-aif)).
Look for a flat baseline before the bolus, one clear first-pass peak, and a tail that is not cut.

### Correct for Partial Volume

Divide the curve by the arterial volume fraction of the AIF voxels, here 0.3:

```python
import dataclasses

corrected_aif = dataclasses.replace(aif, concentration=aif.concentration / 0.3)
```

### Detect the AIF Automatically

`detect_aif()` takes a `PerfusionDataset` of the DCE signal with pre-contrast frames, for example from `load_nifti()`.

??? example "Make an example signal dataset"

    ```python
    dataset = osipy.PerfusionDataset(
        data=100.0 * (1.0 + concentration),  # signal with a baseline of 100
        affine=np.eye(4),
        modality=osipy.Modality.DCE,
        time_points=time,
    )
    ```

```python
detection = osipy.common.aif.detect_aif(dataset, detector="multi_criteria")
print(f"Selected {detection.voxel_mask.sum()} arterial voxels")
```

On the example data, the detector selects the 8 arterial voxels.
`detector` is a name in `AIF_DETECTORS` or a detector config. To limit the search, pass a bool array as `roi_mask`.

!!! warning "The detected AIF is in signal units"

    The curve of `detection.aif` is in the units of the dataset, not in mM.
    Convert it to concentration before a fit, with the same steps as the tissue signal (see the [DCE-MRI Tutorial](../tutorials/dce-analysis.md)).
    As an alternative, use `detection.voxel_mask` as the arterial ROI on the concentration data.

### Use the AIF for DSC

`compute_perfusion_maps()` takes the AIF as an array, not as an `ArterialInputFunction`.
You need `delta_r2`, an array of shape `(x, y, z, t)` in 1/s, and `aif_curve`, the ΔR2* curve of the artery with shape `(t,)`.

<!-- no-run: needs DSC data -->
```python
import osipy.dsc

perfusion_maps = osipy.dsc.compute_perfusion_maps(delta_r2, aif_curve, time)
```

## Common Issues

- osipy expects seconds. If the time points are in minutes, multiply them by 60 before you make the AIF.
- Noise can give negative concentrations. Clip the values before you make the AIF: `aif_conc = np.maximum(aif_conc, 0)`.
- If the bolus arrives late, shift the AIF by a known delay or fit the delay of each voxel: see [AIF Timing Mismatch](handle-fitting-failures.md#aif-timing-mismatch).

## See Also

- [How to Choose Population AIF](choose-population-aif.md)
- [DCE-MRI Tutorial](../tutorials/dce-analysis.md)
- [DSC-MRI Tutorial](../tutorials/dsc-analysis.md)
