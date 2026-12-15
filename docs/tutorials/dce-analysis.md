# DCE-MRI Analysis Tutorial

DCE-MRI workflow: data loading, T1 mapping, signal-to-concentration conversion, model fitting, and BIDS export.

## Prerequisites

- Completed [Getting Started](getting-started.md) tutorial
- No data files are necessary: Step 1 has a script that makes example data.

To run the same analysis from a YAML file, see [How to Run Pipeline from YAML](../how-to/run-pipeline-cli.md).

## Background

DCE-MRI measures tissue perfusion by tracking the passage of a gadolinium-based contrast agent. The analysis has three steps:

1. T1 mapping: estimate the pre-contrast T1 relaxation times.
2. Signal conversion: convert the MRI signal to contrast agent concentration.
3. Model fitting: fit a pharmacokinetic model to get the parameters.

The parameters are:

| Parameter | Symbol | Units | Description |
|-----------|--------|-------|-------------|
| Transfer constant | Ktrans | min⁻¹ | Rate of contrast transfer from plasma to EES |
| EES volume fraction | ve | fraction (0 to 1) | Extravascular extracellular space volume |
| Plasma volume fraction | vp | fraction (0 to 1) | Blood plasma volume in tissue |

Symbols and units follow the OSIPI CAPLEX consensus lexicon (Dickie BR
et al. MRM 2024;91(5):1761-1773, [doi:10.1002/mrm.29840](https://doi.org/10.1002/mrm.29840),
PMID 37831600). CAPLEX gives ve and vp in mL/100mL. osipy reports them as
fractions (0 to 1). Multiply by 100 to get mL/100mL.

For more theory, see [Understanding Pharmacokinetic Models](../explanation/pharmacokinetic-models.md).

## Step 1: Load Your Data

You need two NIfTI files of one subject, on the same voxel grid:

- `dce_4d.nii.gz`: the dynamic series. Signal in arbitrary units, shape `(x, y, z, t)`.
- `vfa_images.nii.gz`: the variable flip angle (VFA) images for T1 mapping. Signal in arbitrary units, shape `(x, y, z, n_flip_angles)`.

You also need the repetition time (ms), the VFA flip angles and the flip angle of the dynamic series (degrees), the time between frames (seconds), and the number of frames before the contrast agent arrives. Set your values in Step 1 (files, TR, VFA flip angles, time between frames) and in Step 4 (flip angle of the dynamic series, baseline frames, relaxivity).

??? example "No data? Make the two example files"

    This script writes `dce_4d.nii.gz` (12 x 12 x 4 voxels, 60 frames) and `vfa_images.nii.gz` (4 flip angles) into the current directory. The tissue follows the Extended Tofts model with Ktrans near 0.1 min⁻¹, ve near 0.2 and vp near 0.02. The contrast agent arrives after 5 baseline frames. The values in Step 1 and Step 4 are the values of these files.

    ```python
    import numpy as np
    import osipy
    from osipy.common.io import save_nifti

    rng = np.random.default_rng(0)
    shape = (12, 12, 4)
    tr = 5.0                    # ms
    time = np.arange(60) * 3.5  # seconds
    t1 = 1200.0 * (0.9 + 0.2 * rng.random(shape))  # ms

    # Plasma concentration: a Parker AIF that arrives 5 frames late
    aif_true = osipy.ParkerAIF()(time).concentration
    aif_true = np.concatenate([np.zeros(5), aif_true[:-5]])

    # Tissue concentration (mM) from the Extended Tofts model
    model = osipy.ExtendedToftsModel()
    conc = np.zeros((*shape, time.size))
    for index in np.ndindex(shape):
        params = model.params_to_array({
            "Ktrans": 0.1 * (0.8 + 0.4 * rng.random()),
            "ve": 0.2 * (0.8 + 0.4 * rng.random()),
            "vp": 0.02 * (0.8 + 0.4 * rng.random()),
        })
        conc[index] = model.predict(time, aif_true, params)


    def spgr(flip_angle, r1):
        """Spoiled gradient echo signal. Flip angle in degrees, R1 in 1/s."""
        e1 = np.exp(-tr / 1000.0 * r1)
        alpha = np.deg2rad(flip_angle)
        return 1000.0 * np.sin(alpha) * (1 - e1) / (1 - np.cos(alpha) * e1)


    # DCE signal at 15 degrees with relaxivity 4.5 /mM/s, and VFA signal
    dce = spgr(15.0, 1000.0 / t1[..., None] + 4.5 * conc)
    dce *= 1 + 0.002 * rng.standard_normal(dce.shape)
    vfa = np.stack([spgr(fa, 1000.0 / t1) for fa in (2, 5, 10, 15)], axis=-1)

    save_nifti(dce, "dce_4d.nii.gz", affine=np.eye(4))
    save_nifti(vfa, "vfa_images.nii.gz", affine=np.eye(4))
    ```

```python
import numpy as np
import osipy

dce_dataset = osipy.load_nifti("dce_4d.nii.gz")   # signal, shape (x, y, z, t)
vfa_data = osipy.load_nifti("vfa_images.nii.gz")  # signal, shape (x, y, z, n_flip_angles)

tr = 5.0                      # ms, repetition time of both acquisitions
flip_angles = [2, 5, 10, 15]  # degrees, one for each VFA volume
time = np.arange(dce_dataset.shape[-1]) * 3.5  # seconds, 3.5 s between frames
```

## Step 2: Compute T1 Map

The conversion from signal to concentration needs the T1 of each voxel before the contrast agent arrives.

```python
t1_result = osipy.compute_t1_map(signal=vfa_data.data, flip_angles=flip_angles, tr=tr)
t1_values = t1_result.t1_map.values  # ms
t1_quality = t1_result.quality_mask  # True where the T1 fit is valid

print(f"T1 range: {t1_values[t1_quality].min():.0f} - {t1_values[t1_quality].max():.0f} ms")
```

The example data gives `T1 range: 1080 - 1320 ms`.

!!! tip "T1 Quality Check"

    Typical tissue T1 values at 3T:

    - White matter: ~832 ms (Wansapura 1999, PMID 10232510)
    - Gray matter: ~1331 ms (Wansapura 1999, PMID 10232510)
    - Blood: ~1664 ms arterial at Hct 0.42 (Lu 2004, PMID 15334591);
      ISMRM ASL consensus uses 1650 ms (Alsop 2015, PMC4190138)
    - CSF: ~4000+ ms (Rooney et al., MRM 2007;57:308, PMID 17260370)

    If your values are outside these ranges, check your flip angles and TR.

## Step 3: Create a Tissue Mask

The mask keeps the voxels with a mean signal above 10% of the maximum and a valid T1 below 3000 ms. The T1 limit removes CSF.

```python
mean_signal = dce_dataset.data.mean(axis=-1)
mask = (mean_signal > 0.1 * mean_signal.max()) & t1_quality & (t1_values < 3000)

print(f"Tissue voxels: {mask.sum()} / {mask.size}")
```

In the example data, all 576 voxels are tissue.

## Step 4: Convert Signal to Concentration

The relaxivity of 4.5 mM⁻¹ s⁻¹ is the value for Gd-DTPA in water at 3T (Sasaki 2005, PMID 16462135). The relaxivity in plasma in vivo at 3T is lower. Use the value for your contrast agent.

```python
from osipy.dce import DCEAcquisitionParams

acq_params = DCEAcquisitionParams(
    tr=tr,             # ms
    flip_angles=[15],  # degrees, flip angle of the dynamic series
    baseline_frames=5,
    relaxivity=4.5,    # 1/(mM s)
)
concentration = osipy.dce_signal_to_concentration(
    signal=dce_dataset.data,
    t1_map=t1_result.t1_map,
    acquisition_params=acq_params,
)

print(f"Concentration range: {concentration[mask].min():.3f} - {concentration[mask].max():.3f} mM")
```

The example data gives `Concentration range: 0.000 - 0.217 mM`.

!!! warning "Negative Concentrations"

    If you see negative concentrations, check:

    1. Baseline selection (should be pre-contrast)
    2. T1 map accuracy
    3. Flip angle and TR values

## Step 5: Select an Arterial Input Function

The AIF describes contrast agent concentration in blood plasma.

### Option A: Population-based AIF (Recommended for beginners)

The Parker AIF is a population average from 23 abdominal cancer patients at 1.5T who received gadodiamide (Parker 2006, PMID 17036301). Use it with caution at 3T, in brain or head and neck, or with a different contrast agent. `osipy.GeorgiouAIF` is an alternative with a different shape.

```python
aif = osipy.ParkerAIF()(time)

print(f"AIF peak: {aif.concentration.max():.2f} mM at {time[aif.concentration.argmax()]:.1f} s")
```

The output is `AIF peak: 6.07 mM at 10.5 s`.

### Option B: Measured AIF

To measure the AIF in an arterial region of your data, see [How to Use a Custom AIF](../how-to/use-custom-aif.md).

## Step 6: Fit the Pharmacokinetic Model

The data has baseline frames before the contrast agent arrives. The population AIF has no baseline frames. `fit_delay=True` adds the arterial delay (in seconds) to the fitted parameters, which aligns the AIF with the bolus arrival in each voxel.

The quality mask marks the fitted voxels. It does not apply an R² threshold, thus the block keeps the fitted voxels that also have R² >= 0.5.

```python
result = osipy.fit_model(
    "extended_tofts",
    concentration=concentration,
    aif=aif,
    time=time,
    mask=mask,
    fit_delay=True,
)

r_squared = result.r_squared_map
valid = result.quality_mask & (r_squared >= 0.5)
print(f"Fitting Results (valid voxels: {valid.sum()}):")
for name, pmap in result.parameter_maps.items():
    print(f"  {name}: {pmap.values[valid].mean():.4f} ± {pmap.values[valid].std():.4f} {pmap.units}")
print(f"  R²: {r_squared[valid].mean():.4f}")
```

Output for the example data:

```text
Fitting Results (valid voxels: 576):
  Ktrans: 0.0994 ± 0.0119 1/min
  ve: 0.1996 ± 0.0232 fraction
  vp: 0.0199 ± 0.0023 fraction
  delay: 17.5024 ± 0.0242 s
  R²: 0.9997
```

The means are close to the values of the example data (Ktrans 0.1 min⁻¹, ve 0.2, vp 0.02, arrival after 5 frames of 3.5 s).

See [Understanding Pharmacokinetic Models](../explanation/pharmacokinetic-models.md) for model comparison and selection guidance.

### Compare with Standard Tofts

The Standard Tofts model has no vp term. The example data has plasma signal, thus the Standard Tofts fit has a lower R² (0.9238 against 0.9997).

```python
result_standard = osipy.fit_model(
    "tofts", concentration=concentration, aif=aif, time=time, mask=mask, fit_delay=True
)

print(f"Standard Tofts R²: {result_standard.r_squared_map[valid].mean():.4f}")
print(f"Extended Tofts R²: {r_squared[valid].mean():.4f}")
```

## Step 7: Visualize Results

This block shows the middle slice of each parameter map and of the R² map. For color maps and layouts, see [How to Visualize Parameter Maps](../how-to/visualize-parameter-maps.md).

```python
import matplotlib.pyplot as plt

z = dce_dataset.shape[2] // 2
fig, axes = plt.subplots(1, 4, figsize=(14, 3))
for ax, name in zip(axes, ["Ktrans", "ve", "vp"]):
    fig.colorbar(ax.imshow(result.parameter_maps[name].values[:, :, z]), ax=ax)
    ax.set_title(name)
fig.colorbar(axes[3].imshow(r_squared[:, :, z], cmap="gray", vmin=0, vmax=1), ax=axes[3])
axes[3].set_title("R²")
fig.savefig("dce_parameter_maps.png")
```

This block shows the AIF and the concentration curves of a maximum of 5 valid voxels.

```python
fig, ax = plt.subplots()
ax.plot(time, aif.concentration, "r-", label="AIF")
for x, y, z in np.argwhere(valid)[::100][:5]:
    ax.plot(time, concentration[x, y, z], alpha=0.5, label=f"Voxel ({x}, {y}, {z})")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Concentration (mM)")
ax.legend()
fig.savefig("dce_time_curves.png")
```

## Step 8: Export Results

`export_bids` writes the parameter maps as BIDS derivatives.

```python
osipy.export_bids(
    parameter_maps=result.parameter_maps,
    output_dir="derivatives/osipy",
    subject_id="01",
    session_id="01",
)
```

`export_bids` writes one file for each map in `parameter_maps`, and one JSON sidecar. It does not write the R² map or the quality mask. The output structure is:

```text
derivatives/osipy/
├── dataset_description.json
└── sub-01/
    └── ses-01/
        └── perf/
            ├── sub-01_ses-01_Ktrans.nii.gz
            ├── sub-01_ses-01_delay.nii.gz
            ├── sub-01_ses-01_ve.nii.gz
            ├── sub-01_ses-01_vp.nii.gz
            └── sub-01_ses-01_perf.json
```

!!! warning "Experimental Feature"

    BIDS derivative export is partially implemented and may not produce fully compliant output for all use cases.

## The Same Analysis in One Call

`DCEPipeline` does Steps 2 to 6 in one call. This block uses the data and the acquisition parameters of the steps above. It gives the same parameter maps.

```python
config = osipy.DCEPipelineConfig(acquisition_params=acq_params, fit_delay=True)
pipeline_result = osipy.DCEPipeline(config).run(
    dce_dataset,
    time=time,
    t1_data=vfa_data,
    flip_angles=np.array(flip_angles),
    tr=tr,
)

print(list(pipeline_result.fit_result.parameter_maps))  # ['Ktrans', 've', 'vp', 'delay']
```

To load DICOM data for the pipeline, see [How to Load Perfusion Data](../how-to/load-perfusion-data.md).

## Next Steps

- [How to Use a Custom AIF](../how-to/use-custom-aif.md) for measured AIF workflows
- [How to Compare Multiple DCE Models](../how-to/fit-multiple-models.md) for model selection
- [Understanding Pharmacokinetic Models](../explanation/pharmacokinetic-models.md) for theory
- [DSC-MRI Tutorial](dsc-analysis.md) for brain perfusion analysis

## Troubleshooting

### Low R² Values

- Check `t1_result.quality_mask` and the T1 range from Step 2
- Verify AIF timing matches bolus arrival. Step 6 uses `fit_delay=True` to estimate the arterial delay
- Consider simpler model (Standard Tofts)

### Unrealistic Ktrans Values

- Ktrans > 1 min⁻¹ often indicates fitting failure
- Check time units (osipy expects seconds)
- Verify relaxivity value for your contrast agent

### Memory Issues

- Use masking to reduce voxel count
- Process in chunks for large datasets
- Consider GPU acceleration for large-scale fitting
