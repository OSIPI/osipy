# DSC-MRI Perfusion Analysis Tutorial

Generate CBV, CBF, and MTT maps from Dynamic Susceptibility Contrast (DSC) MRI using SVD deconvolution, with optional leakage correction.

## Prerequisites

- Completed [Getting Started](getting-started.md) tutorial
- A 4D DSC-MRI NIfTI file, or the synthetic file of Step 1
- Understanding of basic perfusion MRI concepts

## Background

DSC-MRI tracks the first pass of a gadolinium bolus through brain tissue. The T2* signal drop is related to contrast agent concentration, and deconvolution with the arterial input function yields the tissue residue function, from which perfusion parameters are calculated.

Parameters:

| Parameter | Symbol | Units | Description |
|-----------|--------|-------|-------------|
| Cerebral Blood Volume | CBV | mL/100g | Blood volume in tissue |
| Cerebral Blood Flow | CBF | mL/100g/min | Blood flow rate |
| Mean Transit Time | MTT | seconds | Average transit time |
| Time to Peak | TTP | seconds | Time to signal minimum |
| Tmax | Tmax | seconds | Time to residue function maximum. Negative for cSVD, oSVD and Tikhonov when the tissue curve arrives before the AIF |

For theory, see [Understanding DSC Deconvolution](../explanation/dsc-deconvolution.md).

## Step 1: Load DSC-MRI Data

You need one 4D NIfTI file with the DSC signal: shape `(x, y, z, t)`, arbitrary signal units, time on the last axis, and at least 10 frames before the bolus. You also need the time between frames in seconds and the echo time in milliseconds.

??? example "Make example data"

    This script writes `dsc_4d.nii.gz` into the current directory: shape `(16, 16, 4, 60)`, 1.5 s between frames, TE 30 ms. With the default density and hematocrit ratio of `compute_perfusion_maps`, the tissue has a CBV near 3.4 mL/100g. One corner of the volume is a block of arterial voxels.

    ```python
    import numpy as np
    from osipy.common.io import save_nifti

    rng = np.random.default_rng(1)
    shape = (16, 16, 4)
    time = np.arange(60) * 1.5  # seconds

    # Arterial ΔR2* (1/s): a gamma-variate bolus that arrives at 15 s
    t_bolus = np.clip(time - 15.0, 0, None)
    aif_true = 100.0 * (t_bolus / 4.5) ** 3 * np.exp(3 - t_bolus / 1.5)

    # Tissue ΔR2*: flow times the AIF convolved with an exponential residue function
    tissue = 0.01 * np.convolve(aif_true, np.exp(-time / 4.0))[: time.size] * 1.5
    delta_r2_true = tissue * (0.7 + 0.6 * rng.random((*shape, 1)))

    # A block of arterial voxels, with a brighter baseline
    s0 = np.full((*shape, 1), 1000.0)
    delta_r2_true[:5, :5] = aif_true
    s0[:5, :5] = 1300.0

    # Signal at TE = 30 ms, with noise
    signal = s0 * np.exp(-0.030 * delta_r2_true)
    signal *= 1 + 0.005 * rng.standard_normal(signal.shape)
    save_nifti(signal, "dsc_4d.nii.gz", affine=np.eye(4))
    ```

```python
import numpy as np
import osipy
import osipy.dsc

dsc_dataset = osipy.load_nifti("dsc_4d.nii.gz")
temporal_resolution = 1.5  # seconds between frames
te = 30.0  # echo time in milliseconds
time = np.arange(dsc_dataset.shape[-1]) * temporal_resolution
```

!!! info "Typical DSC Acquisition"

    - TR (repetition time): 1-2 seconds
    - TE (echo time): 25-40 ms (for T2* weighting)
    - Duration: 60-120 seconds
    - Timepoints: 40-80 frames

## Step 2: Make a Brain Mask

A threshold on the mean signal is a stand-in for a brain mask. Use your own mask if you have one.

```python
mean_signal = dsc_dataset.data.mean(axis=-1)
brain_mask = mean_signal > np.percentile(mean_signal[mean_signal > 0], 10)
```

## Step 3: Find the Bolus Arrival

The frames before the bolus arrival are the baseline. The bolus arrival is the first frame in which the mean signal of the mask is more than 5% below the mean of the first 10 frames.

```python
global_signal = dsc_dataset.data[brain_mask].mean(axis=0)
baseline_signal = global_signal[:10].mean()
signal_drop = (baseline_signal - global_signal) / baseline_signal
bolus_arrival = np.where(signal_drop > 0.05)[0][0]
print(f"Bolus arrival: frame {bolus_arrival} ({time[bolus_arrival]:.1f} s)")
```

For the example data, the output is `Bolus arrival: frame 11 (16.5 s)`.

## Step 4: Convert Signal to ΔR2*

ΔR2* is proportional to the contrast agent concentration. S₀ is the mean signal of the baseline frames:

$$
\Delta R_2^* = -\frac{1}{TE} \ln\left(\frac{S(t)}{S_0}\right) \propto C(t)
$$

```python
delta_r2 = osipy.dsc.signal_to_delta_r2(
    signal=dsc_dataset.data,
    te=te,
    baseline_end=bolus_arrival,  # number of baseline frames
)
```

`delta_r2` has the shape of the signal and the unit s⁻¹.

## Step 5: Select the Arterial Input Function

The deconvolution needs the ΔR2* curve of an artery (the AIF). Arterial voxels have the largest ΔR2* peak. This step takes the 5% of mask voxels with the largest peak as arterial voxels and averages them.

```python
peak_drop = delta_r2.max(axis=-1)
aif_mask = brain_mask & (peak_drop > np.percentile(peak_drop[brain_mask], 95))
aif_curve = delta_r2[aif_mask].mean(axis=0)
print(f"AIF: {aif_mask.sum()} voxels, peak {aif_curve.max():.1f} 1/s at {time[aif_curve.argmax()]:.1f} s")
```

For the example data, the output is `AIF: 46 voxels, peak 100.2 1/s at 19.5 s`. The true peak is 100 s⁻¹ at 19.5 s.

If you have an arterial ROI mask, use `aif_curve = delta_r2[roi_mask].mean(axis=0)`. Do not use `osipy.common.aif.detect_aif` in this step. It is for DCE-MRI data.

## Step 6: Compute Perfusion Maps

`compute_perfusion_maps` calculates CBV from the ratio of the area under the tissue curve to the area under the AIF. It applies the hematocrit ratio and the tissue density (`hematocrit_ratio` and `density`). CBF and MTT come from the deconvolution. The function returns a `DSCPerfusionMaps` object. Each map is a `ParameterMap` with the array in `.values`.

```python
perfusion_maps = osipy.dsc.compute_perfusion_maps(
    delta_r2=delta_r2,
    aif=aif_curve,
    time=time,
    mask=brain_mask,
    deconvolution="oSVD",  # the default; a name or a config
)
cbv = perfusion_maps.cbv.values  # mL/100g
cbf = perfusion_maps.cbf.values  # mL/100g/min
mtt = perfusion_maps.mtt.values  # s

valid = perfusion_maps.quality_mask
print(f"Median CBV {np.median(cbv[valid]):.2f} mL/100g, CBF {np.median(cbf[valid]):.1f} mL/100g/min, MTT {np.median(mtt[valid]):.2f} s")
```

```text
Median CBV 3.40 mL/100g, CBF 39.3 mL/100g/min, MTT 6.90 s
```

The true CBV of the example tissue is near 3.4 mL/100g. `quality_mask` holds the mask voxels with a CBV, a CBF and an MTT above 0. It also holds the arterial voxels, which have large values. Thus the median describes the tissue, and the mean does not.

### Deconvolution Methods

| Method | Description | Pros | Cons |
|--------|-------------|------|------|
| sSVD | Standard SVD | Simple | Noise sensitive |
| cSVD | Circular SVD | Delay-insensitive | May underestimate |
| oSVD | Oscillation-index SVD | Robust, accurate | More complex |
| tikhonov | Tikhonov-filtered SVD | No hard truncation of the singular values | One fixed `lambda_` for all voxels |

Each method has options, and its config holds them. To set an option, give the config in place of the name:

```python
from osipy.dsc import SSVDConfig

maps_ssvd = osipy.dsc.compute_perfusion_maps(
    delta_r2, aif_curve, time, brain_mask, deconvolution=SSVDConfig(threshold=0.1)
)
print(f"Median CBF {np.median(maps_ssvd.cbf.values[valid]):.1f} mL/100g/min")
```

For the example data, the output is `Median CBF 55.4 mL/100g/min`. The oSVD result of this step is 39.3 mL/100g/min.

The true CBF of the example tissue is near 58 mL/100g/min. The default options are the optimal values of Wu et al. 2003 for TR 1 s and SNR 20. The example data has a higher SNR, thus the defaults smooth the residue function too much and give a low CBF. For data with an SNR near 100, set `oscillation_index` to 0.065 (TR 1 s) or 0.085 (TR 1.5 s). With `OSVDConfig(oscillation_index=0.085)`, the median CBF of the example data is 47.1 mL/100g/min. [Understanding DSC Deconvolution](../explanation/dsc-deconvolution.md) gives the optimal values for each acquisition.

## Step 7: Correct Leakage (Optional)

Where the blood-brain barrier is damaged, for example in a high-grade glioma, contrast agent leaks out of the vessels and the CBV is not correct. `correct_leakage` applies the Boxerman-Schmainda-Weisskoff (BSW) correction. Compute the maps again from the corrected ΔR2*.

The example data has no leakage. Use this step only on data with contrast agent leakage.

```python
leakage_result = osipy.dsc.correct_leakage(
    delta_r2=delta_r2,
    aif=aif_curve,
    time=time,
    mask=brain_mask,
    method="bsw",  # the default; a name or a config such as BSWConfig(...)
)
corrected_maps = osipy.dsc.compute_perfusion_maps(
    leakage_result.corrected_delta_r2, aif_curve, time, brain_mask
)
```

## Step 8: Normalize to White Matter (rCBV)

`normalize_to_white_matter()` divides a `ParameterMap` by the reference value of a white matter region. Its `method` selects how the region becomes one value (`mean`, `median` or `robust_mean`). The mask in this example is a stand-in: the voxels between the 30th and the 50th percentile of CBV. Use your white matter mask.

```python
from osipy.dsc import normalize_to_white_matter

wm_mask = (cbv > np.percentile(cbv[valid], 30)) & (cbv < np.percentile(cbv[valid], 50))
normalized = normalize_to_white_matter(perfusion_maps.cbv, wm_mask, method="median")
rcbv = normalized.normalized_map.values
print(f"Reference CBV: {normalized.reference_value:.2f} mL/100g")
```

For the example data, the output is `Reference CBV: 3.18 mL/100g`. `rcbv` is the CBV map divided by this value.

## Step 9: Visualize the Results

```python
import matplotlib.pyplot as plt

z = dsc_dataset.shape[2] // 2
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (title, values) in zip(axes, {"CBV (mL/100g)": cbv, "CBF (mL/100g/min)": cbf, "MTT (s)": mtt}.items()):
    fig.colorbar(ax.imshow(values[:, :, z]), ax=ax)
    ax.set_title(title)
plt.show()
```

For more plots, see [How to Visualize Parameter Maps](../how-to/visualize-parameter-maps.md).

## Step 10: Export Results

```python
osipy.export_bids(
    parameter_maps={"CBV": perfusion_maps.cbv, "CBF": perfusion_maps.cbf, "MTT": perfusion_maps.mtt},
    output_dir="derivatives/osipy",
    subject_id="01",
    session_id="01",
)
```

The call writes `derivatives/osipy/sub-01/ses-01/perf/sub-01_ses-01_<name>.nii.gz` for each map, one sidecar `sub-01_ses-01_perf.json`, and `derivatives/osipy/dataset_description.json`.

## Run the Same Analysis from the Command Line

`osipy --dump-defaults dsc > config.yaml` writes a config template, and `osipy config.yaml dsc_4d.nii.gz` runs it. The example data of this page needs two changes before the run:

- The CLI reads the time between frames from a JSON sidecar beside the NIfTI file, or from the NIfTI header. The header of the example file gives 1 s. Write the file `dsc_4d.json` with the content `{"RepetitionTime": 1.5}` (seconds).
- The template applies the leakage correction, and the example data has no leakage. Set `leakage.method` to `none` and delete the other keys of the `leakage` block.

The log then shows a median CBV of 3.49 mL/100g, a median CBF of 41.1 mL/100g/min and a median MTT of 6.84 s. The CLI uses all voxels unless you set `data.mask`. For the other options, see [How to Run a Pipeline from YAML](../how-to/run-pipeline-cli.md).

## Next Steps

- [Understanding DSC Deconvolution](../explanation/dsc-deconvolution.md) for theory
- [How to Use a Custom AIF](../how-to/use-custom-aif.md) for measured AIF
- [How to Export Results in BIDS Format](../how-to/export-bids.md) for the export options
- [DCE-MRI Tutorial](dce-analysis.md) for pharmacokinetic analysis
