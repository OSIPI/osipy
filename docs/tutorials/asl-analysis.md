# ASL CBF Quantification Tutorial

Quantify Cerebral Blood Flow (CBF) from Arterial Spin Labeling (ASL) MRI data: label/control differencing, M0 calibration and single-PLD quantification.

## Prerequisites

- Completed [Getting Started](getting-started.md) tutorial
- An ASL series and an M0 calibration image as NIfTI files, or the synthetic files of Step 1

## Background

Arterial Spin Labeling is a non-contrast MRI technique that magnetically labels arterial blood water as an endogenous tracer. The CBF is calculated from the difference between labeled and control images.

Parameters:

| Parameter | Symbol | Units | Description |
|-----------|--------|-------|-------------|
| Cerebral Blood Flow | CBF | mL/100g/min | Tissue perfusion rate |
| Labeling duration | τ | ms | Duration of labeling pulse |
| Post-labeling delay | PLD | ms | Wait time after labeling |

For theory details, see [Understanding ASL Physics](../explanation/asl-physics.md).

## Step 1: Load ASL Data

You need two NIfTI files. The ASL series has the shape `(x, y, z, 2 × n_pairs)`, with control and label volumes that alternate. The M0 calibration image has the shape `(x, y, z)` and the signal scale of the ASL series. You also need the labeling type, and the labeling duration and the post-labeling delay (PLD) in milliseconds.

??? example "Make example data"

    This script writes `asl_data.nii.gz`, shape `(12, 12, 4, 20)`, and `m0_calibration.nii.gz`, shape `(12, 12, 4)`, into the current directory. The CBF is 60 mL/100g/min in each voxel. The series is pCASL data with a labeling duration and a PLD of 1800 ms. It has 10 control-label pairs, with the control volume first. The M0 image has a TR of 6000 ms.

    ```python
    import numpy as np
    from osipy.common.io import save_nifti

    rng = np.random.default_rng(2)
    shape = (12, 12, 4)
    n_pairs = 10
    m0 = 1000.0 * (0.8 + 0.4 * rng.random(shape))
    cbf_true = 60.0 / 6000.0  # 60 mL/100g/min in mL/g/s
    alpha, lam, t1b, tau, pld = 0.85, 0.9, 1.65, 1.8, 1.8  # efficiency, mL/g, s, s, s

    # pCASL difference signal for M0 = 1
    ratio = 2 * alpha * cbf_true / lam * t1b * (np.exp(-pld / t1b) - np.exp(-(tau + pld) / t1b))

    # Control and label volumes alternate, with the control volume first
    control = m0[..., None] + rng.normal(0, 0.5, (*shape, n_pairs))
    label = m0[..., None] * (1 - ratio) + rng.normal(0, 0.5, (*shape, n_pairs))
    asl = np.stack([control, label], axis=-1).reshape(*shape, 2 * n_pairs)

    # M0 scan with TR = 6000 ms in tissue with T1 = 1330 ms: not fully relaxed
    m0_scan = m0 * (1 - np.exp(-6000.0 / 1330.0))

    save_nifti(asl, "asl_data.nii.gz", affine=np.eye(4))
    save_nifti(m0_scan, "m0_calibration.nii.gz", affine=np.eye(4))
    ```

```python
import numpy as np
import osipy

asl_dataset = osipy.load_nifti("asl_data.nii.gz")
m0_dataset = osipy.load_nifti("m0_calibration.nii.gz")
n_pairs = asl_dataset.shape[-1] // 2
assert m0_dataset.shape == asl_dataset.shape[:3]
```

The M0 array must have the shape `(x, y, z)`. If your M0 array has the shape `(x, y, z, 1)`, use `m0_dataset.data[..., 0]` in Step 3.

## Step 2: Compute the Difference Image

`compute_control_label_difference` needs the type of each volume. The example data starts with a control volume. For data that starts with a label volume, use `["label", "control"] * n_pairs`. Find the order of your data in the DICOM headers or in the BIDS sidecar.

```python
from osipy.asl import compute_control_label_difference

context = ["control", "label"] * n_pairs
delta_m = compute_control_label_difference(asl_dataset.data, context, method="pairwise")
print(f"ΔM range: {delta_m.min():.1f} to {delta_m.max():.1f}")
```

For the example data, the output is `ΔM range: 5.2 to 8.6`. The `pairwise` method subtracts each control-label pair and averages the differences.

!!! warning "Sign Convention"

    ΔM is control minus label, thus perfusion gives a positive ΔM. If most ΔM values are negative, the order in `context` is incorrect.

## Step 3: Calibrate M0 and Make a Mask

The M0 image gives the equilibrium magnetization, which the absolute CBF needs. The `voxelwise` method corrects each voxel of the M0 image for incomplete T1 recovery, from the TR of the M0 scan and the T1 of the tissue. `method` is a registry name (`"single"`, `"voxelwise"` or `"reference_region"`) or the config of a method.

`apply_m0_calibration` returns two arrays: the ratio ΔM/M0, which this tutorial does not use, and the corrected M0. A threshold on the corrected M0 is a stand-in for a brain mask. Use your own mask if you have one.

```python
from osipy.asl import VoxelwiseM0Config

m0_config = VoxelwiseM0Config(t1_tissue=1330.0, tr_m0=6000.0)  # ms, the defaults
_, m0_corrected = osipy.apply_m0_calibration(
    asl_data=delta_m, m0_image=m0_dataset.data, method=m0_config
)
brain_mask = m0_corrected > np.percentile(m0_corrected[m0_corrected > 0], 10)
```

!!! tip "No M0 Scan?"

    If the ASL series has a long TR and no background suppression, the mean control image is a stand-in for M0. Use it in place of `m0_corrected` in Step 4:

    ```python
    m0_proxy = asl_dataset.data[..., np.array(context) == "control"].mean(axis=-1)
    ```

## Step 4: Quantify CBF

The acquisition parameters are the values that the scan fixes. The config of the quantification method holds the assumed constants. The values in this example are the defaults.

```python
from osipy.asl import ASLAcquisitionParams, LabelingType, SinglePLDConfig

acquisition = ASLAcquisitionParams(
    labeling_type=LabelingType.PCASL,
    labeling_duration=1800.0,  # ms
    pld=1800.0,  # ms
)
quant_config = SinglePLDConfig(
    labeling_efficiency=0.85,
    t1_blood=1650.0,  # ms at 3T
    partition_coefficient=0.9,  # λ (mL/g)
)
```

The three main labeling types are pulsed ASL (PASL), continuous ASL (CASL), and pseudo-continuous ASL (pCASL):

| Parameter | PASL | CASL | pCASL |
|-----------|------|------|-------|
| labeling_duration | not used | τ | τ |
| bolus_duration | TI₁ | not used | not used |
| labeling_efficiency | 0.95-0.98 | 0.68-0.73 | 0.80-0.90 |
| Typical PLD | 0.8-1.2 s | 1.5-2.0 s | 1.5-2.0 s |

`quantify_cbf` returns an `ASLQuantificationResult` object. Its `cbf_map` is a `ParameterMap` with the array in `.values`.

```python
cbf_result = osipy.quantify_cbf(
    delta_m=delta_m,
    m0=m0_corrected,
    acquisition=acquisition,
    method=quant_config,
    mask=brain_mask,
)
cbf = cbf_result.cbf_map.values  # mL/100g/min

valid = cbf_result.quality_mask
print(f"CBF: {cbf[valid].mean():.1f} ± {cbf[valid].std():.1f} mL/100g/min")
```

```text
CBF: 60.0 ± 2.0 mL/100g/min
```

The true CBF of the example data is 60 mL/100g/min. `quality_mask` holds the mask voxels with a CBF between 0 and 200 mL/100g/min. It is not an R² filter. A CBF out of this range usually shows incorrect labeling parameters, an incorrect M0 calibration or motion.

| Tissue | Typical CBF (mL/100g/min) |
|--------|-------------------|
| Gray matter | 50-80 |
| White matter | 20-30 |
| Whole brain average | 40-60 |
| Tumor (enhancing) | 50-150+ |

## Step 5: Visualize the Results

```python
import matplotlib.pyplot as plt

z = cbf.shape[2] // 2
plt.imshow(cbf[:, :, z], cmap="hot", vmin=0, vmax=100)
plt.colorbar(label="CBF (mL/100g/min)")
plt.show()
```

For more plots, see [How to Visualize Parameter Maps](../how-to/visualize-parameter-maps.md).

## Step 6: Export Results

!!! warning

    BIDS derivative export is experimental. It is possible that the output is not fully BIDS compliant.

```python
osipy.export_bids(
    parameter_maps={"CBF": cbf_result.cbf_map},
    output_dir="derivatives/osipy",
    subject_id="01",
    session_id="01",
)
```

The call writes `derivatives/osipy/sub-01/ses-01/perf/sub-01_ses-01_CBF.nii.gz`, one sidecar `sub-01_ses-01_perf.json`, and `derivatives/osipy/dataset_description.json`.

## Run the Same Analysis from the Command Line

`osipy --dump-defaults asl > config.yaml` writes a config template, and `osipy config.yaml asl_data.nii.gz` runs it. The example data of this page needs two changes before the run:

- Set `acquisition.label_control_order` to `control_first`. The template has `label_first`. With the incorrect order, the CLI gives no error and no voxel has a valid CBF.
- Remove the `#` from the `data.m0_data` line and set the value to `m0_calibration.nii.gz`. Without an M0 image, the CLI uses M0 = 1.

The log then shows a mean CBF of 60 mL/100g/min. The CLI uses all voxels unless you set `data.mask`. For the other options, see [How to Run a Pipeline from YAML](../how-to/run-pipeline-cli.md).

## Next Steps

- [Understanding ASL Physics](../explanation/asl-physics.md) for deeper theory
- [How to Export Results in BIDS Format](../how-to/export-bids.md) for the export options
- [IVIM Tutorial](ivim-analysis.md) for another non-contrast technique
