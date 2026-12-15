# How to Load Perfusion Data

Load perfusion MRI data from different vendors and formats.

You need one of these: a NIfTI file (3D or 4D, with an optional JSON sidecar of the same name), a DICOM directory, or a BIDS dataset.
Each loader returns a [`PerfusionDataset`](../reference/common/dataset.md): `data` with shape `(x, y, z, t)`, `time_points` in seconds, `affine`, and `acquisition_params` (TR and TE in ms).
The classes of `acquisition_params` are in [`osipy.common.types`](../reference/common/types.md):

- `load_nifti()` and `load_bids()` return the class of the modality (for example `DCEAcquisitionParams`) when they find a sidecar. Without a sidecar and without the `acquisition_params` argument, `load_nifti()` returns the generic `AcquisitionParams`.
- `load_dicom_series()` returns the generic `AcquisitionParams` with `tr`, `te`, `flip_angle` and `field_strength`. For a list of VFA series, it returns `DCEAcquisitionParams` with the list `flip_angles`.

The NIfTI and BIDS examples use files in the current directory: `dce.nii.gz` and `dsc.nii.gz` with their sidecars, `dwi.nii.gz`, `dwi.bval`, and the ASL dataset `bids_dataset/`.
The DICOM examples need your own DICOM directory, here `dicom_dir`.

??? example "Make example data"

    ```python
    import json
    from pathlib import Path

    import nibabel as nib
    import numpy as np

    rng = np.random.default_rng(0)


    def write(path, shape, sidecar=None):
        """Write a random image and, with `sidecar`, the JSON file of the same name."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(rng.random(shape, dtype=np.float32), np.diag([2.0, 2.0, 3.0, 1.0])), path)
        if sidecar:
            path.with_name(path.name.replace(".nii.gz", ".json")).write_text(json.dumps(sidecar))


    write("dce.nii.gz", (8, 8, 4, 10), {"RepetitionTime": 0.005, "RepetitionTimePreparation": 3.0, "EchoTime": 0.002, "FlipAngle": 15})
    write("dsc.nii.gz", (8, 8, 4, 10), {"RepetitionTime": 1.5, "EchoTime": 0.03})
    write("dwi.nii.gz", (8, 8, 4, 6))
    Path("dwi.bval").write_text("0 10 50 100 400 800\n")

    asl = {
        "ArterialSpinLabelingType": "PCASL",
        "PostLabelingDelay": 1.8,
        "LabelingDuration": 1.8,
        "RepetitionTimePreparation": 4.0,
        "MagneticFieldStrength": 3,
        "M0Type": "Separate",
        "BackgroundSuppression": False,
    }
    for sub in ("01", "02"):
        perf = f"bids_dataset/sub-{sub}/perf"
        write(f"{perf}/sub-{sub}_asl.nii.gz", (8, 8, 4, 6), asl)
        write(f"{perf}/sub-{sub}_m0scan.nii.gz", (8, 8, 4), {"RepetitionTimePreparation": 10.0})
        Path(f"{perf}/sub-{sub}_aslcontext.tsv").write_text("volume_type\n" + "control\nlabel\n" * 3)
    Path("bids_dataset/dataset_description.json").write_text('{"Name": "example", "BIDSVersion": "1.8.0"}')
    ```

## Quick Start

The examples of this page use these imports:

```python
from osipy.common.io import discover_dicom, load_bids, load_dicom_series, load_nifti
from osipy.common.types import Modality
```

Use the loader that matches your input:

=== "NIfTI"

    ```python
    dataset = load_nifti("dce.nii.gz", modality=Modality.DCE)
    print(dataset.shape, dataset.time_points[:3])
    ```

    The loader reads the sidecar `dce.json`. The output is `(8, 8, 4, 10) [0. 3. 6.]`.

=== "DICOM"

    <!-- no-run: needs a DICOM folder -->
    ```python
    series = discover_dicom("dicom_dir")
    dataset = load_dicom_series(series[0], modality=Modality.DCE)
    ```

    `discover_dicom()` finds the series and reads no pixel data. `load_dicom_series()` loads the series that you select (see [DICOM: Discover, Then Load](#dicom-discover-then-load)).

=== "BIDS"

    ```python
    dataset = load_bids("bids_dataset", subject="01", modality=Modality.ASL)
    ```

## Which Function to Use

| Format | Extension | Loader | Notes |
|--------|-----------|--------|-------|
| NIfTI | `.nii`, `.nii.gz` | `load_nifti()` | Reads the JSON sidecar that has the same name as the image file |
| DICOM | `.dcm`, `.IMA`, enhanced | `discover_dicom()` + `load_dicom_series()` | Two steps, thus you see the series before the load |
| BIDS | Directory | `load_bids()`, `load_bids_with_m0()`, `load_asl_context()` | Metadata from the sidecars |

!!! warning "Time axis of a 4D NIfTI"

    The time axis is the volume index multiplied by the `RepetitionTimePreparation` value of the sidecar.
    If that key is absent, the loader uses `RepetitionTime`. If the two keys are absent, it uses the time step of the NIfTI header.

    For DCE data, make sure that this value is the time between two dynamic volumes. Examine `dataset.time_points[:3]`.
    If the sidecar holds only the TR of the excitation pulse (for example `0.005`), the time axis of the dataset is wrong.
    In that case, make the time array yourself, `time = np.arange(dataset.shape[-1]) * dt` with `dt` in seconds, and pass it as `time` to `fit_model()` or to the pipeline.

## DICOM: Discover, Then Load

`discover_dicom()` goes through the directory, groups the files by `SeriesInstanceUID`, and gives each series a `role_hint` from the headers. It reads no pixel data.
Print the series before you load one:

<!-- no-run: needs a DICOM folder -->
```python
series = discover_dicom("dicom_dir")
for s in series:
    print(s.series_number, s.description, s.role_hint, s.n_temporal_positions)
```

For a study with one dynamic series of 5 time points and a per-timepoint export of 4 frames, the output is:

```text
5 DCE_dynamic dynamic 5
10 TWIST_TT=0.0s dynamic_frame 0
11 TWIST_TT=4.5s dynamic_frame 0
12 TWIST_TT=9.0s dynamic_frame 0
13 TWIST_TT=13.5s dynamic_frame 0
```

| Hint | Meaning |
|------|---------|
| `dynamic` | One series that contains all timepoints (indexed by `TemporalPositionIdentifier`). |
| `dynamic_frame` | One 3D volume that is **one timepoint** of a dynamic acquisition exported as one series for each frame (for example Siemens TWIST and TWIST-VIBE, with a `TT=X.Xs` suffix on the `SeriesDescription`). The frames of one acquisition share a `group_key`. |
| `vfa` | Single flip-angle structural, part of a VFA T1 mapping set. |
| `t1_look_locker` | Look-Locker T1 mapping series. |
| `unknown` | Anything else (structurals, localizers, non-image objects). |

Role hints are hints. You can select by each `SeriesInfo` attribute. Pass the selection that matches the output of `discover_dicom()` to `load_dicom_series()`:

| Output of `discover_dicom()` | Selection |
|------------------------------|-----------|
| One `dynamic` series | `next(s for s in series if s.role_hint == "dynamic")` |
| Many `dynamic_frame` series | `[s for s in series if s.role_hint == "dynamic_frame"]` |
| The series of a VFA set | `[s for s in series if s.role_hint == "vfa"]` |
| A `SeriesInstanceUID` that you know | `next(s for s in series if s.uid == uid)` |

For one `SeriesInfo`, `load_dicom_series()` returns a 3D or 4D `PerfusionDataset`.
For a list of per-timepoint `SeriesInfo`, it sorts the frames by their time and stacks them into one 4D dataset with a time vector.

### Load a VFA Set and Run the DCE Pipeline

For a list of `vfa` series, `load_dicom_series()` returns one dataset with the list `flip_angles`. Give it to the DCE pipeline as the T1 data:

<!-- no-run: needs a DICOM folder with VFA series and a dynamic series -->
```python
import osipy
from osipy.dce import DCEAcquisitionParams

series = osipy.discover_dicom("dicom_dir")
perf = osipy.load_dicom_series(
    next(s for s in series if s.role_hint == "dynamic"),
    modality=osipy.Modality.DCE,
)
vfa = osipy.load_dicom_series(
    [s for s in series if s.role_hint == "vfa"],
    modality=osipy.Modality.DCE,
)

config = osipy.DCEPipelineConfig(
    acquisition_params=DCEAcquisitionParams(
        tr=perf.acquisition_params.tr,
        te=perf.acquisition_params.te,
        flip_angles=[perf.acquisition_params.flip_angle],
        baseline_frames=5,
        relaxivity=4.5,
    ),
)
result = osipy.DCEPipeline(config).run(
    perf,
    time=perf.time_points,
    t1_data=vfa,
    flip_angles=vfa.acquisition_params.flip_angles,
    tr=vfa.acquisition_params.tr,
)
```

Set `baseline_frames` and `relaxivity` to the values of your acquisition and contrast agent.

## Check the Metadata of Each Modality

### DCE-MRI

The fit needs TR (`RepetitionTime`) and the flip angle (`FlipAngle`):

```python
dataset = load_nifti("dce.nii.gz", modality=Modality.DCE)
print(dataset.acquisition_params.tr, dataset.acquisition_params.flip_angles)  # 5.0 [15.0]
```

The two loaders keep the flip angle in different attributes.
`load_nifti()` puts the `FlipAngle` value of the sidecar in the list `flip_angles`.
`load_dicom_series()` puts the flip angle of one series in `flip_angle`.

### DSC-MRI

The analysis needs TE (`EchoTime`) and TR (`RepetitionTime`):

```python
dataset = load_nifti("dsc.nii.gz", modality=Modality.DSC)
print(dataset.acquisition_params.te, dataset.acquisition_params.tr)  # 30.0 1500.0
```

### ASL

```python
from osipy.common.io import load_asl_context, load_bids_with_m0

# ASL series and M0 calibration image
asl_data, m0_data = load_bids_with_m0("bids_dataset", subject="01")

# Volume types (control/label order)
context = load_asl_context("bids_dataset", subject="01")
print(sorted(set(context)))  # ['control', 'label']

params = asl_data.acquisition_params
print(params.labeling_type, params.pld, params.labeling_duration)  # LabelingType.PCASL 1800.0 1800.0
```

`pld` and `labeling_duration` are in ms.

**Required BIDS metadata** (per [BIDS ASL appendix](https://bids-specification.readthedocs.io/en/stable/appendices/arterial-spin-labeling.html)):

For all ASL types:

- `ArterialSpinLabelingType` (PCASL, PASL, or CASL)
- `PostLabelingDelay`

For PCASL / CASL, additionally:

- `LabelingDuration`

For PASL, additionally (instead of `LabelingDuration`):

- `BolusCutOffFlag`
- when `BolusCutOffFlag` is `true`: `BolusCutOffTechnique` and `BolusCutOffDelayTime`

**ASL-BIDS Files:**

- `*_asl.nii.gz`: ASL timeseries
- `*_asl.json`: Sidecar with parameters
- `*_aslcontext.tsv`: Volume types (control, label, m0scan, deltam)
- `*_m0scan.nii.gz`: Separate M0 calibration (optional)

### IVIM

The loaders do not read `.bval` files. Read the file yourself and pass the b-values in `acquisition_params`:

```python
import numpy as np

from osipy.common.types import IVIMAcquisitionParams

dataset = load_nifti(
    "dwi.nii.gz",
    modality=Modality.IVIM,
    acquisition_params=IVIMAcquisitionParams(b_values=np.loadtxt("dwi.bval")),
)
print(dataset.acquisition_params.b_values)  # [  0.  10.  50. 100. 400. 800.]
```

Without `acquisition_params`, `load_nifti()` reads the b-values only from the sidecar keys `bValues` or `DiffusionBValue`. These keys are not part of BIDS.
In the CLI, give the b-values with `data.b_values` or `data.b_values_file`.

!!! warning "Default b-values"

    If a sidecar is present and it has no b-values, `load_nifti()` uses a default list of 15 b-values and gives no message.
    These values are not the b-values of your data. Always pass the b-values as the example shows.

## BIDS Batch Processing

Find the subject directories and call `load_bids()` for each subject. osipy does not use `pybids`.

```python
from pathlib import Path

bids_dir = Path("bids_dataset")
subjects = sorted(d.name[4:] for d in bids_dir.glob("sub-*") if d.is_dir())

for subject in subjects:
    dataset = load_bids(bids_dir, subject=subject, modality=Modality.ASL, interactive=False)
    print(subject, dataset.shape, dataset.acquisition_params.pld)
```

The first line of the output is `01 (8, 8, 4, 6) 1800.0`.
`interactive=False` stops the prompt for a parameter that the sidecar does not have.

## Loading DICOM via the CLI

The CLI loads DICOM without a setting: `data.format` is `auto` by default, and the CLI uses the same discovery and load steps.

```yaml
modality: dce
data:
  format: dicom  # optional
```

```bash
osipy config.yaml /path/to/dicom_dir/
```

The path can be one series directory, a study directory with a subdirectory for each series, or a per-timepoint export.
For DCE, the CLI also finds the VFA series (`role_hint == "vfa"`) and uses them for T1 mapping.
For the pipeline keys, see [How to Run a Pipeline from YAML (CLI)](run-pipeline-cli.md).

## Metadata Priority

When you load NIfTI or BIDS data, osipy resolves metadata in this priority order:

1. Explicit `acquisition_params=` argument (highest priority, `load_nifti()` only)
2. BIDS sidecar JSON
3. User prompt for a missing required parameter, when `interactive=True`
4. Default values (lowest priority)

When you load DICOM data, osipy reads TR, TE, flip angle, and field
strength from the standard DICOM tags. osipy does not read vendor private
tags for metadata. It reads only the Philips private scale tags, to scale
pixel values. For the tags that osipy reads, see the
[Vendor DICOM Tag Reference](../reference/vendor-dicom-tags.md).

## Common BIDS Fields for Perfusion

| Field | Description | Modality |
|-------|-------------|----------|
| `RepetitionTime` | TR in seconds | All |
| `EchoTime` | TE in seconds | All |
| `FlipAngle` | Flip angle in degrees | DCE |
| `ArterialSpinLabelingType` | PASL, CASL, PCASL | ASL |
| `LabelingDuration` | Label duration in seconds | ASL |
| `PostLabelingDelay` | PLD in seconds | ASL |
| `M0Type` | `Included`, `Separate`, `Estimate`, `Absent` (BIDS 1.8+) | ASL |
| `_dwi.bval` (sibling file) | b-values, space-delimited s/mm² (not a JSON field). osipy does not read this file, see [IVIM](#ivim) | IVIM/DWI |

## Troubleshooting

**"Data directory not found"**

- Check that subject/session directories exist
- osipy checks both `sub-XX/perf/` and `sub-XX/` for ASL data

**"4D data requires time_points array"**

- Make sure that the sidecar JSON specifies TR
- Provide `RepetitionTime` or `RepetitionTimePreparation` in metadata

**`discover_dicom` returned no series**

- The directory contained no DICOM files, or all had unreadable headers
- Enable `INFO` logging to see the per-file rejection reasons

**Per-timepoint frames were not grouped into one 4D volume**

- `discover_dicom()` groups by `(StudyInstanceUID, rows, columns, stripped_description)`
- If your exporter does not strip the `TT=X.Xs` suffix, frames may not cluster. Examine `SeriesInfo.trigger_time_hint` to verify

## See Also

- [Vendor DICOM Tag Reference](../reference/vendor-dicom-tags.md)
- [BIDS Specification](https://bids-specification.readthedocs.io/)
