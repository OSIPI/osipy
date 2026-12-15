# How to Run a Complete Pipeline (Python API)

Run a full analysis from Python with one pipeline class for each modality.
A pipeline takes arrays and returns the maps in memory. It does not make a mask and it does not write files.

To run a pipeline from a config file with no Python code, see [How to Run a Pipeline from YAML](run-pipeline-cli.md).

## What Each Pipeline Takes

| Pipeline | Input | Shape | Unit |
|----------|-------|-------|------|
| DCE | `dce_data`: the signal. The first `baseline_frames` frames (default 5) are before the bolus | `(x, y, z, t)` | arbitrary |
| DCE | `time` | `(t,)` | seconds |
| DSC | `dsc_data`: the signal | `(x, y, z, t)` | arbitrary |
| DSC | `dsc_time` | `(t,)` | seconds |
| ASL | `label_data`, `control_data` | `(x, y, z, n)` | arbitrary |
| ASL | `m0_data` | `(x, y, z)` | arbitrary |
| IVIM | `dwi_data`: the signal | `(x, y, z, b)` | arbitrary |
| IVIM | `b_values` | `(b,)` | s/mm² |
| All | `mask` (optional): the voxels to fit | `(x, y, z)` | bool |

The pipelines for DCE, DSC and IVIM also accept a `PerfusionDataset` from a loader in place of the array (see [How to Load Perfusion Data](load-perfusion-data.md)).

??? example "Make example data"

    This script makes the inputs of the four pipelines, with 8 x 8 x 4 voxels.
    It also writes two NIfTI files for the section [Process Many Subjects](#process-many-subjects).

    ```python
    from pathlib import Path

    import nibabel as nib
    import numpy as np

    import osipy

    rng = np.random.default_rng(0)
    shape = (8, 8, 4)
    mask = np.ones(shape, dtype=bool)

    # DCE: SPGR signal, TR 5 ms, flip angle 15 degrees, T1 1400 ms, relaxivity 4.5 1/(mM s).
    # Ktrans = 0.10 1/min, ve = 0.20, vp = 0.02. The bolus arrives after 5 baseline frames (17.5 s).
    time = np.arange(60) * 3.5  # seconds
    my_aif = np.concatenate([np.zeros(5), osipy.ParkerAIF()(time).concentration[:-5]])  # mM, (t,)
    truth = np.tile([[0.10], [0.20], [0.02]], (1, 256))
    model = osipy.DCE_MODELS.create("extended_tofts")
    concentration = model.predict_batch(time, my_aif, truth, np).T.reshape(*shape, 60)  # mM
    e1 = np.exp(-0.005 * (1 / 1.4 + 4.5 * concentration))
    angle = np.deg2rad(15.0)
    dce_data = 1000 * np.sin(angle) * (1 - e1) / (1 - np.cos(angle) * e1)
    dce_data *= 1 + 0.002 * rng.standard_normal(dce_data.shape)

    # DSC: gradient-echo signal, TE 30 ms, 10 baseline frames, one arterial voxel.
    dsc_time = np.arange(60) * 1.5  # seconds
    t_bolus = np.clip(dsc_time - 15, 0, None)
    bolus = t_bolus**3 * np.exp(-t_bolus / 1.5)
    tissue = np.convolve(bolus, np.exp(-dsc_time / 4.0))[:60]
    delta_r2 = (10 + 10 * rng.random((*shape, 1))) * tissue / tissue.max()  # 1/s
    delta_r2[1, 1, 1] = 60 * bolus / bolus.max()
    dsc_data = 1000 * np.exp(-0.030 * delta_r2) * (1 + 0.002 * rng.standard_normal(delta_r2.shape))

    # ASL: 10 label volumes, 10 control volumes and M0.
    control_data = 1000 + rng.standard_normal((*shape, 10))
    label_data = control_data - 8.0
    m0_data = np.full(shape, 1000.0)

    # IVIM: D = 1.0e-3 mm²/s, D* = 2.0e-2 mm²/s, f = 0.15.
    b_values = np.array([0, 10, 20, 50, 100, 200, 400, 800.0])  # s/mm²
    dwi_data = 1000 * (0.85 * np.exp(-b_values * 1.0e-3) + 0.15 * np.exp(-b_values * 2.0e-2))
    dwi_data = dwi_data * (1 + 0.005 * rng.standard_normal((*shape, 8)))

    # Two subjects for the batch section. The header holds the frame interval (3.5 s).
    for subject in ("sub-01", "sub-02"):
        image = nib.Nifti1Image(dce_data.astype(np.float32), np.eye(4))
        image.header.set_zooms((1, 1, 1, 3.5))
        folder = Path("bids_dataset") / subject / "perf"
        folder.mkdir(parents=True, exist_ok=True)
        nib.save(image, folder / f"{subject}_dce.nii.gz")
    ```

## Quick Start: One Function

`run_analysis()` runs the pipeline of the modality that you name.
The other keyword arguments go to the config and to the `run()` method of that pipeline:

```python
import numpy as np

import osipy
from osipy.dce import DCEAcquisitionParams

acquisition = DCEAcquisitionParams(
    tr=5.0,              # ms
    flip_angles=[15.0],  # degrees, the dynamic series
    t1_assumed=1400.0,   # ms
    baseline_frames=5,
)
result = osipy.run_analysis(
    dce_data,
    modality="dce",  # or "dsc", "asl", "ivim"
    time=time,       # seconds
    acquisition_params=acquisition,
    fit_delay=True,
)
ktrans = result.parameter_maps["Ktrans"].values
print(f"Median Ktrans: {np.median(ktrans[result.quality_mask]):.3f} 1/min")
```

For the example data, the block prints `Median Ktrans: 0.100 1/min`, which is the true value.

!!! warning "Spelling of the modality"

    A `modality` string that is not `dce`, `dsc`, `asl` or `ivim` selects the DCE pipeline and gives no message.

## Run the Pipeline of a Modality

Each pipeline has a config class and a `run()` method.
A selection in a config is a registry name or the config of a component with its options.

=== "DCE"

    ```python
    config = osipy.DCEPipelineConfig(
        model="extended_tofts",
        aif="population",  # the Parker population AIF is the default model
        acquisition_params=acquisition,
        fit_delay=True,
    )
    pipeline = osipy.DCEPipeline(config)
    result = pipeline.run(dce_data, time)

    fit = result.fit_result
    delay = fit.parameter_maps["delay"].values[fit.quality_mask]
    print(f"Median delay: {np.median(delay):.1f} s")
    ```

    `fit_delay=True` fits the arterial delay of each voxel and adds the map `delay`, in seconds.
    The population AIF starts at time 0, and the bolus of the example data arrives after the baseline frames. The block prints `Median delay: 17.5 s`.
    For the same option in `fit_model()` and for a fixed AIF shift, see [AIF Timing Mismatch](handle-fitting-failures.md#aif-timing-mismatch).

    !!! warning "Signal without T1"

        If you give no `t1_data`, no `t1_map` and no `t1_assumed`, the pipeline does not convert the signal. It fits the input as concentration and gives no message.

    To use a T1 map that you have, pass `t1_map=` to `run()`.
    To compute the T1 map from variable flip angle (VFA) data, pass `t1_data=`, `flip_angles=` and `tr=` to `run()`. For a DICOM study with VFA series, see [How to Load Perfusion Data](load-perfusion-data.md).

=== "DSC"

    ```python
    from osipy.common.types import DSCAcquisitionParams
    from osipy.dsc import BSWConfig, OSVDConfig
    from osipy.pipeline import DSCPipeline, DSCPipelineConfig

    config = DSCPipelineConfig(
        acquisition_params=DSCAcquisitionParams(te=30.0, baseline_frames=10),
        leakage=BSWConfig(use_t1_correction=True, use_t2_correction=True),
        deconvolution=OSVDConfig(oscillation_index=0.035, default_threshold=0.2),
    )
    dsc_result = DSCPipeline(config).run(dsc_data, dsc_time, mask=mask)

    maps = dsc_result.perfusion_maps
    print(f"CBV mean: {maps.cbv.values[mask].mean():.2f} mL/100g")
    print(f"CBF mean: {maps.cbf.values[mask].mean():.1f} mL/100g/min")
    ```

    For the example data, the block prints a mean CBV of 50.77 mL/100g and a mean CBF of 1945.5 mL/100g/min. The example curves are not physiological.
    The deconvolution configs are `OSVDConfig`, `SSVDConfig`, `CSVDConfig` and `TikhonovConfig`. For no leakage correction, use `leakage="none"`.
    The pipeline finds the AIF in the voxels with the highest peak. To give the AIF, pass `aif_signal=` or `aif_voxels=` to `run()`.
    The pipeline has no normalization step. To get relative maps, call `osipy.dsc.normalize_to_white_matter()` on the maps of the result.
    For the steps of the pipeline, see [DSC Deconvolution](../explanation/dsc-deconvolution.md#the-steps-of-the-dsc-pipeline).

=== "ASL"

    The defaults of `ASLAcquisitionParams` and `SinglePLDConfig` are the values of the consensus paper for healthy adults below 70 years (Alsop et al. 2015, doi:10.1002/mrm.25197, PMC4190138, Table 1). For older adults or clinical populations, use `pld=2000.0`.

    ```python
    from osipy.asl import ASLAcquisitionParams, LabelingType, SinglePLDConfig
    from osipy.pipeline import ASLPipeline, ASLPipelineConfig

    config = ASLPipelineConfig(
        acquisition_params=ASLAcquisitionParams(
            labeling_type=LabelingType.PCASL,
            labeling_duration=1800.0,  # ms
            pld=1800.0,                # ms
        ),
        quantification=SinglePLDConfig(
            t1_blood=1650.0,           # ms at 3 T (Alsop Table 3)
            labeling_efficiency=0.85,  # pCASL (Alsop Table 3)
        ),
        m0="single",                   # or a config: SingleM0Config(tr_m0=6000.0)
        difference="pairwise",
    )
    asl_result = ASLPipeline(config).run(label_data, control_data, m0_data)

    cbf = asl_result.cbf_result.cbf_map.values
    print(f"CBF mean: {cbf[asl_result.cbf_result.quality_mask].mean():.1f} mL/100g/min")
    ```

    For the example data, the block prints `CBF mean: 68.3 mL/100g/min`.

=== "IVIM"

    ```python
    from osipy.common.fitting import LMFitterConfig
    from osipy.ivim import SegmentedFittingConfig
    from osipy.pipeline import IVIMPipeline, IVIMPipelineConfig

    config = IVIMPipelineConfig(
        model="biexponential",
        fitting=SegmentedFittingConfig(
            b_threshold=200.0,
            fitter=LMFitterConfig(max_iterations=500),
        ),
    )
    ivim_result = IVIMPipeline(config).run(dwi_data, b_values)

    ivim_fit = ivim_result.fit_result
    valid = ivim_fit.quality_mask
    print(f"D mean: {ivim_fit.d_map.values[valid].mean() * 1e3:.3f} x10^-3 mm²/s")
    print(f"f mean: {ivim_fit.f_map.values[valid].mean():.3f}")
    ```

    For the example data, the block prints a mean D of 0.998 x10^-3 mm²/s and a mean f of 0.151. The true values are 1.000 x10^-3 mm²/s and 0.150.

## Read and Save the Results

The result of each pipeline has the property `parameter_maps`. It is a dict of `ParameterMap` objects, with the OSIPI symbol as the key:

| Pipeline result | Keys |
|-----------------|------|
| `DCEPipelineResult` | The keys of `fit_result.parameter_maps`, for example `Ktrans`, `ve`, `vp` |
| `DSCPipelineResult` | `CBV`, `CBF`, `MTT`, and `TTP`, `Tmax`, `delay` when the deconvolution computes them |
| `ASLPipelineResult` | `CBF` |
| `IVIMPipelineResult` | `D`, `D*`, `f`, `S0` |

`run_analysis()` returns the same dict in `PipelineResult.parameter_maps`.

The pipelines write no files. To write the maps, use `save_nifti()` with the affine of your data.
This loop uses the file names of the CLI: the key in lower case, with `*` written as `_star`:

```python
from pathlib import Path

from osipy.common.io import save_nifti

out = Path("osipy_output")
out.mkdir(exist_ok=True)
affine = np.eye(4)  # the affine of your data
for name, parameter_map in result.parameter_maps.items():
    save_nifti(parameter_map, out / f"{name.lower().replace('*', '_star')}.nii.gz", affine=affine)
save_nifti(fit.quality_mask.astype(np.uint8), out / "quality_mask.nii.gz", affine=affine)
```

In DCE, `quality_mask` marks the voxels that osipy fitted. It is not an R² filter. In DSC, ASL and IVIM, the mask also removes voxels with values out of range (for example a CBF that is not positive, or D* not larger than D). No modality applies an R² limit.
For statistics of reliable voxels, add an R² threshold:

```python
reliable = fit.quality_mask & (fit.r_squared_map >= 0.5)
print(f"Median Ktrans: {np.median(fit.parameter_maps['Ktrans'].values[reliable]):.3f} 1/min")
```

For the example data, the block prints `Median Ktrans: 0.100 1/min`.

## Use Your Own Mask or AIF

`DCEPipeline` has no methods to override. Pass your mask and your AIF to `run()`.
The mask selects the voxels to fit. An AIF from the caller has precedence over the AIF source of the config:

```python
my_mask = mask.copy()
my_mask[0] = False  # 224 of 256 voxels

# my_aif: the AIF in mM, one value for each time point
result = pipeline.run(dce_data, time, mask=my_mask, aif=my_aif)
print(f"Fitted voxels: {result.fit_result.quality_mask.sum()}")
```

The block prints `Fitted voxels: 224`.
To add an AIF source or a different component, see [Add DCE Component](add-pharmacokinetic-model.md).

## Process Many Subjects

Use one pipeline for all subjects. `data.time_points` is the time axis that the loader made, in seconds (see [How to Load Perfusion Data](load-perfusion-data.md#which-function-to-use)):

```python
results = {}
for subject_dir in sorted(Path("bids_dataset").glob("sub-*")):
    subject = subject_dir.name
    data = osipy.load_nifti(subject_dir / "perf" / f"{subject}_dce.nii.gz")
    results[subject] = pipeline.run(data, data.time_points)
    print(f"{subject}: {results[subject].fit_result.quality_mask.sum()} fitted voxels")
```

For the example data, the block prints `256 fitted voxels` for `sub-01` and for `sub-02`.
An error in one subject stops the loop. To continue with the next subject, catch `osipy.common.exceptions.OsipyError` in the loop.

## See Also

- [DCE-MRI Tutorial](../tutorials/dce-analysis.md)
- [How to Export BIDS Results](export-bids.md)
- [How to Compare Multiple Models](fit-multiple-models.md)
