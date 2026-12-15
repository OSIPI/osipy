# How to Export Results in BIDS Format

Export analysis results in Brain Imaging Data Structure (BIDS) derivatives format.

!!! warning "Experimental Feature"

    `export_bids()` writes the parameter maps and one sidecar file. It writes no R² map and no quality mask.
    osipy does not check the output with the BIDS validator.

The examples use `concentration`, a float array of shape `(x, y, z, t)` in mM, `time`, a float array of shape `(t,)` in seconds, and `aif`, an `osipy.ArterialInputFunction` sampled at `time`.
They also use `result = osipy.fit_model("extended_tofts", concentration, aif, time)` and `affine`, the 4 x 4 affine of the source image (for example `osipy.load_nifti(path).affine`).

??? example "Make example data"

    ```python
    import numpy as np

    import osipy

    rng = np.random.default_rng(0)
    time = np.arange(60) * 2.0  # seconds
    artery = osipy.ParkerAIF()(np.clip(time - 10, 0, None)).concentration  # mM, bolus at 10 s
    truth = np.stack([rng.uniform(0.05, 0.4, 256), rng.uniform(0.1, 0.5, 256), rng.uniform(0.01, 0.1, 256)])
    model = osipy.DCE_MODELS.create("extended_tofts")  # parameters: Ktrans, ve, vp
    concentration = model.predict_batch(time, artery, truth, np).T.reshape(8, 8, 4, 60)  # mM, (x, y, z, t)
    concentration[3:5, 3:5, 1:3] = artery  # 8 arterial voxels
    truth_ktrans = truth[0].reshape(8, 8, 4)

    aif = osipy.ArterialInputFunction(time=time, concentration=artery, aif_type=osipy.AIFType.MEASURED)
    result = osipy.fit_model("extended_tofts", concentration, aif, time)
    affine = np.diag([2.0, 2.0, 3.0, 1.0])  # voxels of 2 x 2 x 3 mm
    ```

## Export the Maps

The maps of `fit_model()` and of the pipelines have an identity affine, not the affine of the source image.
`export_bids()` writes the affine of each map. Thus set the affine first, or the files lose the voxel size, the position and the orientation.

```python
import dataclasses

import osipy

maps = {
    name: dataclasses.replace(pmap, affine=affine)
    for name, pmap in result.parameter_maps.items()
}
out_dir = osipy.export_bids(maps, "derivatives/osipy", subject_id="01", session_id="01")
```

`export_bids()` returns the directory of the files, here `derivatives/osipy/sub-01/ses-01/perf`. Without `session_id`, the path and the file names have no `ses-` part.

- To export some of the maps, pass a dict with those maps: `{name: maps[name] for name in ("Ktrans", "ve")}`.
- To add your own keys to `*_perf.json`, pass `metadata`, for example `metadata={"aif_type": "parker"}`. The keys go to the top level of the file.

## Output Structure

```text
derivatives/osipy/
├── dataset_description.json
└── sub-01/
    └── ses-01/
        └── perf/
            ├── sub-01_ses-01_Ktrans.nii.gz
            ├── sub-01_ses-01_ve.nii.gz
            ├── sub-01_ses-01_vp.nii.gz
            └── sub-01_ses-01_perf.json
```

`export_bids()` writes one NIfTI file for each map of `parameter_maps`. The file name has the key of the map.
The file `*_perf.json` holds the units, the model, the fitting method, the reference and the statistics of each map, and your `metadata`.
To save the R² map and the quality mask, use `save_nifti()` as the [DCE pipeline example](run-complete-pipeline.md#read-and-save-the-results) shows.

`export_bids()` writes `dataset_description.json` if the file does not exist. You can add `SourceDatasets` to this file.

!!! warning "Use one call for each subject and session"

    A second call for the same subject and session writes `*_perf.json` again, with only the maps of that call.
    It does not remove the map files of the first call, and it replaces a map file that has the same key.

## Export Other Modalities

`export_bids()` takes the `ParameterMap` objects of each modality. Make the `parameter_maps` dict from the result:

| Modality | Result | `parameter_maps` |
|----------|--------|------------------|
| DSC | `perfusion_maps = osipy.compute_perfusion_maps(...)` | `{"CBV": perfusion_maps.cbv, "CBF": perfusion_maps.cbf, "MTT": perfusion_maps.mtt}` |
| ASL | `cbf_result = osipy.quantify_cbf(...)` | `{"CBF": cbf_result.cbf_map}` |
| IVIM | `ivim_result = osipy.fit_ivim(...)` | `{"D": ivim_result.d_map, "D_star": ivim_result.d_star_map, "f": ivim_result.f_map}` |

Each call writes one `*_perf.json` for the subject and session. Thus give each modality its own `output_dir`.

## Export Several Subjects

Call `export_bids()` one time for each subject. The example reads a concentration image (mM) for each subject.
`aif` and `time` are the AIF and the time points of the acquisition, the same for each subject.

??? example "Make example files"

    ```python
    from pathlib import Path

    import nibabel as nib

    for subj in ("02", "03"):
        Path(f"sub-{subj}/perf").mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(concentration, affine), f"sub-{subj}/perf/concentration.nii.gz")
    ```

```python
for subj in ("02", "03"):
    data = osipy.load_nifti(f"sub-{subj}/perf/concentration.nii.gz")
    result = osipy.fit_model("extended_tofts", data.data, aif, time)
    maps = {
        name: dataclasses.replace(pmap, affine=data.affine)
        for name, pmap in result.parameter_maps.items()
    }
    osipy.export_bids(maps, "derivatives/osipy", subject_id=subj, session_id="01")
```

## See Also

- [How to Load Perfusion Data](load-perfusion-data.md)
- [BIDS Derivatives Specification](https://bids-specification.readthedocs.io/en/stable/derivatives/introduction.html)
