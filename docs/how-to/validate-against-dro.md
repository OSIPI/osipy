# How to Validate Against a DRO

Compare the parameter maps of a fit with the true values of a digital reference object (DRO).

You need two inputs:

- The computed maps: `result.parameter_maps` of a fit, or a dict of arrays `(x, y, z)`.
- The reference: a folder with one NIfTI file `(x, y, z)` for each true parameter map, or a dict of arrays with the same keys and shapes as the computed maps.

The examples use the inputs of a DCE fit (`concentration` in mM, `time` in seconds, `aif`) and the reference folder `dro/`.

??? example "Make example data"

    The curves are Extended Tofts curves without noise. The script writes the true maps and a mask of the tissue voxels in `dro/`.

    ```python
    from pathlib import Path

    import nibabel as nib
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
    tissue = np.ones((8, 8, 4), dtype=np.uint8)
    tissue[3:5, 3:5, 1:3] = 0
    Path("dro").mkdir(exist_ok=True)
    for name, values in zip(("Ktrans", "ve", "vp"), truth):
        nib.save(nib.Nifti1Image(values.reshape(8, 8, 4), np.eye(4)), f"dro/{name}.nii.gz")
    nib.save(nib.Nifti1Image(tissue, np.eye(4)), "dro/mask.nii.gz")
    ```

## Load the Reference

`load_dro()` reads a folder. It finds the maps by the file names: a name that contains `Ktrans`, `ve`, `vp`, `CBF` or `Diff` (for D).
A file with `mask` in its name is the mask of the voxels to compare:

```python
from osipy.common.validation import load_dro, validate_against_dro

dro = load_dro("dro")
print(sorted(dro.parameters), int(dro.mask.sum()))
```

For the example data, the block prints `['Ktrans', 've', 'vp'] 248`.
The [OSIPI DCE-MRI DRO](https://osf.io/u7a6f/) has maps for Ktrans and vp only.

## Compare the Maps

Fit the data, and compare the maps of the result with the reference:

```python
import osipy.dce

result = osipy.dce.fit_model("extended_tofts", concentration, aif, time)
report = validate_against_dro(computed=result.parameter_maps, reference=dro)
print(report.summary())
```

For the example data, the block prints:

```text
Validation Report: dro
Overall: PASS

Parameter Results:
  Ktrans: 100.0% within tolerance [PASS]
  ve: 100.0% within tolerance [PASS]
  vp: 100.0% within tolerance [PASS]
```

`validate_against_dro()` compares the parameters that are in the two inputs.
A voxel is within tolerance if its absolute error or its relative error is within the tolerance of the parameter.
The report passes if 95 % or more of the voxels of each parameter are within tolerance.
For the tolerances and the results that the report holds, see [OSIPI Standards](../explanation/osipi-standards.md#validation-reports).
To use different tolerances, give the `tolerances` argument. To use a different mask, give the `mask` argument.

## Read the Report

```python
print(f"Overall pass: {report.overall_pass}")
for name, rate in report.pass_rate.items():
    max_error = report.get_statistics(name)["max_absolute_error"]
    print(f"{name}: pass rate {rate:.1%}, largest absolute error {max_error:.1e}")
```

For the example data, each pass rate is 100.0%.

## Save the Report

`to_json()` returns the report as a JSON string. With a path, it also writes the file. `to_dict()` returns the same content as a dictionary:

```python
report.to_json("validation_report.json")
```

## See Also

- [OSIPI Standards](../explanation/osipi-standards.md)
- [How to Compare Multiple DCE Models](fit-multiple-models.md)
