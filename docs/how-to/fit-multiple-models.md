# How to Compare Multiple DCE Models

Fit two or more pharmacokinetic models to the same data and compare the fits.

The examples use three inputs:

- `concentration`: a float array `(x, y, z, t)`, in mM.
- `time`: a float array `(t,)`, in seconds.
- `aif`: an `osipy.common.aif.ArterialInputFunction` sampled at `time` (see [How to Use a Custom AIF](use-custom-aif.md)).

The last section also uses `tumor_mask`, a bool array `(x, y, z)`.

??? example "Make example data"

    The curves are Extended Tofts curves without noise, 60 frames of 2 s. Eight voxels hold the arterial curve.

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
    tumor_mask = np.zeros((8, 8, 4), dtype=bool)
    tumor_mask[5:, 5:, :] = True  # 36 voxels
    ```

## Available Models

| Registry name | Model | Parameters | Use Case |
|---------------|-------|------------|----------|
| `tofts` | Standard Tofts | Ktrans, ve | Simple exchange, low vp |
| `extended_tofts` | Extended Tofts | Ktrans, ve, vp | General use, tumors |
| `patlak` | Patlak | Ktrans, vp | Unidirectional influx |
| `2cum` | 2CUM | Fp, PS, vp | Unidirectional uptake, flow/permeability separation |
| `2cxm` | 2CXM | Fp, PS, ve, vp | High temporal resolution, full exchange |

## Fit All Models

Fit each model to the same data. The key of each result is the registry name:

```python
import numpy as np

import osipy.dce

models = ["tofts", "extended_tofts", "patlak", "2cum", "2cxm"]
results = {name: osipy.dce.fit_model(name, concentration, aif, time) for name in models}
```

## Compare the R² of the Models

`quality_mask` marks the voxels that a model fitted. It is not an R² filter.
Compare the models in the voxels that each model fitted:

```python
combined_mask = np.all([result.quality_mask for result in results.values()], axis=0)
print(f"Voxels fitted by all models: {combined_mask.sum()}")

for name, result in results.items():
    r2 = result.r_squared_map[combined_mask]
    print(f"{name:15s} R² = {r2.mean():.4f} ± {r2.std():.4f}")
```

For the example data, the mask has 256 voxels. The mean R² is 1.0000 for `extended_tofts`, which made the data, 0.8697 for `patlak` and 0.6487 for `tofts`.

## Compare with an Information Criterion

R² does not decrease when a model has more parameters. An information criterion adds a penalty for each parameter.

For a least-squares fit, the Akaike information criterion (AIC) is $n \ln(\mathrm{RSS}/n) + 2k$.
$n$ is the number of time points, $k$ is the number of fitted parameters, and RSS is the residual sum of squares.
This form assumes that the residuals are independent and Gaussian with one variance, and that the fit found the least-squares minimum.

osipy gives $R^2 = 1 - \mathrm{RSS}/\mathrm{TSS}$, thus $\mathrm{RSS} = (1 - R^2)\,\mathrm{TSS}$ and

$$
\mathrm{AIC} = n \ln(1 - R^2) + 2k + n \ln(\mathrm{TSS}/n)
$$

The total sum of squares (TSS) of a voxel is the same for each model, thus the last term has no effect on the comparison and the code omits it.
A lower AIC is better.

```python
n_points = time.size
aic = {}
for name, result in results.items():
    n_params = len(osipy.dce.DCE_MODELS.create(name).parameters)
    # RSS / TSS = 1 - R². The lower limit prevents log(0) for a perfect fit.
    rss_fraction = np.maximum(1 - result.r_squared_map, 1e-12)
    aic[name] = n_points * np.log(rss_fraction) + 2 * n_params
    print(f"{name:15s} k = {n_params}, mean AIC = {aic[name][combined_mask].mean():.1f}")
```

For the example data, `extended_tofts` has the lowest mean AIC (-1651.9). The next model is `patlak` (-195.7).
For the Bayesian information criterion (BIC), replace `2 * n_params` with `n_params * np.log(n_points)`.

## Select a Model for Each Voxel

Take the model with the lowest AIC in each voxel. The value -1 marks a voxel that not all models fitted:

```python
best = np.argmin(np.stack([aic[name] for name in models]), axis=0)  # index in `models`
best[~combined_mask] = -1

for index, name in enumerate(models):
    print(f"{name:15s} {(best == index).sum():4d} voxels")
```

For the example data, `extended_tofts` has 248 voxels and `patlak` has the 8 arterial voxels.
In an arterial voxel the two models fit the curve with vp = 1, and `patlak` has one parameter less.

## Compare the Fitted Parameters

Compare the estimates of a parameter that two models share:

```python
ktrans_tofts = results["tofts"].parameter_maps["Ktrans"].values[combined_mask]
ktrans_extended = results["extended_tofts"].parameter_maps["Ktrans"].values[combined_mask]
correlation = np.corrcoef(ktrans_tofts, ktrans_extended)[0, 1]
print(f"Ktrans correlation (tofts and extended_tofts): {correlation:.4f}")
```

For the example data, the correlation is -0.3508: the Standard Tofts model has no vp term, and it does not give the Ktrans of these curves.
For a scatter plot or a map of the two estimates, see [How to Visualize Parameter Maps](visualize-parameter-maps.md).

## Compare the Models in a Region

To compare the estimates in a region, for example a tumor, apply the region mask together with `combined_mask`.
The models `2cum` and `2cxm` give Fp and PS, not Ktrans:

```python
roi = tumor_mask & combined_mask
for name in ("tofts", "extended_tofts", "patlak"):
    ktrans = results[name].parameter_maps["Ktrans"].values[roi]
    r2 = results[name].r_squared_map[roi].mean()
    print(f"{name:15s} Ktrans = {ktrans.mean():.4f} ± {ktrans.std():.4f} 1/min, R² = {r2:.4f}, n = {roi.sum()}")
```

For the example data, the region has 36 voxels with a true mean Ktrans of 0.2321 1/min. `extended_tofts` gives 0.2321, `tofts` gives 0.6269 and `patlak` gives 0.1184.

## Compare Models with the CLI

One CLI run fits one model, thus make one config for each model.
Copy the config and change `pipeline.model.method` in each copy (`tofts`, `extended_tofts`, `patlak`, `2cum` or `2cxm`).
For a NIfTI file, the config must also have `pipeline.acquisition.t1_assumed`, `tr` and `flip_angles` (see [How to Run a Pipeline from YAML](run-pipeline-cli.md#create-a-config-file)).

```bash
osipy config_tofts.yaml data.nii.gz -o results/tofts/
osipy config_extended_tofts.yaml data.nii.gz -o results/extended_tofts/
osipy config_patlak.yaml data.nii.gz -o results/patlak/
```

Compare the `Parameter statistics` lines of the logs and the maps of the three folders.
With the example data and the config of the CLI page, the mean Ktrans is 0.1316 1/min for `tofts`, 0.1001 for `extended_tofts` (the true value is 0.10) and 0.0518 for `patlak`.
The CLI writes no R² map. To compare R² or AIC, use the Python API.

## See Also

- [Understanding Pharmacokinetic Models](../explanation/pharmacokinetic-models.md)
- [DCE-MRI Tutorial](../tutorials/dce-analysis.md)
- [How to Handle Fitting Failures](handle-fitting-failures.md)
