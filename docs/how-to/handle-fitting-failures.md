# How to Handle Fitting Failures

Find the voxels where a fit failed, find the cause, and fit them again.

The examples use the inputs of a DCE fit:

- `concentration`: a float array `(x, y, z, t)`, in mM.
- `time`: a float array `(t,)`, in seconds.
- `aif`: an `osipy.ArterialInputFunction` sampled at `time` (see [How to Use a Custom AIF](use-custom-aif.md)).

Two sections use more inputs: `signal`, the DCE signal `(x, y, z, t)` before the conversion to concentration, and `mask`, a bool array `(x, y, z)` of the voxels to fit.

??? example "Make example data"

    The curves are Extended Tofts curves without noise, 60 frames of 2 s. Eight voxels hold the arterial curve, and `mask` excludes them.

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
    signal = 1000.0 * (1 + 0.3 * concentration) + rng.standard_normal(concentration.shape)  # a.u.
    mask = np.ones((8, 8, 4), dtype=bool)
    mask[3:5, 3:5, 1:3] = False  # tissue only
    ```

## Identify Fitting Failures

`quality_mask` marks the voxels that the fitter fitted. It is not a quality filter: a voxel with a bad fit is also `True`.
Use R² to find the failed fits.
The example fits the Standard Tofts model, which cannot describe the example data, thus some fits fail:

```python
import numpy as np

import osipy

result = osipy.fit_model("tofts", concentration, aif, time)

fitted = result.quality_mask
r_squared = result.r_squared_map

# A failed fit: R² is not finite, or it is below the threshold
failed = fitted & (~np.isfinite(r_squared) | (r_squared < 0.5))
reliable = fitted & ~failed

print(f"Fitted voxels: {fitted.sum()}")
print(f"Reliable fits: {reliable.sum()} ({100 * reliable.mean():.1f}%)")
print(f"Failed fits:   {failed.sum()}")
print(f"R² of the fitted voxels: mean {np.nanmean(r_squared[fitted]):.4f}, min {np.nanmin(r_squared[fitted]):.4f}")
```

For the example data, the fit has 256 fitted voxels and 52 failed fits, and the mean R² is 0.6487.

## Find the Cause

Each section below is independent and starts from `result` of the block above.

| Symptom | Possible cause |
|---------|----------------|
| All fits fail, Ktrans is at a bound (0 or 5.0) | [Incorrect time units](#incorrect-time-units) |
| R² is low everywhere, the tissue curves do not follow the AIF | [AIF timing mismatch](#aif-timing-mismatch) |
| Good fits in some regions, bad fits in others | [Inappropriate model](#inappropriate-model) |
| Parameters at a bound | [Values at a bound](#values-at-a-bound) |
| Low R², many failed voxels, noisy maps | [Poor signal quality](#poor-signal-quality) |
| Errors or NaN in the result | [Negative concentrations](#negative-concentrations) |

### Incorrect Time Units

The time array must be in seconds. Print its first and last values:

```python
print(time[:5], time[-5:])
```

The example data gives `[0. 2. 4. 6. 8.] [110. 112. 114. 116. 118.]`: 60 frames of 2 s.
If your array is in minutes, multiply it by 60. If it is in milliseconds, divide it by 1000.

### AIF Timing Mismatch

Plot the arterial input function (AIF) together with the tissue curve of the voxel that has the lowest R²:

```python
import matplotlib.pyplot as plt

x, y, z = np.unravel_index(np.nanargmin(result.r_squared_map), result.r_squared_map.shape)
curve = concentration[x, y, z]

fig, ax = plt.subplots()
ax.plot(time, aif.concentration, "r-", label="AIF")
ax.plot(time, curve / curve.max() * aif.concentration.max(), "b-", label="Tissue (scaled)")
ax.set_xlabel("Time (s)")
ax.legend()
plt.show()
```

If the tissue curve starts later than the AIF, fit the arterial delay of each voxel:

```python
result_delay = osipy.fit_model("extended_tofts", concentration, aif, time, fit_delay=True)

delay = result_delay.parameter_maps["delay"].values[result_delay.quality_mask]
print(f"Estimated delay: {delay.min():.1f} to {delay.max():.1f} s")
```

The delay is in seconds. The example data has no delay, and each estimate is 0.0 s.
In a pipeline, set `fit_delay=True` in `DCEPipelineConfig`. In the CLI, set `fitting.fit_delay: true`.

If you know the delay, shift the AIF with `shift_aif` and fit with the shifted AIF:

```python
from osipy.common.aif import shift_aif

shifted = shift_aif(aif.concentration, time, delay=5.0, xp=np)  # delay in seconds
aif_shifted = osipy.ArterialInputFunction(
    time=time, concentration=shifted, aif_type=osipy.AIFType.MEASURED
)
result_shifted = osipy.fit_model("extended_tofts", concentration, aif_shifted, time)
```

### Inappropriate Model

Fit a second model and compare the R² of the two fits:

```python
result_extended = osipy.fit_model("extended_tofts", concentration, aif, time)

r2_diff = result_extended.r_squared_map - result.r_squared_map
print(f"Mean R² increase with Extended Tofts: {r2_diff.mean():.4f}")
```

For the example data, the mean increase is 0.3513: the Standard Tofts model is the cause of the failed fits.
To compare more models, see [How to Compare Multiple DCE Models](fit-multiple-models.md).

### Values at a Bound

Count the voxels where a parameter is at a bound. The default bounds of Ktrans are 0 and 5.0 1/min:

```python
ktrans = result.parameter_maps["Ktrans"].values[result.quality_mask]
print(f"At the lower bound: {(ktrans < 0.001).sum()}")
print(f"At the upper bound: {(ktrans > 4.99).sum()}")
```

For the example data, no voxel is at the lower bound and 8 voxels are at the upper bound. They are the 8 arterial voxels.

A value at a bound usually shows a different cause, for example the time unit, the AIF timing or the model. Examine those causes first.
A narrower range does not remove a value at a bound. Make a bound wider only if the larger range is physiologically possible.
`get_bounds()` gives the default bounds of a model:

```python
print(osipy.ExtendedToftsModel().get_bounds())
```

```text
{'Ktrans': (0.0, 5.0), 've': (0.001, 1.0), 'vp': (0.0, 1.0)}
```

`bounds_override` replaces the bounds of the parameters that you name:

```python
result_bounds = osipy.fit_model(
    "extended_tofts", concentration, aif, time,
    bounds_override={"Ktrans": (0.0, 10.0)},
)
```

### Poor Signal Quality

Calculate the signal-to-noise ratio (SNR) from the signal before the conversion to concentration.
The concentration before the bolus is near 0, thus it gives no SNR:

```python
n_baseline = 5  # frames before the bolus
baseline = signal[..., :n_baseline].mean(axis=-1)
noise = signal[..., :n_baseline].std(axis=-1)
snr = baseline / (noise + 1e-10)

print(f"SNR range: {snr.min():.0f} to {snr.max():.0f}")
print(f"Voxels with SNR < 10: {(snr < 10).sum()}")
```

For the example data, the SNR range is 526 to 4915 and no voxel is below 10.
To exclude the voxels with a low SNR, pass a mask to the fit:

```python
result_snr = osipy.fit_model("extended_tofts", concentration, aif, time, mask=snr > 10)
```

osipy has no smoothing function. To smooth the data before the fit, use a different library.

### Negative Concentrations

Count the voxels that have a negative concentration:

```python
negative_voxels = (concentration < 0).any(axis=-1).sum()
print(f"Voxels with negative concentration: {negative_voxels}")
```

The example data has 0 such voxels. If your data has many, examine the baseline of the conversion to concentration. To set the negative values to 0:

```python
concentration_clipped = np.maximum(concentration, 0)
```

## Visualize Failures

Show the R² map of one slice and the R² distribution, with the threshold:

```python
slice_idx = result.r_squared_map.shape[2] // 2

fig, (ax_map, ax_hist) = plt.subplots(1, 2, figsize=(10, 4))
image = ax_map.imshow(result.r_squared_map[:, :, slice_idx], cmap="viridis", vmin=0, vmax=1)
fig.colorbar(image, ax=ax_map, label="R²")
ax_hist.hist(result.r_squared_map[fitted & np.isfinite(result.r_squared_map)], bins=50)
ax_hist.axvline(0.5, color="r", linestyle="--", label="Threshold")
ax_hist.set_xlabel("R²")
ax_hist.legend()
fig.savefig("fitting_diagnostics.png", dpi=150)
```

For more figure layouts, see [How to Visualize Parameter Maps](visualize-parameter-maps.md).

## Fit the Failed Voxels with a Second Model

Fit all voxels with one model. Then fit the failed voxels again with a second model, and put the two results in one map.
This function returns the merged Ktrans map and the map of the voxels that have the result of the second model:

```python
def fit_with_fallback(concentration, aif, time, mask, first, second, r2_min=0.5):
    """Fit `first`, then fit the voxels with R² < r2_min again with `second`."""
    result_first = osipy.fit_model(first, concentration, aif, time, mask=mask)
    r_squared = result_first.r_squared_map
    failed = mask & (~np.isfinite(r_squared) | (r_squared < r2_min))
    ktrans = result_first.parameter_maps["Ktrans"].values.copy()
    if failed.any():
        result_second = osipy.fit_model(second, concentration, aif, time, mask=failed)
        ktrans[failed] = result_second.parameter_maps["Ktrans"].values[failed]
    return ktrans, failed


ktrans, from_second = fit_with_fallback(concentration, aif, time, mask, "tofts", "extended_tofts")
print(f"Voxels with the result of the second model: {from_second.sum()}")
# For the example data only: `truth_ktrans` is its true Ktrans map.
assert np.allclose(ktrans[from_second], truth_ktrans[from_second], atol=1e-3)
```

For the example data, 44 voxels get the Extended Tofts result, and their Ktrans agrees with the true Ktrans.
The example goes from Standard Tofts to Extended Tofts because the example data needs the vp term. For noisy data, the usual direction is from a complex model to a simpler one.
Merge only the parameters that the two models share. For example, a voxel with a Standard Tofts result has no vp.

## Find a Failed Run in the CLI Log

The CLI gives no warning for a low R². Read the log lines `Quality:` and `Parameter statistics`, which the CLI prints without the `-v` option.
A parameter that has `std=0` and `min` equal to `max` is at a bound in each voxel: the fits failed.
These lines are from a DCE run on a NIfTI file with a config that has no `t1_assumed`, `tr` and `flip_angles`:

```text
INFO osipy.cli.runner: Quality: 256 / 256 voxels valid (100.0%)
INFO osipy.cli.runner: Parameter statistics (valid voxels only):
INFO osipy.cli.runner:   Ktrans      mean=5  std=0  min=5  max=5  median=5  [1/min]
INFO osipy.cli.runner:   ve          mean=1  std=0  min=1  max=1  median=1  [fraction]
INFO osipy.cli.runner:   vp          mean=1  std=0  min=1  max=1  median=1  [fraction]
```

Other usual config errors are a wrong population AIF model (`aif.model`), a wrong `tr` or `flip_angles`, and no `mask`.
For the config of a correct run, see [How to Run a Pipeline from YAML](run-pipeline-cli.md).

## See Also

- [DCE-MRI Tutorial](../tutorials/dce-analysis.md)
- [How to Compare Multiple Models](fit-multiple-models.md)
- [Understanding Pharmacokinetic Models](../explanation/pharmacokinetic-models.md)
