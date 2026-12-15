# How to Choose a Population AIF

Select a population arterial input function (AIF) for DCE-MRI analysis.

The Python examples use `concentration`, a float array of shape `(x, y, z, t)` in mM, and `time`, a float array of shape `(t,)` in seconds.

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
    ```

## Population or Measured AIF

| Scenario | Recommendation |
|----------|----------------|
| No visible artery in FOV | Population AIF |
| Large artery available | Measured AIF (see [How to Use a Custom AIF](use-custom-aif.md)) |
| Comparing across subjects | Population AIF (consistent) |
| Absolute quantification | Measured AIF (more accurate) |
| Rapid screening | Population AIF |
| Research publication | Consider both, report which |

## Which Model

| Name | Shape | Use when |
|------|-------|----------|
| `parker` | Dual Gaussian + exponential tail | Standard DCE with less than 5 s between two dynamic volumes. Tumors, muscle, or general tissues. A first analysis (most validated). |
| `georgiou` | Dual Gaussian + exponential decay | More than 5 s between two dynamic volumes. A slow bolus injection. Smoother concentration curves. |
| `fritz_hansen` | Bi-exponential decay | See the note below. |
| `weinmann` | Bi-exponential decay | See the note below. |
| `mcgrath` | Gamma-variate + exponential washout | Preclinical (small animal) studies, where a human population AIF is not applicable. |

In osipy, the `fritz_hansen` and `weinmann` models have the same constants.
The two curves have the same shape: the maximum is at t = 0 and there is no first-pass peak.
They differ only in scale. The default Weinmann curve is the Fritz-Hansen curve multiplied by 0.1, the default `dose` of the Weinmann model in mmol/kg.

To see the five curves at the time points of your data:

```python
import osipy
from osipy.common.visualization import plot_multi_curves

names = osipy.POPULATION_AIFS.names()
curves = [osipy.POPULATION_AIFS.create(name)(time).concentration for name in names]
ax = plot_multi_curves(time, curves, labels=names, ylabel="Concentration (mM)")
```

## Select the Model

=== "YAML config (CLI)"

    The `population` AIF source has a nested `model` block. The `method` key of that block selects the model:

    ```yaml
    modality: dce
    pipeline:
      model:
        method: extended_tofts
      aif:
        method: population
        model:
          method: parker  # or georgiou, fritz_hansen, weinmann, mcgrath
    ```

    The config shows only the AIF keys. For a NIfTI file of signal, also set `t1_assumed`, `tr` and `flip_angles` in `pipeline.acquisition` (see [How to Run a Pipeline from YAML (CLI)](run-pipeline-cli.md)).

=== "Python"

    Make the model, then call it with the time points in seconds:

    ```python
    aif = osipy.POPULATION_AIFS.create("parker")(time)
    print(f"Peak: {aif.peak_concentration:.2f} mM at {aif.peak_time:.0f} s")
    ```

    The output is `Peak: 6.04 mM at 10 s`.
    `osipy.ParkerAIF()(time)`, `osipy.GeorgiouAIF()(time)` and `osipy.FritzHansenAIF()(time)` give the same curves as the registry names.

## Scale a Population AIF

Multiply the concentration by a factor. `dataclasses.replace()` keeps the other fields of the AIF:

```python
import dataclasses

factor = 0.05 / 0.1  # half of the standard dose
scaled_aif = dataclasses.replace(aif, concentration=aif.concentration * factor)
```

| Reason | `factor` |
|--------|----------|
| Dose (mmol/kg) different from the standard 0.1 | `dose / 0.1` |
| Hematocrit `hct` different from the standard 0.45 | `(1 - 0.45) / (1 - hct)` |
| Peak different from the peak that you see in the data (mM) | `observed_peak / aif.peak_concentration` |

The Weinmann model has the dose as a parameter:

```python
from osipy.common.aif.population import WeinmannAIF, WeinmannAIFParams

weinmann_half_dose = WeinmannAIF(WeinmannAIFParams(dose=0.05))(time)
```

## Compare Fits

Fit the data with each candidate AIF and compare the mean R² of the fitted voxels:

```python
for name in ("parker", "georgiou"):
    result = osipy.fit_model("extended_tofts", concentration, osipy.POPULATION_AIFS.create(name)(time), time)
    print(f"{name}: mean R² = {result.r_squared_map[result.quality_mask].mean():.4f}")
```

On the example data, the output is:

```text
parker: mean R² = 0.6267
georgiou: mean R² = 0.5579
```

The two values are low because the bolus of the example data arrives 10 s later than the bolus of the population AIFs.
In that case, shift the AIF or fit the delay of each voxel (see [AIF Timing Mismatch](handle-fitting-failures.md#aif-timing-mismatch)).

## See Also

- [How to Use a Custom AIF](use-custom-aif.md)
- [Understanding Pharmacokinetic Models](../explanation/pharmacokinetic-models.md)
- [DCE-MRI Tutorial](../tutorials/dce-analysis.md)
