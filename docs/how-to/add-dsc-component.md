# How to add a DSC component

DSC has three component types: the deconvolution method, the leakage correction method and the normalization method.
Each component type has a registry in `osipy.dsc`. This page has one section for each of them.

This page gives only the steps that are specific to each component type.
The file location, the options, the config, the option checks and the tests are in [Rules for every component](../contributing.md#rules-for-every-component).
The deconvolution method is the example with an option and a config. The other examples have no options.

The echo time and the number of baseline frames are values that the acquisition fixes. They go in the `acquisition` block of the config and in `DSCAcquisitionParams`. They are not an option of a method. See [Acquisition and method](../explanation/configuration.md#acquisition-and-method).

Use the CAPLEX names for the quantities that a component returns (`CBF`, `MTT`, `K1`, `K2`). The arterial delay (symbol Ta) has the key `delay`, as in DCE.

## Add a deconvolution method

A deconvolution method is a class that inherits `BaseDeconvolver` and is registered in the `DECONVOLUTION_METHODS` registry (`osipy/dsc/deconvolution/registry.py`).
The built-in methods are `sSVD`, `cSVD`, `oSVD` and `tikhonov`.

`BaseDeconvolver` inherits `BaseFitter`. A deconvolver works on a `BoundDSCModel`, which holds the SVD of the AIF convolution matrix.
The base class derives CBF and the arterial delay Ta from the solution of the inversion, and MTT as the area under the solution divided by its maximum. Thus a new method implements only the regularized inversion.

1. Write a class that inherits `BaseDeconvolver`, and implement `solve_residue()`.
   `solve_residue()` gets the bound model and the observed curves with the shape `(m, n_voxels)`. For a circulant matrix, m is `2 * n_timepoints`, and the base class adds the zeros. For a Toeplitz matrix, m is `n_timepoints`. It returns the solutions with the same shape, and the truncation threshold (or `None`).
2. Get the SVD from `model.svd`.
3. Set the class attribute `matrix_type` to `"toeplitz"` if the method needs the causal convolution matrix. The default is `"circulant"`.
4. Set the class attribute `fitting_method_name`. `fit_image()` writes it to the field `fitting_method` of each `ParameterMap`. The default is `"unknown"`.

The method in this example is a Tikhonov filter with a regularization parameter that is a fraction of the largest singular value.

```python
from typing import Any, Literal, override

from pydantic import Field, field_validator

from osipy.common.backend.array_module import get_array_module
from osipy.common.checks import check_in_validator, check_positive
from osipy.common.config import MethodConfig
from osipy.dsc import DECONVOLUTION_METHODS, BaseDeconvolver


class RelativeTikhonovConfig(MethodConfig):
    """Configuration of the Tikhonov filter with a relative parameter."""

    method: Literal["example_relative_tikhonov"] = "example_relative_tikhonov"
    relative_lambda: float = Field(
        default=0.1,
        description="regularization parameter as a fraction of the largest singular value",
    )

    @field_validator("relative_lambda")
    @classmethod
    def validate_relative_lambda(cls, v: float) -> float:
        """Validate that ``relative_lambda`` is above 0."""
        return check_in_validator(check_positive, "relative_lambda", v)


@DECONVOLUTION_METHODS.register(
    "example_relative_tikhonov", config=RelativeTikhonovConfig
)
class RelativeTikhonov(BaseDeconvolver):
    """Tikhonov filter with lambda = relative_lambda * S_max."""

    fitting_method_name = "example_relative_tikhonov"
    name = "Tikhonov (relative lambda)"
    reference = "No literature reference"

    def __init__(self, relative_lambda: float = 0.1) -> None:
        self.relative_lambda = check_positive("relative_lambda", relative_lambda)

    @override
    def solve_residue(self, model: Any, observed_batch: Any) -> tuple[Any, None]:
        xp = get_array_module(observed_batch)
        u, s, vh = model.svd
        lam = self.relative_lambda * s[0]
        filter_factors = s / (s**2 + lam**2)
        residue = vh.T @ (filter_factors[:, xp.newaxis] * (u.T @ observed_batch))
        # The method does not truncate, thus there is no threshold.
        return residue, None
```

The check needs the delta-R2* curves `(x, y, z, t)`, the AIF `(t,)` and the time points `(t,)` in seconds.
The curves come from an exponential residue function with a flow of 0.01 1/s.
The check convolves the residue function with the AIF in the discrete form that osipy uses: each AIF sample is the weighted average (1, 4, 1) / 6 of the sample and its two neighbors (Østergaard 1996, Eq. 14).
Thus the check tests the component alone, without the error of a different discretization.
The two entry points give the flow on different scales:

- `deconvolve()` gives CBF in the unit of the curves, here 0.01 1/s.
- `compute_perfusion_maps()` and the pipeline give CBF in mL/100g/min. They multiply by 60 / density x 100, with a density of 1.04 g/mL. Here the true value is 57.7 mL/100g/min, and the method gives 57.5 with a `relative_lambda` of 0.001.

With the default `relative_lambda` of 0.1, the filter is stronger and the CBF is lower (41.2 mL/100g/min).

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.dsc import compute_perfusion_maps

    time = np.arange(60) * 1.5
    shifted = time - 20.0
    aif = np.where(shifted > 0, shifted**3.0 * np.exp(-shifted / 1.5), 0.0)
    aif = aif / aif.max() * 10.0
    residue = 0.01 * np.exp(-time / 4.0)
    # The AIF in the discrete form of osipy (Ostergaard 1996, Eq. 14)
    aif_mean = (np.r_[0.0, aif[:-1]] + 4.0 * aif + np.r_[aif[1:], 0.0]) / 6.0
    curve = np.convolve(aif_mean, residue)[: len(time)] * 1.5
    delta_r2 = np.tile(curve, (4, 4, 1, 1))

    deconvolution_config = RelativeTikhonovConfig(relative_lambda=0.001)
    result = DECONVOLUTION_METHODS.create(deconvolution_config).deconvolve(
        delta_r2, aif, time
    )
    assert np.allclose(result.cbf, 0.01, rtol=0.01)

    by_config = compute_perfusion_maps(
        delta_r2, aif, time, deconvolution=deconvolution_config
    )
    assert by_config.cbf.units == "ml/100g/min"
    assert np.allclose(by_config.cbf.values, 0.01 * 60.0 / 1.04 * 100.0, rtol=0.01)

    by_name = compute_perfusion_maps(
        delta_r2, aif, time, deconvolution="example_relative_tikhonov"
    )
    assert np.allclose(by_name.cbf.values, 41.2, atol=0.1)
    ```

In a YAML config, the method is the `pipeline.deconvolution` block:

```yaml
modality: dsc
pipeline:
  deconvolution:
    method: example_relative_tikhonov
    relative_lambda: 0.01
```

The CLI accepts a YAML block of this page when the package imports the module of the component (rule 2 of [Rules for every component](../contributing.md#rules-for-every-component)).
In one Python session, the block is valid as soon as the class is registered.

### Rules for a deconvolution method

- `solve_residue()` returns the residue function scaled by CBF. Do not remove the negative values. The base class uses the full solution, with its negative values, for CBF, MTT, the delay, R2, and the returned residue function.
- `fit_image()` and `deconvolve()` are the two entry points, and the two use `solve_residue()`. `compute_perfusion_maps()` and the pipeline use `fit_image()`. Override `fit_batch()` only if the method needs a different R2 calculation.
- A deconvolver is not a fitter for a parametric model. The `FITTERS` registry (`lm`, `bayesian`) does not hold the deconvolution methods.

## Add a leakage correction method

A leakage correction method is a class that inherits `BaseLeakageCorrector` and is registered in the `LEAKAGE_METHODS` registry (`osipy/dsc/leakage/registry.py`).
The built-in methods are `bsw` and `none`. The method `none` returns the data unchanged. Select it to run the pipeline without leakage correction.

Write a class that inherits `BaseLeakageCorrector`, and implement `correct()`.

- `delta_r2` is the delta-R2* data `(..., t)`. `aif` and `time` have the shape `(t,)`, and `time` is in seconds.
- `mask` (the brain mask) and `reference_mask` (the reference tissue mask) are boolean arrays `(...)` or `None`.
- The return value is a `LeakageCorrectionResult`.

The method in this example estimates one T2* leakage coefficient for each voxel from the last 5 frames of the curve.

```python
from typing import Any, override

from osipy.common.backend.array_module import get_array_module
from osipy.dsc import LEAKAGE_METHODS, BaseLeakageCorrector, LeakageCorrectionResult

N_TAIL = 5


@LEAKAGE_METHODS.register("example_tail")
class TailLeakageCorrector(BaseLeakageCorrector):
    """Estimate K2 from the last frames and remove the T2* leakage term."""

    name = "Tail leakage estimate"
    reference = "No literature reference"

    @override
    def correct(
        self,
        delta_r2: Any,
        aif: Any,
        time: Any,
        mask: Any = None,
        reference_mask: Any = None,
    ) -> LeakageCorrectionResult:
        xp = get_array_module(delta_r2, aif)
        spatial_shape = delta_r2.shape[:-1]
        if mask is None:
            mask = xp.ones(spatial_shape, dtype=bool)
        if reference_mask is None:
            reference_mask = mask
        reference_curve = xp.mean(delta_r2[reference_mask & mask], axis=0)

        dt = time[1] - time[0]
        aif_integral = xp.cumsum(aif) * dt
        tail = slice(-N_TAIL, None)
        difference = delta_r2[..., tail] - reference_curve[tail]
        k2 = xp.mean(difference, axis=-1) / xp.mean(aif_integral[tail])
        k2 = xp.where(mask, k2, 0.0)

        corrected = delta_r2 - k2[..., xp.newaxis] * aif_integral
        corrected = xp.where(mask[..., xp.newaxis], corrected, 0.0)
        return LeakageCorrectionResult(
            corrected_delta_r2=corrected,
            k1=xp.zeros(spatial_shape),
            k2=k2,
            reference_curve=reference_curve,
        )
```

The check needs the delta-R2* curves `(x, y, z, t)`, the AIF `(t,)`, the time points `(t,)` in seconds and a reference tissue mask `(x, y, z)`.
The curves have a known K2 map, and the method gives that map and the curves without leakage.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.dsc import correct_leakage

    time = np.arange(60) * 1.5
    shifted = time - 10.0
    aif = np.where(shifted > 0, shifted**3.0 * np.exp(-shifted / 1.5), 0.0)
    aif = aif / aif.max() * 5.0
    # The first rows are the reference tissue. They have no leakage.
    true_k2 = np.random.default_rng(0).uniform(0.01, 0.05, size=(6, 6, 2))
    reference_mask = np.zeros((6, 6, 2), dtype=bool)
    reference_mask[:2] = True
    true_k2[reference_mask] = 0.0
    delta_r2 = 0.8 * aif + true_k2[..., np.newaxis] * np.cumsum(aif) * 1.5

    result = correct_leakage(
        delta_r2, aif, time, method="example_tail", reference_mask=reference_mask
    )
    assert np.allclose(result.k2, true_k2)
    assert np.allclose(result.corrected_delta_r2, 0.8 * aif)
    ```

In a YAML config, the method is the `pipeline.leakage` block:

```yaml
modality: dsc
pipeline:
  leakage:
    method: example_tail
```

### Rules for a leakage correction method

- Return K1 and K2 maps with the spatial shape of the data. Use zeros for a coefficient that the method does not estimate.
- The pipeline calls `correct()` without a reference tissue mask. Thus the method must select the reference tissue when `reference_mask` is `None`.
- The reference tissue mask is data. It is an argument of `correct()`, and it is not an option in the config.

## Add a normalization method

A normalization method is a class that inherits `BaseNormalizer` and is registered in the `NORMALIZATION_METHODS` registry (`osipy/dsc/normalization/registry.py`).
The built-in methods are `mean`, `median` and `robust_mean`.
A normalization method reduces the values of the reference region to one reference value. `normalize_to_white_matter()` divides the parameter map by that value.

Write a class that inherits `BaseNormalizer`, and implement `reference_value()`.
`reference_value()` gets the values of the reference region as an array `(n_voxels,)`. The values are finite and above 0. It returns one number.

The method in this example is a trimmed mean: the mean without the smallest quarter and the largest quarter of the values.

```python
from typing import Any, override

from osipy.common.backend.array_module import get_array_module
from osipy.dsc import NORMALIZATION_METHODS, BaseNormalizer


@NORMALIZATION_METHODS.register("example_trimmed_mean")
class TrimmedMeanNormalizer(BaseNormalizer):
    """Reference value is the mean of the middle half of the values."""

    name = "Trimmed mean"
    reference = "No literature reference"

    @override
    def reference_value(self, values: Any) -> float:
        xp = get_array_module(values)
        ordered = xp.sort(values)
        n_trim = len(ordered) // 4
        return float(xp.mean(ordered[n_trim : len(ordered) - n_trim]))
```

The check needs a CBV `ParameterMap` and a white matter mask `(x, y, z)`.
The white matter region has the value 2 and one outlier of 50. The method gives the reference value 2. The built-in `mean` method gives a larger value.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.common.parameter_map import ParameterMap
    from osipy.dsc import normalize_to_white_matter

    values = np.full((8, 8, 2), 4.0)
    wm_mask = np.zeros((8, 8, 2), dtype=bool)
    wm_mask[2:6, 2:6, :] = True
    values[wm_mask] = 2.0
    values[2, 2, 0] = 50.0
    cbv_map = ParameterMap(
        name="CBV", symbol="CBV", units="mL/100g", values=values, affine=np.eye(4)
    )

    result = normalize_to_white_matter(cbv_map, wm_mask, method="example_trimmed_mean")
    assert result.reference_value == 2.0
    assert result.normalized_map.name == "rCBV"
    by_mean = normalize_to_white_matter(cbv_map, wm_mask, method="mean")
    assert by_mean.reference_value > 2.0
    ```

The DSC pipeline and the YAML config do not have a normalization step. Call `normalize_to_white_matter()` on the maps that the pipeline returns.
