# How to add a DSC component

DSC has three component types: the deconvolution method, the leakage correction method and the normalization method.
Each component type has a registry in `osipy.dsc`. This page has one section for each of them.

A method is an algorithm that you can replace on the same dataset.
The echo time and the number of baseline frames are values that the acquisition fixes. They are not an option of a method.
They go in the `acquisition` block of the config and in `DSCAcquisitionParams`. See [Registry-driven configuration](../explanation/configuration.md#acquisition-and-method).

Use the CAPLEX names for the quantities that a component returns (`CBF`, `MTT`, `K1`, `K2`). The arterial delay (symbol Ta) has the key `delay`, as in DCE.

## Add a deconvolution method

A deconvolution method is a class that inherits `BaseDeconvolver` and is registered in the `DECONVOLUTION_METHODS` registry (`osipy/dsc/deconvolution/registry.py`).
The built-in methods are `sSVD`, `cSVD`, `oSVD` and `tikhonov`.

`BaseDeconvolver` inherits `BaseFitter`. A deconvolver works on a `BoundDSCModel`, which holds the SVD of the AIF convolution matrix.
The base class derives CBF, MTT and the arterial delay Ta from the residue function. Thus a new method implements only the regularized inversion.

1. Write a class that inherits `BaseDeconvolver`.
   Implement `solve_residue()`.
   Set the class attributes `name` and `reference`.
   `solve_residue()` gets the bound model and the observed curves with the shape `(n_timepoints, n_voxels)`. It returns the residue functions with the same shape, and the truncation threshold (or `None`).
2. Get the SVD from `model.svd`. Use the array module `xp` for each array operation. The method then runs on the CPU and on the GPU.
3. Set the class attribute `matrix_type` to `"toeplitz"` if the method needs the causal convolution matrix. The default is `"circulant"`.
4. Give each option as a keyword parameter of the constructor.
5. Declare a `MethodConfig` subclass with the same option names and the same defaults.
   If the method has no options, omit `config`. The registry then generates an empty config.
6. Register the class with `@DECONVOLUTION_METHODS.register("name", config=YourConfig)`.

The method in this example is a Tikhonov filter with a regularization parameter that is a fraction of the largest singular value.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.dsc import (
    DECONVOLUTION_METHODS,
    BaseDeconvolver,
    compute_perfusion_maps,
)
from osipy.pipeline import DSCPipeline, DSCPipelineConfig


class RelativeTikhonovConfig(MethodConfig):
    """Configuration of the Tikhonov filter with a relative parameter."""

    method: Literal["example_relative_tikhonov"] = "example_relative_tikhonov"
    relative_lambda: float = Field(
        default=0.1,
        gt=0.0,
        description="regularization parameter as a fraction of the largest singular value",
    )


@DECONVOLUTION_METHODS.register("example_relative_tikhonov", config=RelativeTikhonovConfig)
class RelativeTikhonov(BaseDeconvolver):
    """Tikhonov filter with lambda = relative_lambda * S_max."""

    fitting_method_name = "example_relative_tikhonov"
    name = "Tikhonov (relative lambda)"
    reference = "No literature reference"

    def __init__(self, relative_lambda: float = 0.1) -> None:
        # A component that is made without a config gets no validation
        # from the config model.
        if not relative_lambda > 0.0:
            msg = f"relative_lambda must be above 0, got {relative_lambda!r}"
            raise DataValidationError(msg)
        self.relative_lambda = relative_lambda

    def solve_residue(self, model: Any, observed_batch: Any) -> tuple[Any, None]:
        xp = get_array_module(observed_batch)
        u, s, vh = model.svd
        lam = self.relative_lambda * s[0]
        filter_factors = s / (s**2 + lam**2)
        residue = vh.T @ (filter_factors[:, xp.newaxis] * (u.T @ observed_batch))
        # The method does not truncate, thus there is no threshold.
        return residue, None


# Make the method by name. All options have their defaults.
deconvolver = DECONVOLUTION_METHODS.create("example_relative_tikhonov")
assert isinstance(deconvolver, RelativeTikhonov)
assert deconvolver.relative_lambda == 0.1

# Make the method from a config. The options go to the constructor.
deconvolution_config = RelativeTikhonovConfig(relative_lambda=0.01)
deconvolver = DECONVOLUTION_METHODS.create(deconvolution_config)
assert deconvolver.relative_lambda == 0.01

# Make tissue curves from an exponential residue function with CBF = 60.
time = np.arange(60) * 1.5
shifted = time - 20.0
aif = np.where(shifted > 0, shifted**3.0 * np.exp(-shifted / 1.5), 0.0)
aif = aif / aif.max() * 10.0
residue = 60.0 * np.exp(-time / 4.0)
curve = np.convolve(aif, residue)[: len(time)] * 1.5
delta_r2 = np.tile(curve, (4, 4, 1, 1))

# deconvolve() keeps the residue function.
result = deconvolver.deconvolve(delta_r2, aif, time)
assert result.residue_function.shape == delta_r2.shape
assert np.allclose(result.cbf, 60.0, atol=1.0)
assert result.threshold_used is None

# Use the method through the public function.
by_name = compute_perfusion_maps(
    delta_r2, aif, time, deconvolution="example_relative_tikhonov"
)
by_config = compute_perfusion_maps(
    delta_r2, aif, time, deconvolution=deconvolution_config
)
assert by_config.delay is not None
assert not np.allclose(by_name.cbf.values, by_config.cbf.values)

# Use the method in the pipeline.
config = DSCPipelineConfig(leakage="none", deconvolution=deconvolution_config)
assert config.deconvolution == deconvolution_config
signal = 1000.0 * np.exp(-0.025 * delta_r2)
pipeline_result = DSCPipeline(config).run(
    signal, time, aif_signal=1000.0 * np.exp(-0.025 * aif)
)
assert np.all(pipeline_result.perfusion_maps.cbf.values > 0)
```

In a YAML config, the method is the `pipeline.deconvolution` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: dsc
pipeline:
  deconvolution:
    method: example_relative_tikhonov
    relative_lambda: 0.01
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.deconvolution.method == "example_relative_tikhonov"
assert selected.deconvolution.relative_lambda == 0.01
```

The config validation reads the registry when it runs. Thus the method is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the method. Then call `osipy.cli.config.load_config()`.

### Rules for a deconvolution method

- `solve_residue()` returns the residue function scaled by CBF. Do not remove the negative values. The base class does this before it derives the parameters.
- `fit_image()` and `deconvolve()` are the two entry points, and the two use `solve_residue()`. `compute_perfusion_maps()` and the pipeline use `fit_image()`. Override `fit_batch()` only if the method needs a different R2 calculation.
- A deconvolver is not a fitter for a parametric model. The `FITTERS` registry (`lm`, `bayesian`) does not hold the deconvolution methods.

## Add a leakage correction method

A leakage correction method is a class that inherits `BaseLeakageCorrector` and is registered in the `LEAKAGE_METHODS` registry (`osipy/dsc/leakage/registry.py`).
The built-in methods are `bsw` and `none`. The method `none` returns the data unchanged. Select it to run the pipeline without leakage correction.

1. Write a class that inherits `BaseLeakageCorrector`.
   Implement `correct()`.
   Set the class attributes `name` and `reference`.
   `correct()` gets the delta-R2* data, the AIF, the time points, the brain mask and an optional reference tissue mask. It returns a `LeakageCorrectionResult`.
2. Give each option as a keyword parameter of the constructor.
3. Declare a `MethodConfig` subclass with the same option names and the same defaults.
4. Register the class with `@LEAKAGE_METHODS.register("name", config=YourConfig)`.

The method in this example estimates one T2* leakage coefficient for each voxel from the last frames of the curve.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.dsc import (
    LEAKAGE_METHODS,
    BaseLeakageCorrector,
    LeakageCorrectionResult,
    correct_leakage,
)
from osipy.pipeline import DSCPipelineConfig


class TailLeakageConfig(MethodConfig):
    """Configuration of the leakage estimate from the tail of the curve."""

    method: Literal["example_tail"] = "example_tail"
    n_tail: int = Field(
        default=10, ge=1, description="number of frames at the end of the curve"
    )


@LEAKAGE_METHODS.register("example_tail", config=TailLeakageConfig)
class TailLeakageCorrector(BaseLeakageCorrector):
    """Estimate K2 from the last frames and remove the T2* leakage term."""

    name = "Tail leakage estimate"
    reference = "No literature reference"

    def __init__(self, n_tail: int = 10) -> None:
        if n_tail < 1:
            msg = f"n_tail must be 1 or more, got {n_tail!r}"
            raise DataValidationError(msg)
        self.n_tail = n_tail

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
        tail = slice(-self.n_tail, None)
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


# Make the method by name, and from a config.
assert LEAKAGE_METHODS.create("example_tail").n_tail == 10
leakage_config = TailLeakageConfig(n_tail=5)
assert LEAKAGE_METHODS.create(leakage_config).n_tail == 5

# Make curves with a known T2* leakage. The first rows have no leakage.
rng = np.random.default_rng(0)
time = np.arange(60) * 1.5
shifted = time - 10.0
aif = np.where(shifted > 0, shifted**3.0 * np.exp(-shifted / 1.5), 0.0)
aif = aif / aif.max() * 5.0
true_k2 = rng.uniform(0.01, 0.05, size=(6, 6, 2))
reference_mask = np.zeros((6, 6, 2), dtype=bool)
reference_mask[:2] = True
true_k2[reference_mask] = 0.0
aif_integral = np.cumsum(aif) * 1.5
delta_r2 = 0.8 * aif + true_k2[..., np.newaxis] * aif_integral

# Use the method through the public function.
result = correct_leakage(
    delta_r2, aif, time, method=leakage_config, reference_mask=reference_mask
)
assert np.allclose(result.k2, true_k2)
assert np.allclose(result.corrected_delta_r2, 0.8 * aif)

# Select the method in the pipeline config.
config = DSCPipelineConfig(leakage=leakage_config)
assert config.leakage == leakage_config
```

In a YAML config, the method is the `pipeline.leakage` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: dsc
pipeline:
  leakage:
    method: example_tail
    n_tail: 5
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.leakage.method == "example_tail"
assert selected.leakage.n_tail == 5
```

### Rules for a leakage correction method

- Return K1 and K2 maps with the spatial shape of the data. Use zeros for a coefficient that the method does not estimate.
- The pipeline calls `correct()` without a reference tissue mask. Thus the method must select the reference tissue when `reference_mask` is `None`.
- The reference tissue mask is data. It is an argument of `correct()`, and it is not an option in the config.

## Add a normalization method

A normalization method is a class that inherits `BaseNormalizer` and is registered in the `NORMALIZATION_METHODS` registry (`osipy/dsc/normalization/registry.py`).
The built-in methods are `mean`, `median` and `robust_mean`.
A normalization method reduces the values of the reference region to one reference value. `normalize_to_white_matter()` divides the parameter map by that value.

1. Write a class that inherits `BaseNormalizer`.
   Implement `reference_value()`.
   Set the class attributes `name` and `reference`.
   `reference_value()` gets the values of the reference region as a 1D array. The values are finite and above 0.
2. Give each option as a keyword parameter of the constructor. An option that holds a list is a tuple.
3. Declare a `MethodConfig` subclass with the same option names and the same defaults.
4. Register the class with `@NORMALIZATION_METHODS.register("name", config=YourConfig)`.

The method in this example is a trimmed mean.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.dsc import (
    NORMALIZATION_METHODS,
    BaseNormalizer,
    normalize_to_white_matter,
)


class TrimmedMeanConfig(MethodConfig):
    """Configuration of the trimmed mean normalization."""

    method: Literal["example_trimmed_mean"] = "example_trimmed_mean"
    trim_fraction: float = Field(
        default=0.1,
        ge=0.0,
        lt=0.5,
        description="fraction of the values that is removed at each end",
    )


@NORMALIZATION_METHODS.register("example_trimmed_mean", config=TrimmedMeanConfig)
class TrimmedMeanNormalizer(BaseNormalizer):
    """Reference value is the mean without the smallest and largest values."""

    name = "Trimmed mean"
    reference = "No literature reference"

    def __init__(self, trim_fraction: float = 0.1) -> None:
        if not 0.0 <= trim_fraction < 0.5:
            msg = f"trim_fraction must be in [0, 0.5), got {trim_fraction!r}"
            raise DataValidationError(msg)
        self.trim_fraction = trim_fraction

    def reference_value(self, values: Any) -> float:
        xp = get_array_module(values)
        ordered = xp.sort(values)
        n_trim = int(self.trim_fraction * len(ordered))
        return float(xp.mean(ordered[n_trim : len(ordered) - n_trim]))


# Make the method by name, and from a config.
assert NORMALIZATION_METHODS.create("example_trimmed_mean").trim_fraction == 0.1
normalization_config = TrimmedMeanConfig(trim_fraction=0.25)
assert NORMALIZATION_METHODS.create(normalization_config).trim_fraction == 0.25

# Make a CBV map. The white matter region has the value 2 and one outlier.
values = np.full((8, 8, 2), 4.0)
wm_mask = np.zeros((8, 8, 2), dtype=bool)
wm_mask[2:6, 2:6, :] = True
values[wm_mask] = 2.0
values[2, 2, 0] = 50.0
cbv_map = ParameterMap(
    name="CBV", symbol="CBV", units="mL/100g", values=values, affine=np.eye(4)
)

# Use the method through the public function.
result = normalize_to_white_matter(cbv_map, wm_mask, method=normalization_config)
assert result.reference_value == 2.0
assert result.normalized_map.name == "rCBV"
assert np.allclose(result.normalized_map.values[~wm_mask], 2.0)

# The mean method is sensitive to the outlier.
by_mean = normalize_to_white_matter(cbv_map, wm_mask, method="mean")
assert by_mean.reference_value > 2.0
```

The DSC pipeline and the YAML config do not have a normalization step. Call `normalize_to_white_matter()` on the maps that the pipeline returns.

## Tests

A new component needs a registry test, a test with known ground truth, and a config test.
The conformance test in `tests/unit/common/test_registry_conformance.py` checks each component of the three DSC registries automatically.
