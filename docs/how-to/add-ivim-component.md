# How to add an IVIM component

IVIM has two component types: the signal model and the fitting method.
Each component type has a registry in `osipy.ivim`. This page has one section for each of them.

A method is an algorithm that you can replace on the same dataset.
The b-values are values that the acquisition fixes. They are not an option of a model or of a fitting method.
The b-values come from the data, and they are an argument of `fit_ivim()` and of `IVIMPipeline.run()`. See [Registry-driven configuration](../explanation/configuration.md#acquisition-and-method).

Use the parameter names of the built-in models (`S0`, `D`, `D*`, `f`) where they apply.

## Add a signal model

A signal model is a class that inherits `IVIMModel` and is registered in the `IVIM_MODELS` registry (`osipy/ivim/models/registry.py`).
The built-in models are `biexponential` and `simplified`.

1. Write a class that inherits `IVIMModel`.
   Implement `_predict()` and `get_bounds()`.
   Set the class attributes `name`, `reference`, `parameters` and `parameter_units`.
   Annotate `parameters` and `parameter_units` with `ClassVar`.
   `_predict()` gets the b-values and the parameter array. It returns the signal.
2. Use the array module `xp` for each array operation in `_predict()`. The model then runs on the CPU and on the GPU.
3. Give each option as a keyword parameter of the constructor.
4. Declare a `MethodConfig` subclass with the same option names and the same defaults.
   If the model has no options, omit `config`. The registry then generates an empty config.
5. Register the class with `@IVIM_MODELS.register("name", config=YourConfig)`.

The model in this example is the bi-exponential model with an upper bound for the perfusion fraction that the user can set.

```python
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field

from osipy.common.config import MethodConfig
from osipy.ivim import (
    IVIM_MODELS,
    IVIMModel,
    fit_ivim,
)
from osipy.pipeline import IVIMPipeline, IVIMPipelineConfig


class BoundedFractionConfig(MethodConfig):
    """Configuration of the bi-exponential model with a bound for f."""

    method: Literal["example_bounded_fraction"] = "example_bounded_fraction"
    f_max: float = Field(
        default=0.3, gt=0.0, le=1.0, description="upper bound of the perfusion fraction"
    )


@IVIM_MODELS.register("example_bounded_fraction", config=BoundedFractionConfig)
class BoundedFractionModel(IVIMModel):
    """Bi-exponential IVIM model with a configurable upper bound for f."""

    name = "IVIM bi-exponential (bounded f)"
    reference = "No literature reference"
    parameters: ClassVar[list[str]] = ["S0", "D", "D*", "f"]
    parameter_units: ClassVar[dict[str, str]] = {
        "S0": "a.u.",
        "D": "mm^2/s",
        "D*": "mm^2/s",
        "f": "",
    }

    def __init__(self, f_max: float = 0.3) -> None:
        self.f_max = f_max

    def _predict(self, b_values: Any, params: Any, xp: Any) -> Any:
        s0, d, d_star, f = params[0], params[1], params[2], params[3]
        return s0 * ((1 - f) * xp.exp(-b_values * d) + f * xp.exp(-b_values * d_star))

    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "S0": (0.0, np.inf),
            "D": (0.1e-3, 5.0e-3),
            "D*": (2.0e-3, 100.0e-3),
            "f": (0.0, self.f_max),
        }


# Make the model by name. All options have their defaults.
model = IVIM_MODELS.create("example_bounded_fraction")
assert isinstance(model, BoundedFractionModel)
assert model.f_max == 0.3

# Make the model from a config. The options go to the constructor.
model_config = BoundedFractionConfig(f_max=0.1)
model = IVIM_MODELS.create(model_config)
assert model.get_bounds()["f"] == (0.0, 0.1)

# Make a signal with a perfusion fraction of 0.2.
b_values = np.array([0.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
truth = {"S0": 1.0, "D": 1.0e-3, "D*": 15.0e-3, "f": 0.2}
signal = np.tile(model.predict(b_values, truth), (4, 4, 1, 1))

# Use the model through the public function.
by_name = fit_ivim(signal, b_values, model="example_bounded_fraction")
by_config = fit_ivim(signal, b_values, model=model_config)
assert np.allclose(by_name.f_map.values, 0.2, atol=0.01)
# With the bound of 0.1, the fit stops at the bound.
assert np.allclose(by_config.f_map.values, 0.1, atol=1.0e-6)

# Use the model in the pipeline.
pipeline = IVIMPipeline(IVIMPipelineConfig(model=model_config))
result = pipeline.run(signal, b_values)
assert result.config.model == model_config
assert np.allclose(result.fit_result.f_map.values, by_config.f_map.values)
```

In a YAML config, the model is the `pipeline.model` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: ivim
pipeline:
  model:
    method: example_bounded_fraction
    f_max: 0.1
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.model.method == "example_bounded_fraction"
assert selected.model.f_max == 0.1
```

The config validation reads the registry when it runs. Thus the model is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the model. Then call `osipy.cli.config.load_config()`.

### Limits of a new model

The built-in fitting methods bind the model to the b-values with `BoundIVIMModel` (`osipy/ivim/models/binding.py`).
This class has two limits:

- The model must have the parameters `D` and `f`. The initial estimates and the IVIM quality mask use them.
- The analytical Jacobian is that of the bi-exponential equation, or of the simplified equation when the model has no `D*`. A model with a different equation gets a Jacobian that is not correct.

For a model with a different equation, write a `BaseBoundModel` subclass (`osipy/common/models/fittable.py`) and a fitting method that uses it.

The parameter names of the model are the valid keys of the `bounds` and `initial_guess` options of the fitting methods.
A key that is not a parameter name of the selected model raises `DataValidationError`.

## Add a fitting method

A fitting method is a class that inherits `BaseIVIMFittingMethod` and is registered in the `IVIM_FITTING_METHODS` registry (`osipy/ivim/fitting/registry.py`).
The built-in methods are `segmented`, `full` and `bayesian`.
A fitting method is not a fitter. A fitter (`lm`, `bayesian`) is a component of the `FITTERS` registry, and a fitting method has a fitter as a nested selection.

1. Write a class that inherits `BaseIVIMFittingMethod`.
   Implement `fit()`.
   Set the class attributes `name` and `reference`.
   `fit()` gets the signal, the b-values, the signal model, the mask and a progress callback. It returns one `ParameterMap` for each parameter, with the parameter name as the key.
2. Give each option as a keyword parameter of the constructor.
3. Give the method a nested `fitter` config field, and make the fitter with `FITTERS.create()`. Do not write an optimizer.
   Declare the field as `fitter: MethodConfig = FITTERS.choice(default=...)`. In the constructor, call `FITTERS.to_config(fitter, default=...)` with the same default.
4. Declare a `MethodConfig` subclass with the same option names and the same defaults.
5. Register the class with `@IVIM_FITTING_METHODS.register("name", config=YourConfig)`.

Three functions in `osipy.ivim.fitting` do the steps that the built-in methods share:

- `prepare_fit_data()` gives the signal as a 4D array and the mask as a 3D array, on the device of the backend.
- `apply_ivim_quality_and_swap()` applies the IVIM quality mask to the maps. It also exchanges `D` and `D*` in the voxels where `D` is larger.
- `check_parameter_names()` raises `DataValidationError` for a parameter name that the model does not have.

The method in this example holds `D*` at a constant value and fits the other parameters.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import FITTERS, LMFitterConfig
from osipy.ivim import IVIM_FITTING_METHODS, BaseIVIMFittingMethod, fit_ivim
from osipy.ivim.fitting import apply_ivim_quality_and_swap, prepare_fit_data
from osipy.ivim.models.binding import BoundIVIMModel
from osipy.pipeline import IVIMPipeline, IVIMPipelineConfig

# The default fitter of the method: the LM fitter with 200 iterations.
DEFAULT_FITTER = LMFitterConfig(max_iterations=200)


class FixedDStarConfig(MethodConfig):
    """Configuration of the fit with a constant D*."""

    method: Literal["example_fixed_dstar"] = "example_fixed_dstar"
    d_star: float = Field(
        default=10.0e-3, gt=0.0, description="mm^2/s, constant value of D*"
    )
    fitter: MethodConfig = FITTERS.choice(
        default=DEFAULT_FITTER, description="fitter for the signal model + parameters"
    )


@IVIM_FITTING_METHODS.register("example_fixed_dstar", config=FixedDStarConfig)
class FixedDStarFitting(BaseIVIMFittingMethod):
    """Fit S0, D and f with D* at a constant value."""

    name = "example_fixed_dstar"
    reference = "No literature reference"

    def __init__(
        self,
        d_star: float = 10.0e-3,
        fitter: str | MethodConfig = DEFAULT_FITTER,
    ) -> None:
        self.d_star = d_star
        self.fitter = FITTERS.to_config(fitter, default=DEFAULT_FITTER)

    def check_model(self, model: Any) -> None:
        if "D*" not in model.parameters:
            msg = f"example_fixed_dstar needs a model with D*, got {model.name}"
            raise DataValidationError(msg)

    def fit(
        self,
        signal: Any,
        b_values: Any,
        model: Any,
        mask: Any = None,
        progress_callback: Any = None,
    ) -> dict[str, Any]:
        signal_4d, b_values, mask_3d = prepare_fit_data(signal, b_values, mask)
        # The bound model removes D* from the free parameters.
        bound_model = BoundIVIMModel(model, b_values, fixed={"D*": self.d_star})
        param_maps = FITTERS.create(self.fitter).fit_image(
            model=bound_model,
            data=signal_4d,
            mask=mask_3d,
            progress_callback=progress_callback,
        )
        apply_ivim_quality_and_swap(param_maps)
        return param_maps


# Make the method by name. All options have their defaults.
method = IVIM_FITTING_METHODS.create("example_fixed_dstar")
assert isinstance(method, FixedDStarFitting)
assert method.d_star == 10.0e-3
assert method.fitter == LMFitterConfig(max_iterations=200)

# Make the method from a config. The options go to the constructor.
fitting_config = FixedDStarConfig(d_star=15.0e-3, fitter={"tolerance": 1.0e-8})
method = IVIM_FITTING_METHODS.create(fitting_config)
assert method.d_star == 15.0e-3
assert method.fitter == LMFitterConfig(max_iterations=200, tolerance=1.0e-8)

# Make a bi-exponential signal with D* = 15e-3 mm^2/s.
b_values = np.array([0.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
signal = 0.85 * np.exp(-b_values * 1.0e-3) + 0.15 * np.exp(-b_values * 15.0e-3)
signal = np.tile(signal, (4, 4, 1, 1))

# Use the method through the public function.
by_name = fit_ivim(signal, b_values, fitting="example_fixed_dstar")
by_config = fit_ivim(signal, b_values, fitting=fitting_config)
assert np.allclose(by_config.f_map.values, 0.15, atol=1.0e-3)
assert np.allclose(by_config.d_map.values, 1.0e-3, atol=1.0e-5)
assert not np.allclose(by_name.f_map.values, by_config.f_map.values, atol=1.0e-3)

# Use the method in the pipeline.
pipeline = IVIMPipeline(IVIMPipelineConfig(fitting=fitting_config))
result = pipeline.run(signal, b_values)
assert result.config.fitting == fitting_config
assert np.allclose(result.fit_result.f_map.values, by_config.f_map.values)
```

In a YAML config, the method is the `pipeline.fitting` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: ivim
pipeline:
  fitting:
    method: example_fixed_dstar
    d_star: 0.015
    fitter:
      method: lm
      tolerance: 1.0e-8
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.fitting.method == "example_fixed_dstar"
assert selected.fitting.d_star == 0.015
assert selected.fitting.fitter.max_iterations == 200
assert selected.fitting.fitter.tolerance == 1.0e-8
```

The config validation reads the registry when it runs. Thus the method is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the method. Then call `osipy.cli.config.load_config()`.

### Rules for the output and the options

- `fit()` must return the maps `D` and `f`. `fit_ivim()` puts a map of zeros in the result for `D*` or `S0` if the method does not return it.
- `fit_ivim()` and the pipeline config call `check_model()` before the fit. The default `check_model()` reads the attributes `bounds` and `initial_guess` of the method, and raises `DataValidationError` for a key that is not a parameter name of the model. If your method has these options, store them in these attributes. Override `check_model()` to add a rule, as in the example.
- An option that holds a mapping (for example `bounds`) has the default `None` in the config and in the constructor.
- A component that is made without a config gets no validation from the config model. Validate the options in the constructor and raise `DataValidationError`. `checked_bounds()` and `checked_initial_guess()` in `osipy/ivim/fitting/base.py`, and `check_b_threshold()` in `osipy/ivim/models/base.py`, do this for the built-in methods.
- The fitter option `r2_threshold` does not change the quality mask. This is a known limitation of the fitters.

## Tests

A new component needs a registry test, a test with known ground truth, and a config test.
The conformance test in `tests/unit/common/test_registry_conformance.py` checks each component of the two IVIM registries automatically.
