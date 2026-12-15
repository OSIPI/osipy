# How to add an IVIM component

IVIM has two component types: the signal model and the fitting method.
Each component type has a registry in `osipy.ivim`. This page has one section for each of them.

This page gives only the steps that are specific to each component type.
The file location, the options, the config, the option checks and the tests are in [Rules for every component](../contributing.md#rules-for-every-component).
The fitting method is the example with options and a config. The signal model has no options.

The b-values are values that the acquisition fixes. They come from the data, and they are an argument of `fit_ivim()` and of `IVIMPipeline.run()`. They are not an option of a model or of a fitting method. See [Acquisition and method](../explanation/configuration.md#acquisition-and-method).

Use the parameter names of the built-in models (`S0`, `D`, `D*`, `f`) where they apply.

## Add a signal model

A signal model is a class that inherits `IVIMModel` and is registered in the `IVIM_MODELS` registry (`osipy/ivim/models/registry.py`).
The built-in models are `biexponential` and `simplified`.

1. Write a class that inherits `IVIMModel`.
   Set the class attributes `parameters` and `parameter_units`, and annotate them with `ClassVar`.
2. Implement `_predict()` and `get_bounds()`.
   The fitter calls `_predict()` with `b_values` in s/mm^2 of shape `(n_b, 1)` and `params` of shape `(n_params, n_voxels)`. It returns the signal with the shape `(n_b, n_voxels)`.

The model in this example is the bi-exponential model with an upper bound of 0.3 for the perfusion fraction.

```python
from typing import Any, ClassVar, override

import numpy as np

from osipy.ivim import IVIM_MODELS, IVIMModel


@IVIM_MODELS.register("example_bounded_fraction")
class BoundedFractionModel(IVIMModel):
    """Bi-exponential IVIM model with an upper bound of 0.3 for f."""

    name = "IVIM bi-exponential (bounded f)"
    reference = "No literature reference"
    parameters: ClassVar[list[str]] = ["S0", "D", "D*", "f"]
    parameter_units: ClassVar[dict[str, str]] = {
        "S0": "a.u.",
        "D": "mm^2/s",
        "D*": "mm^2/s",
        "f": "",
    }

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "S0": (0.0, np.inf),
            "D": (0.1e-3, 5.0e-3),
            "D*": (2.0e-3, 100.0e-3),
            "f": (0.0, 0.3),
        }

    def _predict(self, b_values: Any, params: Any, xp: Any) -> Any:
        """Predict the signal from ``[S0, D, D*, f]``.

        ``b_values`` has the shape ``(n_b,)`` or ``(n_b, 1)``. ``params`` has
        the shape ``(4,)`` or ``(4, n_voxels)``.
        """
        s0, d, d_star, f = params[0], params[1], params[2], params[3]
        return s0 * ((1 - f) * xp.exp(-b_values * d) + f * xp.exp(-b_values * d_star))
```

The check needs a signal `(x, y, z, n_b)` and the b-values `(n_b,)` in s/mm^2.
The signal has a perfusion fraction of 0.2, and the fit gives it within 0.01.

??? example "Check the component"

    ```python
    from osipy.ivim import fit_ivim

    b_values = np.array([0.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    truth = {"S0": 1.0, "D": 1.0e-3, "D*": 15.0e-3, "f": 0.2}
    signal = np.tile(BoundedFractionModel().predict(b_values, truth), (4, 4, 1, 1))

    result = fit_ivim(signal, b_values, model="example_bounded_fraction")
    assert np.allclose(result.f_map.values, 0.2, atol=0.01)
    ```

In a YAML config, the model is the `pipeline.model` block:

```yaml
modality: ivim
pipeline:
  model:
    method: example_bounded_fraction
```

The CLI accepts a YAML block of this page when the package imports the module of the component (rule 2 of [Rules for every component](../contributing.md#rules-for-every-component)).
In one Python session, the block is valid as soon as the class is registered.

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

1. Write a class that inherits `BaseIVIMFittingMethod`, and implement `fit()`.
   `signal` has the shape `(x, y, z, n_b)`, `(x, y, n_b)` or `(n_voxels, n_b)`. `b_values` has the shape `(n_b,)`, in s/mm^2. `mask` has the spatial shape of `signal`, or is `None`.
   The return value is one 3D `ParameterMap` for each parameter, with the parameter name as the key.
2. Give the method a nested `fitter` config field, and make the fitter with `FITTERS.create()`. Do not write an optimizer.
   Declare the field as `fitter: MethodConfig = FITTERS.choice(default=...)`. In the constructor, call `FITTERS.to_config(fitter, default=...)` with the same default.
   A partial `fitter` block then keeps the default options of the method.

Three functions in `osipy.ivim.fitting` do the steps that the built-in methods share:

- `prepare_fit_data()` gives the signal as a 4D array and the mask as a 3D array, on the device of the backend.
- `apply_ivim_quality_and_swap()` applies the IVIM quality mask to the maps. It also exchanges `D` and `D*` in the voxels where `D` is larger.
- `check_parameter_names()` raises `DataValidationError` for a parameter name that the model does not have.

The method in this example holds `D*` at a constant value and fits the other parameters.

```python
from typing import Any, Literal, override

from pydantic import Field, field_validator

from osipy.common.checks import check_in_validator, check_positive
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import FITTERS, LMFitterConfig
from osipy.ivim import IVIM_FITTING_METHODS, BaseIVIMFittingMethod
from osipy.ivim.fitting import apply_ivim_quality_and_swap, prepare_fit_data
from osipy.ivim.models.binding import BoundIVIMModel

# The default fitter of the method: the LM fitter with 200 iterations.
DEFAULT_FITTER = LMFitterConfig(max_iterations=200)


class FixedDStarConfig(MethodConfig):
    """Configuration of the fit with a constant D*."""

    method: Literal["example_fixed_dstar"] = "example_fixed_dstar"
    d_star: float = Field(default=10.0e-3, description="mm^2/s, constant value of D*")
    fitter: MethodConfig = FITTERS.choice(
        default=DEFAULT_FITTER, description="fitter for the signal model + parameters"
    )

    @field_validator("d_star")
    @classmethod
    def validate_d_star(cls, v: float) -> float:
        """Validate that ``d_star`` is above 0."""
        return check_in_validator(check_positive, "d_star", v)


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
        self.d_star = check_positive("d_star", d_star)
        self.fitter = FITTERS.to_config(fitter, default=DEFAULT_FITTER)

    def check_model(self, model: Any) -> None:
        """Raise ``DataValidationError`` if the model has no ``D*``."""
        if "D*" not in model.parameters:
            msg = f"example_fixed_dstar needs a model with D*, got {model.name}"
            raise DataValidationError(msg)

    @override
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
```

The check needs a signal `(x, y, z, n_b)` and the b-values `(n_b,)` in s/mm^2.
The signal has `D*` = 15e-3 mm^2/s, `f` = 0.15 and `D` = 1e-3 mm^2/s. With `d_star=15.0e-3`, the fit gives `f` and `D`. With the default `d_star`, the fit gives a different `f`.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.ivim import fit_ivim

    # A partial fitter block keeps the default options of the method.
    fitting_config = FixedDStarConfig(d_star=15.0e-3, fitter={"tolerance": 1.0e-8})
    method = IVIM_FITTING_METHODS.create(fitting_config)
    assert method.fitter == LMFitterConfig(max_iterations=200, tolerance=1.0e-8)

    b_values = np.array([0.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    signal = 0.85 * np.exp(-b_values * 1.0e-3) + 0.15 * np.exp(-b_values * 15.0e-3)
    signal = np.tile(signal, (4, 4, 1, 1))

    by_name = fit_ivim(signal, b_values, fitting="example_fixed_dstar")
    by_config = fit_ivim(signal, b_values, fitting=fitting_config)
    assert np.allclose(by_config.f_map.values, 0.15, atol=1.0e-3)
    assert np.allclose(by_config.d_map.values, 1.0e-3, atol=1.0e-5)
    assert not np.allclose(by_name.f_map.values, 0.15, atol=1.0e-3)
    ```

In a YAML config, the method is the `pipeline.fitting` block. The `fitter` block is partial, thus `max_iterations` keeps the value 200 of the method.

```yaml
modality: ivim
pipeline:
  fitting:
    method: example_fixed_dstar
    d_star: 0.015
    fitter:
      method: lm
      tolerance: 1.0e-8
```

### Rules for the output and the options

- `fit()` must return the maps `D` and `f`. `fit_ivim()` puts a map of zeros in the result for `D*` or `S0` if the method does not return it.
- `fit_ivim()` and the pipeline config call `check_model()` before the fit. The default `check_model()` reads the attributes `bounds` and `initial_guess` of the method, and raises `DataValidationError` for a key that is not a parameter name of the model. If your method has these options, store them in these attributes. Override `check_model()` to add a rule, as in the example.
- An option that holds a mapping (for example `bounds`) has the default `None` in the config and in the constructor.
- `checked_bounds()` and `checked_initial_guess()` in `osipy/ivim/fitting/base.py`, and `check_b_threshold()` in `osipy/ivim/models/base.py`, are the option checks of the built-in methods. Use them for the same options.
- The fitter option `r2_threshold` does not change the quality mask. This is a known limitation of the fitters.
