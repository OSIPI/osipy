# How to add a fitter

A fitter is a class that inherits `BaseFitter` and is registered in the `FITTERS` registry (`osipy/common/fitting/registry.py`).
The built-in fitters are `lm`, `wls` and `bayesian`.

This page gives only the steps that are specific to a fitter.
The file location, the options, the config, the option checks and the tests are in [Rules for every component](../contributing.md#rules-for-every-component).

## Steps

1. Write a class that inherits `BaseFitter`, and implement `fit_batch()`.
   `fit_batch()` gets a bound model and the observed data with the shape `(n_observations, n_voxels)`.
   It returns the parameters with the shape `(n_params, n_voxels)`, and the R-squared values and the convergence flags with the shape `(n_voxels,)`.
2. Set the class attribute `fitting_method_name`. `fit_image()` writes it to the field `fitting_method` of each `ParameterMap`. The default is `"unknown"`.
3. If you override `fit_image()`, include the key `"r_squared"` in the returned dict.
   `osipy.dce.fit_model()` raises `FittingError` if the key is absent.

## Example

The fitter in this example does no optimization.
It returns the initial guess of the model, which is sufficient to show the registration.

```python
from typing import Any, Literal, override

from pydantic import Field

from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.fitting import FITTERS, BaseFitter


class InitialGuessFitterConfig(MethodConfig):
    """Configuration of the initial-guess fitter."""

    method: Literal["example_initial_guess"] = "example_initial_guess"
    clip_to_bounds: bool = Field(
        default=True, description="Clip the initial guess to the parameter bounds."
    )


@FITTERS.register("example_initial_guess", config=InitialGuessFitterConfig)
class InitialGuessFitter(BaseFitter):
    """Fitter that returns the initial guess of the model."""

    fitting_method_name = "example_initial_guess"
    name = "Initial guess"
    reference = "No literature reference"

    def __init__(self, clip_to_bounds: bool = True) -> None:
        self.clip_to_bounds = clip_to_bounds

    @override
    def fit_batch(
        self, model: Any, observed_batch: Any, bounds_override: Any = None
    ) -> tuple[Any, Any, Any]:
        xp = get_array_module(observed_batch)
        params = model.get_initial_guess_batch(observed_batch, xp)
        if self.clip_to_bounds:
            bounds = self._merge_bounds(model.get_bounds(), bounds_override)
            for i, parameter in enumerate(model.parameters):
                lower, upper = bounds[parameter]
                params[i] = xp.clip(params[i], lower, upper)
        residual = observed_batch - model.predict_array_batch(params, xp)
        centered = observed_batch - xp.mean(observed_batch, axis=0, keepdims=True)
        ss_tot = xp.sum(centered**2, axis=0)
        r2 = 1.0 - xp.sum(residual**2, axis=0) / xp.where(ss_tot > 0, ss_tot, 1.0)
        converged = xp.ones(observed_batch.shape[1], dtype=bool)
        return params, r2, converged
```

The check needs a concentration array `(x, y, z, t)` in mM, the time points `(t,)` in seconds and an AIF.
The registry makes the fitter from a name or from a config, and the parameter maps of a DCE fit carry the name of the fitter.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.common.aif import ParkerAIF
    from osipy.dce import fit_model

    # A name gives the default options. A config gives its options.
    assert FITTERS.create("example_initial_guess").clip_to_bounds is True
    fitter = FITTERS.create(InitialGuessFitterConfig(clip_to_bounds=False))
    assert fitter.clip_to_bounds is False

    time = np.linspace(0.0, 300.0, 30)
    aif = ParkerAIF()(time)
    concentration = np.tile(0.1 * aif.concentration, (2, 2, 1, 1))
    result = fit_model("tofts", concentration, aif, time, fitter=fitter)
    ktrans_map = result.parameter_maps["Ktrans"]
    assert ktrans_map.fitting_method == "example_initial_guess"
    ```

## Use the fitter

`FITTERS.create()` returns a fitter instance.
Pass the instance to a function that accepts a fitter, for example `osipy.dce.fit_model(..., fitter=fitter)`.
A function that accepts a fitter name makes the fitter with its default settings.

A config field that selects a fitter accepts the new fitter.
Examples are the `pipeline.fitting.fitter` block of a DCE config and the nested `fitter` block of a T1 mapping method:

```yaml
modality: dce
pipeline:
  t1_mapping:
    method: look_locker
    fitter:
      method: example_initial_guess
  fitting:
    fitter:
      method: example_initial_guess
      clip_to_bounds: false
```

The CLI accepts this block when the package imports the module of the fitter (rule 2 of [Rules for every component](../contributing.md#rules-for-every-component)).
In one Python session, the block is valid as soon as the class is registered.
