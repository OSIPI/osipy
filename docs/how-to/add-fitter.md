# How to add a fitter

A fitter is a class that inherits `BaseFitter` and is registered in the `FITTERS` registry (`osipy/common/fitting/registry.py`).
The registry makes the fitter from a name or from a config object.

## Steps

1. Write a class that inherits `BaseFitter`.
   Implement `fit_batch()`.
   Set the class attributes `name` and `reference`.
   Use the `xp` array module for all array operations.
2. Declare a `MethodConfig` subclass for the tunable options.
   Set the `method` field to a `Literal` of the registry name, with the same value as the default.
   Give each option the same name and the same default as the constructor parameter.
   If you override `fit_image()`, include the key `"r_squared"` in the returned dict.
   `osipy.dce.fit_model()` raises `FittingError` if the key is absent.
3. Register the class with `@FITTERS.register("name", config=YourConfig)`.
   If the fitter has no options, omit `config`. The registry then generates an empty config.
4. Make the fitter with `FITTERS.create("name")` or `FITTERS.create(YourConfig(...))`.

The registry checks the config against the constructor when Python imports the module.
If a config field is not a constructor parameter, or if a default is different, the decorator raises `TypeError`.
A constructor parameter without a config field is permitted. Such a parameter is available from Python only.

## Example

The fitter in this example does no optimization.
It returns the initial guess of the model, which is sufficient to show the registration.

```python
from typing import Any, Literal

from pydantic import Field

from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.fitting import FITTERS, BaseFitter


class InitialGuessFitterConfig(MethodConfig):
    """Configuration of the initial-guess fitter."""

    method: Literal["example_initial_guess"] = "example_initial_guess"
    clip_to_bounds: bool = Field(
        True, description="Clip the initial guess to the parameter bounds."
    )
    r2_threshold: float = Field(
        0.5, ge=0.0, le=1.0, description="Minimum R-squared value for a valid fit."
    )


@FITTERS.register("example_initial_guess", config=InitialGuessFitterConfig)
class InitialGuessFitter(BaseFitter):
    """Fitter that returns the initial guess of the model."""

    fitting_method_name = "example_initial_guess"
    name = "Initial guess"
    reference = "No literature reference"

    def __init__(self, clip_to_bounds: bool = True, r2_threshold: float = 0.5) -> None:
        self.clip_to_bounds = clip_to_bounds
        self.r2_threshold = r2_threshold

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


# Make the fitter by name. All options have their defaults.
fitter = FITTERS.create("example_initial_guess")
assert isinstance(fitter, InitialGuessFitter)
assert fitter.clip_to_bounds is True
assert fitter.r2_threshold == 0.5

# Make the fitter from a config. The options go to the constructor.
config = InitialGuessFitterConfig(clip_to_bounds=False, r2_threshold=0.8)
fitter = FITTERS.create(config)
assert fitter.clip_to_bounds is False
assert fitter.r2_threshold == 0.8

# The registry lists the name and holds the config model.
assert "example_initial_guess" in FITTERS.names()
assert FITTERS.config_class("example_initial_guess") is InitialGuessFitterConfig
```

## Use the fitter

`FITTERS.create()` returns a fitter instance.
Pass the instance to a function that accepts a fitter, for example `osipy.dce.fit_model(..., fitter=fitter)`.
A function that accepts a fitter name makes the fitter with its default settings.

A config field that selects a fitter accepts the new fitter.
Examples are the `pipeline.fitting.fitter` block of a DCE config and the nested `fitter` block of a T1 mapping method:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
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
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.t1_mapping.fitter == InitialGuessFitterConfig()
assert selected.fitting.fitter == InitialGuessFitterConfig(clip_to_bounds=False)

# The method configs accept the same selection in Python.
from osipy.asl import MultiPLDConfig

multi_pld = MultiPLDConfig(fitter="example_initial_guess")
assert multi_pld.fitter == InitialGuessFitterConfig()
```

The config validation reads the registry when it runs. Thus the fitter is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the fitter. Then call `osipy.cli.config.load_config()`.

## Tests

A new fitter needs a recovery test on synthetic data and a config test.
The conformance test in `tests/unit/common/test_registry_conformance.py` checks each registered fitter automatically.
