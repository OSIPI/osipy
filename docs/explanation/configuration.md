# Registry-Driven Configuration

osipy's YAML/CLI configuration is **generated from the component registries**.
Each pipeline-component selection — the DCE pharmacokinetic model, the DSC
deconvolution method, the ASL M0 calibration, the IVIM fitting method, and so
on — is a nested, validated block whose options and parameters come directly
from what is registered.

## How it works

### Each component declares a `MethodConfig`

Every selectable component ships a small pydantic model
(`osipy.common.config.MethodConfig`). The model has the `method` field, a
`Literal` equal to the registry name of the component, and one field for each
option of the component:

```python
class OSVDConfig(MethodConfig):
    method: Literal["oSVD"] = "oSVD"
    oscillation_index: float = Field(default=0.035, gt=0.0)
    default_threshold: float = Field(default=0.2, gt=0.0, lt=1.0)
```

`MethodConfig` sets `extra="forbid"`, so a typo or an option belonging to a
different method raises a validation error instead of being silently ignored.

### The `method` key selects the parameters you see

In YAML you select a component with the `method` key, and only the options of
that component are valid:

```yaml
deconvolution:
  method: oSVD            # cSVD | oSVD | sSVD | tikhonov
  oscillation_index: 0.035
  default_threshold: 0.2
```

Switch the method and the surfaced options change with it (`sSVD`/`cSVD` expose a
single `threshold`; `oSVD` exposes `oscillation_index` and `default_threshold`;
`tikhonov` exposes `lambda_`).
The key is `method` for all components. The name of the block gives
the topic, for example `model: {method: biexponential}`.

### The config is generated from `registry × schema`

The modality config models have one field for each selection.
Each field is declared with `registry.choice()`.
This field reads the registry when it validates a value.
The `--dump-defaults` templates and the `--help-me-pls` wizard come from these same models.
The `# A | B | C` option comments are the registry names at the time the template is made.

### The same schema validates *and* builds the component

Each component type has one `Registry` (`osipy.common.registry`).
A component is registered together with its config model:

```python
@FITTERS.register("lm", config=LMFitterConfig)
class LevenbergMarquardtFitter(BaseFitter):
    def __init__(self, max_iterations=100, tolerance=1e-6, chunk_size=None, r2_threshold=0.5):
        ...
```

When the class is registered, the registry compares the config with the constructor.
Each config field other than `method` must be a keyword parameter of the constructor, with an equal default.
If it is not, the decorator raises `TypeError`.
A component without options is registered without `config`, and the registry generates a config that has only the `method` field.

The registry builds the component from a name or from a config instance:

```python
from osipy.common.fitting import FITTERS, LMFitterConfig

fitter = FITTERS.create("lm")                               # all defaults
fitter = FITTERS.create(LMFitterConfig(max_iterations=50))  # options go to the constructor
```

`registry.to_config()` changes a name or a config instance into a config instance.
`registry.choice()` gives a pydantic field that selects a component:

```python
class VFAConfig(MethodConfig):
    method: Literal["vfa"] = "vfa"
    fitter: MethodConfig = FITTERS.choice(default="lm", description="fitter for the nonlinear fit")
```

Validation and construction use one schema, so each option that the schema accepts goes to the component.

A `choice()` field accepts three kinds of value:

- A config instance, for example `LMFitterConfig(max_iterations=50)`.
- A registry name, for example `"lm"`. The result is the config of that component with its defaults.
- A mapping, for example a YAML block. The `method` key selects the config model. Unknown keys and the keys of a different method are errors.

The value of the field is always a config instance.
`model_dump()` writes all fields of the selected config model, and `model_validate()` reads them back.

A tool finds the registry of a field with `registry_choice_of()`:

```python
from osipy.asl import MultiPLDConfig
from osipy.common.registry_choice import registry_choice_of

field_choice = registry_choice_of(MultiPLDConfig.model_fields["fitter"])
print(field_choice.registry.names())    # the fitter names at this time
print(field_choice.registry.configs)    # name -> config model
print(field_choice.default)             # the default config of the field
```

### Defaults of a nested selection

A method config can select a second component. For example, the Look-Locker T1 method has a `fitter` field.
The default of that field can be different from the default of the fitter config. The Look-Locker default is the `lm` fitter with `tolerance=1e-8`, and the `lm` config has `tolerance=1e-6`.

The field gets that default: `FITTERS.choice(default=LMFitterConfig(tolerance=1e-8))`.
The field then completes a partial block from the default instance:

```yaml
t1_mapping:
  method: look_locker
  fitter:
    method: lm
    max_iterations: 200   # tolerance stays 1e-8
```

These rules apply to a field with a default:

- A block that selects the default component takes each absent key from the default instance.
- A block without a `method` key selects the default component.
- A name that selects the default component gives the default instance.
- A block that selects a different component takes the defaults of that component.

The constructor of the component obeys the same rule through `registry.to_config(value, default=...)`.
Thus `LookLockerT1Mapping(fitter="lm")` also has `tolerance=1e-8`.

All registries use `Registry`: the fitter registry, the three ASL registries (M0 calibration, difference method, quantification method), the three DCE registries (pharmacokinetic model, T1 mapping method, concentration model), the three AIF registries (population AIF model, AIF detector, AIF source), the three DSC registries (deconvolution method, leakage correction method, normalization method) and the two IVIM registries (signal model, fitting method).

### Adding a method

1. Write the component class and its `MethodConfig` subclass.
2. Register the class with the decorator of the registry, for example `@FITTERS.register("mymethod", config=MyConfig)`.

See [How to add a fitter](../how-to/add-fitter.md) for a complete example, and [Extension Points](architecture.md#extension-points) for the decorator of each registry.

The component then becomes a selectable option in the config, in
`--dump-defaults`, and in the wizard. No edit of the schema, runner, or
wizard is necessary.

## When a new component becomes selectable

A component is selectable as soon as it is registered.
This applies to `registry.create()`, `registry.to_config()`, the pipeline configs, the config models and the YAML schema.
Each of them reads the registry when it runs. The order of the imports has no effect.

```python
from osipy.cli.config import load_config   # the config models exist now
import my_package.my_fitter                # registers "my_fitter" later

config = load_config("config.yaml")        # "my_fitter" is a valid selection
```

The `--dump-defaults` template and the wizard also list the component while it is registered.
To use a custom component with the `osipy` command, the module that registers it must be imported in the same process before the config is loaded.

## Acquisition and method

A config has two kinds of blocks.

- An `acquisition` block holds each value that the acquisition of the data fixes. Examples are the ASL labeling type, the post-labeling delay, the labeling duration and the DSC echo time. A user cannot select a different value for the same dataset. The keys are fields of the acquisition class of the modality in `osipy/common/types.py` (for example `ASLAcquisitionParams`), which the data loaders also fill.
- A `method` block selects an algorithm that a user can replace on the same dataset. Examples are `single_pld` and `multi_pld` for ASL quantification.
- An assumed constant (for example `t1_blood` or `partition_coefficient`) is an option of the method that uses it.

A property of the data is not a registry entry. For example, the ASL labeling type selects the equation inside the `single_pld` method. It does not select a component.

## Per-modality shape

| Modality | Nested component blocks |
|----------|-------------------------|
| DCE | `acquisition` (TR, flip angles, baseline frames, relaxivity, assumed T1), `t1_mapping.method` (`vfa` with `fit_method`, or `look_locker`, each with a nested `fitter`), `concentration.method`, `aif.method` (`population` with a nested `model`, `detected` with a nested `detector`, or `provided`), `model.method`, `fitting` (a nested `fitter`, `fit_delay`, `bounds`, `initial_guess`) |
| DSC | `acquisition` (echo time, baseline frames), `leakage.method` (`bsw` with `use_t1_correction`, `use_t2_correction` and `fitting_range`, or `none` for no correction), `deconvolution.method` (`sSVD` or `cSVD` with `threshold`, `oSVD` with `oscillation_index` and `default_threshold`, or `tikhonov` with `lambda_`) |
| ASL | `acquisition` (labeling type, PLD, labeling duration, bolus duration, volume order), `m0.method`, `difference.method`, `quantification.method` (`single_pld` or `multi_pld`, with a nested `fitter`) |
| IVIM | `model.method` (`biexponential`, or `simplified` with `b_threshold`), `fitting.method` (`segmented`, `full` or `bayesian`, each with a nested `fitter`, `bounds` and `initial_guess`) |

Other parameters that do not belong to a method or to the acquisition (DSC
`hematocrit_ratio`, IVIM `normalize_signal`, …) stay as flat keys in the
`pipeline` block. Generate an
authoritative template with `osipy --dump-defaults dce` (or `dsc`/`asl`/`ivim`);
see [How to Run a Pipeline from YAML](../how-to/run-pipeline-cli.md) for runnable
examples.
