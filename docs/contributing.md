# Contributing to osipy

This page gives the setup, the conventions and the checks for a change to osipy.
To add an algorithm, read [Add a component](#add-a-component).

## Development Setup

The environment and the lockfile are managed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/OSIPI/osipy.git
cd osipy
uv sync --extra dev --extra docs   # Set up the environment
```

### Tests

```bash
uv run pytest                      # All tests
uv run pytest tests/unit/dce       # One area
uv run pytest -m "not slow"        # Skip slow tests
```

### Code quality

```bash
uv run pre-commit run -a           # Lint, format, and type check, as CI does
uv run ruff check .                # Lint (autofix is on)
uv run ruff format .               # Format
uv run ty check                    # Type check
```

The type checker is [ty](https://docs.astral.sh/ty/). The pre-commit hook runs it in an isolated environment, thus it does not change `uv.lock` or your virtual environment.

### Documentation

```bash
uv run mkdocs build                # Build docs to site/
uv run mkdocs serve                # Docs at http://127.0.0.1:8000
```

## Key Conventions

### Array module (`xp`)

All numerical code gets the array module from its inputs, so that it runs on the CPU (NumPy) and on the GPU (CuPy):

```python
from osipy.common.backend.array_module import get_array_module

def my_function(data, other):
    xp = get_array_module(data, other)
    return xp.exp(-data / other)
```

Direct `np.*` is permitted only for type hints, constants (`np.pi`), I/O and matplotlib code.
SciPy is not a dependency. [The xp Abstraction Pattern](explanation/xp-abstraction.md#replacements-for-scipy) gives the replacement for each SciPy module.

### Time units

The public API uses seconds. DCE models convert to minutes internally with `_convert_time()`. Ktrans is in 1/min.

### Units of `ve` and `vp`

osipy gives `ve` and `vp` as fractions (0 to 1), with the unit string `"fraction"`. The OSIPI CAPLEX gives these quantities in mL/100mL. Multiply by 100 to get mL/100mL.

### Quality masks

Invalid voxels hold NaN or 0. Apply a mask before you aggregate a parameter map.
`quality_mask` marks the voxels that were fitted. It is not an R-squared filter. For the voxels with a reliable fit, also apply an R-squared threshold.

This example is for a DCE fit: `result` is the `DCEFitResult` that `osipy.dce.fit_model()` returns, and `quality_mask` and `r_squared_map` have the shape `(x, y, z)`.
The ASL and IVIM results name the R-squared field `r_squared`.

??? example "Make example data"

    ```python
    import numpy as np

    from osipy.common.aif import ParkerAIF
    from osipy.dce import DCE_MODELS, fit_model

    time = np.linspace(0.0, 300.0, 40)
    aif = ParkerAIF()(time)
    curve = DCE_MODELS.create("tofts").predict(
        time, aif.concentration, {"Ktrans": 0.2, "ve": 0.3}
    )
    result = fit_model("tofts", np.tile(curve, (4, 4, 2, 1)), aif, time)
    ```

```python
reliable = result.quality_mask & (result.r_squared_map >= 0.5)
mean_ktrans = result.parameter_maps["Ktrans"].values[reliable].mean()
print(round(float(mean_ktrans), 3))
```

With the example data, the output is `0.2` (the Ktrans of the data, in 1/min).

### OSIPI standards

Use the CAPLEX parameter names (Ktrans, ve, vp, CBF). Put the OSIPI codes in the docstrings. See [OSIPI Standards](explanation/osipi-standards.md).

## Add a component

A component is one algorithm in a registry, for example a pharmacokinetic model or a deconvolution method.
Each component type has a how-to page with the steps that are specific to it and a complete example:

- [How to add a DCE component](how-to/add-pharmacokinetic-model.md) (pharmacokinetic model, T1 mapping method, concentration model, population AIF, AIF detector, AIF source)
- [How to add an ASL component](how-to/add-asl-quantification-model.md) (quantification method, M0 calibration method, difference method)
- [How to add an IVIM component](how-to/add-ivim-component.md) (signal model, fitting method)
- [How to add a DSC component](how-to/add-dsc-component.md) (deconvolution method, leakage correction method, normalization method)
- [How to add a fitter](how-to/add-fitter.md)

The rules in the next section apply to each component type.
[Registry-Driven Configuration](explanation/configuration.md) explains how a registered component becomes a config option.
[Extension Points](explanation/architecture.md#extension-points) lists the registries and their packages.

### Rules for every component

1. Make sure that the component is a method. A method is an algorithm that a user can replace on the same dataset.
   A value that the acquisition fixes is not a method and is not an option of a method. See [Acquisition and method](explanation/configuration.md#acquisition-and-method).
2. Write the class and its config in one file, in the package of the registry.
   Import the file in the `__init__.py` of that package. The decorator runs when Python imports the file, and the component is not in the registry before that.
3. Inherit the base class of the registry. Set the class attributes `name` and `reference` at the top of the class.
   Annotate a class attribute that holds a list or a dict with `ClassVar`.
4. Give each option as a keyword parameter of the constructor.
5. Declare a `MethodConfig` subclass (`osipy.common.config`) for the options.
   Set the `method` field to a `Literal` of the registry name, with the same value as the default.
   Give each option a field with the same name and the same default as the constructor parameter.
   Declare the default as a keyword: `Field(default=0.5, description="...")`.
   An option that holds a list is a tuple in the config and in the constructor.
6. Write the check of an option one time, as a function that raises `DataValidationError`.
   Call the function in the constructor. Call it in a pydantic validator of the config through `check_in_validator`.
   `osipy/common/checks.py` has the shared checks (`check_positive`, `check_fraction`, `check_lower_upper`, `check_parameter_names`).
   A component that is made without a config gets no validation from the config model. Thus the constructor must do the check.
7. Register the class with `@REGISTRY.register("name", config=YourConfig)`.
   If the component has no options, omit `config`. The registry then generates a config that has only the `method` field.
8. Use the `xp` array module for each array operation (see [The xp Abstraction Pattern](explanation/xp-abstraction.md)).
   Raise `DataValidationError` for invalid input.
9. Write the file in this order: module docstring, imports, module constants, config classes, component classes, public functions, private helper functions, `__all__`.
   A method that overrides a documented base method and adds no information has no docstring. Decorate it with `@override`.
10. Write the docstrings and the `Field` descriptions. They become the API reference and the configuration reference.
    Cite the source of the method in the docstring and in `reference`, and read the source first.
11. Add the tests in [Tests for a component](#tests-for-a-component).

The registry checks the config against the constructor when Python imports the module.
If a config field is not a constructor parameter, or if a default is different, the decorator raises `TypeError`.
A constructor parameter without a config field is permitted. Such a parameter is available from Python only.

Do not edit the CLI schema, the wizard or the YAML template. They read the registry.
The component is a valid selection in Python and in YAML as soon as it is registered. See [When a new component becomes selectable](explanation/configuration.md#when-a-new-component-becomes-selectable).

A user selects a registered component in one of these ways:

- By name, with the default options: `fit_model("name", ...)`.
- By config, with its options: `fit_model(XConfig(option=value), ...)`.
- In a pipeline config: `DCEPipelineConfig(model="name")` or `DCEPipelineConfig(model=XConfig(...))`.
- In a YAML config, as a block with the key `method` and one key for each option.

`REGISTRY.create(name_or_config)` makes the component from a name or from a config. These ways apply to each registry, thus the how-to pages show only one of them for each example.

This example shows rules 3 to 9 for a normalization method with one option.
The constructor and the config use the same check, thus the two reject the same value with the same message.

```python
"""Quantile normalization (example)."""

from typing import Any, Literal, override

from pydantic import Field, field_validator

from osipy.common.backend.array_module import get_array_module
from osipy.common.checks import check_in_validator, is_finite_number
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.dsc import NORMALIZATION_METHODS, BaseNormalizer


class QuantileNormalizerConfig(MethodConfig):
    """Configuration of the quantile normalization."""

    method: Literal["example_quantile"] = "example_quantile"
    quantile: float = Field(
        default=0.5, description="quantile of the reference region (0 to 1)"
    )

    @field_validator("quantile")
    @classmethod
    def validate_quantile(cls, v: float) -> float:
        """Validate that ``quantile`` is from 0 to 1."""
        return check_in_validator(_check_quantile, v)


@NORMALIZATION_METHODS.register("example_quantile", config=QuantileNormalizerConfig)
class QuantileNormalizer(BaseNormalizer):
    """Reference value is a quantile of the reference region."""

    name = "Quantile"
    reference = "No literature reference"

    def __init__(self, quantile: float = 0.5) -> None:
        self.quantile = _check_quantile(quantile)

    @override
    def reference_value(self, values: Any) -> float:
        xp = get_array_module(values)
        return float(xp.quantile(values, self.quantile))


def _check_quantile(value: object) -> float:
    """Return ``value`` as a float if it is a number from 0 to 1."""
    if not is_finite_number(value) or not 0.0 <= value <= 1.0:
        msg = f"quantile must be a number from 0 to 1, got {value!r}"
        raise DataValidationError(msg)
    return float(value)
```

The check shows that the option changes the result, and that the constructor and the config give the same message for a value that is not valid.

??? example "Check the component"

    ```python
    import numpy as np
    from pydantic import ValidationError

    # The option changes the result.
    values = np.arange(1.0, 102.0)
    median = NORMALIZATION_METHODS.create("example_quantile").reference_value(values)
    upper = NORMALIZATION_METHODS.create(
        QuantileNormalizerConfig(quantile=0.9)
    ).reference_value(values)
    print(median, upper)

    # The constructor raises DataValidationError.
    try:
        QuantileNormalizer(quantile=1.5)
    except DataValidationError as exc:
        print(exc)

    # The config raises ValidationError with the same message.
    try:
        QuantileNormalizerConfig(quantile=1.5)
    except ValidationError as exc:
        print(exc.errors()[0]["msg"])
    ```

    ```text
    51.0 91.0
    quantile must be a number from 0 to 1, got 1.5
    Value error, quantile must be a number from 0 to 1, got 1.5
    ```

### Tests for a component

Write the tests in the same pull request as the component, in `tests/unit/<area>/`.
A new component needs these tests:

1. A registry test. The name is in `REGISTRY.names()`, `REGISTRY.create()` returns the component, and an unknown name raises `DataValidationError`.
2. A recovery test. Run the component on synthetic data with known ground truth and assert that it recovers the parameters.
3. A config test, if the component has a `MethodConfig`. The config validates, and it makes the component with the options applied.
4. A test for each option. A value that is not the default changes the result of the component. The same value in a YAML config changes the result of the CLI run.

A component with a new numerical path also needs a case in `tests/integration/test_gpu_equivalence.py`. That test is skipped when CuPy is not installed.

These rules apply to the tests:

- Use the shared fixtures in `tests/conftest.py` (`dce_dro`, `dsc_dro`, `asl_dro`, `ivim_dro`, the `osipi_*_dro` reference fixtures and the `generate_synthetic_*_data` helpers).
- Take the tolerances for parameter accuracy from `DEFAULT_TOLERANCES` in `osipy/common/validation/comparison.py`. Do not use a larger tolerance.
- Give each random generator a seed.
- Do not make a test pass with a larger tolerance, a deleted assertion, a `skip` or `xfail` marker, or a warning filter. Warnings are errors in the test run.

`tests/unit/common/test_registry_conformance.py` checks each component of each registry without a change to the test: the base class, `name`, `reference`, and that the config makes the component.
`tests/unit/docs/test_howto_examples.py` runs the Python examples of the five how-to pages, and validates their YAML blocks.

## Docstrings

Write NumPy-style docstrings. Give the OSIPI code of each quantity that has one, and cite the lexicon:

```python
def kep_from_ktrans(ktrans: float, ve: float) -> float:
    """Return the rate constant kep = Ktrans / ve.

    Parameters
    ----------
    ktrans : float
        Volume transfer constant (OSIPI: Q.PH1.008), 1/min.
    ve : float
        Relative volume fraction of the extravascular extracellular space
        (OSIPI: Q.PH1.001), as a fraction (0 to 1).

    Returns
    -------
    float
        Rate constant kep, 1/min.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    """
    return ktrans / ve
```

## What a page says

A page says what the user gives and what the user gets. It does not record defects.

- State a necessary input as an instruction at the point of use ("For a NIfTI file of signal, set `t1_assumed`").
- State a limit that is part of the design one time, on the page where the user meets it, as plain text.
- Do not describe a defect on a page. Open an issue and correct the code. A silent incorrect result is a defect: the code must raise an error.
- Use a warning box only for a risk that stays when the software is correct. The home page and the README have only the development status notice.

## Scope of a pull request

A pull request does one thing: one bug fix, one feature, or one refactor.

- Do not include refactors, renames, or style changes that the change does not need.
- Do not change a public signature, a default value, or a config shape outside the stated scope.
- Ask a maintainer before you change a public signature, a default value, a bound or tolerance, or the numbers that a method gives for the same input.
- If you find a defect that is not in the scope, report it in the description or open an issue.

The full rules are in `AGENTS.md` at the root of the repository ("Scope of a Change" and "Definition of Done").

## Show that results are identical

If your change must not change results (a refactor, a rename, a performance change), show it with the golden-output regression test:

```bash
uv run python -m tests.regression.capture --ref main   # Capture a regression baseline
uv run pytest tests/regression                         # Compare the working tree with the baseline
```

Add `--backend gpu` to the capture command to make a GPU baseline. The CPU comparison is bitwise.
The capture script reads the `osipy` package of the ref with `git archive`, thus your branch and your working tree do not change.
The baseline goes to `tests/regression/baseline/`, which git ignores. Do not commit it.
Without a baseline, the regression tests are skipped. Capture a new baseline when the base changes.
State the result in the description of the pull request.

## Validating against DROs

A Digital Reference Object (DRO) holds parameter maps with known values.
`load_dro()` reads the reference maps, and `validate_against_dro()` compares your maps with them.
The example reads the DRO fixtures of the repository. Run it from the root of the repository:

<!-- no-run: reads tests/fixtures/osipi_dro of the repository; run it from the root of the repository -->
```python
from osipy.common.validation import load_dro, validate_against_dro

dro = load_dro("tests/fixtures/osipi_dro/dce")
print(sorted(dro.parameters))

# `computed` holds the maps of your fit, with the shape of the reference maps.
# This example makes them from the reference maps with a small error.
computed = {name: values + 0.001 for name, values in dro.parameters.items()}
report = validate_against_dro(computed, dro)
print(report.summary())
```

```text
['Ktrans', 'vp']
Validation Report: dce
Overall: PASS

Parameter Results:
  Ktrans: 100.0% within tolerance [PASS]
  vp: 100.0% within tolerance [PASS]
```

The default tolerances are `DEFAULT_TOLERANCES` in `osipy/common/validation/comparison.py`.
See the [OSIPI DCE Challenge (OSF)](https://osf.io/u7a6f/) for DCE DROs and the [OSIPI IVIM Code Collection](https://github.com/OSIPI/TF2.4_IVIM-MRI_CodeCollection) for IVIM test data.
