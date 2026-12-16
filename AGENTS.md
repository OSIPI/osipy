# osipy Development Guidelines

osipy is an MRI perfusion analysis library implementing OSIPI standards for four modalities: DCE-MRI (pharmacokinetic modeling), DSC-MRI (deconvolution-based perfusion), ASL (arterial spin labeling), and IVIM (intravoxel incoherent motion). It provides data loading, signal processing, model fitting, a config-driven CLI, and BIDS-compliant export.

**Stack**: Python 3.12+, numpy (optional cupy for GPU), nibabel, pydicom, pydantic, pyyaml, matplotlib. Docs are MkDocs + mkdocstrings. Environment and lockfile are managed with `uv`.

Scope and requirements live in [PRD.md](PRD.md). Before a major feature or architectural change, check it against the PRD; if it contradicts or extends the PRD, flag it for discussion instead of proceeding.

## Layout

```text
osipy/
├── common/      # Shared: I/O, AIF, fitting, config, validation, backend (xp)
├── dce/         # T1 mapping, signal-to-concentration, PK models
├── dsc/         # Deconvolution, leakage correction, normalization
├── asl/         # M0 calibration, differencing, CBF/ATT quantification
├── ivim/        # Signal models and fitting methods
├── pipeline/    # End-to-end workflows
└── cli/         # Config schema, wizard, runner
tests/unit/<area>/     # Unit tests, one directory per package above
tests/integration/     # Pipeline, CLI, reproducibility, GPU equivalence
tests/regression/      # Golden-output comparison with a captured baseline
tests/fixtures/        # OSIPI DRO and CodeCollection reference data
docs/                  # tutorials/, how-to/, reference/, explanation/
```

Architecture is described in [docs/explanation/architecture.md](docs/explanation/architecture.md); configuration in [docs/explanation/configuration.md](docs/explanation/configuration.md).

## Commands

```bash
uv sync --extra dev --extra docs   # Set up the environment
uv run pytest                      # All tests
uv run pytest tests/unit/dce       # One area
uv run pytest -m "not slow"        # Skip slow tests
uv run python -m tests.regression.capture --ref main   # Capture a regression baseline
uv run pytest tests/regression     # Compare the working tree with the baseline
uv run ruff check .                # Lint (autofix is on)
uv run ruff format .               # Format
uv run ty check                    # Type check
uv run pre-commit run -a           # Lint, format, and type check, as CI does
uv run mkdocs build                # Build docs to site/
uv run mkdocs serve                # Docs at http://127.0.0.1:8000
```

## Definition of Done

A change is finished when all of these hold. Report any that were skipped or failing; do not describe work as done otherwise.

1. `pre-commit run -a` passes. It runs `ruff check`, `ruff format`, and the `ty` type checker. CI runs the same hooks.
2. `ty` reports no diagnostics. If a diagnostic cannot be corrected, suppress it on its line with `# ty: ignore[rule]` and give the reason in the PR description. Do not change the `ty` configuration to hide it.
3. Tests for the change exist (see [Testing](#testing)) and the full `pytest` run passes.
4. Docs are updated where the change calls for it (see [Documentation](#documentation)) and `mkdocs build` succeeds.
5. Every new quantity, model, and process is named per the OSIPI lexicons (see [OSIPI naming and units](#osipi-naming-and-units)).
6. Every source is cited and its license checked **before committing** (see [Sources and Licensing](#sources-and-licensing)).
7. The diff contains only the change: no files from `scratch/`, `data/`, `site/`, or `test_runs/`.
8. An independent self-review has been run and its findings resolved (see [Self-Review Before Opening a PR](#self-review-before-opening-a-pr)).
9. The change stays in its scope (see [Scope of a Change](#scope-of-a-change)).

## Scope of a Change

A PR does one thing. A reviewer must be able to see from the title what the diff contains.

- One concern for each PR: one bug fix, one feature, or one refactor. Open a second PR for a second concern.
- Do not include refactors, renames, or style changes that the stated change does not need. `ruff format` output on the lines that you changed is not a style change.
- Do not change a public signature, a default value, or a config shape outside the stated scope. If the change needs one, say so in the PR title and description.
- Do not edit release notes, changelogs, or version fields. CI writes them.

Stop and ask the maintainer before you make one of these changes, unless the issue or the maintainer asked for it:

- A change to a public function signature, a public class, or a name in an `__all__` list.
- A change to a default value, a bound, a tolerance, or a threshold.
- A change that gives different numbers for the same input (a different equation, convention, unit, or algorithm step).
- The removal of a registered component, a config key, or a CLI option.
- A new dependency.

If you find a defect that is not in the scope of the PR, do not correct it in the same PR. Report it in the PR description or open an issue.

### Show that results are identical

A refactor, a rename, a performance change, or a dependency update must not change results. Show this with the golden-output regression test:

1. Capture a baseline from the base of the PR: `python -m tests.regression.capture --ref main` (add `--backend gpu` for the GPU).
2. Run `pytest tests/regression` on the PR branch. The comparison is bitwise on the CPU and on the GPU. Capture the GPU baseline on the machine that runs the test.
3. State the result in the PR description. If a case differs, the PR changes numbers: stop and ask the maintainer, or explain each difference.

The capture script exports the `osipy` package of the ref with `git archive`. It does not change the branch or the working tree. The baseline goes to `tests/regression/baseline/`, which git ignores. Do not commit a baseline. Without a baseline, the regression tests are skipped. A baseline stays in effect until you capture a new one or delete the directory, thus capture a new one when the base changes.

The cases come from the registries, thus a new component gets a case automatically. A new case that is not in the baseline is skipped. The ref must have the `Registry` API.

## Code Rules

- Type-hint every function. `ty` checks the types, and the ruff `ANN` rules reject a function in `osipy/` without annotations.
- NumPy-style docstrings on public classes and functions (ruff `D` rules enforce this).
- A method that overrides a documented base method and adds no information has no docstring. Decorate it with `@override` (`typing`). The API reference then shows the docstring of the base method. If the override has a different equation, unit, default, OSIPI code, citation, parameter, or error, write its full docstring.
- The API reference does not show a name that starts with an underscore. Give a private helper a short docstring: a summary line, and the units, shapes, or reasons that the signature does not show.
- Raise exceptions from `osipy.common.exceptions` (`DataValidationError`, `FittingError`, `AIFError`, `IOError`), not bare `ValueError`. The exception is pydantic validators, which must raise `ValueError`.
- Public API takes time in **seconds**. DCE models convert to minutes internally (`time_unit`, `_convert_time()`); Ktrans is in 1/min.
- Invalid voxels hold NaN/0. Always apply the quality mask before aggregating a parameter map. The R² validity threshold defaults to 0.5 (`r2_threshold`).
- Arterial delay is optional via `fit_model(..., fit_delay=True)`, in seconds, using `shift_aif()` from `osipy.common.aif.delay`.

### Array module abstraction (no scipy)

Numerical code must run unchanged on numpy and cupy. Get the module from the inputs and use it for every array operation:

```python
from osipy.common.backend.array_module import get_array_module

def my_numerical_function(data, aif):
    xp = get_array_module(data, aif)
    return xp.exp(-data / aif)
```

Direct `np.*` is acceptable only for type hints (`numpy.typing.NDArray`), constants (`np.pi`, `np.inf`), I/O (nibabel, pydicom), and matplotlib code. Use `xp.where()` rather than Python branching on array values.

scipy is not a dependency of the library and must not be imported by `osipy`. It is a development dependency for one purpose: the tests use its solvers as a reference for the accuracy of the osipy fitters (`TestAgainstScipyReference` in `tests/unit/common/test_fitting.py`). In the library, use instead:

| Instead of | Use |
|------------|-----|
| `scipy.optimize` | `LevenbergMarquardtFitter` (`osipy/common/fitting/least_squares.py`) |
| `scipy.linalg` | `xp.linalg.*` |
| `scipy.ndimage` | xp-based filtering or FFT convolution |
| `scipy.interpolate` | xp-based interpolation |
| `scipy.integrate` | `xp.trapezoid()` |

### Registries and config

Each type of component that a user can select (PK model, deconvolution method, fitter, T1 method, AIF, M0 calibration, ...) has one `Registry` (`osipy/common/registry.py`). The registry is a constant in the `registry.py` of its package. For example, `osipy/common/fitting/registry.py` has `FITTERS: Registry[BaseFitter] = Registry("fitter", BaseFitter)`.

A registry has five operations. Use them directly. Do not write wrapper functions for them.

| Operation | Use |
|-----------|-----|
| `@REGISTRY.register("name", config=XConfig)` | Add a component (class decorator) |
| `REGISTRY.names()` | List the registered names, sorted |
| `REGISTRY.create(name_or_config)` | Make the component |
| `REGISTRY.to_config(name_or_config)` | Get the config instance of a selection |
| `REGISTRY.choice(default=...)` | Declare a config field that selects a component |

Components:

- A component is a class that inherits `BaseComponent` (`osipy/common/models/base.py`), which requires `name` and `reference`. Signal models inherit `BaseSignalModel`, which also requires `parameters` and `parameter_units`. Give these values as class attributes at the top of the class. Use a property only when the value depends on the instance. Annotate a list or dict attribute with `ClassVar[...]`. Fitters inherit `BaseFitter`.
- Register a component in one file with one decorator: `@REGISTRY.register("name", config=XConfig)`. `XConfig` is a pydantic `MethodConfig` (`osipy/common/config/`). It has the field `method: Literal["name"] = "name"` and one field for each option of the component.
- Each config field other than `method` is a keyword parameter of the component constructor, with an equal default. The decorator raises `TypeError` at import time if this is not true. A constructor parameter without a config field is permitted.
- A component without options needs only `@REGISTRY.register("name")`. The registry generates its config. Do not write a config class that has only the `method` field.
- Make a component with `REGISTRY.create(name_or_config)`. Do not add `if name == ...` dispatch. If a component needs a property of its class (for example the convolution matrix of a deconvolution method), declare it as a class attribute and read it with `REGISTRY.component_class(name_or_config)`.
- The registry name of a config is `config.method`.
- Registries raise `DataValidationError` for unknown names and log a warning on overwrite.

Component file layout:

- Write a component file in this order: module docstring, imports, module constants, config classes, component classes, public functions, private helper functions, `__all__`. In a component class, write the class attributes first (with `name` and `reference`), then `__init__`, then the public methods, then the private methods. A helper or a constant that the module uses at import time (in a class body, a decorator argument, a default value, or another constant) goes above its first use.

Config fields:

- A config field that selects a component is one line: `fitter: MethodConfig = FITTERS.choice(default="lm", description="...")`. Use this form in the CLI schema and in a `MethodConfig` with a nested selection. Do not write a type alias or an `if TYPE_CHECKING:` block for it.
- A `choice()` field accepts a config instance, a registry name, or a mapping. It reads the registry when it validates a value. A component that is registered at any time before the validation is selectable from Python and from YAML. Import order has no effect.
- A pipeline config field for a selection accepts a name or a config. Change it into a config with `REGISTRY.to_config(value)`.
- Lookups are live. Do not copy a registry into a module-level dict or a hand-written `*_CONFIGS` mapping. Use `REGISTRY.names()`, `REGISTRY.configs`, and `name in REGISTRY`.
- Nested defaults: if the default of a nested selection is not the plain default of its config class (for example the Look-Locker `fitter`, which has `tolerance=1e-8`), make one module constant for it. Use the constant in three places: `REGISTRY.choice(default=CONSTANT)`, the default of the constructor parameter, and `REGISTRY.to_config(value, default=CONSTANT)` in the constructor. A mapping that selects the default component, or that has no `method` key, then takes each absent key from the constant. A name that selects the default component gives the constant. For the plain `lm` fitter, use `DEFAULT_FITTER` from `osipy.common.fitting`.
- A config instance is immutable (`frozen`). To change a value, build a new instance with `model_copy(update={...})`.
- Declare each config field with the default as a keyword: `Field(default=1650.0, ...)`. A type checker then knows that `XConfig()` is a valid call.
- An option that holds a list is a tuple in the config and in the constructor (`plds: tuple[float, ...] = (500.0, 1000.0)`). The registry compares the two defaults for equality, and a list default is mutable.
- Write the check of an option one time, as a function that raises `DataValidationError`. Call it from the constructor, and from the pydantic validator through `check_in_validator` (`osipy/common/checks.py`). That module has the shared number, bound and parameter-name checks.
- A new option needs a test that shows that the option changes the result (see [Testing](#testing)). An option that is validated and then not read is a defect.

Generated tools:

- The CLI/YAML config, wizard, and `--dump-defaults` output are generated from the registries and the config models. A new option goes in the `MethodConfig` and the constructor, never in hand-written CLI wiring, so it cannot be collected and then ignored.
- A tool that reads a config model finds the registry of a field with `registry_choice_of(field_info)` (`osipy/common/registry_choice.py`). The result has `.registry` and `.default`.

Scope of a method:

- Fitting goes through the shared fitters via the `FittableModel` protocol. Wrap a signal model in a `BaseBoundModel` subclass (`osipy/common/models/fittable.py`) that fixes the independent variables. Do not write a per-modality optimizer.
- A `method` is an algorithm that a user can replace on the same dataset. A value that the acquisition of the data fixes (for example the ASL labeling type or the PLD) goes in an `acquisition` block and in the acquisition class of the modality in `osipy/common/types.py` (the class that the loaders fill), and is not a registry entry. An assumed constant (for example `t1_blood`) is an option of the method that uses it.

These checks enforce the rules above:

| Rule | Check |
|------|-------|
| Config fields agree with the constructor parameters and defaults | The `register` decorator raises `TypeError` at import time |
| Each component has the base class, `name`, and `reference`, and its config makes it | `tests/unit/common/test_registry_conformance.py` (covers each component of each `Registry` without a change to the test) |
| A component that is registered late is selectable from Python, from YAML, and in the YAML template | `tests/integration/test_live_config.py` |
| The configuration reference shows each field and the nested defaults that apply | `tests/unit/docs/test_config_reference.py` |
| The examples in the how-to pages run | `tests/unit/docs/test_howto_examples.py` |
| A YAML config with an unknown key is rejected | `extra="forbid"` on the config models, `tests/unit/cli/test_config.py` |

When you add a `Registry`, add it to `test_live_config.py`, and add its how-to page to `HOWTO_PAGES` in `test_howto_examples.py`.

#### Checklist: add a component

A component is one algorithm in an existing registry (for example a new deconvolution method).

1. Read the how-to page of the registry in `docs/how-to/` (`add-pharmacokinetic-model.md`, `add-fitter.md`, `add-asl-quantification-model.md`, `add-dsc-component.md`, `add-ivim-component.md`). Use the nearest existing component as the pattern.
2. Decide if it is a method. If the acquisition fixes the value, it goes in the `acquisition` block and is not a component.
3. Write the class and its `MethodConfig` in one file in the package of the registry, in the order of [Component file layout](#registries-and-config). Register it with one decorator. Import the file in the `__init__.py` of the package so that the registration runs.
4. Set the class attributes `name` and `reference`. Cite the source and read it first (see [Sources and Licensing](#sources-and-licensing)). Look up the OSIPI name and code.
5. Use the `xp` array module. Raise `DataValidationError` for invalid constructor arguments and invalid input.
6. Add the tests of [Testing](#testing): registry, recovery, config, and one test for each option.
7. Add a GPU equivalence case if the component has a new numerical path.
8. Write the docstrings and the `Field` descriptions. They become the API reference and the configuration reference. Add a how-to page only if use of the component needs more than its name in the config.
9. Do not edit the CLI schema, the wizard, or the YAML template. They read the registry.

### OSIPI naming and units

Parameter names, symbols, units, and docstrings follow the two OSIPI lexicons:

- **CAPLEX** (DCE, DSC): https://osipi.github.io/OSIPI_CAPLEX/ — Dickie BR et al. MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
- **ASL Lexicon**: https://osipi.github.io/ASL-Lexicon/ — Suzuki Y et al. MRM 2024;91(5):1743-1760. doi:10.1002/mrm.29815

Look the quantity, model, or process up in the lexicon before naming it, and use the lexicon's name, symbol, units, and code exactly. This applies to `ParameterMap` fields, public parameter names, config keys, docstrings, and docs. If something has no lexicon entry, say so in the docstring and choose a name consistent with the neighbouring entries; never invent an OSIPI code or guess one from memory.

`ParameterMap.name`, `.symbol`, and `.units` are ASCII only: no Greek letters, subscripts, or superscripts (`"Ktrans"`, `"D*"`, `"mm^2/s"`).

| Parameter | Units | OSIPI code | Modality |
|-----------|-------|------------|----------|
| Ktrans | `"1/min"` | Q.PH1.008 | DCE |
| ve, vp | `"mL/100mL"` | Q.PH1.001 | DCE |
| Fp, PS | `"mL/min/100mL"` | Q.PH1.002, Q.PH1.004 | DCE |
| delay | `"s"` | Q.PH1.007 | DCE |
| CBF | `"mL/100g/min"` | Q.PH1.003 | DSC |
| MTT | `"s"` | Q.PH1.006 | DSC |
| Ta (arterial delay) | `"s"` | Q.PH1.007 | DSC |
| CBF | `"mL/100g/min"` | ASL Lexicon | ASL |
| ATT | `"ms"` | ASL Lexicon | ASL |
| D, D* | `"mm^2/s"` | -- | IVIM |

Put OSIPI codes in the docstring summary and parameter descriptions, and cite the lexicon in a `References` section:

```python
"""Short description (OSIPI: M.IC1.004).

Parameters
----------
Ktrans : float
    Volume transfer constant (OSIPI: Q.PH1.008), 1/min.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Dickie BR et al. MRM 2024. doi:10.1002/mrm.29840
"""
```

## Sources and Licensing

osipy is Apache-2.0. Anything that enters the repository from elsewhere must be attributed and license-compatible, and that is checked before the commit, not after.

**Cite the source of every method.** An algorithm, equation, model, default value, bound, or tolerance taken from a paper, standard, or other implementation carries a citation in the docstring `References` section (authors, journal, year, DOI) and in the component's `reference` attribute where it has one. Do not reconstruct citations from memory.

**Verify every citation by reading the source.** A DOI that resolves is not verification. For each citation added or changed, open the source (publisher page, PubMed record, full text, or the cited repository file) and confirm both:

1. **It exists as cited.** Authors, title, journal, year, volume, pages, and DOI match the record that was actually retrieved.
2. **It applies.** The source contains the specific thing it is cited for: the equation, model, parameter value, bound, tolerance, or claim, in the form used in the code. Read the relevant passage; a matching title or abstract on the same topic is not enough. If the code departs from the source (different parametrisation, units, or assumptions), say so in the docstring.

If the source cannot be accessed, or only its abstract can be read and the abstract does not contain the cited content, do not present the citation as verified: say which citations are unverified and why in the PR description, and leave them for a maintainer to confirm.

**Before committing code, data, or figures derived from an external source:**

1. Identify the source and its license. Read the license in the source repository or dataset page itself; a paper being published does not make its accompanying code or data freely licensed.
2. Confirm the license is compatible with Apache-2.0 redistribution. Permissive licenses (Apache-2.0, MIT, BSD) are acceptable. Copyleft (GPL, LGPL, AGPL), non-commercial or research-only terms, and sources with no license are not: stop and raise it with the maintainers instead of committing.
3. Record the attribution:
   - in `NOTICE` under "Third-party attributions": source URL, license, version or commit, the osipy file it applies to, and what was modified (see the existing dcmri entry);
   - in the module or function docstring of the derived code, stating that it is a derivative work and what was changed;
   - for test data, in `tests/fixtures/README.md` with source, license, and how it was obtained.
4. Add any new dependency to `pyproject.toml` only after the same license check.

Implementing a method from the equations in a paper needs a citation, not a `NOTICE` entry. Translating, porting, or adapting someone else's source code is a derivative work and needs both, even when it has been rewritten for the `xp` abstraction.

Do not commit patient or otherwise identifiable imaging data. Local data stays in `data/`, which is untracked.

## Testing

Tests are part of the change, written in the same PR as the code.

- **Every behavior change has a test.** New code gets new tests; a bug fix starts with a test that fails before the fix and passes after.
- **Location**: `tests/unit/<area>/`, in the existing file for that module when there is one (`osipy/dce/models/*` → `tests/unit/dce/test_models.py`). Cross-module and pipeline behavior goes in `tests/integration/`.
- **A new registered component needs**:
  1. a registry test: it is in `REGISTRY.names()`, `REGISTRY.create()` returns it, an unknown name raises `DataValidationError`;
  2. a recovery test: fit or run it on synthetic data with known ground truth and assert the parameters are recovered;
  3. a config test if it declares a `MethodConfig`: the config validates and constructs the component with its options applied;
  4. a test for each option: a value that is not the default changes the result of the component, and the same value in a YAML config changes the result of the CLI run.
- **Use the shared fixtures** in `tests/conftest.py` (`dce_dro`, `dsc_dro`, `asl_dro`, `ivim_dro`, the `osipi_*_dro` reference fixtures, and the `generate_synthetic_*_data` helpers) rather than building ad hoc phantoms.
- **Tolerances** for parameter accuracy come from `DEFAULT_TOLERANCES` in `osipy/common/validation/comparison.py`, which holds the OSIPI CodeCollection values. Do not invent looser ones in a test.
- **Never make a test pass by weakening it**: no loosened tolerances, deleted assertions, `skip`/`xfail`, or warning filters added to get green. If a test is wrong, say why and fix the test in its own clearly described change.
- **Warnings are errors** (`filterwarnings = ["error"]`), and markers are strict. Registered markers: `slow`, `integration`, `dro`, `localdata` (needs local files in `data/`), `generate_figures`, `regression` (golden-output comparison, see [Show that results are identical](#show-that-results-are-identical)).
- **Numerical code must stay backend-agnostic.** GPU equivalence is covered by `tests/integration/test_gpu_equivalence.py`, which skips without cupy; extend it when adding a new numerical path.
- Tests are deterministic: seed any random generator.
- Coverage is measured with `pytest --cov=osipy`; do not lower `fail_under`.

## Self-Review Before Opening a PR

The author of a change is biased toward believing it is correct. Before opening a PR, have the diff reviewed independently, by a reviewer that did not write it and is given the code, not the author's summary or reasoning.

In Claude Code, use the built-in `/code-review` skill. It reviews the diff for correctness bugs and for violations of this file, at the effort level given.

1. **First review**: `/code-review high`, once per PR.
2. **Citation check**, once per PR: `/code-review` does not open sources. Separately verify every citation and attribution added or changed by reading the source, as described in [Sources and Licensing](#sources-and-licensing).
3. **Resolve every finding**: fix it, or record in the PR description why it was not acted on. Do not dismiss a finding without checking it against the code.
4. **Re-run the Definition of Done checks** after applying fixes.
5. **State in the PR description** that the self-review was run, what it found, and what was changed in response.

Do not use `/code-review max` unless the maintainer asks for it.

### Re-review

One thorough review per PR. A review after fixes is a short follow-up, not a second full pass:

- **When**: only if the fixes changed behavior (numerics, validation, public API, quality criteria). Wording, docstring, formatting, and test-only fixes need no re-review; the Definition of Done checks cover them.
- **How**: `/code-review low`, looking only at what changed since the first review: is each earlier finding resolved, and did the fixes introduce a new defect?
- **Not repeated**: the citation check, license checks, and lexicon lookups, unless a citation or attribution itself changed.
- **Stop after one follow-up.** If it still finds a blocking defect, fix it and state that in the PR description instead of starting a third round.

Without Claude Code, do the equivalent: a fresh reviewer (another agent or person, or the author in a separate sitting) reads the full diff once, and only the fixes on a second look.

## Documentation

Docs follow the [Diátaxis framework](https://diataxis.fr/): four types, never mixed in one page.

| Reader need | Type | Location |
|-------------|------|----------|
| "I'm new, teach me" | Tutorial: complete, step-by-step, working example | `docs/tutorials/` |
| "I need to do X" | How-to: concise steps for one goal, titled "How to ..." | `docs/how-to/` |
| "What are the parameters of Y?" | Reference: generated from docstrings | `docs/reference/` |
| "Why does Z work this way?" | Explanation: theory, design decisions, trade-offs | `docs/explanation/` |

The API reference is generated from docstrings by `docs/gen_ref_pages.py`, and the configuration reference from the `MethodConfig` schemas by `docs/gen_config_docs.py`. Do not hand-write either; the docstring and the schema field descriptions are the reference documentation, so keep them accurate and complete.

Update docs in the same PR as the code:

| Change | Required doc update |
|--------|---------------------|
| Any public function, class, or parameter added or changed | Its docstring (parameters, returns, raises, units, OSIPI codes) |
| New registered component or config option | Docstring and `MethodConfig` field descriptions; a how-to page if using it takes more than naming it in the config |
| New extension point or registry | A how-to page for adding one (see `docs/how-to/add-pharmacokinetic-model.md`), and `docs/contributing.md` |
| Renamed or removed public API, changed config shape | Every tutorial, how-to, and notebook that uses it; grep `docs/` and `README.md` for the old name |
| New concept, algorithm, or architectural pattern | An explanation page, or a section in the existing one, plus `docs/explanation/architecture.md` if the structure changed |
| New modality or workflow | A tutorial |

Bug fixes and internal refactors that do not change public behavior need no doc update. New pages must be added to the `nav` in `mkdocs.yml`, and code examples in docs must run against the current API.

### What a page says

A page says what the user gives and what the user gets. It does not record defects.

- State a necessary input as an instruction at the point of use ("For a NIfTI file of signal, set `t1_assumed`").
- State a limit that is part of the design one time, on the page where the user meets it, as plain text.
- Do not describe a defect on a page. Open an issue and correct the code. A silent incorrect result is a defect: the code must raise an error.
- Use a warning box only for a risk that stays when the software is correct. The home page and the README have only the development status notice.
