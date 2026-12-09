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
├── ivim/        # Signal models and fitting strategies
├── pipeline/    # End-to-end workflows
└── cli/         # Config schema, wizard, runner
tests/unit/<area>/     # Unit tests, one directory per package above
tests/integration/     # Pipeline, CLI, reproducibility, GPU equivalence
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
uv run ruff check .                # Lint (autofix is on)
uv run ruff format .               # Format
uv run mypy osipy                  # Type check (strict)
uv run mkdocs build                # Build docs to site/
uv run mkdocs serve                # Docs at http://127.0.0.1:8000
```

## Definition of Done

A change is finished when all of these hold. Report any that were skipped or failing; do not describe work as done otherwise.

1. `ruff check .` and `ruff format .` are clean (CI runs both via pre-commit).
2. `mypy osipy` reports no new errors. CI does not run mypy, so this check is on the author.
3. Tests for the change exist (see [Testing](#testing)) and the full `pytest` run passes.
4. Docs are updated where the change calls for it (see [Documentation](#documentation)) and `mkdocs build` succeeds.
5. Every new quantity, model, and process is named per the OSIPI lexicons (see [OSIPI naming and units](#osipi-naming-and-units)).
6. Every source is cited and its license checked **before committing** (see [Sources and Licensing](#sources-and-licensing)).
7. The diff contains only the change: no files from `scratch/`, `data/`, `site/`, or `test_runs/`.
8. An independent self-review has been run and its findings resolved (see [Self-Review Before Opening a PR](#self-review-before-opening-a-pr)).

## Code Rules

- Type-hint every function; mypy runs in strict mode.
- NumPy-style docstrings on public classes and functions (ruff `D` rules enforce this).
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

scipy is not a dependency and must not be added. Use instead:

| Instead of | Use |
|------------|-----|
| `scipy.optimize` | `LevenbergMarquardtFitter` (`osipy/common/fitting/least_squares.py`) |
| `scipy.linalg` | `xp.linalg.*` |
| `scipy.ndimage` | xp-based filtering or FFT convolution |
| `scipy.interpolate` | xp-based interpolation |
| `scipy.integrate` | `xp.trapezoid()` |

### Registries and config

Every selectable component (PK model, deconvolver, fitter, T1 method, AIF, M0 calibration, ...) is added the same way: one file, one `@register_*("name")` decorator, looked up with `get_*("name")` and enumerated with `list_*()`. Find the registry for an area in its `registry.py` (for example `osipy/dce/models/registry.py`). Do not add `if name == ...` dispatch.

- Components inherit from `BaseComponent` (`osipy/common/models/base.py`), which provides `name` and `reference`. Signal models inherit from `BaseSignalModel`; fitters from `BaseFitter`.
- Fitting goes through the shared fitters via the `FittableModel` protocol. Wrap a signal model in a `BaseBoundModel` subclass (`osipy/common/models/fittable.py`) that fixes the independent variables; do not write a per-modality optimizer.
- Registries raise `DataValidationError` for unknown names, log a warning on overwrite, and `list_*()` returns a sorted list.
- Each selectable component declares a pydantic `MethodConfig` (`osipy/common/config/`) with a discriminator literal and its tunable knobs. The CLI/YAML config, wizard, and `--dump-defaults` output are generated from the registry and that schema, and `construct_from_config()` builds the component from it. A new knob goes in the `MethodConfig`, never in hand-written CLI wiring, so it cannot be collected and then ignored.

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

**Cite the source of every method.** An algorithm, equation, model, default value, bound, or tolerance taken from a paper, standard, or other implementation carries a citation in the docstring `References` section (authors, journal, year, DOI) and in the component's `reference` property where it has one. Do not reconstruct citations from memory.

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
  1. a registry test: it appears in `list_*()`, `get_*()` returns it, an unknown name raises `DataValidationError`;
  2. a recovery test: fit or run it on synthetic data with known ground truth and assert the parameters are recovered;
  3. a config test if it declares a `MethodConfig`: the config validates and constructs the component with its knobs applied.
- **Use the shared fixtures** in `tests/conftest.py` (`dce_dro`, `dsc_dro`, `asl_dro`, `ivim_dro`, the `osipi_*_dro` reference fixtures, and the `generate_synthetic_*_data` helpers) rather than building ad hoc phantoms.
- **Tolerances** for parameter accuracy come from `DEFAULT_TOLERANCES` in `osipy/common/validation/comparison.py`, which holds the OSIPI CodeCollection values. Do not invent looser ones in a test.
- **Never make a test pass by weakening it**: no loosened tolerances, deleted assertions, `skip`/`xfail`, or warning filters added to get green. If a test is wrong, say why and fix the test in its own clearly described change.
- **Warnings are errors** (`filterwarnings = ["error"]`), and markers are strict. Registered markers: `slow`, `integration`, `dro`, `localdata` (needs local files in `data/`), `generate_figures`.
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
| New registered component or config knob | Docstring and `MethodConfig` field descriptions; a how-to page if using it takes more than naming it in the config |
| New extension point or registry | A how-to page for adding one (see `docs/how-to/add-pharmacokinetic-model.md`), and `docs/contributing.md` |
| Renamed or removed public API, changed config shape | Every tutorial, how-to, and notebook that uses it; grep `docs/` and `README.md` for the old name |
| New concept, algorithm, or architectural pattern | An explanation page, or a section in the existing one, plus `docs/explanation/architecture.md` if the structure changed |
| New modality or workflow | A tutorial |

Bug fixes and internal refactors that do not change public behavior need no doc update. New pages must be added to the `nav` in `mkdocs.yml`, and code examples in docs must run against the current API.
