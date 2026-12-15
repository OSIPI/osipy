# How to Run a Pipeline from YAML (CLI)

Run osipy pipelines from the command line using YAML configuration files.

## Create a Config File

### Interactive wizard

The wizard walks you through every setting interactively and writes a
validated config file.  It adapts its questions based on your earlier
answers -- for example, it only asks for a T1 mapping method if you do not
give an assumed T1, and only prompts for an AIF file path when you choose
manual AIF:

```bash
osipy --help-me-pls
```

### Template

Alternatively, dump a fully-commented template and edit it by hand:

```bash
osipy --dump-defaults dce > config.yaml
```

Available modalities: `dce`, `dsc`, `asl`, `ivim`.

## Run a Pipeline

Point the CLI at your config and data:

```bash
osipy config.yaml /path/to/data.nii.gz
```

Override the output directory:

```bash
osipy config.yaml /path/to/data.nii.gz -o results/
```

Enable verbose logging:

```bash
osipy config.yaml /path/to/data.nii.gz -v
```

## Validate a Config

Check a config file for errors without running the pipeline:

```bash
osipy --validate config.yaml
```

## YAML Config Structure

Every config has these top-level sections:

| Section    | Purpose                                        |
|------------|------------------------------------------------|
| `modality` | Which pipeline to run (`dce`, `dsc`, `asl`, `ivim`) |
| `pipeline` | Modality-specific parameters                    |
| `data`     | Input data paths and format settings            |
| `output`   | Output format and directory                     |
| `backend`  | GPU/CPU settings                                |
| `logging`  | Log level configuration                         |

### Common Fields

**data**:

- `format` -- Input format: `auto`, `nifti`, `dicom`, or `bids`
- `mask` -- Path to brain/tissue mask
- `t1_map` -- Pre-computed T1 map (DCE)
- `aif_file` -- Measured AIF file (DCE, with `aif: {method: provided}`)
- `m0_data` -- M0 calibration image (ASL)
- `b_values` -- b-value list (IVIM)
- `b_values_file` -- Path to b-values file (IVIM)

**output**:

- `format` -- Output format (`nifti`)

**backend**:

- `force_cpu` -- Force CPU execution even if GPU is available (`true`/`false`)

**logging**:

- `level` -- Log verbosity: `INFO`, `DEBUG`, or `WARNING`

## Modality Examples

### DCE-MRI

With T1 mapping from VFA data:

```yaml
modality: dce
pipeline:
  acquisition:
    tr: 5.0
    flip_angles: [2, 5, 10, 15]
    baseline_frames: 5
    relaxivity: 4.5
  t1_mapping:
    method: vfa               # vfa or look_locker
    fit_method: linear        # linear (fast) or nonlinear (fitter refinement)
  concentration:
    method: spgr              # spgr or linear
  aif:
    method: population        # population, detected or provided
    model:
      method: parker
  model:
    method: extended_tofts
  fitting:
    fitter:
      method: lm              # lm or bayesian
      max_iterations: 100
      tolerance: 1.0e-6
    fit_delay: false
data:
  mask: brain_mask.nii.gz
output:
  format: nifti
```

The `acquisition` block holds the values that the scan fixes.
Each other block selects a component with the `method` key, and holds the options of that component.
For example, `t1_mapping.fit_method` is an option of `vfa` only.
The `aif` block selects the AIF source. The `population` source has a nested `model` block, and the `detected` source has a nested `detector` block.
The `fitting` block has a nested `fitter` block with the options of the fitter (`max_iterations`, `tolerance`), and the fit options `fit_delay`, `bounds` and `initial_guess`.
The config rejects a key that is not in the schema.

Known limitations: for NIfTI input, the CLI uses the T1 map file or the assumed T1, and the `t1_mapping` block has no effect.
The `detected` AIF source finds the AIF in the data. The `provided` AIF source reads the AIF from `data.aif_file`.

Without T1 data (assumed T1):

```yaml
modality: dce
pipeline:
  model:
    method: extended_tofts
  aif:
    method: population
    model:
      method: parker
  acquisition:
    t1_assumed: 1400.0
    baseline_frames: 5
    relaxivity: 4.5
data:
  mask: brain_mask.nii.gz
output:
  format: nifti
```

### DSC-MRI

```yaml
modality: dsc
pipeline:
  acquisition:
    te: 30.0                # ms, echo time
    baseline_frames: 10
  leakage:
    method: bsw             # bsw | none
    use_t1_correction: true
    use_t2_correction: true
  deconvolution:
    method: oSVD            # cSVD | oSVD | sSVD | tikhonov
    oscillation_index: 0.035
    default_threshold: 0.2
  hematocrit_ratio: 0.73
data:
  mask: brain_mask.nii.gz
output:
  format: nifti
```

The `acquisition` block holds the values that the acquisition fixes.
The blocks `leakage` and `deconvolution` each select a method with `method`, and the method brings its options.
`oSVD` has `oscillation_index` and `default_threshold`. `sSVD` and `cSVD` have one `threshold`, for example `deconvolution: {method: sSVD, threshold: 0.2}`. `tikhonov` has `lambda_`.
To run without leakage correction, use `leakage: {method: none}`.
An unknown key is a validation error.

### ASL

```yaml
modality: asl
pipeline:
  acquisition:
    labeling_type: pcasl    # pcasl | pasl | casl | pasl_fair | pasl_epistar | pasl_picore
    pld: 1800.0             # ms
    labeling_duration: 1800.0  # ms
    label_control_order: label_first
  m0:
    method: single          # single | voxelwise | reference_region
  difference:
    method: pairwise        # pairwise | surround | mean
  quantification:
    method: single_pld      # single_pld | multi_pld
    t1_blood: 1650.0
    labeling_efficiency: 0.85
data:
  mask: brain_mask.nii.gz
  m0_data: m0.nii.gz
output:
  format: nifti
```

The `acquisition` block holds the values that the scan fixes.
The other blocks select a method and its assumed constants.
The config rejects a key that is not in the schema.
It also rejects a `pld` list with the `single_pld` method, and one `pld` value with the `multi_pld` method.

For a multi-PLD acquisition, the CLI reads an interleaved series with one label/control pair for each PLD.
Give `pld` as a list with one value for each label/control pair (half the number of volumes), in the order of the pairs.
Then select the `multi_pld` method to estimate CBF and arterial transit time (ATT) with the Buxton general kinetic model:

```yaml
  acquisition:
    pld: [500.0, 1000.0, 1500.0, 2000.0, 2500.0]  # ms, one value per label/control pair
  quantification:
    method: multi_pld
    fitter:
      method: lm
      max_iterations: 100
```

### IVIM

```yaml
modality: ivim
pipeline:
  model:
    method: biexponential    # biexponential | simplified
  fitting:
    method: segmented        # segmented | full | bayesian
    b_threshold: 200.0       # only for segmented and bayesian
    bounds:
      D: [1.0e-4, 3.0e-3]    # [lower, upper], mm^2/s
      D*: [5.0e-3, 0.05]     # [lower, upper], mm^2/s
    fitter:
      method: lm             # lm | bayesian
      max_iterations: 500
      tolerance: 1.0e-6
  normalize_signal: true
data:
  mask: brain_mask.nii.gz
  b_values: [0, 10, 20, 50, 100, 200, 400, 800]
output:
  format: nifti
```

The `model` block selects the signal model. The `simplified` model has the option `b_threshold`: the b-value above which the perfusion term is 0.

The `fitting` block selects the fitting method and its options:

- `segmented` and `bayesian` have the option `b_threshold`: the b-value that separates the two segments of the initial estimates. `full` has no threshold.
- `bayesian` also has `prior_scale`, `noise_std` and `compute_uncertainty`.
- Each method has a nested `fitter` block that selects the fitter. The `lm` fitter has `max_iterations`, `tolerance` and `r2_threshold`. The `bayesian` fitter has `n_samples`, `noise_std`, `compute_uncertainty`, `tolerance` and `r2_threshold`. For the `bayesian` fitting method, the fitter does the first stage of the fit.
- `r2_threshold` does not change the quality mask today. This is a known limitation of the fitters.
- Each method has `bounds` and `initial_guess`. The keys are the parameter names of the selected model: `S0`, `D`, `D*` and `f` for `biexponential`, and `S0`, `D` and `f` for `simplified`. A different key (for example `D_star`) is an error.

`fitting.b_threshold` and `model.b_threshold` are two different options. Set each of them where you need a value that is not the default.

The b-values are a property of the data. Give them in the `data` block, or let the loader read them from DICOM or BIDS metadata.

To add a signal model or a fitting method, see [How to add an IVIM component](add-ivim-component.md).

## See Also

- [YAML Configuration Reference](../reference/cli-config.md) — Complete field-by-field reference (auto-generated)
- [How to Run a Complete Pipeline](run-complete-pipeline.md) — Python API for programmatic control
- [Architecture](../explanation/architecture.md) — Design context and pipeline internals
