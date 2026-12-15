# How to Run a Pipeline from YAML (CLI)

Run an osipy pipeline from the command line with a YAML config file.

## What You Need

- The data: one 4D NIfTI file `(x, y, z, t)`, a DICOM directory, or a BIDS dataset.
- The frame interval of a NIfTI file. The CLI takes it from the JSON sidecar (`RepetitionTimePreparation`, else `RepetitionTime`), else from the header (`pixdim[4]`). If the file has none of these, the interval is 1 s.
- The files of the `data` block (`mask`, `m0_data`, `t1_map`, `aif_file`, `b_values_file`). A relative path starts at the folder of the data, not at the folder of the config. If the CLI does not find a mask or an M0 file, it logs a warning and continues without the file.
- A place for the output. The CLI writes to `osipy_output/` beside the data, or to the folder of the `-o` option.

The commands of this page use `data.nii.gz`, a DCE series `(8, 8, 4, 60)` with a frame interval of 3.5 s, and `brain_mask.nii.gz`.

??? example "Make example data"

    This script writes the two files in the current folder.
    Each voxel has Ktrans = 0.10 1/min, ve = 0.20 and vp = 0.02.
    The bolus arrives after 5 baseline frames (17.5 s).

    ```python
    import nibabel as nib
    import numpy as np

    import osipy

    rng = np.random.default_rng(0)
    time = np.arange(60) * 3.5  # seconds
    aif = osipy.ParkerAIF()(time).concentration  # mM
    aif = np.concatenate([np.zeros(5), aif[:-5]])  # 5 baseline frames before the bolus
    truth = np.tile([[0.10], [0.20], [0.02]], (1, 256))  # Ktrans (1/min), ve, vp
    model = osipy.DCE_MODELS.create("extended_tofts")
    concentration = model.predict_batch(time, aif, truth, np).T.reshape(8, 8, 4, 60)  # mM

    # SPGR signal: TR 5 ms, flip angle 15 degrees, T1 1400 ms, relaxivity 4.5 1/(mM s)
    e1 = np.exp(-0.005 * (1 / 1.4 + 4.5 * concentration))
    angle = np.deg2rad(15.0)
    signal = 1000 * np.sin(angle) * (1 - e1) / (1 - np.cos(angle) * e1)
    signal *= 1 + 0.002 * rng.standard_normal(signal.shape)

    image = nib.Nifti1Image(signal.astype(np.float32), np.eye(4))
    image.header.set_zooms((1, 1, 1, 3.5))  # frame interval: 3.5 s
    nib.save(image, "data.nii.gz")

    mask = np.ones((8, 8, 4), dtype=np.uint8)
    mask[0] = 0  # 224 of 256 voxels
    nib.save(nib.Nifti1Image(mask, np.eye(4)), "brain_mask.nii.gz")
    ```

## Create a Config File

The wizard asks for each setting and writes a validated config file:

```bash
osipy --help-me-pls
```

As an alternative, write a template with a comment on each key, and edit it. The modalities are `dce`, `dsc`, `asl` and `ivim`:

```bash
osipy --dump-defaults dce > config.yaml
```

!!! warning "DCE on a NIfTI file needs three keys"

    For a NIfTI file, set `t1_assumed` (ms), `tr` (ms) and `flip_angles` in `pipeline.acquisition` before the run. As an alternative to `t1_assumed`, set `data.t1_map`.
    The CLI does not compute a T1 map from a NIfTI file, and the `t1_mapping` block has no effect.
    The template has the three keys as comments. If you run it as it is, the CLI fits the signal as if it were concentration and gives no message. The parameter maps are then wrong.

    Give one value in `flip_angles`: the flip angle of the dynamic series. With a NIfTI file there is no VFA step, and the CLI uses the list for the dynamic series. The list of four VFA angles of the template comment gives wrong maps and no message.

## Edit the Config

The `acquisition` block holds the values that the scan fixes.
Each other block of `pipeline` selects a component with the `method` key, and holds the options of that component.
The `pipeline` block rejects a key that is not in the schema.
The blocks `data`, `output`, `backend` and `logging`, and the top level of the file, ignore an unknown key and give no message.
Thus `osipy --validate` does not find a key with a spelling error in these blocks (for example `data.msk`).
The [YAML Configuration Reference](../reference/cli-config.md) lists each key.

=== "DCE"

    For a NIfTI file. This config is correct for the example data: save it as `config.yaml`.

    ```yaml
    modality: dce
    pipeline:
      acquisition:
        t1_assumed: 1400.0        # ms
        tr: 5.0                   # ms
        flip_angles: [15]         # degrees, the dynamic series
        baseline_frames: 5
        relaxivity: 4.5           # 1/(mM s)
      aif:
        method: population        # population, detected or provided
        model:
          method: parker
      model:
        method: extended_tofts
      fitting:
        fit_delay: true
    data:
      mask: brain_mask.nii.gz
    ```

    The population AIF starts at time 0, and the bolus of the example data arrives after the baseline frames. Thus the config fits the arterial delay.
    The `detected` AIF source finds the AIF in the data. The `provided` AIF source reads the AIF from `data.aif_file`.

    For a DICOM directory with VFA series (`osipy config.yaml /path/to/dicom_dir/`), the CLI computes the T1 map.
    It reads the TR and the flip angles of the VFA series and of the dynamic series from the DICOM headers. The keys `tr`, `flip_angles` and `t1_assumed` have no effect in this case:

    ```yaml
    modality: dce
    pipeline:
      acquisition:
        baseline_frames: 5
        relaxivity: 4.5
      t1_mapping:
        method: vfa               # vfa or look_locker
        fit_method: linear        # linear (fast) or nonlinear (fitter refinement)
      concentration:
        method: spgr              # spgr or linear
      aif:
        method: population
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
    ```

    `t1_mapping.fit_method` is an option of `vfa` only.
    The `population` AIF source has a nested `model` block, and the `detected` source has a nested `detector` block.
    The `fitting` block has a nested `fitter` block with the options of the fitter, and the fit options `fit_delay`, `bounds` and `initial_guess`.

=== "DSC"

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
    ```

    `oSVD` has `oscillation_index` and `default_threshold`. `sSVD` and `cSVD` have one `threshold`, for example `deconvolution: {method: sSVD, threshold: 0.2}`. `tikhonov` has `lambda_`.
    To run without leakage correction, use `leakage: {method: none}`.

=== "ASL"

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
        method: single_pld
        t1_blood: 1650.0
        labeling_efficiency: 0.85
    data:
      mask: brain_mask.nii.gz
      m0_data: m0.nii.gz
    ```

=== "IVIM"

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
    ```

    The `model` block selects the signal model. The `simplified` model has the option `b_threshold`: the b-value above which the perfusion term is 0.

    The `fitting` block selects the fitting method and its options:

    - `segmented` and `bayesian` have the option `b_threshold`: the b-value that separates the two segments of the initial estimates. `full` has no threshold.
    - `bayesian` also has `prior_scale`, `noise_std` and `compute_uncertainty`.
    - Each method has a nested `fitter` block that selects the fitter. The `lm` fitter has `max_iterations`, `tolerance` and `r2_threshold`. The `bayesian` fitter has `n_samples`, `noise_std`, `compute_uncertainty`, `tolerance` and `r2_threshold`. For the `bayesian` fitting method, the fitter does the first stage of the fit.
    - `r2_threshold` does not change the quality mask today. This is a known limitation of the fitters.
    - Each method has `bounds` and `initial_guess`. The keys are the parameter names of the selected model: `S0`, `D`, `D*` and `f` for `biexponential`, and `S0`, `D` and `f` for `simplified`. A different key (for example `D_star`) is an error.

    `fitting.b_threshold` and `model.b_threshold` are two different options. Set each of them where you need a value that is not the default.

    The b-values are a property of the data. Give them with `data.b_values` or `data.b_values_file`.
    For a BIDS dataset, set `data.b_values_file` to the `_dwi.bval` file.
    The loaders do not read the b-values from a `.bval` file or from DICOM headers.

    !!! warning "Default b-values"

        If you give no b-values and the image has a JSON sidecar, the CLI uses the b-values of the sidecar keys `bValues` or `DiffusionBValue`.
        If the sidecar does not have these keys, the CLI uses a default list of 15 b-values and gives no message.
        Always give the b-values in the `data` block.

    To add a signal model or a fitting method, see [How to add an IVIM component](add-ivim-component.md).

## Validate the Config

Check the config for errors before the run:

```bash
osipy --validate config.yaml
```

The command prints `Config valid.`, or the key that has the error.

## Run the Pipeline

Give the config and the data:

```bash
osipy config.yaml data.nii.gz -o results/
```

Without `-o`, the output goes to `osipy_output/` beside the data. The `-v` option adds DEBUG lines to the log.

## Read the Output

For the example data, the log has these lines (shown without the time stamps):

```text
INFO osipy.cli.runner: Quality: 224 / 256 voxels valid (87.5%)
INFO osipy.cli.runner: Parameter statistics (valid voxels only):
INFO osipy.cli.runner:   Ktrans      mean=0.1001  std=0.0003291  min=0.09911  max=0.1012  median=0.1001  [1/min]
INFO osipy.cli.runner:   ve          mean=0.1999  std=0.0006362  min=0.1979  max=0.2015  median=0.1999  [fraction]
INFO osipy.cli.runner:   vp          mean=0.02005  std=0.0001511  min=0.01968  max=0.02052  median=0.02005  [fraction]
INFO osipy.cli.runner:   delay       mean=17.5  std=0.01978  min=17.46  max=17.57  median=17.5  [s]
INFO osipy.cli.runner: Results saved to results
```

The means are the values of the example data: Ktrans 0.10 1/min, ve 0.20, vp 0.02, and a delay of 17.5 s.
The CLI gives no warning for a bad fit, thus read the statistics of each run.
A parameter with `std=0` and `min` equal to `max` is at a bound in each voxel: the run failed.

The folder `results/` holds one NIfTI file for each map, the quality mask, and the run record:

```text
delay.nii.gz
ktrans.nii.gz
osipy_run.json
quality_mask.nii.gz
ve.nii.gz
vp.nii.gz
```

`osipy_run.json` holds the config of the run and the osipy version.
The keys `output.format` and `logging.level` have no effect in this version: the output is always NIfTI, and the log level is `INFO`, or `DEBUG` with `-v`.

## See Also

- [YAML Configuration Reference](../reference/cli-config.md): the reference of each field (auto-generated)
- [How to Run a Complete Pipeline](run-complete-pipeline.md): the Python API
- [Architecture](../explanation/architecture.md): design context and pipeline internals
