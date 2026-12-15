# How-To Guides

Each guide solves one task. For a complete first analysis, start with the [tutorials](../tutorials/index.md).

## Data Loading

- [Load Perfusion Data](load-perfusion-data.md): Load NIfTI, DICOM, or BIDS data.

## Pipelines

- [Run Pipeline from YAML (CLI)](run-pipeline-cli.md): Run pipelines from the command line with YAML configuration.
- [Run Complete Pipeline (Python API)](run-complete-pipeline.md): End-to-end analysis via Python API.

## AIF Selection

- [Use Custom AIF](use-custom-aif.md): Provide your own measured arterial input function.
- [Choose Population AIF](choose-population-aif.md): Select the right population AIF model for your data.

## Model Fitting

- [Compare Models](fit-multiple-models.md): Fit and compare different DCE models.
- [Handle Failures](handle-fitting-failures.md): Diagnose and resolve fitting problems.
- [Validate Against a DRO](validate-against-dro.md): Compare parameter maps with the true values of a digital reference object.

## Export & Visualization

- [Export BIDS](export-bids.md): Save results in BIDS derivatives format.
- [Visualize Maps](visualize-parameter-maps.md): Create parameter map visualizations.

## GPU Acceleration

- [Configure GPU/CPU Backend](enable-gpu-acceleration.md): Enable GPU acceleration with CuPy or force CPU execution.

## Extension

- [Add DCE Component](add-pharmacokinetic-model.md): Add a pharmacokinetic model, a T1 mapping method, a concentration model, a population AIF, an AIF detector, or an AIF source.
- [Add ASL Component](add-asl-quantification-model.md): Add a quantification method, an M0 calibration method, a difference method, or a labeling scheme.
- [Add IVIM Component](add-ivim-component.md): Add a signal model or a fitting method.
- [Add DSC Component](add-dsc-component.md): Add a DSC deconvolution, leakage correction or normalization method.
- [Add Fitter](add-fitter.md): Register a custom fitter with a config model.
