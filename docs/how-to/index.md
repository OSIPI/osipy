# How-To Guides

## Data Loading

- [Load Perfusion Data](load-perfusion-data.md) — Load NIfTI, DICOM, or BIDS data.

## AIF Selection

- [Use Custom AIF](use-custom-aif.md) — Provide your own measured arterial input function.
- [Choose Population AIF](choose-population-aif.md) — Select the right population AIF model for your data.

## GPU Acceleration

- [Configure GPU/CPU Backend](enable-gpu-acceleration.md) — Enable GPU acceleration with CuPy or force CPU execution.

## Export & Visualization

- [Export BIDS Results](export-bids.md) — Save results in BIDS derivatives format.
- [Visualize Parameter Maps](visualize-parameter-maps.md) — Create parameter map visualizations.

## Model Fitting

- [Compare Multiple Models](fit-multiple-models.md) — Fit and compare different DCE models.
- [Handle Fitting Failures](handle-fitting-failures.md) — Diagnose and resolve fitting problems.

## Pipelines

- [Run Pipeline from YAML (CLI)](run-pipeline-cli.md) — Run pipelines from the command line with YAML configuration.
- [Run Complete Pipeline (Python API)](run-complete-pipeline.md) — End-to-end analysis via Python API.

## Extension

- [Add DCE Component](add-pharmacokinetic-model.md) — Add a pharmacokinetic model, a T1 mapping method, a concentration model, a population AIF, an AIF detector, or an AIF source.
- [Add ASL Component](add-asl-quantification-model.md) — Add a quantification method, an M0 calibration method, a difference method, or a labeling scheme.
- [Add IVIM Component](add-ivim-component.md) — Add a signal model or a fitting method.
- [Add DSC Component](add-dsc-component.md) — Add a DSC deconvolution, leakage correction or normalization method.
- [Add Fitter](add-fitter.md) — Register a custom fitter with a config model.
