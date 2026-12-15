---
hide:
  - navigation
---

<div class="hero" markdown>

# osipy

Unified OSIPI-compliant MRI perfusion analysis.
{ .hero-tagline }

[Get Started](tutorials/getting-started.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/OSIPI/osipy){ .md-button }

</div>

!!! danger "GSoC Contributors: Read This First"
    **Do not open issues or pull requests before reaching out.**
    Join the [OSIPI Slack workspace](https://osipi.slack.com/) and introduce yourself in the project channel.
    Discuss your proposed contribution with a maintainer **before** writing any code or filing issues.
    Issues and PRs containing AI-generated content (ChatGPT, Copilot, etc.) will be closed without review.

!!! warning "Development release"
    osipy is under active development and has **not** been validated for clinical, research, or any other use.
    Do not use in professional imaging pipelines. Testing and validation are still in progress.
    APIs may change between releases.

## Quick Start

```bash
pip install osipy

# Write a config template (or let the wizard ask for each option: osipy --help-me-pls)
osipy --dump-defaults dce > config.yaml

# For a NIfTI file of signal, first set acquisition.t1_assumed (or data.t1_map),
# tr and flip_angles (one value: the flip angle of the dynamic series) in config.yaml
osipy config.yaml /path/to/dce_data.nii.gz
```

Without a T1 value, the CLI fits the signal as concentration and gives no message. The CLI takes the time between frames from the JSON sidecar or the header of the NIfTI file, not from the config: see [Run from the Command Line](tutorials/getting-started.md#run-from-the-command-line).

To use the Python API, see [Getting Started](tutorials/getting-started.md).

<div class="grid cards" markdown>

-   :material-check-decagram:{ .lg .middle } **OSIPI Standards**

    ---

    All naming, units, and symbols follow [CAPLEX](https://osipi.github.io/OSIPI_CAPLEX/) and the [ASL Lexicon](https://osipi.github.io/ASL-Lexicon/).

-   :material-chip:{ .lg .middle } **CPU & GPU**

    ---

    Array-module abstraction (`xp`) runs identical code on NumPy or CuPy without changes.

-   :material-puzzle-outline:{ .lg .middle } **Registry-Driven**

    ---

    Add a model or method with one file and one decorator.

-   :material-speedometer:{ .lg .middle } **Fast**

    ---

    Vectorized Levenberg-Marquardt fitting and batch processing on the CPU and the GPU.

</div>

## Modalities

<div class="modality-grid" markdown>

<div class="modality-card dce" markdown>

### DCE-MRI

Pharmacokinetic modeling: Tofts, Extended Tofts, Patlak, 2CXM, 2CUM. T1 mapping, signal-to-concentration conversion, population and patient-specific AIFs.

[Tutorial :octicons-arrow-right-24:](tutorials/dce-analysis.md)

</div>

<div class="modality-card dsc" markdown>

### DSC-MRI

SVD-based deconvolution (sSVD, cSVD, oSVD, Tikhonov). Leakage correction, normalization to white matter, concentration-time curve processing.

[Tutorial :octicons-arrow-right-24:](tutorials/dsc-analysis.md)

</div>

<div class="modality-card asl" markdown>

### ASL

CBF quantification for pCASL and PASL. M0 calibration.

[Tutorial :octicons-arrow-right-24:](tutorials/asl-analysis.md)

</div>

<div class="modality-card ivim" markdown>

### IVIM

Bi-exponential diffusion fitting: segmented, full, and Bayesian fitting methods for D, D*, and perfusion fraction.

[Tutorial :octicons-arrow-right-24:](tutorials/ivim-analysis.md)

</div>

</div>
