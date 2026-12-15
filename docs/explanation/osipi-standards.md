# OSIPI Standards Compliance

osipy follows the Open Science Initiative for Perfusion Imaging (OSIPI) standards for parameter naming, units, and validation.

## What is OSIPI?

[OSIPI](https://osipi.ismrm.org/) is an ISMRM initiative that aims to:

- Develop consensus-based standards for perfusion imaging
- Create publicly available software tools
- Share code and data for validation
- Promote reproducibility in perfusion research

## OSIPI Task Forces

OSIPI does its work in task forces. The [OSIPI task force page](https://osipi.github.io/taskforces/) gives the full list. These task forces are related to osipy:

| Task Force | Focus (from the OSIPI page) |
|------------|-----------------------------|
| TF2.3 | DSC/DCE code contributions: a tested collection of open-source Python functions |
| TF2.6 | OSIPI Python package |
| TF4.1 | ASL Lexicon |
| TF4.2 | DSC/DCE Lexicon (CAPLEX) |
| TF6.2 | DSC/DCE challenges |

osipy takes its names and units from the two lexicons. Its tests use reference data from the DCE-DSC-MRI CodeCollection (see [OSIPI CodeCollection Compliance](#osipi-codecollection-compliance)).

## CAPLEX Naming Convention

### What is CAPLEX?

CAPLEX (Contrast Agent based Perfusion Lexicon) standardizes parameter names.
osipy uses the CAPLEX names as the keys of `parameter_maps`, for example `result.parameter_maps["Ktrans"]`.

### Standard Parameters

| CAPLEX Name | Description | Units |
|-------------|-------------|-------|
| Ktrans | Volume transfer constant | min⁻¹ |
| ve | EES volume fraction | fraction, 0 to 1 |
| vp | Plasma volume fraction | fraction, 0 to 1 |
| kep | Rate constant (EES to plasma) | min⁻¹ |
| Fp | Plasma flow | mL/min/100mL |
| PS | Permeability-surface area | mL/min/100mL |
| CBV | Cerebral blood volume | mL/100g |
| CBF | Cerebral blood flow | mL/100g/min |
| MTT | Mean transit time | s |

CAPLEX gives ve and vp in mL/100mL. osipy gives them as fractions. Multiply an osipy value by 100 to get mL/100mL.

### osipy Parameter Classes

Each map is a `ParameterMap` with `name`, `symbol`, `units`, `values`, `affine` and `quality_mask`. See the [`parameter_map` reference](../reference/common/parameter_map.md).

## Digital Reference Objects (DROs)

### What are DROs?

DROs are synthetic datasets with known ground truth parameters.
They are generated from mathematical models, and include realistic noise and artifacts.
A comparison with the ground truth gives a quantitative validation.

### OSIPI DCE DRO

osipy is validated against the [OSIPI DCE-MRI DRO](https://osf.io/u7a6f/).
To compare your maps with a DRO, see [How to Validate Against a DRO](../how-to/validate-against-dro.md).

### Validation Reports

`validate_against_dro` compares each computed map with the reference map, voxel by voxel. A voxel is within tolerance if its absolute error or its relative error is within the tolerance of the parameter. The `ValidationReport` holds these results:

| Result | Description |
|--------|-------------|
| `absolute_errors`, `relative_errors` | Error of each voxel, for each parameter |
| `within_tolerance` | Boolean array for each parameter |
| `pass_rate` | Fraction of voxels within tolerance, for each parameter |
| `overall_pass` | True if the pass rate of each parameter is 0.95 or more |
| `get_statistics(name)` | Mean, standard deviation and maximum of the absolute and relative errors |
| `to_dict()`, `to_json(path)` | The report as a dictionary or as JSON, for records and for CI |

For a fit of synthetic Extended Tofts data, `print(report.summary())` gives:

```text
Validation Report: synthetic
Overall: PASS

Parameter Results:
  Ktrans: 100.0% within tolerance [PASS]
  ve: 100.0% within tolerance [PASS]
  vp: 100.0% within tolerance [PASS]
```

For the same fit, `report.get_statistics("Ktrans")` gives:

```json
{
  "mean_absolute_error": 0.0005023505617207484,
  "std_absolute_error": 0.00042136615418830265,
  "max_absolute_error": 0.0014593631310358957,
  "mean_relative_error": 0.002842034423751364,
  "std_relative_error": 0.0019413166489291999,
  "max_relative_error": 0.007495113273791109
}
```

## Unit Conventions

### Time Units

These time units are conventions of osipy:

| Context | Unit | Example |
|---------|------|---------|
| Time arrays (all modalities) | seconds | `time = np.linspace(0, 300, 60)` |
| DCE models (internal) | minutes | Ktrans in min⁻¹ |
| Arterial delay (`fit_delay=True`) | seconds | `result.parameter_maps["delay"]` |
| ASL (PLD, τ, T1) | milliseconds | `pld=1800.0`, `labeling_duration=1800.0` |
| DSC (TE, TR in params) | milliseconds | `te=30.0`, `tr=1500.0` |

osipy converts between these units. You give the time in seconds, and `fit_model` returns Ktrans in min⁻¹ (the CAPLEX unit).

### Concentration Units

| Technique | Unit |
|-----------|------|
| DCE (tissue) | mM (millimolar) |
| DSC (ΔR2*) | s⁻¹ |
| ASL (ΔM) | arbitrary units |

## Quality Control Standards

### Quality Mask and R²

In DCE, `quality_mask` marks the voxels that osipy fitted. It is not an R² filter. In DSC, ASL and IVIM, the mask also removes voxels with values out of range (for example a CBF that is not positive, or D* not larger than D). No modality applies an R² limit. The R² of each voxel is in `r_squared_map` of a DCE fit result (`r_squared` in the ASL and IVIM results). To keep only the reliable voxels, apply the two conditions, for example `result.quality_mask & (result.r_squared_map >= 0.5)`. A usual R² limit is 0.5.

Voxels that osipy did not fit hold NaN or 0. Always apply the mask before you compute statistics of a parameter map.

## BIDS Compliance

### BIDS Derivatives

`export_bids` writes the parameter maps in a [BIDS derivatives](https://bids-specification.readthedocs.io/en/stable/derivatives/introduction.html) layout: one NIfTI file for each map and one JSON sidecar for all maps.
It does not write a quality mask file or an R² file.
For the call and the folder layout, see [How to Export BIDS Results](../how-to/export-bids.md).

### Sidecar JSON

The sidecar holds the software version, the time of the export, and the units, model, fitting method, reference and statistics of each map. This sidecar is from a Standard Tofts fit, and shows one of its maps:

```json
{
  "Description": "Perfusion parameter maps from osipy analysis",
  "GeneratedBy": {
    "Name": "osipy",
    "Version": "0.1.4"
  },
  "Timestamp": "2026-12-14T09:44:34.308268+00:00",
  "Parameters": {
    "Ktrans": {
      "Units": "1/min",
      "Model": "Standard Tofts",
      "FittingMethod": "levenberg_marquardt",
      "Reference": "Tofts PS, Kermode AG (1991). Magn Reson Med 17(2):357-367.",
      "ValidFraction": 1.0,
      "Statistics": {
        "mean": 0.1836557155150732,
        "std": 0.0772595888376933,
        "min": 0.05068462504017362,
        "max": 0.2993024839472752,
        "median": 0.20654334984566064
      }
    }
  }
}
```

The sidecar does not hold the options of the analysis, for example the AIF or the fitter settings. To record them, give a dictionary in the `metadata` argument. `export_bids` adds its keys to the sidecar.

## Interoperability

### Data Exchange

osipy exchanges data in standard file formats:

| Format | Use |
|--------|-----|
| NIfTI | Parameter maps |
| JSON | Metadata |
| BIDS | Dataset organization |

## OSIPI CodeCollection Compliance

osipy is validated against the [OSIPI DCE-DSC-MRI CodeCollection](https://github.com/OSIPI/DCE-DSC-MRI_CodeCollection), the community benchmark for DCE/DSC-MRI implementations. Reference test data and tolerances are committed in `tests/fixtures/osipi_codecollection/` for automated cross-implementation testing.

### OSIPI Tolerances

Validation uses OSIPI-agreed tolerances per parameter:

| Parameter | Absolute Tolerance | Relative Tolerance |
|-----------|-------------------|-------------------|
| Ktrans | 0.005 | 0.1 |
| ve | 0.05 | 0.0 |
| vp | 0.025 | 0.0 |
| Fp | 5.0 | 0.1 |
| PS | 0.005 | 0.1 |
| delay | 1.0 s | 0.0 |
| CBF (DSC) | 15.0 | 0.1 |

These tolerances are defined in `osipy.common.validation.comparison.DEFAULT_TOLERANCES`.

## OSIPI Resources

### Useful Links

- [OSIPI Website](https://osipi.ismrm.org/)
- [CAPLEX Lexicon](https://osipi.github.io/OSIPI_CAPLEX/)
- [DCE-MRI DRO (OSF)](https://osf.io/u7a6f/)
- ASL DRO (OSF): link pending verification
- [OSIPI GitHub](https://github.com/OSIPI)

### OSIPI Publications

- Dickie BR et al. "A community-endorsed open-source lexicon for contrast agent-based perfusion MRI: A consensus guidelines report from the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI)." *Magn Reson Med* 2024;91(5):1761-1773. [doi:10.1002/mrm.29840](https://doi.org/10.1002/mrm.29840)
- van Houdt PJ et al. "Contrast-agent-based perfusion MRI code repository and testing framework: ISMRM Open Science Initiative for Perfusion Imaging (OSIPI)." *Magn Reson Med* 2024;91(5):1774-1786. [doi:10.1002/mrm.29826](https://doi.org/10.1002/mrm.29826)
- Shalom ES et al. "The ISMRM Open Science Initiative for Perfusion Imaging (OSIPI): Results from the OSIPI-Dynamic Contrast-Enhanced challenge." *Magn Reson Med* 2024;91(5):1803-1821. [doi:10.1002/mrm.29909](https://doi.org/10.1002/mrm.29909)

## Contributing to OSIPI

osipy contributes to OSIPI with shared implementations, tests against DROs, documentation of the standards compliance, and performance comparisons.

## See Also

- [Architecture Overview](architecture.md)
- [DCE-MRI Tutorial](../tutorials/dce-analysis.md)
- [How to Export BIDS Results](../how-to/export-bids.md)
- [How to Validate Against a DRO](../how-to/validate-against-dro.md)
