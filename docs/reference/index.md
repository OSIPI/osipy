# Reference

Signatures, parameters, units and examples of each module, from the docstrings.
The YAML keys of the CLI are in the [YAML Configuration Reference](cli-config.md).

## CLI

- [YAML Configuration Reference](cli-config.md): each key of a CLI config file, with its type, default and description

## Modules

Each module of a package has one page. The table gives the pages to start with. The navigation lists all pages.

| Package | Description | Start pages |
|---------|-------------|-------------|
| `osipy.cli` | Command-line interface and config parsing | [`main`](cli/main.md), [`config`](cli/config.md), [`runner`](cli/runner.md), [`wizard`](cli/wizard.md) |
| `osipy.common` | Shared utilities: I/O, AIF, fitting, validation, backend | [`dataset`](common/dataset.md), [`parameter_map`](common/parameter_map.md), [`types`](common/types.md), [`io/nifti`](common/io/nifti.md), [`aif/population`](common/aif/population.md), [`fitting/base`](common/fitting/base.md), [`registry`](common/registry.md) |
| `osipy.dce` | DCE-MRI pharmacokinetic modeling (Tofts, Extended Tofts, Patlak, 2CXM, 2CUM) | [`fitting`](dce/fitting.md), [`models/base`](dce/models/base.md), [`t1_mapping/vfa`](dce/t1_mapping/vfa.md), [`concentration/signal_to_conc`](dce/concentration/signal_to_conc.md) |
| `osipy.dsc` | DSC-MRI deconvolution-based perfusion (sSVD, cSVD, oSVD, Tikhonov) | [`parameters/maps`](dsc/parameters/maps.md), [`deconvolution/base`](dsc/deconvolution/base.md), [`leakage/correction`](dsc/leakage/correction.md), [`concentration/signal_to_conc`](dsc/concentration/signal_to_conc.md) |
| `osipy.asl` | Arterial spin labeling (CBF quantification, M0 calibration) | [`quantification/cbf`](asl/quantification/cbf.md), [`calibration/m0`](asl/calibration/m0.md), [`differencing/methods`](asl/differencing/methods.md) |
| `osipy.ivim` | Intravoxel incoherent motion (bi-exponential fitting) | [`fitting/estimators`](ivim/fitting/estimators.md), [`models/biexponential`](ivim/models/biexponential.md) |
| `osipy.pipeline` | End-to-end analysis pipelines | [`runner`](pipeline/runner.md), [`dce_pipeline`](pipeline/dce_pipeline.md), [`dsc_pipeline`](pipeline/dsc_pipeline.md), [`asl_pipeline`](pipeline/asl_pipeline.md), [`ivim_pipeline`](pipeline/ivim_pipeline.md) |

## Data Formats

- [Vendor DICOM Tags](vendor-dicom-tags.md): the DICOM tags that osipy reads, and the Philips pixel scaling
