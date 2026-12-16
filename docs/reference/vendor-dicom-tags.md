# Vendor DICOM Tag Reference

This page lists the DICOM tags that osipy reads. osipy reads standard tags for the metadata and for the geometry. Of the vendor private tags, it reads only the Philips scale tags `(2005,100E)` and `(2005,100D)`, to scale pixel values.

## Standard DICOM Tags That osipy Reads

`discover_dicom()` and `load_dicom_series()` read these tags:

| Tag | Keyword | Use in osipy |
|-----|---------|--------------|
| (0020,000E) | SeriesInstanceUID | Identifies the series |
| (0020,000D) | StudyInstanceUID | Keeps the series of different studies apart |
| (0008,103E) | SeriesDescription | Series description. Groups the series that hold one time point each |
| (0020,0011) | SeriesNumber | Recorded in the series information |
| (0008,0060) | Modality | Series of a non-image modality are not loaded |
| (0008,0070) | Manufacturer | Vendor. Selects the Philips pixel scaling |
| (0008,0008) | ImageType | Phase images are not loaded |
| (0018,0080) | RepetitionTime | TR in ms |
| (0018,0081) | EchoTime | TE in ms |
| (0018,1314) | FlipAngle | Flip angle in degrees |
| (0018,0087) | MagneticFieldStrength | Field strength in T |
| (0020,0100) | TemporalPositionIdentifier | Index of the time point |
| (0020,0012) | AcquisitionNumber | Index of the time point, if TemporalPositionIdentifier is absent |
| (0020,0013) | InstanceNumber | Index of the time point, if the two tags above are absent |
| (0018,1060) | TriggerTime | Time of each volume, in ms |
| (0008,0032) | AcquisitionTime | Time of each volume, if TriggerTime is not usable |
| (0020,1041) | SliceLocation | Slice order |
| (0028,0010), (0028,0011) | Rows, Columns | Matrix size |
| (0028,0030) | PixelSpacing | Affine |
| (0018,0050) | SliceThickness | Affine |
| (0020,0037) | ImageOrientationPatient | Affine |
| (0020,0032) | ImagePositionPatient | Affine |
| (0028,1053), (0028,1052) | RescaleSlope, RescaleIntercept | Pixel scaling |

If TriggerTime and AcquisitionTime do not give one different time for each volume, osipy computes the time points as TR × number of slices and logs a warning.

osipy does not read these values from DICOM files:

- ASL labeling type, post-labeling delay, labeling duration and control/label order
- Diffusion b-values
- The number of baseline frames
- Values in vendor private tags or in the Siemens CSA header

## Enhanced Multi-Frame DICOM

The DICOM loader of osipy reads series of single-frame files. It has no code for enhanced multi-frame files, which hold all slices and time points in one file. Convert such data to NIfTI with an external tool (for example dcm2niix). Then load the NIfTI file and its sidecar with `load_nifti()`.

## Philips Pixel Scaling

Philips stores pixel values with two sets of scale values. The standard tags RescaleSlope (RS) and RescaleIntercept (RI) give the display value (DV). The private tags ScaleSlope (SS, `(2005,100E)`) and ScaleIntercept (SI, `(2005,100D)`) are necessary to get the floating-point value (FP) for quantitative analysis. Chenevert et al. (2014) give these relations for a stored pixel value PV:

$$
DV = PV \cdot RS + RI
$$

$$
FP = \frac{DV}{RS \cdot SS} = \frac{PV + RI / RS}{SS} = \frac{PV - SI}{SS}
$$

osipy applies the last form:

$$
FP = \frac{PV - SI}{SS}
$$

osipy applies this formula when the Manufacturer contains "Philips" and the tag `(2005,100E)` holds a number that is not zero. If the tag `(2005,100D)` is absent, SI is 0. In all other cases, osipy applies the standard DICOM formula:

$$
value = PV \cdot RS + RI
$$

GE and Siemens images in the study of Chenevert et al. did not use the rescale tags.

## Missing Values

If osipy does not read a value from the DICOM files, give the value by one of these methods:

- Convert the data to NIfTI and put the value in the BIDS sidecar. See [How to Load Perfusion Data](../how-to/load-perfusion-data.md#metadata-priority).
- Give the value in the `acquisition_params` argument of `load_nifti()`.
- For the CLI, set the value in the `acquisition` section or the `data` section of the YAML file. See the [YAML Configuration Reference](cli-config.md).

## Verification Checklist

Before you analyze data from a new scanner or protocol, make sure that these items are correct.

DCE:

- TR is in the range that you expect (typically 2-10 ms for fast DCE)
- The flip angle or flip angles are present
- The number of time points is correct
- The time points agree with the temporal resolution of the protocol

DSC:

- TE is applicable (typically 25-50 ms for gradient echo)
- TR is in the range that you expect (typically 1-2 s)
- The number of baseline volumes is known

ASL:

- The labeling type is known (PCASL, PASL, CASL)
- The PLD is given
- The labeling duration is given (pCASL and CASL)
- The control/label order is known (from `aslcontext.tsv`)
- The M0 type is known (Separate, Included, Absent)

IVIM:

- The b-values are correct and in the order of the volumes
- A b = 0 acquisition is present
- There are sufficient b-values (4 or more, ideally 6 or more)
- Low b-values are present (below 200 s/mm²)

## References

1. Chenevert TL et al. "Errors in Quantitative Image Analysis due to Platform-Dependent Image Scaling." *Transl Oncol* 2014;7(1):65-71. [doi:10.1593/tlo.13811](https://doi.org/10.1593/tlo.13811) (PMC3998685)

## See Also

- [How to Load Perfusion Data](../how-to/load-perfusion-data.md)
- [DICOM Standard](https://www.dicomstandard.org/)
- [BIDS Specification](https://bids-specification.readthedocs.io/)
