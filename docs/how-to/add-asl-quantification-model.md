# How to add an ASL component

ASL has three component types: the quantification method, the M0 calibration method and the difference method.
Each component type has a registry in `osipy.asl`. This page has one section for each of them.

This page gives only the steps that are specific to each component type.
The file location, the options, the config, the option checks and the tests are in [Rules for every component](../contributing.md#rules-for-every-component).
The quantification method is the example with an option and a config. The other examples have no options.

The values that the acquisition fixes (labeling type, PLD, labeling duration, bolus duration) are fields of `ASLAcquisitionParams` (`osipy/common/types.py`), the class that the data loaders also fill. They are not options of a method. See [Acquisition and method](../explanation/configuration.md#acquisition-and-method).

## Add a quantification method

A quantification method is a class that inherits `BaseQuantificationMethod` and is registered in the `QUANTIFICATION_METHODS` registry (`osipy/asl/quantification/registry.py`).
The built-in methods are `single_pld` and `multi_pld`.

1. Write a class that inherits `BaseQuantificationMethod`, and implement `quantify()`.
   `delta_m` is the difference image `(x, y, z)`. `m0` is a number or an array `(x, y, z)`. `mask` is a boolean array `(x, y, z)` or `None`.
   The return value is an `ASLQuantificationResult` with the CBF map in mL/100g/min.
2. Give each assumed constant (for example `t1_blood`) as an option.
   Read the acquisition values from the `acquisition` argument (`acquisition.pld` and the labeling duration are in ms). Do not add them as options.

The method in this example uses the pCASL equation and adds a correction for the efficiency of the background suppression.
The example has one option, to keep it short. The other constants are module constants here. In a method for the package, give each of them as an option.

```python
from typing import Any, Literal, override

import numpy as np
from pydantic import Field, field_validator

from osipy.asl import (
    QUANTIFICATION_METHODS,
    ASLAcquisitionParams,
    ASLQuantificationResult,
    BaseQuantificationMethod,
)
from osipy.common.backend.array_module import get_array_module
from osipy.common.checks import check_fraction, check_in_validator
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap

T1_BLOOD = 1.65  # s
PARTITION_COEFFICIENT = 0.9  # mL/g
LABELING_EFFICIENCY = 0.85


class SuppressedPCASLConfig(MethodConfig):
    """Configuration of the pCASL method with background suppression."""

    method: Literal["example_suppressed_pcasl"] = "example_suppressed_pcasl"
    suppression_efficiency: float = Field(
        default=0.9, description="background suppression efficiency (between 0 and 1)"
    )

    @field_validator("suppression_efficiency")
    @classmethod
    def validate_suppression_efficiency(cls, v: float) -> float:
        """Validate that ``suppression_efficiency`` is between 0 and 1."""
        return check_in_validator(check_fraction, "suppression_efficiency", v)


@QUANTIFICATION_METHODS.register(
    "example_suppressed_pcasl", config=SuppressedPCASLConfig
)
class SuppressedPCASLQuantification(BaseQuantificationMethod):
    """Single-PLD pCASL quantification with a background suppression factor."""

    name = "example_suppressed_pcasl"
    reference = "No literature reference"

    def __init__(self, suppression_efficiency: float = 0.9) -> None:
        self.suppression_efficiency = check_fraction(
            "suppression_efficiency", suppression_efficiency
        )

    @override
    def quantify(
        self,
        delta_m: Any,
        m0: Any,
        acquisition: ASLAcquisitionParams,
        mask: Any = None,
    ) -> ASLQuantificationResult:
        if acquisition.is_multi_pld:
            msg = "example_suppressed_pcasl needs one PLD"
            raise DataValidationError(msg)
        xp = get_array_module(delta_m)
        if mask is None:
            mask = xp.ones(delta_m.shape, dtype=bool)

        # The acquisition gives the timing in ms.
        pld = acquisition.pld / 1000.0
        tau = acquisition.effective_labeling_duration / 1000.0
        alpha = LABELING_EFFICIENCY * self.suppression_efficiency

        cbf = (6000.0 * PARTITION_COEFFICIENT * delta_m * xp.exp(pld / T1_BLOOD)) / (
            2.0 * alpha * T1_BLOOD * m0 * (1.0 - xp.exp(-tau / T1_BLOOD))
        )
        cbf = xp.where(mask & xp.isfinite(cbf), cbf, 0.0)
        quality_mask = mask & (cbf > 0) & (cbf < 200)
        cbf_map = ParameterMap(
            name="CBF",
            symbol="CBF",
            units="mL/100g/min",
            values=cbf,
            affine=np.eye(4),
            quality_mask=quality_mask,
        )
        return ASLQuantificationResult(cbf_map=cbf_map, quality_mask=quality_mask)
```

The check needs a difference image `(x, y, z)`, M0 as a number or an array `(x, y, z)`, and the acquisition parameters.
For a difference signal of 8 and an M0 of 1000, the method gives a CBF of 76.7 mL/100g/min. With `suppression_efficiency=0.8`, the CBF is larger by the factor 0.9 / 0.8.

??? example "Check the component"

    ```python
    from osipy.asl import quantify_cbf

    delta_m = np.full((4, 4, 2), 8.0)
    acquisition = ASLAcquisitionParams(
        labeling_type="pcasl", pld=1800.0, labeling_duration=1800.0
    )
    by_name = quantify_cbf(delta_m, 1000.0, acquisition, "example_suppressed_pcasl")
    by_config = quantify_cbf(
        delta_m, 1000.0, acquisition, SuppressedPCASLConfig(suppression_efficiency=0.8)
    )
    assert np.allclose(by_name.cbf_map.values, 76.71, atol=0.01)
    assert np.allclose(by_config.cbf_map.values, by_name.cbf_map.values * 0.9 / 0.8)
    ```

In a YAML config, the method is the `pipeline.quantification` block. The acquisition values are in the `pipeline.acquisition` block.

```yaml
modality: asl
pipeline:
  acquisition:
    labeling_type: pcasl
    pld: 1800.0
    labeling_duration: 1800.0
  quantification:
    method: example_suppressed_pcasl
    suppression_efficiency: 0.8
```

The CLI accepts a YAML block of this page when the package imports the module of the component (rule 2 of [Rules for every component](../contributing.md#rules-for-every-component)).
In one Python session, the block is valid as soon as the class is registered.

### Add a labeling type

A labeling type is a property of the data. It is not a registry entry.
The `single_pld` method applies the equation for the labeling type of the acquisition.
The mapping `SINGLE_PLD_EQUATIONS` in `osipy/asl/quantification/cbf.py` holds one equation for each `LabelingType` member that has a single-PLD equation.
For a labeling type that is not in the mapping (`vsasl`), the config validation fails: `ASLPipelineConfig` raises `DataValidationError`, and a YAML config is rejected when it is loaded.

Each quantification method states the labeling types that it has an equation for, in the class attribute `labeling_types`.
For `single_pld`, the attribute holds the keys of the mapping.
A method that you write accepts each labeling type unless you set `labeling_types` to a `frozenset` of `LabelingType` members.

To add a labeling type:

1. Add a member to the `LabelingType` enum (`osipy/common/types.py`).
2. Write the equation as a function in `osipy/asl/quantification/cbf.py`, with the signature of `_cbf_continuous`.
3. Add the function to `SINGLE_PLD_EQUATIONS` with the new member as the key.
   Do this in the module: `SinglePLDQuantification.labeling_types` reads the keys of the mapping when the class is defined.

The YAML schema and the wizard read the values of the enum, thus they need no change.

### Add a method that fits a model

A method with more than one free parameter (for example a multi-PLD model, or a model of water exchange across the blood-brain barrier) fits a signal model.
Use `MultiPLDQuantification` in `osipy/asl/quantification/multi_pld.py` as the example:

- Write the signal model as a `BaseSignalModel` subclass, and a `BaseBoundModel` subclass that fixes the PLDs and the constants (see `BuxtonMultiPLDModel` and `BoundASLModel`).
- Give the method a nested `fitter` config field. [Add a fitting method](add-ivim-component.md#add-a-fitting-method) shows the field and the constructor. Do not write an optimizer.
- If the method needs one difference image for each PLD, set the class attribute `multi_pld = True`. The pipeline then keeps the PLD axis, and `delta_m` has the shape `(x, y, z, n_plds)`.
- Return the additional maps in the `ASLQuantificationResult` (`att_map`, `r_squared`).

!!! warning "The multi-PLD results are not reliable in this version"

    The fit of the built-in `multi_pld` method has known defects. Use the class as the example for the structure of a method. Do not use its CBF and ATT results as a reference for a new method.

## Add an M0 calibration method

An M0 calibration method is a class that inherits `BaseM0Calibration` and is registered in the `M0_CALIBRATIONS` registry (`osipy/asl/calibration/registry.py`).
The built-in methods are `single`, `voxelwise` and `reference_region`.

1. Write a class that inherits `BaseM0Calibration`, and implement `calibrate()`.
   `asl_data` is the difference image, and `m0_image` is the M0 image with the same shape. `mask` is a boolean array with that shape or `None`.
   The return value is the calibrated data (the difference image divided by M0) and the corrected M0 image.
2. If the method has a constructor, pass the shared options (`t1_tissue`, `tr_m0`, `te_m0`, `t2_star_tissue`) to `super().__init__()`.
   `self.correct_m0()` applies the T1 recovery correction and the T2* correction with these options.

!!! warning "The pipeline does not call `calibrate()`"

    In this version, `ASLPipeline` uses only `correct_m0()` of the selected method, and the quantification method divides by the corrected M0 image. Thus the selected M0 calibration method does not change the CBF of the pipeline. To apply `calibrate()`, call `apply_m0_calibration()`.

The method in this example divides the difference image by the median of the corrected M0 image.

```python
from typing import Any, override

from osipy.asl import M0_CALIBRATIONS, BaseM0Calibration
from osipy.common.backend.array_module import get_array_module


@M0_CALIBRATIONS.register("example_median_m0")
class MedianM0Calibration(BaseM0Calibration):
    """Divide the difference image by the median of the corrected M0."""

    name = "example_median_m0"
    reference = "No literature reference"

    @override
    def calibrate(
        self, asl_data: Any, m0_image: Any, mask: Any = None
    ) -> tuple[Any, Any]:
        xp = get_array_module(asl_data, m0_image)
        if mask is None:
            mask = xp.ones(asl_data.shape, dtype=bool)
        m0_corrected = self.correct_m0(m0_image)
        return asl_data / xp.median(m0_corrected[mask]), m0_corrected
```

The check needs a difference image and an M0 image with the same shape `(x, y, z)`.
Each voxel of the calibrated data is the difference signal divided by one value, the median of the corrected M0 image.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.asl import apply_m0_calibration

    rng = np.random.default_rng(0)
    m0_image = rng.uniform(800.0, 1200.0, (4, 4, 2))
    delta_m = rng.uniform(5.0, 15.0, (4, 4, 2))
    calibrated, m0_corrected = apply_m0_calibration(
        delta_m, m0_image, "example_median_m0"
    )
    assert np.allclose(calibrated, delta_m / np.median(m0_corrected))
    ```

In a YAML config, the method is the `pipeline.m0` block. In the pipeline, this block selects only the T1 and T2* correction of the M0 image (see the warning above).

```yaml
modality: asl
pipeline:
  m0:
    method: example_median_m0
```

## Add a difference method

A difference method is a class that inherits `BaseDifferenceMethod` and is registered in the `DIFFERENCE_METHODS` registry (`osipy/asl/differencing/registry.py`).
The built-in methods are `pairwise`, `surround` and `mean`.

Write a class that inherits `BaseDifferenceMethod`, and implement `compute_difference()`.
`asl_data` is the full series `(..., n_volumes)`. `control_indices` and `label_indices` give the positions of the control volumes and of the label volumes on the last axis, in ascending order.
The return value is one difference image `(...)` (control minus label).

The method in this example is the median of the pair differences.

```python
from typing import Any, override

from osipy.asl import DIFFERENCE_METHODS, BaseDifferenceMethod
from osipy.common.backend.array_module import get_array_module


@DIFFERENCE_METHODS.register("example_median")
class MedianDifference(BaseDifferenceMethod):
    """Median of the pair differences."""

    name = "example_median"
    reference = "No literature reference"

    @override
    def compute_difference(
        self,
        asl_data: Any,
        control_indices: list[int],
        label_indices: list[int],
    ) -> Any:
        xp = get_array_module(asl_data)
        n_pairs = min(len(control_indices), len(label_indices))
        controls = asl_data[..., control_indices[:n_pairs]]
        labels = asl_data[..., label_indices[:n_pairs]]
        return xp.median(controls - labels, axis=-1)
```

The check needs a series `(x, y, z, n_volumes)` and the volume type (`control` or `label`) of each volume.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.asl import compute_control_label_difference

    series = np.random.default_rng(0).uniform(900.0, 1100.0, (4, 4, 2, 8))
    context = ["control", "label"] * 4
    delta_m = compute_control_label_difference(series, context, "example_median")
    expected = np.median(series[..., 0::2] - series[..., 1::2], axis=-1)
    assert np.allclose(delta_m, expected)
    ```

In a YAML config, the method is the `pipeline.difference` block:

```yaml
modality: asl
pipeline:
  difference:
    method: example_median
```

The pipeline uses the difference method only when the label data and the control data have more than one pair.
