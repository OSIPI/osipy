# How to add an ASL component

ASL has three component types: the quantification method, the M0 calibration method and the difference method.
Each component type has a registry in `osipy.asl`. This page has one section for each of them.

A method is an algorithm that you can replace on the same dataset.
A value that the acquisition fixes (labeling type, PLD, labeling duration, bolus duration) is not a method and is not an option of a method.
Such a value is a field of `ASLAcquisitionParams` (`osipy/common/types.py`), the class that the data loaders also fill. See [Registry-driven configuration](../explanation/configuration.md#acquisition-and-method).

## Add a quantification method

A quantification method is a class that inherits `BaseQuantificationMethod` and is registered in the `QUANTIFICATION_METHODS` registry (`osipy/asl/quantification/registry.py`).
The built-in methods are `single_pld` and `multi_pld`.

1. Write a class that inherits `BaseQuantificationMethod`.
   Implement `quantify()`.
   Set the class attributes `name` and `reference`.
   `quantify()` gets the difference image, M0, the acquisition parameters and the mask. It returns an `ASLQuantificationResult`.
2. Give each assumed constant (for example `t1_blood`) as a keyword parameter of the constructor.
   Read the acquisition values from the `acquisition` argument. Do not add them as options.
3. Declare a `MethodConfig` subclass with the same option names and the same defaults.
4. Register the class with `@QUANTIFICATION_METHODS.register("name", config=YourConfig)`.

The method in this example uses the pCASL equation and adds a correction for the efficiency of the background suppression.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.asl import (
    QUANTIFICATION_METHODS,
    ASLAcquisitionParams,
    ASLQuantificationResult,
    BaseQuantificationMethod,
    quantify_cbf,
)
from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.pipeline import ASLPipeline, ASLPipelineConfig


class SuppressedPCASLConfig(MethodConfig):
    """Configuration of the pCASL method with background suppression."""

    method: Literal["example_suppressed_pcasl"] = "example_suppressed_pcasl"
    suppression_efficiency: float = Field(
        default=0.9, gt=0.0, le=1.0, description="background suppression efficiency"
    )
    t1_blood: float = Field(default=1650.0, gt=0.0, description="ms, T1 of blood")
    partition_coefficient: float = Field(
        default=0.9, gt=0.0, description="blood-brain partition coefficient (mL/g)"
    )
    labeling_efficiency: float = Field(
        default=0.85, gt=0.0, le=1.0, description="labeling efficiency"
    )


@QUANTIFICATION_METHODS.register("example_suppressed_pcasl", config=SuppressedPCASLConfig)
class SuppressedPCASLQuantification(BaseQuantificationMethod):
    """Single-PLD pCASL quantification with a background suppression factor."""

    name = "example_suppressed_pcasl"
    reference = "No literature reference"

    def __init__(
        self,
        suppression_efficiency: float = 0.9,
        t1_blood: float = 1650.0,
        partition_coefficient: float = 0.9,
        labeling_efficiency: float = 0.85,
    ) -> None:
        self.suppression_efficiency = suppression_efficiency
        self.t1_blood = t1_blood
        self.partition_coefficient = partition_coefficient
        self.labeling_efficiency = labeling_efficiency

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

        # The acquisition gives the timing. The method gives the constants.
        pld = acquisition.pld / 1000.0
        tau = acquisition.effective_labeling_duration / 1000.0
        t1b = self.t1_blood / 1000.0
        alpha = self.labeling_efficiency * self.suppression_efficiency

        cbf = (6000.0 * self.partition_coefficient * delta_m * xp.exp(pld / t1b)) / (
            2.0 * alpha * t1b * m0 * (1.0 - xp.exp(-tau / t1b))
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


# Make the method by name. All options have their defaults.
method = QUANTIFICATION_METHODS.create("example_suppressed_pcasl")
assert isinstance(method, SuppressedPCASLQuantification)
assert method.suppression_efficiency == 0.9

# Make the method from a config. The options go to the constructor.
config = SuppressedPCASLConfig(suppression_efficiency=0.8, t1_blood=1600.0)
method = QUANTIFICATION_METHODS.create(config)
assert method.suppression_efficiency == 0.8
assert method.t1_blood == 1600.0

# Use the method through the public function.
rng = np.random.default_rng(0)
delta_m = rng.uniform(5.0, 10.0, (8, 8, 2))
acquisition = ASLAcquisitionParams(labeling_type="pcasl", pld=1800.0)
by_name = quantify_cbf(delta_m, 1000.0, acquisition, "example_suppressed_pcasl")
by_config = quantify_cbf(delta_m, 1000.0, acquisition, config)
assert by_name.cbf_map.units == "mL/100g/min"
assert not np.allclose(by_name.cbf_map.values, by_config.cbf_map.values)

# Use the method in the pipeline.
control = np.repeat((1000.0 + delta_m)[..., np.newaxis], 4, axis=-1)
label = np.full_like(control, 1000.0)
pipeline = ASLPipeline(
    ASLPipelineConfig(acquisition_params=acquisition, quantification=config)
)
result = pipeline.run(label, control, 1000.0)
assert result.config.quantification == config
assert np.allclose(result.cbf_result.cbf_map.values, by_config.cbf_map.values)
```

In a YAML config, the method is the `pipeline.quantification` block. The acquisition values are in the `pipeline.acquisition` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: asl
pipeline:
  acquisition:
    labeling_type: pcasl
    pld: 1800.0
    labeling_duration: 1800.0
  quantification:
    method: example_suppressed_pcasl
    suppression_efficiency: 0.8
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.quantification.method == "example_suppressed_pcasl"
assert selected.quantification.suppression_efficiency == 0.8
```

The config validation reads the registry when it runs. Thus the method is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the method. Then call `osipy.cli.config.load_config()`.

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
- Give the method a nested `fitter` config field, and make the fitter with `FITTERS.create()`. Do not write an optimizer.
- Declare the field as `fitter: MethodConfig = FITTERS.choice(default=...)`. In the constructor, call `FITTERS.to_config(fitter, default=...)` with the same default. Use `MultiPLDQuantification` in `osipy/asl/quantification/multi_pld.py` as the example.
- If the method needs one difference image for each PLD, set the class attribute `multi_pld = True`. The pipeline then keeps the PLD axis.
- Return the additional maps in the `ASLQuantificationResult` (`att_map`, `r_squared`).

## Add an M0 calibration method

An M0 calibration method is a class that inherits `BaseM0Calibration` and is registered in the `M0_CALIBRATIONS` registry (`osipy/asl/calibration/registry.py`).

1. Write a class that inherits `BaseM0Calibration`.
   Implement `calibrate()`.
   Set the class attributes `name` and `reference`.
   `calibrate()` gets the difference image, the M0 image and the mask. It returns the calibrated data and the corrected M0 image.
2. Give each option as a keyword parameter of the constructor.
   Pass the shared options (`t1_tissue`, `tr_m0`, `te_m0`, `t2_star_tissue`) to `super().__init__()`.
   `self.correct_m0()` applies the T1 recovery correction and the T2* correction with these options.
3. Declare a `MethodConfig` subclass with the same option names and the same defaults.
4. Register the class with `@M0_CALIBRATIONS.register("name", config=YourConfig)`.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.asl import (
    M0_CALIBRATIONS,
    BaseM0Calibration,
    apply_m0_calibration,
)
from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.pipeline import ASLPipeline, ASLPipelineConfig


class PercentileM0Config(MethodConfig):
    """Configuration of the percentile M0 calibration."""

    method: Literal["example_percentile"] = "example_percentile"
    percentile: float = Field(
        50.0, ge=0.0, le=100.0, description="percentile of M0 in the mask"
    )
    t1_tissue: float = Field(1330.0, gt=0.0, description="ms, T1 of tissue")
    tr_m0: float = Field(6000.0, gt=0.0, description="ms, TR of the M0 scan")


@M0_CALIBRATIONS.register("example_percentile", config=PercentileM0Config)
class PercentileM0Calibration(BaseM0Calibration):
    """Divide the difference image by a percentile of the corrected M0."""

    name = "example_percentile"
    reference = "No literature reference"

    def __init__(
        self,
        percentile: float = 50.0,
        t1_tissue: float = 1330.0,
        tr_m0: float = 6000.0,
    ) -> None:
        super().__init__(t1_tissue=t1_tissue, tr_m0=tr_m0)
        self.percentile = percentile

    def calibrate(
        self, asl_data: Any, m0_image: Any, mask: Any = None
    ) -> tuple[Any, Any]:
        xp = get_array_module(asl_data, m0_image)
        if mask is None:
            mask = xp.ones(asl_data.shape, dtype=bool)
        m0_corrected = self.correct_m0(m0_image)
        m0_reference = xp.percentile(m0_corrected[mask], self.percentile)
        return asl_data / m0_reference, m0_corrected


# Make the method by name. All options have their defaults.
calibration = M0_CALIBRATIONS.create("example_percentile")
assert isinstance(calibration, PercentileM0Calibration)
assert calibration.percentile == 50.0

# Make the method from a config. The options go to the constructor.
config = PercentileM0Config(percentile=90.0, tr_m0=4000.0)
calibration = M0_CALIBRATIONS.create(config)
assert calibration.percentile == 90.0
assert calibration.tr_m0 == 4000.0

# Use the method through the public function.
rng = np.random.default_rng(0)
m0_image = rng.uniform(800.0, 1200.0, (8, 8, 2))
delta_m = rng.uniform(5.0, 15.0, (8, 8, 2))
by_name, m0_corrected = apply_m0_calibration(delta_m, m0_image, "example_percentile")
by_config, _ = apply_m0_calibration(delta_m, m0_image, config)
assert by_name.shape == delta_m.shape
assert not np.allclose(by_name, by_config)

# Use the method in the pipeline.
control = np.repeat((m0_image + delta_m)[..., np.newaxis], 4, axis=-1)
label = np.repeat(m0_image[..., np.newaxis], 4, axis=-1)
result = ASLPipeline(ASLPipelineConfig(m0=config)).run(label, control, m0_image)
assert result.config.m0 == config
assert result.m0_map is not None
```

In a YAML config, the method is the `pipeline.m0` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: asl
pipeline:
  m0:
    method: example_percentile
    percentile: 90.0
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.m0.method == "example_percentile"
assert selected.m0.percentile == 90.0
```

The config validation reads the registry when it runs. Thus the method is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the method. Then call `osipy.cli.config.load_config()`.

## Add a difference method

A difference method is a class that inherits `BaseDifferenceMethod` and is registered in the `DIFFERENCE_METHODS` registry (`osipy/asl/differencing/registry.py`).

1. Write a class that inherits `BaseDifferenceMethod`.
   Implement `compute_difference()`.
   Set the class attributes `name` and `reference`.
   `compute_difference()` gets the full series and the positions of the control volumes and of the label volumes on its last axis.
   It returns one difference image (control minus label).
2. Give each option as a keyword parameter of the constructor.
   Declare a `MethodConfig` subclass with the same option names and the same defaults.
   If the method has no options, omit `config`. The registry then generates an empty config.
3. Register the class with `@DIFFERENCE_METHODS.register("name", config=YourConfig)`.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.asl import (
    DIFFERENCE_METHODS,
    BaseDifferenceMethod,
    compute_control_label_difference,
)
from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.pipeline import ASLPipeline, ASLPipelineConfig


class MedianDifferenceConfig(MethodConfig):
    """Configuration of the median pair difference."""

    method: Literal["example_median"] = "example_median"
    n_discard: int = Field(
        0, ge=0, description="number of pairs to discard at the start"
    )


@DIFFERENCE_METHODS.register("example_median", config=MedianDifferenceConfig)
class MedianDifference(BaseDifferenceMethod):
    """Median of the pair differences."""

    name = "example_median"
    reference = "No literature reference"

    def __init__(self, n_discard: int = 0) -> None:
        self.n_discard = n_discard

    def compute_difference(
        self,
        asl_data: Any,
        control_indices: list[int],
        label_indices: list[int],
    ) -> Any:
        xp = get_array_module(asl_data)
        n_pairs = min(len(control_indices), len(label_indices))
        if n_pairs <= self.n_discard:
            msg = "No control-label pairs remain after the discard"
            raise DataValidationError(msg)
        controls = asl_data[..., control_indices[self.n_discard : n_pairs]]
        labels = asl_data[..., label_indices[self.n_discard : n_pairs]]
        return xp.median(controls - labels, axis=-1)


# Make the method by name and from a config.
assert DIFFERENCE_METHODS.create("example_median").n_discard == 0
config = MedianDifferenceConfig(n_discard=1)
assert DIFFERENCE_METHODS.create(config).n_discard == 1

# Use the method through the public function.
rng = np.random.default_rng(0)
series = rng.uniform(900.0, 1100.0, (8, 8, 2, 8))
context = ["control", "label"] * 4
by_name = compute_control_label_difference(series, context, "example_median")
by_config = compute_control_label_difference(series, context, config)
assert by_name.shape == (8, 8, 2)
assert not np.allclose(by_name, by_config)

# Use the method in the pipeline.
pipeline = ASLPipeline(ASLPipelineConfig(difference=config))
result = pipeline.run(series[..., 1::2], series[..., 0::2], 1000.0)
assert result.config.difference == config
```

In a YAML config, the method is the `pipeline.difference` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: asl
pipeline:
  difference:
    method: example_median
    n_discard: 1
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.difference.method == "example_median"
assert selected.difference.n_discard == 1
```

The config validation reads the registry when it runs. Thus the method is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the method. Then call `osipy.cli.config.load_config()`.

The pipeline uses the difference method only when the label data and the control data have more than one pair.

## Tests

A new component needs a registry test, a test with known ground truth, and a config test.
The conformance test in `tests/unit/common/test_registry_conformance.py` checks each component of the three ASL registries automatically.
