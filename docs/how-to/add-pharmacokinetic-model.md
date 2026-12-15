# How to add a DCE component

DCE has three component types in `osipy.dce`: the pharmacokinetic model, the T1 mapping method and the concentration model.
The AIF has three component types in `osipy.common.aif`: the population AIF model, the AIF detector and the AIF source.
Each component type has a registry. This page has one section for each of the first five.

This page gives only the steps that are specific to each component type.
The file location, the options, the config, the option checks and the tests are in [Rules for every component](../contributing.md#rules-for-every-component).
The concentration model is the example with an option and a config. The other examples have no options.

The values that the acquisition fixes (TR, flip angles, inversion times, relaxivity) are fields of `DCEAcquisitionParams` (`osipy/common/types.py`) or of the dataset. They are not options of a method. See [Acquisition and method](../explanation/configuration.md#acquisition-and-method).

## Add a pharmacokinetic model

A pharmacokinetic model is a class that inherits `BasePerfusionModel` and is registered in the `DCE_MODELS` registry (`osipy/dce/models/registry.py`).
The built-in models are `tofts`, `extended_tofts`, `patlak`, `2cxm` and `2cum`.

1. Write a dataclass for the parameters that inherits `ModelParameters`.
   Give it one field for each parameter, with the name of the parameter.
2. Write a class that inherits `BasePerfusionModel`.
   Set the class attribute `params_class` to the dataclass.
   Set the class attributes `parameters` and `parameter_units`, and annotate them with `ClassVar`.
   Use the lexicon names for the parameters (see the OSIPI CAPLEX).
3. Implement `_predict()` and `get_bounds()`.
   Write `_predict()` with `xp` operations that broadcast. The fitter calls it with `t` and `aif` of shape `(n_time, 1)` and `params` of shape `(n_params, n_voxels)`.
   It returns the concentration in mM with the shape `(n_time, n_voxels)`.
4. Implement `get_initial_guess_batch()`, `get_initial_guess()`, or both.
   `get_initial_guess_batch()` gives the start values for many voxels in one call. The fitter uses it.
   The default of each method calls the other method. Thus you must implement one of the two.
5. Set the class attribute `time_unit` to `"minutes"` if the rate constants are in 1/min. The public API always gives time in seconds, and `_convert_time()` converts it.

The model in this example has one parameter. The tissue concentration is `Ktrans` multiplied by the time integral of the AIF.

```python
from dataclasses import dataclass
from typing import Any, ClassVar, override

from osipy.dce import DCE_MODELS, BasePerfusionModel, ModelParameters


@dataclass
class UptakeParams(ModelParameters):
    """Parameters of the example uptake model."""

    Ktrans: float = 0.1


@DCE_MODELS.register("example_uptake")
class UptakeModel(BasePerfusionModel[UptakeParams]):
    """Uptake without backflux and without a plasma term."""

    params_class = UptakeParams
    name = "Example uptake"
    reference = "No literature reference"
    time_unit = "minutes"
    parameters: ClassVar[list[str]] = ["Ktrans"]
    parameter_units: ClassVar[dict[str, str]] = {"Ktrans": "1/min"}

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {"Ktrans": (0.0, 5.0)}

    @override
    def get_initial_guess(self, ct: Any, aif: Any, t: Any) -> UptakeParams:
        return UptakeParams(Ktrans=0.1)

    def _predict(self, t: Any, aif: Any, params: Any, xp: Any) -> Any:
        """Predict the concentration from ``[Ktrans]``.

        ``t`` (seconds) and ``aif`` have the shape ``(n_time,)`` or
        ``(n_time, 1)``. ``params`` has the shape ``(1,)`` or ``(1, n_voxels)``.
        """
        t_min = self._convert_time(t, xp)
        area = 0.5 * (aif[1:] + aif[:-1]) * xp.diff(t_min, axis=0)
        integral = xp.concatenate(
            [xp.zeros_like(aif[:1]), xp.cumsum(area, axis=0)], axis=0
        )
        return params[0] * integral
```

The check needs a concentration array `(x, y, z, t)` in mM, the time points `(t,)` in seconds and an AIF.
The fit gives the Ktrans map of the data with a relative error below 0.1%.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.common.aif import ParkerAIF
    from osipy.dce import fit_model

    time = np.linspace(0.0, 300.0, 60)
    aif = ParkerAIF()(time)
    ktrans_true = np.random.default_rng(0).uniform(0.05, 0.3, (4, 4, 2))
    curve = UptakeModel().predict(time, aif.concentration, {"Ktrans": 1.0})
    concentration = ktrans_true[..., np.newaxis] * curve

    result = fit_model("example_uptake", concentration, aif, time)
    assert np.allclose(result.parameter_maps["Ktrans"].values, ktrans_true, rtol=1e-3)
    ```

In a YAML config, the model is the `pipeline.model` block. The fitter and the fit options are in the `pipeline.fitting` block.

```yaml
modality: dce
pipeline:
  model:
    method: example_uptake
  fitting:
    fitter:
      method: lm
      max_iterations: 50
    fit_delay: false
```

The CLI accepts a YAML block of this page when the package imports the module of the component (rule 2 of [Rules for every component](../contributing.md#rules-for-every-component)).
In one Python session, the block is valid as soon as the class is registered.

## Add a T1 mapping method

A T1 mapping method is a class that inherits `BaseT1Method` and is registered in the `T1_METHODS` registry (`osipy/dce/t1_mapping/registry.py`).
The built-in methods are `vfa` and `look_locker`.

1. Write a class that inherits `BaseT1Method`, and implement `compute()`.
   `compute()` gets a `PerfusionDataset`. The last axis of `dataset.data` holds one volume for each flip angle or inversion time.
   It returns a `T1MappingResult` with the T1 map in ms.
2. Read the acquisition values (flip angles in degrees, TR in ms, inversion times) from `dataset.acquisition_params`. Do not add them as options.
3. Set the class attribute `needs_flip_angles = True` if the method needs a variable flip angle stack.
   The pipeline then makes the dataset from the T1 data, the flip angles and the TR.

The method in this example computes T1 from the first flip angle and the last flip angle of a VFA stack.

```python
from typing import ClassVar, override

import numpy as np

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.dce import T1_METHODS, BaseT1Method, DCEAcquisitionParams, T1MappingResult


@T1_METHODS.register("example_two_angle")
class TwoAngleT1Mapping(BaseT1Method):
    """T1 from the SPGR signal at two flip angles."""

    needs_flip_angles: ClassVar[bool] = True
    name = "example_two_angle"
    reference = "No literature reference"

    @override
    def compute(self, dataset: PerfusionDataset) -> T1MappingResult:
        acquisition = dataset.acquisition_params
        if not isinstance(acquisition, DCEAcquisitionParams) or acquisition.tr is None:
            msg = "example_two_angle needs the flip angles and the TR"
            raise DataValidationError(msg)
        if len(acquisition.flip_angles) < 2:
            msg = "example_two_angle needs two or more flip angles"
            raise DataValidationError(msg)
        xp = get_array_module(dataset.data)

        angles = np.deg2rad([acquisition.flip_angles[0], acquisition.flip_angles[-1]])
        first, last = dataset.data[..., 0], dataset.data[..., -1]
        x1, y1 = first / np.tan(angles[0]), first / np.sin(angles[0])
        x2, y2 = last / np.tan(angles[1]), last / np.sin(angles[1])
        e1 = (y2 - y1) / (x2 - x1)
        valid = (e1 > 0) & (e1 < 1)
        t1 = xp.where(valid, -acquisition.tr / xp.log(xp.where(valid, e1, 0.5)), xp.nan)

        t1 = to_numpy(t1)
        quality_mask = np.isfinite(t1)
        t1_map = ParameterMap(
            name="T1",
            symbol="T1",
            units="ms",
            values=t1,
            affine=dataset.affine,
            quality_mask=quality_mask,
        )
        return T1MappingResult(t1_map=t1_map, quality_mask=quality_mask)
```

The check needs a VFA stack `(x, y, z, n_flip)`, the flip angles in degrees and the TR in ms.
The method gives the T1 map of the data.

??? example "Check the component"

    ```python
    from osipy.dce import compute_t1_map

    t1_true = np.random.default_rng(0).uniform(800.0, 1500.0, (4, 4, 2))
    flip_angles = [2.0, 5.0, 10.0, 15.0]
    tr = 5.0
    alpha = np.deg2rad(flip_angles)
    e1_true = np.exp(-tr / t1_true)[..., np.newaxis]
    vfa = 1000.0 * np.sin(alpha) * (1.0 - e1_true) / (1.0 - e1_true * np.cos(alpha))

    result = compute_t1_map(
        signal=vfa, flip_angles=flip_angles, tr=tr, method="example_two_angle"
    )
    assert np.allclose(result.t1_map.values, t1_true, rtol=1e-6)
    ```

In a YAML config, the method is the `pipeline.t1_mapping` block:

```yaml
modality: dce
pipeline:
  t1_mapping:
    method: example_two_angle
```

A method that fits a signal model has a nested `fitter` config field. [Add a fitting method](add-ivim-component.md#add-a-fitting-method) shows the field and the constructor.
`LookLockerT1Mapping` in `osipy/dce/t1_mapping/look_locker.py` is the built-in example. Do not write an optimizer.

## Add a concentration model

A concentration model is a class that inherits `BaseConcentrationModel` and is registered in the `CONCENTRATION_MODELS` registry (`osipy/dce/concentration/registry.py`).
The built-in models are `spgr` and `linear`.

Write a class that inherits `BaseConcentrationModel`, and implement `convert()`.

- `signal` has the shape `(x, y, z, t)`. `s0` (the baseline signal) and `t1_pre` (the pre-contrast T1 in ms) have the shape `(x, y, z)`.
- `tr` is in ms, `cos_a` is the cosine of the flip angle, `relaxivity` is in 1/(mM s), and `xp` is the array module of `signal`.
- The return value is the concentration in mM, with the shape of `signal`.

The model in this example multiplies the relative signal enhancement by a calibration factor.
The calibration factor is an option, thus the model has a config and an option check.

```python
from typing import Any, Literal, override

from pydantic import Field, field_validator

from osipy.common.checks import check_in_validator, check_positive
from osipy.common.config import MethodConfig
from osipy.dce import CONCENTRATION_MODELS, BaseConcentrationModel


class EnhancementConfig(MethodConfig):
    """Configuration of the relative enhancement model."""

    method: Literal["example_enhancement"] = "example_enhancement"
    scale: float = Field(default=1.0, description="mM for a relative enhancement of 1")

    @field_validator("scale")
    @classmethod
    def validate_scale(cls, v: float) -> float:
        """Validate that ``scale`` is above 0."""
        return check_in_validator(check_positive, "scale", v)


@CONCENTRATION_MODELS.register("example_enhancement", config=EnhancementConfig)
class EnhancementModel(BaseConcentrationModel):
    """Concentration in proportion to the relative signal enhancement."""

    name = "example_enhancement"
    reference = "No literature reference"

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = check_positive("scale", scale)

    @override
    def convert(
        self,
        signal: Any,
        s0: Any,
        t1_pre: Any,
        tr: float,
        cos_a: float,
        relaxivity: float,
        xp: Any,
    ) -> Any:
        # s0 has no time axis.
        baseline = s0[..., xp.newaxis]
        return self.scale * (signal - baseline) / (baseline + 1e-10)
```

The check needs a signal `(x, y, z, t)`, a T1 map `(x, y, z)` in ms and the acquisition parameters.
With the default `scale`, the concentration is equal to the relative enhancement of the signal. With `scale=2.0`, it is two times that value.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.common.parameter_map import ParameterMap
    from osipy.dce import DCEAcquisitionParams, signal_to_concentration

    time = np.linspace(0.0, 300.0, 30)
    enhancement = 0.5 * (1.0 - np.exp(-time / 60.0))
    signal = 100.0 * (1.0 + np.broadcast_to(enhancement, (4, 4, 2, 30)))
    t1_map = ParameterMap(
        name="T1",
        symbol="T1",
        units="ms",
        values=np.full((4, 4, 2), 1000.0),
        affine=np.eye(4),
    )
    acquisition = DCEAcquisitionParams(tr=5.0, flip_angles=[15.0], baseline_frames=1)

    by_name = signal_to_concentration(signal, t1_map, acquisition, "example_enhancement")
    by_config = signal_to_concentration(
        signal, t1_map, acquisition, EnhancementConfig(scale=2.0)
    )
    assert np.allclose(by_name[0, 0, 0], enhancement)
    assert np.allclose(by_config, 2.0 * by_name)
    ```

In a YAML config, the model is the `pipeline.concentration` block:

```yaml
modality: dce
pipeline:
  concentration:
    method: example_enhancement
    scale: 2.0
```

## Add a population AIF

A population AIF model is a class that inherits `BaseAIF` and is registered in the `POPULATION_AIFS` registry (`osipy/common/aif/registry.py`).
The built-in models are `parker`, `georgiou`, `fritz_hansen`, `weinmann` and `mcgrath`.

1. Write a class that inherits `BaseAIF`, and implement `__call__()`.
   `__call__()` gets the time points `(t,)` in seconds. It returns an `ArterialInputFunction` with the concentration in mM at each time point.
2. Implement `get_parameters()`, or keep the parameters in a dataclass and set the class attribute `params_class` to it.
   With `params_class`, `BaseAIF` gives the constructor and `get_parameters()`. See `ParkerAIF` in `osipy/common/aif/population.py`.

The model in this example is a sum of two exponential functions.

```python
from typing import Any, override

from osipy.common.aif import POPULATION_AIFS, ArterialInputFunction, BaseAIF
from osipy.common.backend.array_module import get_array_module
from osipy.common.types import AIFType


@POPULATION_AIFS.register("example_biexponential")
class BiexponentialAIF(BaseAIF):
    """Sum of a fast and a slow exponential decay."""

    name = "Example biexponential"
    reference = "No literature reference"

    @override
    def get_parameters(self) -> dict[str, float]:
        return {"a_fast": 4.0, "rate_fast": 1.5, "a_slow": 5.0, "rate_slow": 0.01}

    @override
    def __call__(self, t: Any) -> ArterialInputFunction:
        xp = get_array_module(t)
        t_min = t / 60.0
        concentration = 4.0 * xp.exp(-1.5 * t_min) + 5.0 * xp.exp(-0.01 * t_min)
        return ArterialInputFunction(
            time=t,
            concentration=concentration,
            aif_type=AIFType.POPULATION,
            population_model=self.name,
        )
```

The check needs only the time points `(t,)` in seconds. The concentration at 0 s is 9 mM.

??? example "Check the component"

    ```python
    import numpy as np

    time = np.linspace(0.0, 300.0, 60)
    aif = POPULATION_AIFS.create("example_biexponential")(time)
    assert np.isclose(aif.concentration[0], 9.0)
    ```

In a YAML config, the model is the `model` block of the `population` AIF source:

```yaml
modality: dce
pipeline:
  aif:
    method: population
    model:
      method: example_biexponential
```

An AIF that you pass to `DCEPipeline.run()` has precedence over the AIF source of the config.

## Add an AIF detector

An AIF detector is a class that inherits `BaseAIFDetector` and is registered in the `AIF_DETECTORS` registry (`osipy/common/aif/registry.py`).
The built-in detector is `multi_criteria`.

Write a class that inherits `BaseAIFDetector`, and implement `detect()`.
`detect()` gets a `PerfusionDataset` with the data `(x, y, z, t)`, and an optional ROI mask `(x, y, z)`. It returns an `AIFDetectionResult`.
If the detector finds too few voxels that pass its criteria, raise `AIFError`.

The detector in this example uses the mean curve of the two voxels with the highest peak.

```python
from typing import Any, override

from osipy.common.aif import (
    AIF_DETECTORS,
    AIFDetectionResult,
    ArterialInputFunction,
    BaseAIFDetector,
)
from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import AIFError
from osipy.common.types import AIFType

N_VOXELS = 2


@AIF_DETECTORS.register("example_peak")
class PeakDetector(BaseAIFDetector):
    """Mean curve of the two voxels with the highest peak."""

    name = "example_peak"
    reference = "No literature reference"

    @override
    def detect(
        self, dataset: PerfusionDataset, roi_mask: Any = None
    ) -> AIFDetectionResult:
        if dataset.time_points is None:
            msg = "example_peak needs the time points of the dataset"
            raise AIFError(msg)
        xp = get_array_module(dataset.data)
        spatial_shape = dataset.data.shape[:-1]
        curves = dataset.data.reshape(-1, dataset.data.shape[-1])
        peaks = xp.max(curves, axis=1)
        if roi_mask is not None:
            peaks = xp.where(xp.asarray(roi_mask).ravel(), peaks, -xp.inf)
        selected = xp.argsort(peaks)[::-1][:N_VOXELS]
        voxel_mask = xp.zeros(curves.shape[0], dtype=bool)
        voxel_mask[selected] = True
        aif = ArterialInputFunction(
            time=dataset.time_points,
            concentration=xp.mean(curves[selected], axis=0),
            aif_type=AIFType.AUTOMATIC,
            extraction_method="automatic",
        )
        return AIFDetectionResult(
            aif=aif,
            voxel_mask=to_numpy(voxel_mask.reshape(spatial_shape)),
            detection_params={"n_voxels": N_VOXELS},
        )
```

The check needs a `PerfusionDataset` with the data `(x, y, z, t)` and the time points in seconds.
The data has two arterial voxels, with the peak values 1.0 and 0.8 times the bolus. Thus the detected AIF is 0.9 times the bolus.

??? example "Check the component"

    ```python
    import numpy as np

    from osipy.common.aif import detect_aif
    from osipy.common.types import Modality

    time = np.linspace(0.0, 300.0, 40)
    bolus = time * np.exp(-time / 30.0)
    data = np.broadcast_to(0.05 * bolus, (4, 4, 2, 40)).copy()
    data[0, 0, 0] = bolus
    data[0, 1, 0] = 0.8 * bolus
    dataset = PerfusionDataset(
        data=data, affine=np.eye(4), modality=Modality.DCE, time_points=time
    )

    result = detect_aif(dataset, detector="example_peak")
    assert result.voxel_mask.sum() == 2
    assert np.allclose(result.aif.concentration, 0.9 * bolus)
    ```

In a YAML config, the detector is the `detector` block of the `detected` AIF source:

```yaml
modality: dce
pipeline:
  aif:
    method: detected
    detector:
      method: example_peak
```

The `detected` AIF source of the DCE pipeline calls the detector with the concentration data and the time points of the run.

## AIF sources

An AIF source is the way the pipeline gets its AIF. The `AIF_SOURCES` registry has the sources `population`, `detected` and `provided`.
A new source is a class that inherits `BaseAIFSource`, implements `compute()`, and is registered with `@AIF_SOURCES.register("name", config=YourConfig)`.
An AIF that you pass to `DCEPipeline.run()` has precedence over each source.
