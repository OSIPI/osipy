# How to add a DCE component

DCE has three component types in `osipy.dce`: the pharmacokinetic model, the T1 mapping method and the concentration model.
The AIF has three component types in `osipy.common.aif`: the population AIF model, the AIF detector and the AIF source.
Each component type has a registry. This page has one section for each of the first five.

A method is an algorithm that you can replace on the same dataset.
A value that the acquisition fixes (TR, flip angles, inversion times, relaxivity) is not a method and is not an option of a method.
Such a value is a field of `DCEAcquisitionParams` (`osipy/common/types.py`) or of the dataset. See [Registry-driven configuration](../explanation/configuration.md#acquisition-and-method).

## Add a pharmacokinetic model

A pharmacokinetic model is a class that inherits `BasePerfusionModel` and is registered in the `DCE_MODELS` registry (`osipy/dce/models/registry.py`).
The built-in models are `tofts`, `extended_tofts`, `patlak`, `2cxm` and `2cum`.

1. Write a dataclass for the parameters that inherits `ModelParameters`.
   Give it one field for each parameter, with the name of the parameter.
2. Write a class that inherits `BasePerfusionModel`.
   Set the class attribute `params_class` to the dataclass.
   Implement `_predict()` and `get_bounds()`.
   Set the class attributes `name`, `reference`, `parameters` and `parameter_units`.
   Annotate `parameters` and `parameter_units` with `ClassVar`.
   Use the lexicon names for the parameters (see the OSIPI CAPLEX).
3. Implement `get_initial_guess_batch()`, `get_initial_guess()`, or both.
   `get_initial_guess_batch()` gives the start values for many voxels in one call. The fitter uses it.
   The default of each method calls the other method. Thus you must implement one of the two.
4. Write `_predict()` with `xp` operations that broadcast. The fitter calls it with `t` of shape `(n_time, 1)` and `params` of shape `(n_params, n_voxels)`.
5. Set the class attribute `time_unit` to `"minutes"` if the rate constants are in 1/min. The public API always gives time in seconds, and `_convert_time()` converts it.
6. Register the class with `@DCE_MODELS.register("name")`.
   A model without options needs no config. The registry generates one.

The model in this example has one parameter. The tissue concentration is `Ktrans` multiplied by the time integral of the AIF.

```python
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from osipy.common.aif import ParkerAIF
from osipy.common.fitting import LMFitterConfig
from osipy.dce import (
    DCE_MODELS,
    BasePerfusionModel,
    ModelParameters,
    fit_model,
)
from osipy.pipeline import DCEPipeline, DCEPipelineConfig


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

    def _predict(self, t: Any, aif: Any, params: Any, xp: Any) -> Any:
        # t and aif have the shape (n_time,) or (n_time, 1).
        # params has the shape (1,) or (1, n_voxels).
        t_min = self._convert_time(t, xp)
        area = 0.5 * (aif[1:] + aif[:-1]) * xp.diff(t_min, axis=0)
        integral = xp.concatenate(
            [xp.zeros_like(aif[:1]), xp.cumsum(area, axis=0)], axis=0
        )
        return params[0] * integral

    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {"Ktrans": (0.0, 5.0)}

    def get_initial_guess(self, ct: Any, aif: Any, t: Any) -> UptakeParams:
        return UptakeParams(Ktrans=0.1)


# The model is in the registry.
assert "example_uptake" in DCE_MODELS.names()
assert isinstance(DCE_MODELS.create("example_uptake"), UptakeModel)

# Make data with a known Ktrans map. The time is in seconds.
time = np.linspace(0.0, 300.0, 60)
aif = ParkerAIF()(time)
rng = np.random.default_rng(0)
ktrans_true = rng.uniform(0.05, 0.3, (4, 4, 2))
curve = UptakeModel().predict(time, aif.concentration, {"Ktrans": 1.0})
concentration = ktrans_true[..., np.newaxis] * curve

# Select the model by name.
by_name = fit_model("example_uptake", concentration, aif, time)
assert np.allclose(by_name.parameter_maps["Ktrans"].values, ktrans_true, rtol=1e-3)

# Select the model by config, and the fitter by config.
config = DCE_MODELS.to_config("example_uptake")
by_config = fit_model(
    config, concentration, aif, time, fitter=LMFitterConfig(max_iterations=50)
)
assert np.allclose(by_config.parameter_maps["Ktrans"].values, ktrans_true, rtol=1e-3)

# Use the model in the pipeline. Without T1 data, the input is concentration.
pipeline = DCEPipeline(DCEPipelineConfig(model="example_uptake"))
result = pipeline.run(concentration, time, aif=aif)
assert result.config.model == config
assert np.allclose(
    result.fit_result.parameter_maps["Ktrans"].values, ktrans_true, rtol=1e-3
)
```

In a YAML config, the model is the `pipeline.model` block. The fitter and the fit options are in the `pipeline.fitting` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: dce
pipeline:
  model:
    method: example_uptake
  fitting:
    fitter:
      method: lm
      max_iterations: 50
    fit_delay: false
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.model.method == "example_uptake"
assert selected.fitting.fitter.max_iterations == 50
```

The config validation reads the registry when it runs. Thus the model is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the model. Then call `osipy.cli.config.load_config()`.

To add the model to the package, put the class in a new file in `osipy/dce/models/`, and import the class in `osipy/dce/models/__init__.py`.
The decorator runs when Python imports the file.

## Add a T1 mapping method

A T1 mapping method is a class that inherits `BaseT1Method` and is registered in the `T1_METHODS` registry (`osipy/dce/t1_mapping/registry.py`).
The built-in methods are `vfa` and `look_locker`.

1. Write a class that inherits `BaseT1Method`.
   Implement `compute()`.
   Set the class attributes `name` and `reference`.
   `compute()` gets a `PerfusionDataset` and returns a `T1MappingResult`.
2. Read the acquisition values (flip angles, TR, inversion times) from the dataset. Do not add them as options.
3. Set the class attribute `needs_flip_angles = True` if the method needs a variable flip angle stack.
   The pipeline then makes the dataset from the T1 data, the flip angles and the TR.
4. Give each option as a keyword parameter of the constructor.
   Declare a `MethodConfig` subclass with the same option names and the same defaults.
5. Register the class with `@T1_METHODS.register("name", config=YourConfig)`.

The method in this example computes T1 from the first flip angle and the last flip angle of a VFA stack.

```python
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.config import MethodConfig
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.dce import (
    T1_METHODS,
    BaseT1Method,
    DCEAcquisitionParams,
    T1MappingResult,
    compute_t1_map,
)
from osipy.pipeline import DCEPipeline, DCEPipelineConfig


class TwoAngleConfig(MethodConfig):
    """Configuration of the two-angle T1 mapping method."""

    method: Literal["example_two_angle"] = "example_two_angle"
    max_t1: float = Field(
        default=5000.0, gt=0.0, description="ms, largest T1 that is valid"
    )


@T1_METHODS.register("example_two_angle", config=TwoAngleConfig)
class TwoAngleT1Mapping(BaseT1Method):
    """T1 from the SPGR signal at two flip angles."""

    needs_flip_angles: ClassVar[bool] = True
    name = "example_two_angle"
    reference = "No literature reference"

    def __init__(self, max_t1: float = 5000.0) -> None:
        self.max_t1 = max_t1

    def compute(self, dataset: PerfusionDataset) -> T1MappingResult:
        acquisition = dataset.acquisition_params
        if not isinstance(acquisition, DCEAcquisitionParams) or acquisition.tr is None:
            msg = "example_two_angle needs the flip angles and the TR"
            raise DataValidationError(msg)
        if len(acquisition.flip_angles) < 2:
            msg = "example_two_angle needs two or more flip angles"
            raise DataValidationError(msg)
        xp = get_array_module(dataset.data)

        # The acquisition gives the flip angles and the TR.
        angles = np.deg2rad([acquisition.flip_angles[0], acquisition.flip_angles[-1]])
        first, last = dataset.data[..., 0], dataset.data[..., -1]
        x1, y1 = first / np.tan(angles[0]), first / np.sin(angles[0])
        x2, y2 = last / np.tan(angles[1]), last / np.sin(angles[1])
        e1 = (y2 - y1) / (x2 - x1)
        valid = (e1 > 0) & (e1 < 1)
        t1 = xp.where(valid, -acquisition.tr / xp.log(xp.where(valid, e1, 0.5)), xp.nan)

        t1 = to_numpy(t1)
        quality_mask = np.isfinite(t1) & (t1 < self.max_t1)
        t1_map = ParameterMap(
            name="T1",
            symbol="T1",
            units="ms",
            values=np.where(quality_mask, t1, np.nan),
            affine=dataset.affine,
            quality_mask=quality_mask,
        )
        return T1MappingResult(t1_map=t1_map, quality_mask=quality_mask)


# Make the method by name and from a config.
assert T1_METHODS.create("example_two_angle").max_t1 == 5000.0
config = TwoAngleConfig(max_t1=1200.0)
assert T1_METHODS.create(config).max_t1 == 1200.0

# Make a VFA stack with a known T1 map.
rng = np.random.default_rng(0)
t1_true = rng.uniform(800.0, 1500.0, (4, 4, 2))
flip_angles = [2.0, 5.0, 10.0, 15.0]
tr = 5.0
alpha = np.deg2rad(flip_angles)
e1_true = np.exp(-tr / t1_true)[..., np.newaxis]
vfa = 1000.0 * np.sin(alpha) * (1.0 - e1_true) / (1.0 - e1_true * np.cos(alpha))

# Use the method through the public function.
by_name = compute_t1_map(
    signal=vfa, flip_angles=flip_angles, tr=tr, method="example_two_angle"
)
assert np.allclose(by_name.t1_map.values, t1_true, rtol=1e-6)
by_config = compute_t1_map(signal=vfa, flip_angles=flip_angles, tr=tr, method=config)
assert not by_config.quality_mask.all()

# Use the method in the pipeline.
acquisition = DCEAcquisitionParams(tr=tr, flip_angles=[15.0], baseline_frames=2)
pipeline = DCEPipeline(
    DCEPipelineConfig(acquisition_params=acquisition, t1_mapping="example_two_angle")
)
time = np.linspace(0.0, 300.0, 30)
signal = np.repeat(vfa[..., 3:4], len(time), axis=-1)
result = pipeline.run(
    signal, time, t1_data=vfa, flip_angles=np.asarray(flip_angles), tr=tr
)
assert np.allclose(result.t1_map.values, t1_true, rtol=1e-6)
```

In a YAML config, the method is the `pipeline.t1_mapping` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: dce
pipeline:
  t1_mapping:
    method: example_two_angle
    max_t1: 1200.0
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.t1_mapping.method == "example_two_angle"
assert selected.t1_mapping.max_t1 == 1200.0
```

The config validation reads the registry when it runs. Thus the method is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the method. Then call `osipy.cli.config.load_config()`.

A method that fits a signal model has a nested `fitter` config field, and makes the fitter with `FITTERS.create()`.
The field is `fitter: MethodConfig = FITTERS.choice(default=...)`, and the constructor calls `FITTERS.to_config(fitter, default=...)` with the same default.
A partial `fitter` block then keeps the default options of the method.
Use `LookLockerT1Mapping` in `osipy/dce/t1_mapping/look_locker.py` as the example. Do not write an optimizer.

## Add a concentration model

A concentration model is a class that inherits `BaseConcentrationModel` and is registered in the `CONCENTRATION_MODELS` registry (`osipy/dce/concentration/registry.py`).
The built-in models are `spgr` and `linear`.

1. Write a class that inherits `BaseConcentrationModel`.
   Implement `convert()`.
   Set the class attributes `name` and `reference`.
   `convert()` gets the signal, the baseline signal, the pre-contrast T1, the TR, the cosine of the flip angle, the relaxivity and the array module.
   It returns the concentration in mM, with the shape of the signal.
2. Give each option as a keyword parameter of the constructor.
   Declare a `MethodConfig` subclass with the same option names and the same defaults.
3. Register the class with `@CONCENTRATION_MODELS.register("name", config=YourConfig)`.

The model in this example multiplies the relative signal enhancement by a calibration factor.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.config import MethodConfig
from osipy.common.parameter_map import ParameterMap
from osipy.dce import (
    CONCENTRATION_MODELS,
    BaseConcentrationModel,
    DCEAcquisitionParams,
    signal_to_concentration,
)
from osipy.pipeline import DCEPipeline, DCEPipelineConfig


class EnhancementConfig(MethodConfig):
    """Configuration of the relative enhancement model."""

    method: Literal["example_enhancement"] = "example_enhancement"
    scale: float = Field(
        default=1.0, gt=0.0, description="mM for a relative enhancement of 1"
    )


@CONCENTRATION_MODELS.register("example_enhancement", config=EnhancementConfig)
class EnhancementModel(BaseConcentrationModel):
    """Concentration in proportion to the relative signal enhancement."""

    name = "example_enhancement"
    reference = "No literature reference"

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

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
        baseline = s0[..., xp.newaxis]
        return self.scale * (signal - baseline) / (baseline + 1e-10)


# Make the model by name and from a config.
assert CONCENTRATION_MODELS.create("example_enhancement").scale == 1.0
config = EnhancementConfig(scale=2.0)
assert CONCENTRATION_MODELS.create(config).scale == 2.0

# Make a signal with a known enhancement.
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

# Use the model through the public function.
by_name = signal_to_concentration(signal, t1_map, acquisition, "example_enhancement")
by_config = signal_to_concentration(signal, t1_map, acquisition, config)
assert np.allclose(by_name[0, 0, 0], enhancement)
assert np.allclose(by_config, 2.0 * by_name)

# Use the model in the pipeline.
pipeline = DCEPipeline(
    DCEPipelineConfig(acquisition_params=acquisition, concentration=config)
)
result = pipeline.run(signal, time, t1_map=t1_map)
assert result.config.concentration == config
assert np.allclose(result.concentration, by_config)
```

In a YAML config, the model is the `pipeline.concentration` block:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: dce
pipeline:
  concentration:
    method: example_enhancement
    scale: 2.0
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.concentration.method == "example_enhancement"
assert selected.concentration.scale == 2.0
```

The config validation reads the registry when it runs. Thus the model is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the model. Then call `osipy.cli.config.load_config()`.

## Add a population AIF

A population AIF model is a class that inherits `BaseAIF` and is registered in the `POPULATION_AIFS` registry (`osipy/common/aif/registry.py`).
The built-in models are `parker`, `georgiou`, `fritz_hansen`, `weinmann` and `mcgrath`.

1. Write a class that inherits `BaseAIF`.
   Implement `__call__()`.
   Set the class attributes `name` and `reference`.
   `__call__()` gets the time points in seconds and returns an `ArterialInputFunction`.
   Also implement `get_parameters()`, or keep the parameters in a dataclass and set the class attribute `params_class` to it.
   With `params_class`, `BaseAIF` gives the constructor and `get_parameters()`. See `ParkerAIF` in `osipy/common/aif/population.py`.
2. Give each option as a keyword parameter of the constructor.
   Declare a `MethodConfig` subclass with the same option names and the same defaults.
   If the model has no options, omit `config`. The registry then generates an empty config.
3. Register the class with `@POPULATION_AIFS.register("name", config=YourConfig)`.

The model in this example is a sum of two exponential functions.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.aif import (
    POPULATION_AIFS,
    ArterialInputFunction,
    BaseAIF,
)
from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.types import AIFType
from osipy.pipeline import DCEPipeline, DCEPipelineConfig


class BiexponentialAIFConfig(MethodConfig):
    """Configuration of the example biexponential AIF."""

    method: Literal["example_biexponential"] = "example_biexponential"
    dose: float = Field(default=0.1, gt=0.0, description="mmol/kg, contrast agent dose")


@POPULATION_AIFS.register("example_biexponential", config=BiexponentialAIFConfig)
class BiexponentialAIF(BaseAIF):
    """Sum of a fast and a slow exponential decay."""

    name = "Example biexponential"
    reference = "No literature reference"

    def __init__(self, dose: float = 0.1) -> None:
        self.dose = dose

    def get_parameters(self) -> dict[str, float]:
        return {"dose": self.dose}

    def __call__(self, t: Any) -> ArterialInputFunction:
        xp = get_array_module(t)
        t_min = t / 60.0
        concentration = self.dose * (
            40.0 * xp.exp(-1.5 * t_min) + 50.0 * xp.exp(-0.01 * t_min)
        )
        return ArterialInputFunction(
            time=t,
            concentration=concentration,
            aif_type=AIFType.POPULATION,
            population_model=self.name,
        )


# The model is in the registry.
assert "example_biexponential" in POPULATION_AIFS.names()
time = np.linspace(0.0, 300.0, 60)
by_name = POPULATION_AIFS.create("example_biexponential")(time)
assert np.isclose(by_name.concentration[0], 9.0)

# Make the model from a config. The options go to the constructor.
config = BiexponentialAIFConfig(dose=0.2)
by_config = POPULATION_AIFS.create(config)(time)
assert np.allclose(by_config.concentration, 2.0 * by_name.concentration)

# Use the AIF in the pipeline. An AIF that you pass to run() has precedence
# over the AIF source of the config.
curve = 0.1 * np.cumsum(by_config.concentration) * (time[1] / 60.0)
concentration = np.broadcast_to(curve, (2, 2, 1, 60)).copy()
result = DCEPipeline(DCEPipelineConfig(model="patlak")).run(
    concentration, time, aif=by_config
)
assert result.aif is by_config
assert "Ktrans" in result.fit_result.parameter_maps
```

In a YAML config, the model is the `model` block of the `population` AIF source:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: dce
pipeline:
  aif:
    method: population
    model:
      method: example_biexponential
      dose: 0.2
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.aif.model == BiexponentialAIFConfig(dose=0.2)

# The config of the AIF source accepts the same selection in Python.
from osipy.common.aif import PopulationAIFSourceConfig

source = PopulationAIFSourceConfig(
    model={"method": "example_biexponential", "dose": 0.2}
)
assert source == selected.aif
by_source = DCEPipeline(DCEPipelineConfig(model="patlak", aif=source)).run(
    concentration, time
)
assert np.allclose(by_source.aif.concentration, by_config.concentration)
```

The config validation reads the registry when it runs. Thus the model is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the model. Then call `osipy.cli.config.load_config()`.

## Add an AIF detector

An AIF detector is a class that inherits `BaseAIFDetector` and is registered in the `AIF_DETECTORS` registry (`osipy/common/aif/registry.py`).
The built-in detector is `multi_criteria`.

1. Write a class that inherits `BaseAIFDetector`.
   Implement `detect()`.
   Set the class attributes `name` and `reference`.
   `detect()` gets a `PerfusionDataset` and an optional ROI mask. It returns an `AIFDetectionResult`.
2. Give each option as a keyword parameter of the constructor.
   Declare a `MethodConfig` subclass with the same option names and the same defaults.
3. Register the class with `@AIF_DETECTORS.register("name", config=YourConfig)`.

The detector in this example uses the mean curve of the voxels with the highest peak.

```python
from typing import Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.aif import (
    AIF_DETECTORS,
    AIFDetectionResult,
    ArterialInputFunction,
    BaseAIFDetector,
    detect_aif,
)
from osipy.common.config import MethodConfig
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import AIFError
from osipy.common.types import AIFType, Modality


class PeakDetectorConfig(MethodConfig):
    """Configuration of the example peak detector."""

    method: Literal["example_peak"] = "example_peak"
    n_voxels: int = Field(default=5, gt=0, description="number of voxels in the AIF")


@AIF_DETECTORS.register("example_peak", config=PeakDetectorConfig)
class PeakDetector(BaseAIFDetector):
    """Mean curve of the voxels with the highest peak."""

    name = "example_peak"
    reference = "No literature reference"

    def __init__(self, n_voxels: int = 5) -> None:
        self.n_voxels = n_voxels

    def detect(
        self, dataset: PerfusionDataset, roi_mask: Any = None
    ) -> AIFDetectionResult:
        if dataset.time_points is None:
            msg = "example_peak needs the time points of the dataset"
            raise AIFError(msg)
        data = np.asarray(dataset.data)
        spatial_shape = data.shape[:-1]
        curves = data.reshape(-1, data.shape[-1])
        peaks = curves.max(axis=1)
        if roi_mask is not None:
            peaks = np.where(np.asarray(roi_mask).ravel(), peaks, -np.inf)
        selected = np.argsort(peaks)[::-1][: self.n_voxels]
        voxel_mask = np.zeros(curves.shape[0], dtype=bool)
        voxel_mask[selected] = True
        aif = ArterialInputFunction(
            time=dataset.time_points,
            concentration=curves[selected].mean(axis=0),
            aif_type=AIFType.AUTOMATIC,
            extraction_method="automatic",
        )
        return AIFDetectionResult(
            aif=aif,
            voxel_mask=voxel_mask.reshape(spatial_shape),
            detection_params={"n_voxels": self.n_voxels},
        )


# Make the detector by name and from a config.
assert AIF_DETECTORS.create("example_peak").n_voxels == 5
config = PeakDetectorConfig(n_voxels=2)
assert AIF_DETECTORS.create(config).n_voxels == 2

# Make a dataset with two arterial voxels.
time = np.linspace(0.0, 300.0, 40)
bolus = time * np.exp(-time / 30.0)
data = np.broadcast_to(0.05 * bolus, (4, 4, 2, 40)).copy()
data[0, 0, 0] = bolus
data[0, 1, 0] = 0.8 * bolus
dataset = PerfusionDataset(
    data=data, affine=np.eye(4), modality=Modality.DCE, time_points=time
)

# Use the detector through the public function.
by_name = detect_aif(dataset, detector="example_peak")
by_config = detect_aif(dataset, detector=config)
assert by_name.voxel_mask.sum() == 5
assert by_config.voxel_mask.sum() == 2
assert np.allclose(by_config.aif.concentration, 0.9 * bolus)
```

In a YAML config, the detector is the `detector` block of the `detected` AIF source:

```python
import yaml

from osipy.cli.config import PipelineConfig

text = """
modality: dce
pipeline:
  aif:
    method: detected
    detector:
      method: example_peak
      n_voxels: 2
"""
selected = PipelineConfig(**yaml.safe_load(text)).get_modality_config()
assert selected.aif.detector == PeakDetectorConfig(n_voxels=2)

# The config of the AIF source accepts the same selection in Python.
from osipy.common.aif import DetectedAIFSourceConfig

source = DetectedAIFSourceConfig(detector={"method": "example_peak", "n_voxels": 2})
assert source == selected.aif
```

The config validation reads the registry when it runs. Thus the detector is a valid selection as soon as it is registered.
To validate a config file, import the module that registers the detector. Then call `osipy.cli.config.load_config()`.

The `detected` AIF source of the DCE pipeline calls the detector with the concentration data and the time points of the run.
If the detector finds too few voxels that pass its criteria, it raises `AIFError`.

## AIF sources

An AIF source is the way the pipeline gets its AIF. The `AIF_SOURCES` registry has the sources `population`, `detected` and `provided`.
A new source is a class that inherits `BaseAIFSource`, implements `compute()`, and is registered with `@AIF_SOURCES.register("name", config=YourConfig)`.
An AIF that you pass to `DCEPipeline.run()` has precedence over each source.

## Tests

A new component needs a registry test, a test with known ground truth, and a config test.
The conformance test in `tests/unit/common/test_registry_conformance.py` checks each component of the DCE registries and the AIF registries automatically.
