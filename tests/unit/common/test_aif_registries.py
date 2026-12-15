"""Tests for the three AIF registries: population models, detectors, sources."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from osipy.common.aif import (
    AIF_DETECTORS,
    AIF_SOURCES,
    POPULATION_AIFS,
    ArterialInputFunction,
    BaseAIF,
    BaseAIFDetector,
    BaseAIFSource,
    DetectedAIFSource,
    DetectedAIFSourceConfig,
    GeorgiouAIF,
    MultiCriteriaAIFDetector,
    MultiCriteriaAIFDetectorConfig,
    ParkerAIF,
    PopulationAIFSource,
    PopulationAIFSourceConfig,
    ProvidedAIFSource,
    detect_aif,
)
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import AIFError, DataValidationError
from osipy.common.registry import Registry
from osipy.common.types import AIFType, Modality
from tests.conftest import generate_synthetic_dce_data

POPULATION_NAMES = ["fritz_hansen", "georgiou", "mcgrath", "parker", "weinmann"]

# Non-default value for each option of the multi-criteria detector.
DETECTOR_OPTIONS = {
    "min_peak_enhancement": 5.0,
    "max_fwhm": 30.0,
    "n_candidates": 20,
    "cluster_size": 5,
    "smoothing_sigma": 1.5,
}


@pytest.fixture(scope="module")
def dce_data() -> dict[str, np.ndarray]:
    """Small DCE data set from the shared generator, with time in seconds."""
    data = generate_synthetic_dce_data(shape=(8, 8, 2), n_timepoints=40)
    data["time_s"] = data["time"].astype(np.float64) * 60.0
    return data


class TestPopulationAIFRegistry:
    """Tests for ``POPULATION_AIFS`` and its wrappers."""

    def test_is_a_registry(self) -> None:
        assert isinstance(POPULATION_AIFS, Registry)
        assert POPULATION_AIFS.base is BaseAIF

    def test_list(self) -> None:
        assert POPULATION_AIFS.names() == POPULATION_NAMES
        assert POPULATION_AIFS.names() == POPULATION_NAMES

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown population AIF"):
            POPULATION_AIFS.create("no_such_aif")

    def test_enum_is_not_accepted(self) -> None:
        # Selection by enum is removed. A selection is a name or a config.
        with pytest.raises(TypeError, match="name or a MethodConfig"):
            POPULATION_AIFS.create(AIFType.POPULATION)  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", POPULATION_NAMES)
    def test_generated_config_has_method_discriminator(self, name: str) -> None:
        config_cls = POPULATION_AIFS.config_class(name)
        assert list(config_cls.model_fields) == ["method"]
        assert config_cls().method == name  # type: ignore[attr-defined]

    def test_build_by_config_equals_build_by_name(self, dce_data) -> None:
        time = dce_data["time_s"]
        by_name = POPULATION_AIFS.create("georgiou")(time)
        by_config = POPULATION_AIFS.create(POPULATION_AIFS.to_config("georgiou"))(time)
        np.testing.assert_array_equal(by_name.concentration, by_config.concentration)

    def test_register_aif_rejects_non_aif(self) -> None:
        with pytest.raises(TypeError, match="not a subclass of BaseAIF"):

            @POPULATION_AIFS.register("test_not_an_aif")
            class NotAnAIF:
                pass

    def test_params_argument_is_constructor_only(self) -> None:
        # ``params`` has no config field, thus the generated config has no
        # option for it.
        assert "params" not in POPULATION_AIFS.config_class("parker").model_fields
        assert isinstance(ParkerAIF(params=None), ParkerAIF)


class TestAIFDetectorRegistry:
    """Tests for ``AIF_DETECTORS`` and its wrappers."""

    def test_is_a_registry(self) -> None:
        assert isinstance(AIF_DETECTORS, Registry)
        assert AIF_DETECTORS.base is BaseAIFDetector

    def test_list(self) -> None:
        assert AIF_DETECTORS.names() == ["multi_criteria"]

    def test_unknown_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown AIF detector"):
            AIF_DETECTORS.create("unknown")

    def test_register_rejects_non_detector(self) -> None:
        with pytest.raises(TypeError, match="not a subclass of BaseAIFDetector"):

            @AIF_DETECTORS.register("test_not_a_detector")
            class NotADetector:
                pass


class TestMultiCriteriaDetectorConfig:
    """Tests for the config of the multi-criteria detector."""

    def test_defaults(self) -> None:
        config = MultiCriteriaAIFDetectorConfig()
        assert config.method == "multi_criteria"
        assert config.min_peak_enhancement == 3.0
        assert config.max_fwhm == 15.0
        assert config.n_candidates == 100
        assert config.cluster_size == 3
        assert config.smoothing_sigma == 0.5

    def test_unknown_key_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MultiCriteriaAIFDetectorConfig(no_such_option=1.0)  # type: ignore[call-arg]

    @pytest.mark.parametrize("removed", ["early_arrival_percentile", "use_mask"])
    def test_fields_that_the_algorithm_never_read_are_removed(
        self, removed: str
    ) -> None:
        assert removed not in MultiCriteriaAIFDetectorConfig.model_fields
        with pytest.raises(ValidationError):
            MultiCriteriaAIFDetectorConfig(**{removed: 1})
        with pytest.raises(TypeError):
            MultiCriteriaAIFDetector(**{removed: 1})

    @pytest.mark.parametrize(
        "values",
        [{"min_peak_enhancement": 0.0}, {"max_fwhm": -1.0}, {"cluster_size": 0}],
    )
    def test_out_of_range_is_rejected(self, values: dict) -> None:
        with pytest.raises(ValidationError):
            MultiCriteriaAIFDetectorConfig(**values)

    @pytest.mark.parametrize(("option", "value"), list(DETECTOR_OPTIONS.items()))
    def test_option_reaches_the_detector(self, option: str, value: object) -> None:
        # Each config option reaches the detector instance.
        default = AIF_DETECTORS.create("multi_criteria")
        changed = AIF_DETECTORS.create(
            MultiCriteriaAIFDetectorConfig(**{option: value})
        )
        assert isinstance(changed, MultiCriteriaAIFDetector)
        assert getattr(changed, option) == value
        assert getattr(default, option) != value
        assert changed.get_parameters()[option] == value


class TestDetectAIF:
    """Tests for ``detect_aif``."""

    def _dataset(self, dce_data) -> PerfusionDataset:
        return PerfusionDataset(
            data=dce_data["signal"].astype(np.float64),
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=dce_data["time_s"],
        )

    def test_unknown_detector_raises(self, dce_data) -> None:
        with pytest.raises(DataValidationError, match="Unknown AIF detector"):
            detect_aif(self._dataset(dce_data), detector="no_such_detector")

    def test_wrong_config_type_is_rejected(self, dce_data) -> None:
        with pytest.raises(DataValidationError):
            detect_aif(
                self._dataset(dce_data), detector=AIF_SOURCES.to_config("provided")
            )

    @pytest.mark.parametrize(
        ("detector", "cluster_size"),
        [("multi_criteria", 3), (MultiCriteriaAIFDetectorConfig(cluster_size=2), 2)],
    )
    def test_detection_without_an_artery_raises_aif_error(
        self, dce_data, detector, cluster_size
    ) -> None:
        # The fixture has tissue curves only. The detector runs, by name and
        # by config, and names its ``cluster_size`` in the error.
        with pytest.raises(AIFError, match=f"need {cluster_size}"):
            detect_aif(self._dataset(dce_data), detector=detector)

    def test_detection_finds_the_artery(self) -> None:
        time = np.arange(0.0, 150.0, 1.5)
        artery = ParkerAIF().get_concentration(time)
        data = np.zeros((4, 4, 1, time.size))
        data[1:3, 1:3, 0, :] = artery
        dataset = PerfusionDataset(
            data=data, affine=np.eye(4), modality=Modality.DCE, time_points=time
        )
        result = detect_aif(
            dataset, detector=MultiCriteriaAIFDetectorConfig(smoothing_sigma=0.0)
        )
        assert result.aif.aif_type is AIFType.AUTOMATIC
        assert int(result.voxel_mask.sum()) == 4
        np.testing.assert_allclose(result.aif.concentration, artery)


class TestAIFSourceRegistry:
    """Tests for ``AIF_SOURCES`` and its wrappers."""

    def test_is_a_registry(self) -> None:
        assert isinstance(AIF_SOURCES, Registry)
        assert AIF_SOURCES.base is BaseAIFSource

    def test_list(self) -> None:
        assert AIF_SOURCES.names() == ["detected", "population", "provided"]

    @pytest.mark.parametrize(
        ("name", "cls"),
        [
            ("population", PopulationAIFSource),
            ("detected", DetectedAIFSource),
            ("provided", ProvidedAIFSource),
        ],
    )
    def test_get_returns_component(self, name: str, cls: type) -> None:
        source = AIF_SOURCES.create(name)
        assert isinstance(source, cls)
        assert isinstance(source, BaseAIFSource)
        assert source.name == name
        assert source.reference

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown AIF source"):
            AIF_SOURCES.create("manual")

    def test_register_rejects_non_source(self) -> None:
        with pytest.raises(TypeError, match="not a subclass of BaseAIFSource"):

            @AIF_SOURCES.register("test_not_a_source")
            class NotASource:
                pass


class TestAIFSourceConfigs:
    """Tests for the configs of the AIF sources."""

    def test_population_default_model_is_parker(self) -> None:
        config = PopulationAIFSourceConfig()
        assert config.model == POPULATION_AIFS.to_config("parker")
        assert PopulationAIFSource().model == POPULATION_AIFS.to_config("parker")

    def test_population_model_from_dict(self) -> None:
        config = PopulationAIFSourceConfig.model_validate(
            {"method": "population", "model": {"method": "weinmann"}}
        )
        assert config.model == POPULATION_AIFS.to_config("weinmann")

    def test_population_rejects_unknown_model(self) -> None:
        with pytest.raises(ValidationError):
            PopulationAIFSourceConfig.model_validate({"model": {"method": "nope"}})
        with pytest.raises(DataValidationError, match="Unknown population AIF"):
            PopulationAIFSource(model="nope")

    def test_detected_default_detector(self) -> None:
        config = DetectedAIFSourceConfig()
        assert config.detector == MultiCriteriaAIFDetectorConfig()
        assert DetectedAIFSource().detector == MultiCriteriaAIFDetectorConfig()

    def test_detected_detector_options_from_dict(self) -> None:
        config = DetectedAIFSourceConfig.model_validate(
            {"detector": {"method": "multi_criteria", "cluster_size": 7}}
        )
        source = AIF_SOURCES.create(config)
        assert isinstance(source, DetectedAIFSource)
        assert source.detector == MultiCriteriaAIFDetectorConfig(cluster_size=7)

    def test_provided_has_no_options(self) -> None:
        assert list(AIF_SOURCES.config_class("provided").model_fields) == ["method"]
        with pytest.raises(ValidationError):
            AIF_SOURCES.config_class("provided")(model="parker")  # type: ignore[call-arg]

    def test_cross_method_key_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            PopulationAIFSourceConfig.model_validate(
                {"detector": {"method": "multi_criteria"}}
            )


class TestAIFSourceBehavior:
    """Tests for the AIF that each source returns."""

    def test_population_returns_model_on_time_points(self, dce_data) -> None:
        time = dce_data["time_s"]
        aif = AIF_SOURCES.create("population").get_aif(dce_data["signal"], time)
        assert isinstance(aif, ArterialInputFunction)
        np.testing.assert_array_equal(
            aif.concentration, ParkerAIF()(time).concentration
        )

    def test_population_model_option_changes_aif(self, dce_data) -> None:
        time = dce_data["time_s"]
        default = AIF_SOURCES.create("population").get_aif(dce_data["signal"], time)
        config = PopulationAIFSourceConfig(model=POPULATION_AIFS.to_config("georgiou"))
        changed = AIF_SOURCES.create(config).get_aif(dce_data["signal"], time)
        assert isinstance(default, ArterialInputFunction)
        assert isinstance(changed, ArterialInputFunction)
        np.testing.assert_array_equal(
            changed.concentration, GeorgiouAIF()(time).concentration
        )
        assert not np.array_equal(changed.concentration, default.concentration)

    @pytest.mark.parametrize("name", ["population", "detected", "provided"])
    def test_provided_aif_has_precedence(self, dce_data, name: str) -> None:
        time = dce_data["time_s"]
        own = ArterialInputFunction(
            time=time, concentration=np.ones_like(time), aif_type=AIFType.MEASURED
        )
        aif = AIF_SOURCES.create(name).get_aif(dce_data["signal"], time, provided=own)
        assert aif is own

    def test_provided_array_is_returned_unchanged(self, dce_data) -> None:
        time = dce_data["time_s"]
        own = np.ones_like(time)
        aif = AIF_SOURCES.create("provided").get_aif(
            dce_data["signal"], time, provided=own
        )
        assert aif is own

    def test_provided_without_aif_raises(self, dce_data) -> None:
        with pytest.raises(DataValidationError, match="needs an AIF"):
            AIF_SOURCES.create("provided").get_aif(
                dce_data["signal"], dce_data["time_s"]
            )

    def test_detected_runs_the_detector(self) -> None:
        time = np.arange(0.0, 150.0, 1.5)
        artery = ParkerAIF().get_concentration(time)
        concentration = np.zeros((4, 4, 1, time.size))
        concentration[1:3, 1:3, 0, :] = artery
        source = AIF_SOURCES.create(
            DetectedAIFSourceConfig(
                detector=MultiCriteriaAIFDetectorConfig(smoothing_sigma=0.0)
            )
        )
        aif = source.get_aif(concentration, time)
        assert aif.aif_type is AIFType.AUTOMATIC
        assert int(aif.source_roi.sum()) == 4
        np.testing.assert_allclose(aif.concentration, artery)
        np.testing.assert_array_equal(aif.time, time)


def test_only_the_provided_source_takes_a_provided_aif() -> None:
    """The CLI reads ``data.aif_file`` for a source with ``needs_provided_aif``."""
    from osipy.common.aif import AIF_SOURCES

    flags = {
        name: AIF_SOURCES.component_class(name).needs_provided_aif
        for name in AIF_SOURCES
    }
    assert flags == {"detected": False, "population": False, "provided": True}
