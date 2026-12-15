"""Tests for ``DCEPipelineConfig`` and the options that reach ``DCEPipeline``.

Each selection field accepts a registry name or a config. A value that is
not the default must change the result, unless it is a known limitation that
the value has no effect today.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from osipy.common.aif import (
    AIF_SOURCES,
    POPULATION_AIFS,
    ArterialInputFunction,
    DetectedAIFSourceConfig,
    MultiCriteriaAIFDetectorConfig,
    ParkerAIF,
    PopulationAIFSourceConfig,
)
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import AIFError, DataValidationError
from osipy.common.fitting import FITTERS, BayesianFitterConfig, LMFitterConfig
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import AIFType, ASLAcquisitionParams, Modality
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from osipy.dce import (
    CONCENTRATION_MODELS,
    DCE_MODELS,
    T1_METHODS,
    DCEAcquisitionParams,
    LookLockerConfig,
    VFAConfig,
)
from osipy.dce.models.tofts import ToftsModel
from osipy.pipeline import DCEPipeline, DCEPipelineConfig, run_analysis
from tests.conftest import generate_synthetic_dce_data

pytestmark = pytest.mark.integration

TR_MS = 5.0
FLIP_ANGLE_DEG = 15.0
RELAXIVITY = 4.5
VFA_FLIP_ANGLES = [2.0, 5.0, 10.0, 15.0, 20.0]
LL_TI_MS = np.linspace(50.0, 3000.0, 16)

SELECTION_FIELDS = {
    "t1_mapping": T1_METHODS,
    "concentration": CONCENTRATION_MODELS,
    "aif": AIF_SOURCES,
    "model": DCE_MODELS,
    "fitter": FITTERS,
}
DEFAULT_NAMES = {
    "t1_mapping": "vfa",
    "concentration": "spgr",
    "aif": "population",
    "model": "extended_tofts",
    "fitter": "lm",
}


def _within_default_tolerance(
    estimate: np.ndarray, truth: np.ndarray, parameter: str
) -> np.ndarray:
    """Apply the OSIPI tolerance rule of ``validate_against_dro``."""
    tolerance = DEFAULT_TOLERANCES[parameter]
    absolute = np.abs(estimate - truth)
    relative = absolute / (np.abs(truth) + 1e-10)
    return (absolute <= tolerance["absolute"]) | (relative <= tolerance["relative"])


def _spgr(r1: np.ndarray, flip_deg: float | np.ndarray) -> np.ndarray:
    """SPGR signal for R1 in 1/s, with TR = ``TR_MS``."""
    alpha = np.deg2rad(flip_deg)
    e1 = np.exp(-(TR_MS / 1000.0) * r1)
    return 1000.0 * np.sin(alpha) * (1.0 - e1) / (1.0 - e1 * np.cos(alpha))


@pytest.fixture(scope="module")
def dce() -> dict[str, np.ndarray]:
    """DCE data from the shared generator, as signal with T1 mapping data.

    The generator gives concentration curves, a T1 map and the truth maps.
    The curves start at zero in the first frame. The SPGR signal, the VFA
    stack and the Look-Locker stack are made from the signal equations.
    """
    data = generate_synthetic_dce_data(shape=(8, 8, 2), n_timepoints=40)
    concentration = data["signal"].astype(np.float64)
    concentration[..., 0] = 0.0
    t1 = data["t1_map"].astype(np.float64)
    r1_pre = 1000.0 / t1
    signal = _spgr(r1_pre[..., np.newaxis] + RELAXIVITY * concentration, FLIP_ANGLE_DEG)
    vfa = _spgr(r1_pre[..., np.newaxis], np.asarray(VFA_FLIP_ANGLES))
    look_locker = 100.0 - 200.0 * np.exp(-LL_TI_MS / t1[..., np.newaxis])
    return {
        "signal": signal,
        "concentration": concentration,
        "time": data["time"].astype(np.float64) * 60.0,
        "aif": data["aif"].astype(np.float64),
        "mask": data["mask"],
        "t1": t1,
        "vfa": vfa,
        "look_locker": look_locker,
        "Ktrans": data["ktrans"].astype(np.float64),
        "ve": data["ve"].astype(np.float64),
        "vp": data["vp"].astype(np.float64),
    }


def _acquisition(**kwargs: object) -> DCEAcquisitionParams:
    return DCEAcquisitionParams(
        tr=TR_MS,
        flip_angles=[FLIP_ANGLE_DEG],
        baseline_frames=1,
        relaxivity=RELAXIVITY,
        **kwargs,  # type: ignore[arg-type]
    )


def _run(dce: dict[str, np.ndarray], t1: str = "vfa", **config: object):
    """Run the pipeline on the signal, with the fixture AIF unless ``aif`` is set."""
    run_kwargs: dict[str, object] = {}
    if "run_aif" in config:
        run_kwargs["aif"] = config.pop("run_aif")
    cfg = DCEPipelineConfig(acquisition_params=_acquisition(), **config)  # type: ignore[arg-type]
    if t1 == "vfa":
        run_kwargs.update(
            t1_data=dce["vfa"], flip_angles=np.asarray(VFA_FLIP_ANGLES), tr=TR_MS
        )
    elif t1 == "look_locker":
        run_kwargs["t1_data"] = PerfusionDataset(
            data=dce["look_locker"],
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=LL_TI_MS / 1000.0,
        )
    elif t1 == "map":
        run_kwargs["t1_map"] = ParameterMap(
            name="T1", symbol="T1", units="ms", values=dce["t1"], affine=np.eye(4)
        )
    return DCEPipeline(cfg).run(
        dce["signal"],
        dce["time"],
        mask=dce["mask"],
        **run_kwargs,  # type: ignore[arg-type]
    )


def _measured_aif(dce: dict[str, np.ndarray]) -> ArterialInputFunction:
    return ArterialInputFunction(
        time=dce["time"], concentration=dce["aif"], aif_type=AIFType.MEASURED
    )


class TestDCEPipelineConfigValidation:
    """Tests for the fields of ``DCEPipelineConfig``."""

    def test_fields(self) -> None:
        assert [f.name for f in fields(DCEPipelineConfig)] == [
            "acquisition_params",
            "t1_mapping",
            "concentration",
            "aif",
            "model",
            "fitter",
            "fit_delay",
            "bounds_override",
            "initial_guess",
        ]

    def test_defaults_resolve_to_config_instances(self) -> None:
        config = DCEPipelineConfig()
        for field, registry in SELECTION_FIELDS.items():
            assert getattr(config, field) == registry.to_config(DEFAULT_NAMES[field])
        # The default acquisition is set in __post_init__, as in the
        # DSC and ASL pipeline configs.
        assert config.acquisition_params == DCEAcquisitionParams()
        assert config.fit_delay is False
        assert config.bounds_override is None
        assert config.initial_guess is None

    def test_default_aif_is_parker(self) -> None:
        config = DCEPipelineConfig()
        assert config.aif == PopulationAIFSourceConfig(
            model=POPULATION_AIFS.to_config("parker")
        )

    @pytest.mark.parametrize(
        ("field", "name"),
        [
            ("t1_mapping", "look_locker"),
            ("concentration", "linear"),
            ("aif", "detected"),
            ("aif", "provided"),
            ("model", "2cum"),
            ("fitter", "bayesian"),
        ],
    )
    def test_names_resolve_to_config_instances(self, field: str, name: str) -> None:
        config = DCEPipelineConfig(**{field: name})
        assert getattr(config, field) == SELECTION_FIELDS[field].to_config(name)

    @pytest.mark.parametrize("field", list(SELECTION_FIELDS))
    def test_unknown_name_raises(self, field: str) -> None:
        with pytest.raises(DataValidationError, match="Unknown"):
            DCEPipelineConfig(**{field: "no_such_name"})

    @pytest.mark.parametrize(
        "name", ["detect", "manual", "parker", "fritz-hansen"], ids=str
    )
    def test_removed_aif_names_are_unknown(self, name: str) -> None:
        with pytest.raises(DataValidationError, match="Unknown AIF source"):
            DCEPipelineConfig(aif=name)

    @pytest.mark.parametrize(
        ("field", "wrong"),
        [
            ("t1_mapping", CONCENTRATION_MODELS.to_config("spgr")),
            ("concentration", VFAConfig()),
            ("aif", LMFitterConfig()),
            ("aif", MultiCriteriaAIFDetectorConfig()),
            ("model", LMFitterConfig()),
            ("fitter", VFAConfig()),
        ],
    )
    def test_wrong_config_type_raises(self, field: str, wrong: object) -> None:
        with pytest.raises(DataValidationError):
            DCEPipelineConfig(**{field: wrong})

    @pytest.mark.parametrize("field", list(SELECTION_FIELDS))
    def test_mapping_is_rejected(self, field: str) -> None:
        with pytest.raises(TypeError, match="name or a MethodConfig"):
            DCEPipelineConfig(**{field: {"method": DEFAULT_NAMES[field]}})

    def test_fitter_none_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="name or a MethodConfig"):
            DCEPipelineConfig(fitter=None)  # type: ignore[arg-type]

    def test_wrong_acquisition_class_raises(self) -> None:
        with pytest.raises(DataValidationError, match="DCEAcquisitionParams"):
            DCEPipelineConfig(acquisition_params=ASLAcquisitionParams())  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "removed",
        [
            {"t1_mapping_method": "vfa"},
            {"vfa_fit_method": "nonlinear"},
            {"concentration_method": "spgr"},
            {"aif_source": "population"},
            {"population_aif": "parker"},
            {"aif_detection_method": "multi_criteria"},
            {"initial_guess_override": {"Ktrans": 0.1}},
            {"max_iterations": 50},
            {"tolerance": 1e-4},
            {"r2_threshold": 0.8},
            {"save_intermediate": True},
            {"output_dir": None},
        ],
        ids=lambda removed: next(iter(removed)),
    )
    def test_removed_flat_fields_are_rejected(self, removed: dict) -> None:
        with pytest.raises(TypeError):
            DCEPipelineConfig(**removed)


class TestDCEPipelineRecovery:
    """The default pipeline recovers the truth of the shared generator."""

    def test_recovers_parameters_with_fixture_aif(self, dce) -> None:
        result = _run(dce, run_aif=_measured_aif(dce))
        mask = dce["mask"]
        for parameter in ("Ktrans", "ve", "vp"):
            estimate = result.fit_result.parameter_maps[parameter].values[mask]
            within = _within_default_tolerance(
                estimate, dce[parameter][mask], parameter
            )
            assert within.all(), parameter
        assert result.t1_map is not None
        np.testing.assert_allclose(result.t1_map.values, dce["t1"], rtol=1e-6)
        assert result.config.model == DCE_MODELS.to_config("extended_tofts")

    def test_names_equal_default_configs(self, dce) -> None:
        by_default = _run(dce)
        by_name = _run(dce, **DEFAULT_NAMES)
        by_config = _run(
            dce,
            **{
                field: registry.to_config(DEFAULT_NAMES[field])
                for field, registry in SELECTION_FIELDS.items()
            },
        )
        for other in (by_name, by_config):
            for name, pmap in by_default.fit_result.parameter_maps.items():
                np.testing.assert_array_equal(
                    other.fit_result.parameter_maps[name].values, pmap.values
                )


class TestDCEPipelineOptions:
    """A value that is not the default changes the pipeline result."""

    @staticmethod
    def _ktrans(result) -> np.ndarray:
        return result.fit_result.parameter_maps["Ktrans"].values

    @pytest.mark.parametrize(
        "config",
        [
            {"model": "tofts"},
            {"model": DCE_MODELS.to_config("patlak")},
            {"concentration": CONCENTRATION_MODELS.to_config("linear")},
            {
                "aif": PopulationAIFSourceConfig(
                    model=POPULATION_AIFS.to_config("georgiou")
                )
            },
            {"fitter": "bayesian"},
            {"fitter": LMFitterConfig(max_iterations=2)},
            {"fitter": LMFitterConfig(tolerance=0.1)},
            {"fitter": BayesianFitterConfig(n_samples=3)},
            {"fit_delay": True},
            {"bounds_override": {"Ktrans": (0.0, 0.05)}},
        ],
        ids=[
            "model.name",
            "model.config",
            "concentration",
            "aif.model",
            "fitter.name",
            "fitter.max_iterations",
            "fitter.tolerance",
            "fitter.n_samples",
            "fit_delay",
            "bounds_override",
        ],
    )
    def test_field_changes_ktrans(self, dce, config: dict) -> None:
        default = _run(dce)
        changed = _run(dce, **config)
        assert not np.array_equal(self._ktrans(default), self._ktrans(changed))

    def test_initial_guess_changes_a_short_fit(self, dce) -> None:
        fitter = LMFitterConfig(max_iterations=1)
        default = _run(dce, fitter=fitter)
        changed = _run(
            dce, fitter=fitter, initial_guess={"Ktrans": 0.4, "ve": 0.5, "vp": 0.08}
        )
        assert not np.array_equal(self._ktrans(default), self._ktrans(changed))

    def test_initial_guess_with_unknown_name_raises(self, dce) -> None:
        with pytest.raises(DataValidationError, match="initial_guess names"):
            _run(dce, model="tofts", initial_guess={"vp": 0.02})

    def test_initial_guess_names_are_checked_when_the_config_is_built(self) -> None:
        # A wrong name fails at construction, before any data is processed.
        with pytest.raises(DataValidationError, match=r"initial_guess names.*Ktran"):
            DCEPipelineConfig(initial_guess={"Ktran": 0.1})
        with pytest.raises(DataValidationError, match=r"initial_guess names.*vp"):
            DCEPipelineConfig(model="tofts", initial_guess={"vp": 0.02})
        with pytest.raises(DataValidationError, match=r"initial_guess names.*delay"):
            DCEPipelineConfig(model="tofts", initial_guess={"delay": 1.0})
        config = DCEPipelineConfig(
            model="tofts", fit_delay=True, initial_guess={"Ktrans": 0.1, "delay": 1.0}
        )
        assert config.initial_guess == {"Ktrans": 0.1, "delay": 1.0}
        assert DCEPipelineConfig(initial_guess={}).initial_guess == {}

    def test_fitter_r2_threshold_has_no_effect(self, dce) -> None:
        # Known limitation: the fitters do not apply ``r2_threshold`` to the
        # quality mask, thus the maps and the quality mask do not change.
        default = _run(dce)
        changed = _run(dce, fitter=LMFitterConfig(r2_threshold=1.0))
        np.testing.assert_array_equal(self._ktrans(default), self._ktrans(changed))
        np.testing.assert_array_equal(
            default.fit_result.quality_mask, changed.fit_result.quality_mask
        )

    def test_vfa_fit_method_changes_t1_map(self, dce) -> None:
        linear = _run(dce, t1_mapping=VFAConfig(fit_method="linear"))
        nonlinear = _run(dce, t1_mapping=VFAConfig(fit_method="nonlinear"))
        assert linear.t1_map is not None
        assert nonlinear.t1_map is not None
        assert not np.array_equal(linear.t1_map.values, nonlinear.t1_map.values)

    def test_vfa_nested_fitter_changes_t1_map(self, dce) -> None:
        default = _run(dce, t1_mapping=VFAConfig(fit_method="nonlinear"))
        changed = _run(
            dce,
            t1_mapping=VFAConfig(
                fit_method="nonlinear", fitter=LMFitterConfig(max_iterations=1)
            ),
        )
        assert default.t1_map is not None
        assert changed.t1_map is not None
        assert not np.array_equal(default.t1_map.values, changed.t1_map.values)

    def test_look_locker_from_dataset(self, dce) -> None:
        result = _run(dce, t1="look_locker", t1_mapping="look_locker")
        assert result.t1_map is not None
        np.testing.assert_allclose(result.t1_map.values, dce["t1"], rtol=1e-3)

    def test_look_locker_nested_fitter_changes_t1_map(self, dce) -> None:
        default = _run(dce, t1="look_locker", t1_mapping="look_locker")
        changed = _run(
            dce,
            t1="look_locker",
            t1_mapping=LookLockerConfig(
                fitter=LMFitterConfig(max_iterations=1, tolerance=1e-8)
            ),
        )
        assert default.t1_map is not None
        assert changed.t1_map is not None
        assert not np.array_equal(
            default.t1_map.values, changed.t1_map.values, equal_nan=True
        )

    def test_look_locker_from_array_raises(self, dce) -> None:
        # Look-Locker reads the inversion times from the dataset. An array
        # has none, thus the pipeline asks for a PerfusionDataset.
        cfg = DCEPipelineConfig(
            acquisition_params=_acquisition(), t1_mapping="look_locker"
        )
        with pytest.raises(DataValidationError, match="PerfusionDataset with"):
            DCEPipeline(cfg).run(dce["signal"], dce["time"], t1_data=dce["look_locker"])

    def test_vfa_without_flip_angles_raises(self, dce) -> None:
        cfg = DCEPipelineConfig(acquisition_params=_acquisition())
        with pytest.raises(DataValidationError, match="flip_angles and tr"):
            DCEPipeline(cfg).run(dce["signal"], dce["time"], t1_data=dce["vfa"])


class TestDCEPipelineAIFSources:
    """Tests for the AIF source selection of the pipeline."""

    def test_population_source_result_holds_the_model_aif(self, dce) -> None:
        result = _run(dce, t1="map")
        expected = POPULATION_AIFS.create("parker")(dce["time"])
        np.testing.assert_array_equal(
            result.aif.concentration,
            expected.concentration,  # type: ignore[attr-defined]
        )

    @pytest.mark.parametrize("source", ["population", "detected", "provided"])
    def test_passed_aif_has_precedence(self, dce, source: str) -> None:
        own = _measured_aif(dce)
        result = _run(dce, t1="map", aif=source, run_aif=own)
        assert result.aif is own

    def test_provided_source_equals_passed_aif_with_default_source(self, dce) -> None:
        own = _measured_aif(dce)
        provided = _run(
            dce, t1="map", aif=AIF_SOURCES.to_config("provided"), run_aif=own
        )
        default = _run(dce, t1="map", run_aif=own)
        np.testing.assert_array_equal(
            provided.fit_result.parameter_maps["Ktrans"].values,
            default.fit_result.parameter_maps["Ktrans"].values,
        )

    def test_provided_source_without_aif_raises(self, dce) -> None:
        with pytest.raises(DataValidationError, match="needs an AIF"):
            _run(dce, t1="map", aif="provided")

    def test_detected_source_runs_end_to_end(self) -> None:
        """The detected source finds the artery of a phantom, and a detector
        option changes the AIF and the fit."""
        time = np.arange(0.0, 150.0, 1.5)
        artery = ParkerAIF().get_concentration(time)
        tissue = ToftsModel().predict(time, artery, {"Ktrans": 0.2, "ve": 0.3})
        concentration = np.tile(tissue, (6, 6, 2, 1))
        concentration[1:3, 1:3, 0, :] = artery
        mask = np.ones((6, 6, 2), dtype=bool)

        def run(**options: float):
            config = DCEPipelineConfig(
                model="tofts",
                aif=DetectedAIFSourceConfig(
                    detector=MultiCriteriaAIFDetectorConfig(**options)
                ),
            )
            return DCEPipeline(config).run(concentration, time, mask=mask)

        exact = run(smoothing_sigma=0.0)
        assert exact.aif.aif_type is AIFType.AUTOMATIC
        assert exact.aif.extraction_method == "Multi-criteria AIF"
        expected_roi = np.zeros((6, 6, 2), dtype=bool)
        expected_roi[1:3, 1:3, 0] = True
        np.testing.assert_array_equal(exact.aif.source_roi, expected_roi)
        np.testing.assert_allclose(exact.aif.concentration, artery)
        ktrans = exact.fit_result.parameter_maps["Ktrans"].values
        np.testing.assert_allclose(ktrans[4, 4, 1], 0.2, rtol=1e-3)

        smooth = run(smoothing_sigma=3.0)
        assert not np.allclose(smooth.aif.concentration, artery, atol=0.5)
        assert not np.allclose(
            smooth.fit_result.parameter_maps["Ktrans"].values[4, 4, 1],
            ktrans[4, 4, 1],
            rtol=1e-3,
        )

    def test_detected_source_without_an_artery_raises_aif_error(self, dce) -> None:
        # The shared phantom has tissue curves only. The detector runs and
        # reports that no voxel passes its criteria.
        config = DetectedAIFSourceConfig(
            detector=MultiCriteriaAIFDetectorConfig(cluster_size=2)
        )
        with pytest.raises(AIFError, match="need 2"):
            _run(dce, t1="map", aif=config)

    def test_aif_array_gives_a_measured_aif(self, dce) -> None:
        result = _run(dce, t1="map", run_aif=dce["aif"])
        assert result.aif.aif_type is AIFType.MEASURED
        np.testing.assert_array_equal(result.aif.concentration, dce["aif"])
        np.testing.assert_array_equal(result.aif.time, dce["time"])


class TestRunAnalysisDCE:
    """``run_analysis`` accepts the fields of ``DCEPipelineConfig``."""

    def test_default_equals_pipeline(self, dce) -> None:
        expected = DCEPipeline(DCEPipelineConfig()).run(
            dce["concentration"], dce["time"], mask=dce["mask"]
        )
        result = run_analysis(
            dce["concentration"], "dce", time=dce["time"], mask=dce["mask"]
        )
        np.testing.assert_array_equal(
            result.parameter_maps["Ktrans"].values,
            expected.fit_result.parameter_maps["Ktrans"].values,
        )

    def test_selections_reach_the_pipeline(self, dce) -> None:
        config = {
            "model": "tofts",
            "fitter": LMFitterConfig(max_iterations=3),
            "aif": PopulationAIFSourceConfig(
                model=POPULATION_AIFS.to_config("georgiou")
            ),
            "fit_delay": True,
            "bounds_override": {"Ktrans": (0.0, 1.0)},
            "initial_guess": {"Ktrans": 0.3},
        }
        expected = DCEPipeline(DCEPipelineConfig(**config)).run(  # type: ignore[arg-type]
            dce["concentration"], dce["time"], mask=dce["mask"]
        )
        result = run_analysis(
            dce["concentration"], "dce", time=dce["time"], mask=dce["mask"], **config
        )
        assert set(result.parameter_maps) == {"Ktrans", "ve", "delay"}
        for name, pmap in expected.fit_result.parameter_maps.items():
            np.testing.assert_array_equal(
                result.parameter_maps[name].values, pmap.values
            )

    def test_signal_selections_reach_the_pipeline(self, dce) -> None:
        result = run_analysis(
            dce["signal"],
            "dce",
            time=dce["time"],
            mask=dce["mask"],
            acquisition_params=_acquisition(),
            t1_mapping=VFAConfig(fit_method="nonlinear"),
            concentration="linear",
            t1_data=dce["vfa"],
            flip_angles=np.asarray(VFA_FLIP_ANGLES),
            tr=TR_MS,
        )
        expected = _run(
            dce,
            t1_mapping=VFAConfig(fit_method="nonlinear"),
            concentration="linear",
        )
        np.testing.assert_array_equal(
            result.parameter_maps["Ktrans"].values,
            expected.fit_result.parameter_maps["Ktrans"].values,
        )

    def test_aif_data_goes_to_the_run_method(self, dce) -> None:
        own = _measured_aif(dce)
        result = run_analysis(
            dce["concentration"], "dce", time=dce["time"], mask=dce["mask"], aif=own
        )
        expected = DCEPipeline(DCEPipelineConfig()).run(
            dce["concentration"], dce["time"], mask=dce["mask"], aif=own
        )
        np.testing.assert_array_equal(
            result.parameter_maps["Ktrans"].values,
            expected.fit_result.parameter_maps["Ktrans"].values,
        )

    def test_unknown_selection_raises(self, dce) -> None:
        with pytest.raises(DataValidationError, match="Unknown DCE model"):
            run_analysis(dce["concentration"], "dce", time=dce["time"], model="nope")
