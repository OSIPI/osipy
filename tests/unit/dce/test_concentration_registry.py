"""Tests for the concentration model registry, its configs and recovery."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.common.registry import Registry
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from osipy.dce import (
    CONCENTRATION_MODELS,
    BaseConcentrationModel,
    DCEAcquisitionParams,
    VFAConfig,
    signal_to_concentration,
)
from osipy.dce.concentration import LinearConcentrationModel, SPGRConcentrationModel
from tests.conftest import generate_synthetic_dce_data

TR_MS = 5.0
FLIP_ANGLE_DEG = 15.0
RELAXIVITY = 4.5
BASELINE_FRAMES = 3


def _within_default_tolerance(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Apply the OSIPI tolerance rule of ``validate_against_dro``."""
    tolerance = DEFAULT_TOLERANCES["concentration"]
    absolute = np.abs(estimate - truth)
    relative = absolute / (np.abs(truth) + 1e-10)
    return (absolute <= tolerance["absolute"]) | (relative <= tolerance["relative"])


@pytest.fixture(scope="module")
def truth() -> dict[str, np.ndarray]:
    """Concentration and T1 map of the shared DCE generator.

    The generator gives the tissue concentration curves (in its ``signal``
    key) and a T1 map. The first frames are set to zero, thus the baseline
    signal is the pre-contrast signal.
    """
    data = generate_synthetic_dce_data(shape=(8, 8, 2), n_timepoints=40, noise_level=0)
    concentration = data["signal"].astype(np.float64)
    concentration[..., :BASELINE_FRAMES] = 0.0
    return {
        "concentration": concentration,
        "t1": data["t1_map"].astype(np.float64),
        "mask": data["mask"],
    }


@pytest.fixture(scope="module")
def acquisition() -> DCEAcquisitionParams:
    return DCEAcquisitionParams(
        tr=TR_MS,
        flip_angles=[FLIP_ANGLE_DEG],
        baseline_frames=BASELINE_FRAMES,
        relaxivity=RELAXIVITY,
    )


def _t1_map(t1: np.ndarray) -> ParameterMap:
    return ParameterMap(name="T1", symbol="T1", units="ms", values=t1, affine=np.eye(4))


def _spgr_signal(concentration: np.ndarray, t1_ms: np.ndarray) -> np.ndarray:
    """SPGR signal of a tissue with the given concentration curve."""
    r1 = 1000.0 / t1_ms[..., np.newaxis] + RELAXIVITY * concentration
    e1 = np.exp(-(TR_MS / 1000.0) * r1)
    alpha = np.deg2rad(FLIP_ANGLE_DEG)
    return 1000.0 * np.sin(alpha) * (1.0 - e1) / (1.0 - e1 * np.cos(alpha))


def _linear_signal(concentration: np.ndarray, t1_ms: np.ndarray) -> np.ndarray:
    """Signal of the linear model: enhancement proportional to concentration."""
    r1_pre = 1000.0 / t1_ms[..., np.newaxis]
    return 1000.0 * (1.0 + RELAXIVITY * concentration / r1_pre)


class TestConcentrationRegistry:
    """Tests for ``CONCENTRATION_MODELS`` and its wrappers."""

    def test_is_a_registry(self) -> None:
        assert isinstance(CONCENTRATION_MODELS, Registry)
        assert CONCENTRATION_MODELS.base is BaseConcentrationModel

    def test_list(self) -> None:
        assert CONCENTRATION_MODELS.names() == ["linear", "spgr"]

    @pytest.mark.parametrize(
        ("name", "cls"),
        [("spgr", SPGRConcentrationModel), ("linear", LinearConcentrationModel)],
    )
    def test_get_model(self, name: str, cls: type) -> None:
        model = CONCENTRATION_MODELS.create(name)
        assert isinstance(model, cls)
        assert isinstance(model, BaseConcentrationModel)
        assert model.name == name
        assert model.reference

    def test_unknown_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown concentration model"):
            CONCENTRATION_MODELS.create("unknown")

    def test_register_rejects_non_model(self) -> None:
        with pytest.raises(TypeError, match="not a subclass of BaseConcentrationModel"):

            @CONCENTRATION_MODELS.register("test_not_a_model")
            class NotAModel:
                pass

    @pytest.mark.parametrize(
        "config_cls",
        [
            CONCENTRATION_MODELS.config_class("spgr"),
            CONCENTRATION_MODELS.config_class("linear"),
        ],
    )
    def test_config_has_no_options(self, config_cls) -> None:
        assert list(config_cls.model_fields) == ["method"]
        with pytest.raises(ValidationError):
            config_cls(relaxivity=4.5)
        assert isinstance(
            CONCENTRATION_MODELS.create(config_cls()),
            CONCENTRATION_MODELS.component_class(config_cls().method),
        )


class TestSignalToConcentrationSelection:
    """Tests for the ``method`` argument of ``signal_to_concentration``."""

    def test_unknown_name_raises(self, truth, acquisition) -> None:
        signal = _spgr_signal(truth["concentration"], truth["t1"])
        with pytest.raises(DataValidationError, match="Unknown concentration model"):
            signal_to_concentration(
                signal, _t1_map(truth["t1"]), acquisition, method="no_such_model"
            )

    def test_wrong_config_type_is_rejected(self, truth, acquisition) -> None:
        signal = _spgr_signal(truth["concentration"], truth["t1"])
        with pytest.raises(DataValidationError):
            signal_to_concentration(
                signal, _t1_map(truth["t1"]), acquisition, method=VFAConfig()
            )

    def test_name_equals_config(self, truth, acquisition) -> None:
        signal = _spgr_signal(truth["concentration"], truth["t1"])
        t1_map = _t1_map(truth["t1"])
        by_default = signal_to_concentration(signal, t1_map, acquisition)
        by_name = signal_to_concentration(signal, t1_map, acquisition, method="spgr")
        by_config = signal_to_concentration(
            signal, t1_map, acquisition, method=CONCENTRATION_MODELS.to_config("spgr")
        )
        np.testing.assert_array_equal(by_default, by_name)
        np.testing.assert_array_equal(by_name, by_config)

    def test_method_changes_output(self, truth, acquisition) -> None:
        signal = _spgr_signal(truth["concentration"], truth["t1"])
        t1_map = _t1_map(truth["t1"])
        spgr = signal_to_concentration(signal, t1_map, acquisition, method="spgr")
        linear = signal_to_concentration(
            signal, t1_map, acquisition, method=CONCENTRATION_MODELS.to_config("linear")
        )
        assert not np.array_equal(spgr, linear)


class TestConcentrationRecovery:
    """Each model recovers the concentration from a signal of its own model."""

    @pytest.mark.parametrize(
        ("config", "make_signal"),
        [
            (CONCENTRATION_MODELS.to_config("spgr"), _spgr_signal),
            (CONCENTRATION_MODELS.to_config("linear"), _linear_signal),
        ],
        ids=["spgr", "linear"],
    )
    def test_recovers_concentration(
        self, truth, acquisition, config, make_signal
    ) -> None:
        signal = make_signal(truth["concentration"], truth["t1"])
        estimate = signal_to_concentration(
            signal, _t1_map(truth["t1"]), acquisition, method=config
        )
        assert estimate.shape == signal.shape
        mask = truth["mask"]
        # The curves are far above the absolute tolerance (0.01 mM).
        assert truth["concentration"][mask].max() > 0.1
        within = _within_default_tolerance(estimate[mask], truth["concentration"][mask])
        assert within.all()

    def test_recovers_with_assumed_t1(self, truth) -> None:
        t1 = np.full(truth["t1"].shape, 1000.0)
        signal = _spgr_signal(truth["concentration"], t1)
        acquisition = DCEAcquisitionParams(
            tr=TR_MS,
            flip_angles=[FLIP_ANGLE_DEG],
            baseline_frames=BASELINE_FRAMES,
            relaxivity=RELAXIVITY,
            t1_assumed=1000.0,
        )
        estimate = signal_to_concentration(signal, None, acquisition, method="spgr")
        mask = truth["mask"]
        within = _within_default_tolerance(estimate[mask], truth["concentration"][mask])
        assert within.all()
