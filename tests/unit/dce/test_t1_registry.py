"""Tests for the T1 mapping method registry, its configs and their options."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import BayesianFitterConfig, LMFitterConfig
from osipy.common.registry import Registry
from osipy.common.types import DCEAcquisitionParams, Modality
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from osipy.dce import (
    CONCENTRATION_MODELS,
    T1_METHODS,
    BaseT1Method,
    LookLockerConfig,
    T1MappingResult,
    VFAConfig,
    compute_t1_map,
)
from osipy.dce.t1_mapping import LookLockerT1Mapping, VFAT1Mapping
from tests.conftest import generate_synthetic_dce_data

FLIP_ANGLES = [2.0, 5.0, 10.0, 15.0, 20.0]
TR_MS = 5.0
TI_MS = np.linspace(50.0, 3000.0, 20)


@pytest.fixture(scope="module")
def t1_truth() -> np.ndarray:
    """T1 map (ms) of the shared DCE generator, shape (8, 8, 2)."""
    data = generate_synthetic_dce_data(shape=(8, 8, 2), n_timepoints=10)
    return data["t1_map"].astype(np.float64)


def _r1_within_default_tolerance(t1_estimate: np.ndarray, t1_truth: np.ndarray) -> bool:
    """Apply the OSIPI tolerance rule of ``validate_against_dro`` to R1 (1/s)."""
    tolerance = DEFAULT_TOLERANCES["R1"]
    r1_estimate = 1000.0 / t1_estimate
    r1_truth = 1000.0 / t1_truth
    absolute = np.abs(r1_estimate - r1_truth)
    relative = absolute / (np.abs(r1_truth) + 1e-10)
    within = (absolute <= tolerance["absolute"]) | (relative <= tolerance["relative"])
    return bool(np.all(within))


def _vfa_dataset(t1: np.ndarray, noise: float = 0.0) -> PerfusionDataset:
    """Make a VFA dataset from the SPGR signal equation."""
    angles = np.deg2rad(np.asarray(FLIP_ANGLES))
    e1 = np.exp(-TR_MS / t1)[..., np.newaxis]
    signal = 1000.0 * np.sin(angles) * (1.0 - e1) / (1.0 - e1 * np.cos(angles))
    if noise > 0.0:
        rng = np.random.default_rng(7)
        signal = signal + rng.normal(0.0, noise, signal.shape)
    return PerfusionDataset(
        data=signal,
        affine=np.eye(4),
        modality=Modality.DCE,
        time_points=np.arange(len(FLIP_ANGLES), dtype=np.float64),
        acquisition_params=DCEAcquisitionParams(tr=TR_MS, flip_angles=FLIP_ANGLES),
    )


def _look_locker_dataset(t1: np.ndarray, noise: float = 0.0) -> PerfusionDataset:
    """Make a Look-Locker dataset: S = A - B exp(-TI / T1*), with B = 2 A.

    With B / A = 2 the true T1 equals T1*.
    """
    a = 100.0
    signal = a - 2.0 * a * np.exp(-TI_MS / t1[..., np.newaxis])
    if noise > 0.0:
        rng = np.random.default_rng(7)
        signal = signal + rng.normal(0.0, noise, signal.shape)
    return PerfusionDataset(
        data=signal,
        affine=np.eye(4),
        modality=Modality.DCE,
        time_points=TI_MS / 1000.0,
    )


class TestT1Registry:
    """Tests for ``T1_METHODS`` and its wrappers."""

    def test_is_a_registry(self) -> None:
        assert isinstance(T1_METHODS, Registry)
        assert T1_METHODS.base is BaseT1Method

    def test_list(self) -> None:
        assert T1_METHODS.names() == ["look_locker", "vfa"]

    @pytest.mark.parametrize(
        ("name", "cls"), [("vfa", VFAT1Mapping), ("look_locker", LookLockerT1Mapping)]
    )
    def test_get_method(self, name: str, cls: type) -> None:
        method = T1_METHODS.create(name)
        assert isinstance(method, cls)
        assert isinstance(method, BaseT1Method)
        assert method.name == name
        assert method.reference

    def test_unknown_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown T1 mapping method"):
            T1_METHODS.create("unknown")

    def test_compute_t1_map_unknown_raises(self, t1_truth) -> None:
        with pytest.raises(DataValidationError, match="Unknown T1 mapping method"):
            compute_t1_map(_vfa_dataset(t1_truth), method="unknown")

    def test_compute_t1_map_rejects_wrong_config_type(self, t1_truth) -> None:
        with pytest.raises(DataValidationError):
            compute_t1_map(
                _vfa_dataset(t1_truth), method=CONCENTRATION_MODELS.to_config("spgr")
            )

    def test_register_rejects_non_method(self) -> None:
        with pytest.raises(TypeError, match="not a subclass of BaseT1Method"):

            @T1_METHODS.register("test_not_a_method")
            class NotAMethod:
                pass

    def test_declared_capability(self) -> None:
        assert T1_METHODS.component_class("vfa").needs_flip_angles is True
        assert T1_METHODS.component_class("look_locker").needs_flip_angles is False
        assert T1_METHODS.component_class("vfa").accepts_inversion_times is False
        assert T1_METHODS.component_class("look_locker").accepts_inversion_times is True


class TestT1Configs:
    """Tests for the config models of the T1 mapping methods."""

    def test_vfa_defaults(self) -> None:
        config = VFAConfig()
        assert config.method == "vfa"
        assert config.fit_method == "linear"
        # The default fitter equals the settings that the VFA code used
        # before the fitter became an option.
        assert config.fitter == LMFitterConfig(
            max_iterations=100, tolerance=1e-6, r2_threshold=0.5
        )

    def test_look_locker_defaults(self) -> None:
        config = LookLockerConfig()
        assert config.method == "look_locker"
        # The default fitter equals the settings that the Look-Locker code
        # used before the fitter became an option.
        assert config.fitter == LMFitterConfig(
            max_iterations=100, tolerance=1e-8, r2_threshold=0.5
        )

    def test_vfa_from_dict(self) -> None:
        config = VFAConfig.model_validate(
            {
                "method": "vfa",
                "fit_method": "nonlinear",
                "fitter": {"method": "lm", "max_iterations": 20},
            }
        )
        method = T1_METHODS.create(config)
        assert isinstance(method, VFAT1Mapping)
        assert method.fit_method == "nonlinear"
        assert method.fitter == LMFitterConfig(max_iterations=20)

    def test_look_locker_from_dict(self) -> None:
        config = LookLockerConfig.model_validate(
            {"fitter": {"method": "bayesian", "n_samples": 30}}
        )
        method = T1_METHODS.create(config)
        assert isinstance(method, LookLockerT1Mapping)
        assert method.fitter == BayesianFitterConfig(n_samples=30)

    def test_look_locker_partial_fitter_block_keeps_tolerance(self) -> None:
        """A partial ``fitter`` block keeps the Look-Locker tolerance (1e-8)."""
        from osipy.cli.config import DCEPipelineYAML

        block = {
            "method": "look_locker",
            "fitter": {"method": "lm", "max_iterations": 200},
        }
        expected = LMFitterConfig(max_iterations=200, tolerance=1e-8)
        assert DCEPipelineYAML(t1_mapping=block).t1_mapping.fitter == expected
        assert LookLockerConfig.model_validate(block).fitter == expected
        without_method = LookLockerConfig(fitter={"max_iterations": 200})
        assert without_method.fitter == expected

    def test_look_locker_fitter_name_keeps_tolerance(self) -> None:
        """The fitter name ``"lm"`` selects the Look-Locker default fitter."""
        assert LookLockerT1Mapping(fitter="lm").fitter.tolerance == 1e-8
        assert LookLockerT1Mapping(fitter="lm").fitter == LookLockerConfig().fitter
        assert LookLockerConfig(fitter="lm").fitter.tolerance == 1e-8
        method = T1_METHODS.create(LookLockerConfig(fitter={"method": "lm"}))
        assert method.fitter.tolerance == 1e-8

    def test_look_locker_explicit_tolerance_wins(self) -> None:
        block = {"fitter": {"method": "lm", "tolerance": 1e-4}}
        assert LookLockerConfig.model_validate(block).fitter == LMFitterConfig(
            tolerance=1e-4
        )
        explicit = LMFitterConfig()
        assert LookLockerT1Mapping(fitter=explicit).fitter.tolerance == 1e-6
        assert LookLockerConfig(fitter=explicit).fitter.tolerance == 1e-6

    def test_look_locker_other_fitter_has_its_own_defaults(self) -> None:
        config = LookLockerConfig(fitter={"method": "bayesian"})
        assert config.fitter == BayesianFitterConfig()
        assert LookLockerT1Mapping(fitter="bayesian").fitter == BayesianFitterConfig()

    def test_vfa_fitter_name_gives_default_fitter(self) -> None:
        assert VFAT1Mapping(fitter="lm").fitter == LMFitterConfig()
        assert VFAConfig(fitter={"max_iterations": 20}).fitter == LMFitterConfig(
            max_iterations=20
        )

    def test_unknown_fit_method_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            VFAConfig(fit_method="bogus")  # type: ignore[arg-type]
        with pytest.raises(DataValidationError, match="Unknown VFA method"):
            VFAT1Mapping(fit_method="bogus")

    def test_unknown_key_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            VFAConfig(ti_times=[1.0])  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            LookLockerConfig(fit_method="linear")  # type: ignore[call-arg]

    def test_unknown_fitter_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            VFAConfig.model_validate({"fitter": {"method": "no_such_fitter"}})
        with pytest.raises(DataValidationError, match="Unknown fitter"):
            LookLockerT1Mapping(fitter="no_such_fitter")


class TestT1Recovery:
    """Each method recovers a known T1 map through the registry."""

    @pytest.mark.parametrize("fit_method", ["linear", "nonlinear"])
    def test_vfa_recovers_t1(self, t1_truth, fit_method: str) -> None:
        result = compute_t1_map(
            _vfa_dataset(t1_truth), method=VFAConfig(fit_method=fit_method)
        )
        assert isinstance(result, T1MappingResult)
        assert result.quality_mask is not None
        assert result.quality_mask.all()
        assert _r1_within_default_tolerance(result.t1_map.values, t1_truth)
        assert result.t1_map.units == "ms"

    def test_vfa_by_name_equals_default_config(self, t1_truth) -> None:
        dataset = _vfa_dataset(t1_truth)
        by_name = compute_t1_map(dataset, method="vfa")
        by_config = compute_t1_map(dataset, method=VFAConfig())
        np.testing.assert_array_equal(by_name.t1_map.values, by_config.t1_map.values)

    def test_vfa_array_convention_equals_dataset(self, t1_truth) -> None:
        dataset = _vfa_dataset(t1_truth)
        from_dataset = compute_t1_map(dataset, method="vfa")
        from_arrays = compute_t1_map(
            signal=dataset.data, flip_angles=FLIP_ANGLES, tr=TR_MS, method="vfa"
        )
        np.testing.assert_array_equal(
            from_arrays.t1_map.values, from_dataset.t1_map.values
        )

    def test_array_convention_needs_all_arrays(self, t1_truth) -> None:
        with pytest.raises(DataValidationError, match="Either dataset or"):
            compute_t1_map(signal=_vfa_dataset(t1_truth).data, method="vfa")

    def test_vfa_mask_has_no_effect(self, t1_truth) -> None:
        # Known limitation: the ``mask`` of the array convention becomes the
        # quality mask of the temporary dataset, and the VFA method does not
        # read it. The result with a mask equals the result without a mask.
        dataset = _vfa_dataset(t1_truth)
        mask = np.zeros(t1_truth.shape, dtype=bool)
        mask[2:6, 2:6, :] = True
        kwargs = {"signal": dataset.data, "flip_angles": FLIP_ANGLES, "tr": TR_MS}
        with_mask = compute_t1_map(method="vfa", mask=mask, **kwargs)
        without_mask = compute_t1_map(method="vfa", **kwargs)
        np.testing.assert_array_equal(
            with_mask.t1_map.values, without_mask.t1_map.values
        )
        np.testing.assert_array_equal(with_mask.quality_mask, without_mask.quality_mask)

    def test_look_locker_recovers_t1(self, t1_truth) -> None:
        result = compute_t1_map(_look_locker_dataset(t1_truth), method="look_locker")
        assert result.quality_mask is not None
        assert result.quality_mask.all()
        assert result.m0_map is None
        assert _r1_within_default_tolerance(result.t1_map.values, t1_truth)

    def test_look_locker_ti_times_argument(self, t1_truth) -> None:
        dataset = _look_locker_dataset(t1_truth)
        from_dataset = compute_t1_map(dataset, method="look_locker")
        from_argument = compute_t1_map(dataset, method="look_locker", ti_times=TI_MS)
        np.testing.assert_allclose(
            from_argument.t1_map.values, from_dataset.t1_map.values, rtol=1e-6
        )

    def test_vfa_does_not_accept_ti_times(self, t1_truth) -> None:
        with pytest.raises(
            DataValidationError, match="'vfa' does not accept inversion times"
        ):
            compute_t1_map(_vfa_dataset(t1_truth), method="vfa", ti_times=TI_MS)

    def test_selection_that_is_not_a_name_or_config_raises(self, t1_truth) -> None:
        with pytest.raises(TypeError, match="name or a MethodConfig"):
            compute_t1_map(_vfa_dataset(t1_truth), method=None)  # type: ignore[arg-type]


class TestT1OptionsChangeOutput:
    """An option that is changed through the config changes the T1 map."""

    def test_vfa_fit_method_changes_output(self, t1_truth) -> None:
        dataset = _vfa_dataset(t1_truth, noise=2.0)
        linear = compute_t1_map(dataset, method=VFAConfig(fit_method="linear"))
        nonlinear = compute_t1_map(dataset, method=VFAConfig(fit_method="nonlinear"))
        assert not np.array_equal(linear.t1_map.values, nonlinear.t1_map.values)

    @pytest.mark.parametrize(
        "fitter",
        [
            LMFitterConfig(max_iterations=1),
            LMFitterConfig(tolerance=0.5),
            BayesianFitterConfig(),
        ],
        ids=["max_iterations", "tolerance", "method"],
    )
    def test_vfa_nested_fitter_changes_nonlinear_output(self, t1_truth, fitter) -> None:
        dataset = _vfa_dataset(t1_truth, noise=2.0)
        default = compute_t1_map(dataset, method=VFAConfig(fit_method="nonlinear"))
        changed = compute_t1_map(
            dataset, method=VFAConfig(fit_method="nonlinear", fitter=fitter)
        )
        assert not np.array_equal(default.t1_map.values, changed.t1_map.values)

    def test_vfa_fitter_has_no_effect_on_linear_fit(self, t1_truth) -> None:
        # The linear fit is a closed-form regression. It does not use the
        # fitter.
        dataset = _vfa_dataset(t1_truth, noise=2.0)
        default = compute_t1_map(dataset, method=VFAConfig())
        changed = compute_t1_map(
            dataset, method=VFAConfig(fitter=LMFitterConfig(max_iterations=1))
        )
        np.testing.assert_array_equal(default.t1_map.values, changed.t1_map.values)

    @pytest.mark.parametrize(
        "fitter",
        [
            LMFitterConfig(max_iterations=1, tolerance=1e-8),
            LMFitterConfig(tolerance=0.5),
            BayesianFitterConfig(),
        ],
        ids=["max_iterations", "tolerance", "method"],
    )
    def test_look_locker_nested_fitter_changes_output(self, t1_truth, fitter) -> None:
        dataset = _look_locker_dataset(t1_truth, noise=1.0)
        default = compute_t1_map(dataset, method="look_locker")
        changed = compute_t1_map(dataset, method=LookLockerConfig(fitter=fitter))
        assert not np.array_equal(
            default.t1_map.values, changed.t1_map.values, equal_nan=True
        )

    @pytest.mark.parametrize(
        ("config_cls", "make_dataset", "options"),
        [
            (VFAConfig, _vfa_dataset, {"fit_method": "nonlinear"}),
            (LookLockerConfig, _look_locker_dataset, {}),
        ],
        ids=["vfa", "look_locker"],
    )
    def test_fitter_r2_threshold_has_no_effect(
        self, t1_truth, config_cls, make_dataset, options
    ) -> None:
        # Known limitation: the fitters do not apply ``r2_threshold`` to the
        # quality mask, thus the T1 map and the quality mask do not change.
        dataset = make_dataset(t1_truth, noise=2.0)
        base_fitter = config_cls().fitter
        default = compute_t1_map(dataset, method=config_cls(**options))
        changed = compute_t1_map(
            dataset,
            method=config_cls(
                fitter=base_fitter.model_copy(update={"r2_threshold": 1.0}), **options
            ),
        )
        np.testing.assert_array_equal(default.t1_map.values, changed.t1_map.values)
        np.testing.assert_array_equal(default.quality_mask, changed.quality_mask)
