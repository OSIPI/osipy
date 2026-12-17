"""Unit tests for the DSC deconvolution methods and their registry."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from pydantic import ValidationError

from osipy.common.backend.config import GPUConfig, get_backend, set_backend
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.registry import Registry
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from osipy.dsc import compute_perfusion_maps
from osipy.dsc.deconvolution import (
    DECONVOLUTION_METHODS,
    BaseDeconvolver,
    BoundDSCModel,
    CSVDConfig,
    CSVDFitter,
    DeconvolutionResult,
    OSVDConfig,
    OSVDFitter,
    SSVDConfig,
    SSVDFitter,
    TikhonovConfig,
    TikhonovFitter,
)

ALL_METHODS = ["cSVD", "oSVD", "sSVD", "tikhonov"]


def generate_synthetic_dsc_data(
    n_timepoints: int = 60,
    tr: float = 1.5,
    cbf: float = 60.0,
    mtt: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic DSC concentration data.

    Parameters
    ----------
    n_timepoints : int
        Number of time points.
    tr : float
        Temporal resolution in seconds.
    cbf : float
        True CBF value.
    mtt : float
        True MTT value.

    Returns
    -------
    concentration : ndarray
        Tissue concentration curve.
    aif : ndarray
        Arterial input function.
    time : ndarray
        Time points.
    """
    time = np.arange(n_timepoints) * tr

    # Generate gamma-variate AIF
    alpha = 3.0
    beta = 1.5
    aif = np.zeros(n_timepoints)
    t_shifted = time - 5  # Bolus arrival at t=5s
    mask = t_shifted > 0
    aif[mask] = (t_shifted[mask] ** alpha) * np.exp(-t_shifted[mask] / beta)
    aif = aif / np.max(aif) * 10  # Scale to typical values

    # Generate exponential residue function
    # R(t) = CBF * exp(-t/MTT)
    residue = cbf * np.exp(-time / mtt)

    # Convolve to get tissue concentration
    # C(t) = AIF ⊗ R(t)
    concentration = np.convolve(aif, residue, mode="full")[:n_timepoints] * tr

    return concentration, aif, time


class TestDeconvolverRegistry:
    """Tests for the ``DECONVOLUTION_METHODS`` registry."""

    def test_registry_holds_the_four_methods(self) -> None:
        assert isinstance(DECONVOLUTION_METHODS, Registry)
        assert DECONVOLUTION_METHODS.base is BaseDeconvolver
        assert DECONVOLUTION_METHODS.names() == ALL_METHODS

    @pytest.mark.parametrize(
        ("name", "cls"),
        [
            ("sSVD", SSVDFitter),
            ("cSVD", CSVDFitter),
            ("oSVD", OSVDFitter),
            ("tikhonov", TikhonovFitter),
        ],
    )
    def test_get_deconvolver_returns_the_class(self, name: str, cls: type) -> None:
        deconvolver = DECONVOLUTION_METHODS.create(name)
        assert type(deconvolver) is cls
        assert isinstance(deconvolver, BaseDeconvolver)
        assert deconvolver.name
        assert deconvolver.reference

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown deconvolution method"):
            DECONVOLUTION_METHODS.create("no_such_method")

    def test_the_shared_fitters_are_not_deconvolvers(self) -> None:
        """``lm`` is a fitter for parametric models, not a deconvolver."""
        with pytest.raises(DataValidationError, match="Unknown deconvolution method"):
            DECONVOLUTION_METHODS.create("lm")

    def test_matrix_type_is_declared_on_the_class(self) -> None:
        """The convolution matrix comes from the class, not from its name."""
        _, aif, time = generate_synthetic_dsc_data()
        assert SSVDFitter.matrix_type == "toeplitz"
        for name in ("cSVD", "oSVD", "tikhonov"):
            assert (
                DECONVOLUTION_METHODS.component_class(name).matrix_type == "circulant"
            )

        toeplitz = SSVDFitter().bind(aif, time)
        expected = BoundDSCModel(toeplitz._model, aif, time, matrix_type="toeplitz")
        np.testing.assert_array_equal(toeplitz._S, expected._S)

    def test_register_a_new_method(self) -> None:
        """A method registered at run time is selectable by name and config."""

        class _HalfConfig(MethodConfig):
            method: Literal["test_half_threshold"] = "test_half_threshold"
            scale: float = 0.5

        try:

            @DECONVOLUTION_METHODS.register("test_half_threshold", config=_HalfConfig)
            class _HalfThreshold(CSVDFitter):
                def __init__(self, scale: float = 0.5) -> None:
                    super().__init__(threshold=0.2 * scale)

            built = DECONVOLUTION_METHODS.create(_HalfConfig(scale=0.25))
            assert isinstance(built, _HalfThreshold)
            assert built.threshold == pytest.approx(0.05)

            concentration, aif, time = generate_synthetic_dsc_data()
            maps = compute_perfusion_maps(
                concentration.reshape(1, 1, 1, -1),
                aif,
                time,
                deconvolution="test_half_threshold",
            )
            assert maps.cbf.values[0, 0, 0] > 0
        finally:
            DECONVOLUTION_METHODS._classes.pop("test_half_threshold", None)
            DECONVOLUTION_METHODS._configs.pop("test_half_threshold", None)


class TestDeconvolverConfigs:
    """Each config validates and builds the method with its options applied."""

    @pytest.mark.parametrize(
        ("config", "cls", "options"),
        [
            (SSVDConfig(threshold=0.1), SSVDFitter, {"threshold": 0.1}),
            (CSVDConfig(threshold=0.15), CSVDFitter, {"threshold": 0.15}),
            (
                OSVDConfig(oscillation_index=0.1, default_threshold=0.05),
                OSVDFitter,
                {"oscillation_index": 0.1, "default_threshold": 0.05},
            ),
            (TikhonovConfig(lambda_=0.5), TikhonovFitter, {"lambda_": 0.5}),
        ],
    )
    def test_build_applies_the_options(
        self, config: MethodConfig, cls: type, options: dict[str, float]
    ) -> None:
        deconvolver = DECONVOLUTION_METHODS.create(config)
        assert type(deconvolver) is cls
        for key, value in options.items():
            assert getattr(deconvolver, key) == value

    def test_config_classes_come_from_the_registry(self) -> None:
        assert DECONVOLUTION_METHODS.config_class("sSVD") is SSVDConfig
        assert DECONVOLUTION_METHODS.config_class("cSVD") is CSVDConfig
        assert DECONVOLUTION_METHODS.config_class("oSVD") is OSVDConfig
        assert DECONVOLUTION_METHODS.config_class("tikhonov") is TikhonovConfig
        assert list(OSVDConfig.model_fields) == [
            "method",
            "oscillation_index",
            "default_threshold",
        ]

    @pytest.mark.parametrize(
        ("config_cls", "kwargs"),
        [
            (SSVDConfig, {"threshold": 0.0}),
            (SSVDConfig, {"threshold": 1.0}),
            (CSVDConfig, {"threshold": -0.1}),
            (OSVDConfig, {"oscillation_index": 0.0}),
            (OSVDConfig, {"default_threshold": 1.5}),
            (TikhonovConfig, {"lambda_": 0.0}),
            (TikhonovConfig, {"lambda_": float("inf")}),
            (TikhonovConfig, {"lambda_": float("nan")}),
            (OSVDConfig, {"oscillation_index": float("inf")}),
            (OSVDConfig, {"oscillation_index": float("nan")}),
            (OSVDConfig, {"default_threshold": float("nan")}),
            (SSVDConfig, {"threshold": float("nan")}),
            (CSVDConfig, {"threshold": float("nan")}),
            (SSVDConfig, {"treshold": 0.1}),
        ],
    )
    def test_config_rejects_bad_values(
        self, config_cls: type[MethodConfig], kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            config_cls(**kwargs)

    @pytest.mark.parametrize(
        ("name", "kwargs"),
        [
            ("sSVD", {"threshold": 0.0}),
            ("cSVD", {"threshold": 1.0}),
            ("oSVD", {"oscillation_index": -1.0}),
            ("oSVD", {"default_threshold": float("nan")}),
            ("tikhonov", {"lambda_": 0.0}),
            ("tikhonov", {"lambda_": float("inf")}),
            ("oSVD", {"oscillation_index": float("inf")}),
            ("sSVD", {"threshold": float("nan")}),
            ("tikhonov", {"lambda_": "0.1"}),
        ],
    )
    def test_constructor_rejects_bad_values(
        self, name: str, kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(DataValidationError):
            DECONVOLUTION_METHODS.component_class(name)(**kwargs)


class TestDeconvolve:
    """Tests for ``BaseDeconvolver.deconvolve``, which keeps the residue."""

    @pytest.mark.parametrize("name", ALL_METHODS)
    def test_result_shapes(self, name: str) -> None:
        concentration, aif, time = generate_synthetic_dsc_data()
        conc_2d = concentration.reshape(1, 1, -1)

        result = DECONVOLUTION_METHODS.create(name).deconvolve(conc_2d, aif, time)

        assert isinstance(result, DeconvolutionResult)
        assert result.residue_function.shape == conc_2d.shape
        assert result.cbf.shape == (1, 1)
        assert result.mtt.shape == (1, 1)
        assert result.delay.shape == (1, 1)
        assert np.all(result.residue_function >= 0)

    @pytest.mark.parametrize(
        "name",
        [
            "cSVD",
            "oSVD",
            "sSVD",
            pytest.param(
                "tikhonov",
                marks=pytest.mark.xfail(
                    reason=(
                        "The fixed lambda_ 0.1 has no published source; on the "
                        "2N circulant matrix it under-regularizes and CBF is "
                        "86.5 for a true 60. A published choice of lambda "
                        "(L-curve, #178) is needed."
                    ),
                    strict=True,
                ),
            ),
        ],
    )
    def test_cbf_recovery(self, name: str) -> None:
        """The peak of the residue function recovers the true CBF.

        The data are noise-free and come from an exponential residue
        function scaled by CBF. The tolerance is the OSIPI CodeCollection
        value for CBF.
        """
        true_cbf = 60.0
        concentration, aif, time = generate_synthetic_dsc_data(cbf=true_cbf, mtt=4.0)

        result = DECONVOLUTION_METHODS.create(name).deconvolve(
            concentration.reshape(1, 1, -1), aif, time
        )

        tolerance = DEFAULT_TOLERANCES["CBF"]
        error = abs(float(result.cbf[0, 0]) - true_cbf)
        assert (
            error <= tolerance["absolute"] or error / true_cbf <= tolerance["relative"]
        )

    @pytest.mark.parametrize("name", ALL_METHODS)
    def test_mask_limits_the_voxels(self, name: str) -> None:
        concentration, aif, time = generate_synthetic_dsc_data()
        conc_3d = np.broadcast_to(concentration, (4, 4, len(concentration))).copy()

        mask = np.zeros((4, 4), dtype=bool)
        mask[1:3, 1:3] = True

        result = DECONVOLUTION_METHODS.create(name).deconvolve(
            conc_3d, aif, time, mask=mask
        )

        assert result.cbf.shape == (4, 4)
        assert result.cbf[0, 0] == 0
        assert np.all(result.residue_function[0, 0] == 0)
        assert result.cbf[1, 1] > 0

    @pytest.mark.parametrize("name", ALL_METHODS)
    def test_empty_mask_gives_zeros(self, name: str) -> None:
        concentration, aif, time = generate_synthetic_dsc_data()
        conc_3d = np.broadcast_to(concentration, (2, 2, len(concentration))).copy()

        result = DECONVOLUTION_METHODS.create(name).deconvolve(
            conc_3d, aif, time, mask=np.zeros((2, 2), dtype=bool)
        )

        assert np.all(result.cbf == 0)
        assert np.all(result.residue_function == 0)

    def test_threshold_used(self) -> None:
        concentration, aif, time = generate_synthetic_dsc_data()
        conc_2d = concentration.reshape(1, 1, -1)

        ssvd = DECONVOLUTION_METHODS.create(SSVDConfig(threshold=0.1)).deconvolve(
            conc_2d, aif, time
        )
        csvd = DECONVOLUTION_METHODS.create(CSVDConfig(threshold=0.15)).deconvolve(
            conc_2d, aif, time
        )
        osvd = DECONVOLUTION_METHODS.create("oSVD").deconvolve(conc_2d, aif, time)
        tikhonov = DECONVOLUTION_METHODS.create("tikhonov").deconvolve(
            conc_2d, aif, time
        )

        assert ssvd.threshold_used == 0.1
        assert csvd.threshold_used == 0.15
        assert osvd.threshold_used is not None
        assert 0.01 <= osvd.threshold_used <= 0.5
        assert tikhonov.threshold_used is None

    @pytest.mark.parametrize("name", ALL_METHODS)
    def test_deconvolve_agrees_with_fit_image(self, name: str) -> None:
        """The two entry points of a deconvolver give the same parameters."""
        rng = np.random.default_rng(0)
        concentration, aif, time = generate_synthetic_dsc_data()
        data = concentration * rng.uniform(0.5, 1.5, size=(3, 2, 2, 1))

        deconvolver = DECONVOLUTION_METHODS.create(name)
        result = deconvolver.deconvolve(data, aif, time)
        # ``fit_image`` selects the device from the backend config. Use the
        # CPU so that the two entry points have the same precision.
        original = get_backend()
        set_backend(GPUConfig(force_cpu=True))
        try:
            maps = deconvolver.fit_image(deconvolver.bind(aif, time), data)
        finally:
            set_backend(original)

        np.testing.assert_allclose(maps["CBF"].values, result.cbf, rtol=1e-12)
        np.testing.assert_allclose(maps["MTT"].values, result.mtt, rtol=1e-12)
        np.testing.assert_allclose(maps["delay"].values, result.delay, rtol=1e-12)


class TestComputePerfusionMaps:
    """``compute_perfusion_maps`` selects the method through the registry."""

    def test_name_and_default_config_agree(self) -> None:
        concentration, aif, time = generate_synthetic_dsc_data()
        data = concentration.reshape(1, 1, 1, -1)

        by_name = compute_perfusion_maps(data, aif, time, deconvolution="sSVD")
        by_config = compute_perfusion_maps(data, aif, time, deconvolution=SSVDConfig())

        np.testing.assert_array_equal(by_name.cbf.values, by_config.cbf.values)

    def test_option_changes_the_result(self) -> None:
        concentration, aif, time = generate_synthetic_dsc_data()
        data = concentration.reshape(1, 1, 1, -1)

        default = compute_perfusion_maps(data, aif, time, deconvolution="sSVD")
        tuned = compute_perfusion_maps(
            data, aif, time, deconvolution=SSVDConfig(threshold=0.05)
        )

        assert tuned.cbf.values[0, 0, 0] != default.cbf.values[0, 0, 0]

    def test_unknown_method_raises(self) -> None:
        concentration, aif, time = generate_synthetic_dsc_data()
        with pytest.raises(DataValidationError, match="Unknown deconvolution method"):
            compute_perfusion_maps(
                concentration.reshape(1, 1, 1, -1),
                aif,
                time,
                deconvolution="no_such_method",
            )

    def test_config_of_another_registry_raises(self) -> None:
        from osipy.common.fitting import LMFitterConfig

        concentration, aif, time = generate_synthetic_dsc_data()
        with pytest.raises(DataValidationError):
            compute_perfusion_maps(
                concentration.reshape(1, 1, 1, -1),
                aif,
                time,
                deconvolution=LMFitterConfig(),
            )
