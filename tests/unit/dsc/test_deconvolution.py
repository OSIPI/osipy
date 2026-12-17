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
        n = concentration.shape[-1]
        length = n if name == "sSVD" else 2 * n
        assert result.residue_function.shape == (1, 1, length)
        assert result.cbf.shape == (1, 1)
        assert result.mtt.shape == (1, 1)
        assert result.delay.shape == (1, 1)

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


class TestWu2003:
    """Each departure from Wu et al. 2003 that this module corrects.

    References
    ----------
    .. [1] Wu O et al. MRM 2003;50(1):164-174. doi:10.1002/mrm.10522
    .. [2] Ostergaard L et al. MRM 1996;36(5):715-725.
       doi:10.1002/mrm.1910360510
    """

    def test_matrix_averages_three_aif_samples(self) -> None:
        """Ostergaard 1996 Eq. 14 and Wu 2003 Eq. 5."""
        from osipy.dsc.deconvolution.svd import _build_toeplitz_matrix_xp

        aif = np.array([0.0, 2.0, 5.0, 3.0, 1.0])
        a = _build_toeplitz_matrix_xp(aif, 5, np)
        padded = np.concatenate([[0.0], aif, [0.0]])
        for i in range(5):
            for j in range(5):
                k = i - j
                expected = (
                    (padded[k] + 4 * padded[k + 1] + padded[k + 2]) / 6
                    if k >= 0
                    else 0.0
                )
                assert a[i, j] == pytest.approx(expected)

    def test_circulant_matrix_is_2n_and_wraps_around(self) -> None:
        """The block-circulant matrix D of Wu 2003, with L = 2N."""
        from osipy.dsc.deconvolution.svd import (
            _build_circulant_matrix_xp,
            _build_toeplitz_matrix_xp,
        )

        aif = np.array([0.0, 2.0, 5.0, 3.0, 1.0])
        d = _build_circulant_matrix_xp(aif, 5, np)
        assert d.shape == (10, 10)
        np.testing.assert_array_equal(d[:5, :5], _build_toeplitz_matrix_xp(aif, 5, np))
        for i in range(10):
            np.testing.assert_array_equal(d[i], np.roll(d[0], i))

    def test_oscillation_index_uses_second_differences(self) -> None:
        """Wu 2003 Eq. 6: O = 1/(L f_max) sum |f(k) - 2 f(k-1) + f(k-2)|."""
        from osipy.dsc.deconvolution.svd import _compute_oscillation_index_batch

        f = np.array([[4.0, 2.0, 1.0, 3.0, 0.0, 0.0]])
        second = abs(1 - 4 + 4) + abs(3 - 2 + 2) + abs(0 - 6 + 1) + abs(0 - 0 + 3)
        expected = second / (6 * 4.0)
        np.testing.assert_allclose(_compute_oscillation_index_batch(f, np), [expected])

    def test_linear_residue_has_zero_oscillation(self) -> None:
        """A first-difference index would be nonzero for this curve."""
        from osipy.dsc.deconvolution.svd import _compute_oscillation_index_batch

        f = np.array([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0]])
        np.testing.assert_allclose(_compute_oscillation_index_batch(f, np), [0.0])

    # The AIF arrives at sample 4 of 80, so a shift of -3 to +12 samples
    # keeps the whole tissue curve inside the window.
    SHIFTS = (-3, 3, 6, 12)

    @pytest.mark.parametrize("shift", SHIFTS)
    def test_csvd_cbf_does_not_depend_on_arrival_time(self, shift: int) -> None:
        """CBF is the maximum of the full L-point solution (Wu 2003).

        With a fixed threshold, the circulant solution of a shifted curve is
        the shifted solution, so CBF is the same to rounding.
        """
        conc, aif, time = generate_synthetic_dsc_data(n_timepoints=80)
        method = DECONVOLUTION_METHODS.create("cSVD")
        ref = method.deconvolve(conc.reshape(1, 1, -1), aif, time)
        out = method.deconvolve(np.roll(conc, shift).reshape(1, 1, -1), aif, time)
        assert float(out.cbf[0, 0]) == pytest.approx(float(ref.cbf[0, 0]), rel=1e-9)

    @pytest.mark.parametrize("shift", SHIFTS)
    def test_osvd_cbf_does_not_depend_on_arrival_time(self, shift: int) -> None:
        """A shift moves the oSVD threshold by one grid step at most.

        The oscillation index (Wu 2003, Eq. 6) is not circular, so a shift
        can move the chosen threshold by one step of the search grid. The
        CBF then stays within the OSIPI CBF tolerance.
        """
        conc, aif, time = generate_synthetic_dsc_data(n_timepoints=80)
        method = DECONVOLUTION_METHODS.create("oSVD")
        ref = method.deconvolve(conc.reshape(1, 1, -1), aif, time)
        out = method.deconvolve(np.roll(conc, shift).reshape(1, 1, -1), aif, time)
        assert ref.threshold_used is not None
        assert out.threshold_used is not None
        grid_step = (0.95 - 0.01) / 39
        assert abs(out.threshold_used - ref.threshold_used) <= grid_step + 1e-12
        tolerance = DEFAULT_TOLERANCES["CBF"]
        error = abs(float(out.cbf[0, 0]) - float(ref.cbf[0, 0]))
        assert (
            error <= tolerance["absolute"]
            or error / float(ref.cbf[0, 0]) <= (tolerance["relative"])
        )

    def test_ssvd_cbf_depends_on_arrival_time(self) -> None:
        """sSVD has no delay correction: an early curve gives another CBF."""
        conc, aif, time = generate_synthetic_dsc_data(n_timepoints=80)
        method = DECONVOLUTION_METHODS.create("sSVD")
        ref = float(method.deconvolve(conc.reshape(1, 1, -1), aif, time).cbf[0, 0])
        out = float(
            method.deconvolve(np.roll(conc, -3).reshape(1, 1, -1), aif, time).cbf[0, 0]
        )
        assert abs(out - ref) / ref > 0.1

    @pytest.mark.parametrize("shift", SHIFTS)
    def test_circulant_delay_is_signed(self, shift: int) -> None:
        """Delay is -(L - m) TR for a peak at m >= L/2 (Wu 2003, Methods)."""
        conc, aif, time = generate_synthetic_dsc_data(n_timepoints=80)
        tr = time[1] - time[0]
        method = DECONVOLUTION_METHODS.create("cSVD")
        ref = method.deconvolve(conc.reshape(1, 1, -1), aif, time)
        out = method.deconvolve(np.roll(conc, shift).reshape(1, 1, -1), aif, time)
        assert float(out.delay[0, 0] - ref.delay[0, 0]) == pytest.approx(shift * tr)

    @pytest.mark.parametrize("name", ["sSVD", "cSVD"])
    def test_mtt_does_not_grow_with_the_acquisition_length(self, name: str) -> None:
        """MTT from the unclipped residue does not depend on the length.

        With MTT from the area of the residue clipped at 0, a longer series
        adds the positive part of the noise tail: the median MTT of this
        data then grows by 16% from 60 to 160 time points. With the negative
        values kept, the noise tail cancels. The limit 3% is a margin over
        the change of 1% or less that the unclipped area gives.
        """
        rng = np.random.default_rng(170)
        conc, aif, time = generate_synthetic_dsc_data(n_timepoints=160)
        noisy = conc[None, :] + rng.normal(0, 0.02 * conc.max(), (16, 160))
        method = DECONVOLUTION_METHODS.create(name)
        mtt = [
            float(
                np.median(
                    method.deconvolve(
                        noisy[:, :n].reshape(4, 4, n), aif[:n], time[:n]
                    ).mtt
                )
            )
            for n in (60, 160)
        ]
        assert mtt[1] == pytest.approx(mtt[0], rel=0.03)

    @pytest.mark.parametrize("name", ["sSVD", "cSVD"])
    def test_mtt_is_the_area_of_the_residue_over_its_maximum(self, name: str) -> None:
        """MTT is the area under the full residue divided by its maximum.

        For sSVD the truncation changes the area, thus this value differs
        from CBV / CBF.
        """
        conc, aif, time = generate_synthetic_dsc_data()
        out = DECONVOLUTION_METHODS.create(name).deconvolve(
            conc.reshape(1, 1, -1), aif, time
        )
        residue = out.residue_function[0, 0]
        dt = time[1] - time[0]
        expected = residue.sum() * dt / residue.max()
        assert float(out.mtt[0, 0]) == pytest.approx(expected, rel=1e-10)

    def test_negative_area_gives_negative_mtt_outside_the_quality_mask(
        self,
    ) -> None:
        """A negative area under the residue gives a negative MTT.

        The value is not clipped. ``compute_perfusion_maps`` excludes the
        voxel from the quality mask.
        """
        conc, aif, time = generate_synthetic_dsc_data()
        curves = np.stack([conc, -conc]).reshape(2, 1, 1, -1)
        out = DECONVOLUTION_METHODS.create("sSVD").deconvolve(curves, aif, time)
        assert float(out.cbf[1, 0, 0]) > 0
        assert float(out.mtt[1, 0, 0]) < 0

        maps = compute_perfusion_maps(curves, aif, time, deconvolution="sSVD")
        assert maps.mtt.values[1, 0, 0] < 0
        np.testing.assert_array_equal(maps.quality_mask[:, 0, 0], [True, False])

    @pytest.mark.parametrize("shift", [-6, 0, 6])
    def test_residue_function_is_the_unclipped_full_solution(self, shift: int) -> None:
        """The returned residue holds the CBF peak and its negative values.

        For a curve that arrives before the AIF (negative shift), the peak
        is in the last half of the circulant solution.
        """
        conc, aif, time = generate_synthetic_dsc_data(n_timepoints=80)
        rng = np.random.default_rng(3)
        noisy = np.roll(conc, shift) + rng.normal(0, 0.02 * conc.max(), 80)
        out = DECONVOLUTION_METHODS.create("cSVD").deconvolve(
            noisy.reshape(1, 1, -1), aif, time
        )
        residue = out.residue_function[0, 0]
        assert residue.shape == (160,)
        assert residue.max() == pytest.approx(float(out.cbf[0, 0]), rel=1e-12)
        assert residue.min() < 0

    def test_negative_area_gives_negative_cbv_outside_the_quality_mask(
        self,
    ) -> None:
        """CBV keeps its sign; the quality mask excludes CBV <= 0."""
        conc, aif, time = generate_synthetic_dsc_data()
        curves = np.stack([conc, -conc]).reshape(2, 1, 1, -1)
        maps = compute_perfusion_maps(curves, aif, time, deconvolution="cSVD")
        assert maps.cbv.values[1, 0, 0] < 0
        assert not maps.quality_mask[1, 0, 0]

    @pytest.mark.parametrize("name", ["sSVD", "cSVD"])
    def test_r2_of_a_noise_free_curve_is_close_to_one(self, name: str) -> None:
        """R2 compares the data with the forward model of the solution.

        The forward model uses the unclipped solution and applies the
        sampling interval one time, thus a noise-free curve fits closely.
        """
        conc, aif, time = generate_synthetic_dsc_data()
        method = DECONVOLUTION_METHODS.create(name)
        model = method.bind(aif, time)
        _, r2, _ = method.fit_batch(model, conc[:, None])
        assert float(r2[0]) > 0.99

    def test_osvd_stops_at_the_first_threshold_below_the_target(self) -> None:
        """Raise P_SVD until the index falls below the target (Wu 2003).

        The selected threshold is the first one of the grid with an index
        below the target. The threshold with the lowest index is a different
        one for this curve, thus the test separates the two rules.
        """
        from osipy.dsc.deconvolution.svd import _compute_oscillation_index_batch
        from osipy.dsc.deconvolution.svd_fitters import _truncated_solve

        target = 0.035
        conc, aif, time = generate_synthetic_dsc_data()
        method = OSVDFitter(oscillation_index=target)
        out = method.deconvolve(conc.reshape(1, 1, -1), aif, time)

        model = method.bind(aif, time)
        padded = np.zeros((model.svd[0].shape[0], 1))
        padded[: len(conc), 0] = conc
        grid = np.linspace(0.01, 0.95, 40)
        oi = np.array(
            [
                _compute_oscillation_index_batch(
                    _truncated_solve(model, padded, threshold, np).T, np
                )[0]
                for threshold in grid
            ]
        )
        first_below = grid[np.argmax(oi < target)]
        assert oi.min() < target
        assert grid[np.argmin(oi)] != first_below
        assert out.threshold_used == pytest.approx(first_below)

    def test_all_zero_voxel_gives_zero_mtt(self) -> None:
        """A voxel with CBF 0 gets MTT 0, not NaN."""
        _, aif, time = generate_synthetic_dsc_data()
        out = DECONVOLUTION_METHODS.create("oSVD").deconvolve(
            np.zeros((1, 1, len(time))), aif, time
        )
        assert float(out.mtt[0, 0]) == 0.0
        assert float(out.cbf[0, 0]) == 0.0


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
