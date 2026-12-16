"""Unit tests for DCE pharmacokinetic models.

Tests for Tofts, Extended Tofts, Patlak, 2CXM, and 2CUM implementations.
"""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError, FittingError
from osipy.dce.fitting import fit_model
from osipy.dce.models import (
    DCE_MODELS,
    BasePerfusionModel,
    ExtendedToftsModel,
    ExtendedToftsParams,
    ModelParameters,
    PatlakModel,
    PatlakParams,
    ToftsModel,
    ToftsParams,
    TwoCompartmentModel,
    TwoCompartmentUptakeModel,
    TwoCompartmentUptakeParams,
)


def generate_parker_aif(t: np.ndarray) -> np.ndarray:
    """Generate simplified Parker-like AIF for testing."""
    t_min = t / 60.0
    # Simplified bi-gaussian + exponential
    cb = (
        0.8 * np.exp(-((t_min - 0.17) ** 2) / (2 * 0.05**2))
        + 0.3 * np.exp(-((t_min - 0.4) ** 2) / (2 * 0.1**2))
        + 0.5 * np.exp(-0.1 * t_min)
    )
    return cb


# Time grid (5 minutes, in seconds) and AIF that the tests below share.
t = np.linspace(0, 300, 60)
aif = generate_parker_aif(t)


class TestToftsModel:
    """Tests for Standard Tofts model."""

    def test_model_properties(self) -> None:
        """Test model property accessors."""
        model = ToftsModel()
        assert model.name == "Standard Tofts"
        assert "Ktrans" in model.parameters
        assert "ve" in model.parameters
        assert len(model.parameters) == 2
        assert "Ktrans" in model.parameter_units
        assert model.parameter_units["Ktrans"] == "1/min"

    def test_get_bounds(self) -> None:
        """Test parameter bounds."""
        model = ToftsModel()
        bounds = model.get_bounds()

        assert "Ktrans" in bounds
        assert "ve" in bounds
        assert bounds["Ktrans"][0] < bounds["Ktrans"][1]
        assert bounds["ve"][0] < bounds["ve"][1]

    def test_get_initial_guess(self) -> None:
        """Test initial parameter estimation."""
        model = ToftsModel()

        # Generate synthetic tissue curve
        true_params = ToftsParams(Ktrans=0.2, ve=0.3)
        ct = model.predict(t, aif, true_params)

        guess = model.get_initial_guess(ct, aif, t)

        assert isinstance(guess, ToftsParams)
        assert guess.Ktrans > 0
        assert 0 < guess.ve < 1

    def test_kep_property(self) -> None:
        """Test kep derived property."""
        params = ToftsParams(Ktrans=0.3, ve=0.2)
        assert params.kep == pytest.approx(1.5)

        params_zero = ToftsParams(Ktrans=0.3, ve=0.0)
        assert params_zero.kep == 0.0


class TestExtendedToftsModel:
    """Tests for Extended Tofts model."""

    def test_model_properties(self) -> None:
        """Test model property accessors."""
        model = ExtendedToftsModel()
        assert model.name == "Extended Tofts"
        assert "Ktrans" in model.parameters
        assert "ve" in model.parameters
        assert "vp" in model.parameters
        assert len(model.parameters) == 3

    def test_predict_with_vp(self) -> None:
        """Test that vp adds vascular contribution."""
        model_std = ToftsModel()
        model_ext = ExtendedToftsModel()

        # Same Ktrans, ve; with vp
        params_std = ToftsParams(Ktrans=0.2, ve=0.3)
        params_ext = ExtendedToftsParams(Ktrans=0.2, ve=0.3, vp=0.05)

        ct_std = model_std.predict(t, aif, params_std)
        ct_ext = model_ext.predict(t, aif, params_ext)

        # Extended should be higher due to vascular contribution
        # Especially at early times
        assert ct_ext[5] > ct_std[5]

    def test_get_initial_guess(self) -> None:
        """Test initial guess estimation."""
        model = ExtendedToftsModel()

        true_params = ExtendedToftsParams(Ktrans=0.15, ve=0.25, vp=0.04)
        ct = model.predict(t, aif, true_params)

        guess = model.get_initial_guess(ct, aif, t)

        assert isinstance(guess, ExtendedToftsParams)
        assert guess.Ktrans > 0
        assert guess.vp > 0


class TestToftsConvolution:
    """Tests of the convolution in the Tofts and Extended Tofts models.

    The models integrate the exponential exactly and interpolate the AIF
    linearly between the time points (``expconv``).
    """

    KTRANS = 0.1  # 1/min
    VE = 0.2
    VP = 0.02

    @staticmethod
    def _biexponential_aif(t_min: np.ndarray) -> np.ndarray:
        """AIF with a closed-form Tofts solution, in mM."""
        return 5.0 * np.exp(-t_min / 0.5) + 2.0 * np.exp(-t_min / 3.0)

    def _tofts_biexponential(self, t_min: np.ndarray) -> np.ndarray:
        """Analytic Tofts curve for ``_biexponential_aif``."""
        kep = self.KTRANS / self.VE
        return self.KTRANS * sum(
            amp * (np.exp(-t_min / tau) - np.exp(-kep * t_min)) / (kep - 1.0 / tau)
            for amp, tau in ((5.0, 0.5), (2.0, 3.0))
        )

    def _tofts_ramp(self, t_min: np.ndarray, slope: float) -> np.ndarray:
        """Analytic Tofts curve for the AIF ``slope * t``."""
        kep = self.KTRANS / self.VE
        return self.KTRANS * slope * (t_min / kep + np.expm1(-kep * t_min) / kep**2)

    def test_linear_aif_is_exact_on_non_uniform_time(self) -> None:
        """A linear AIF gives the analytic curve on a non-uniform time grid."""
        rng = np.random.default_rng(0)
        t = np.concatenate([[0.0], np.cumsum(rng.uniform(1.0, 20.0, 60))])  # s
        t_min = t / 60.0
        slope = 0.7  # mM/min
        aif = slope * t_min
        expected = self._tofts_ramp(t_min, slope)

        ct = ToftsModel().predict(t, aif, ToftsParams(Ktrans=self.KTRANS, ve=self.VE))
        ct_ext = ExtendedToftsModel().predict(
            t, aif, ExtendedToftsParams(Ktrans=self.KTRANS, ve=self.VE, vp=self.VP)
        )

        np.testing.assert_allclose(ct, expected, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(
            ct_ext, self.VP * aif + expected, rtol=1e-10, atol=1e-14
        )

    @pytest.mark.parametrize("dt", [1.0, 2.0, 5.0])
    def test_curved_aif_matches_analytic_curve(self, dt: float) -> None:
        """The curve agrees with the analytic solution for time steps to 5 s.

        The only error is the linear interpolation of the AIF, which falls
        with the square of the time step. A rectangle sum has an error above
        3% of the peak at each of these time steps.
        """
        t = np.arange(0.0, 600.0 + dt, dt)
        t_min = t / 60.0
        expected = self._tofts_biexponential(t_min)

        ct = ToftsModel().predict(
            t,
            self._biexponential_aif(t_min),
            ToftsParams(Ktrans=self.KTRANS, ve=self.VE),
        )

        assert np.max(np.abs(ct - expected)) < 1e-4 * dt**2 * np.max(expected)

    @pytest.mark.parametrize("dt", [1.0, 2.0, 5.0])
    def test_extended_tofts_fit_recovers_vp(self, dt: float) -> None:
        """A fit to the analytic curve recovers vp for time steps to 5 s.

        vp takes the error of the convolution near the AIF peak.
        """
        t = np.arange(0.0, 600.0 + dt, dt)
        t_min = t / 60.0
        aif = self._biexponential_aif(t_min)
        ct = self.VP * aif + self._tofts_biexponential(t_min)

        result = fit_model("extended_tofts", ct[None, None, None, :], aif, t)

        fitted = {
            name: float(result.parameter_maps[name].values[0, 0, 0])
            for name in ("Ktrans", "ve", "vp")
        }
        assert fitted["vp"] == pytest.approx(self.VP, rel=5e-3)
        assert fitted["Ktrans"] == pytest.approx(self.KTRANS, rel=5e-3)
        assert fitted["ve"] == pytest.approx(self.VE, rel=5e-3)

    def test_zero_ktrans(self) -> None:
        """Ktrans = 0 gives no leakage term and no warning."""
        t = np.linspace(0.0, 300.0, 61)
        aif = self._biexponential_aif(t / 60.0)

        ct = ToftsModel().predict(t, aif, ToftsParams(Ktrans=0.0, ve=self.VE))
        ct_ext = ExtendedToftsModel().predict(
            t, aif, ExtendedToftsParams(Ktrans=0.0, ve=self.VE, vp=self.VP)
        )

        np.testing.assert_array_equal(ct, np.zeros_like(t))
        np.testing.assert_allclose(ct_ext, self.VP * aif, rtol=1e-15)

    def test_zero_ve(self) -> None:
        """ve = 0 gives no leakage term."""
        t = np.linspace(0.0, 300.0, 61)
        aif = self._biexponential_aif(t / 60.0)

        ct = ToftsModel().predict(t, aif, ToftsParams(Ktrans=self.KTRANS, ve=0.0))

        np.testing.assert_array_equal(ct, np.zeros_like(t))

    def test_nan_ktrans_gives_nan(self) -> None:
        """A NaN parameter gives a NaN curve, not a zero curve."""
        t = np.linspace(0.0, 300.0, 61)
        aif = self._biexponential_aif(t / 60.0)

        ct = ToftsModel().predict(t, aif, np.array([np.nan, self.VE]))
        ct_ext = ExtendedToftsModel().predict(
            t, aif, np.array([np.nan, self.VE, self.VP])
        )

        assert np.all(np.isnan(ct[1:]))
        assert np.all(np.isnan(ct_ext[1:]))

    def test_negative_ktrans_raises(self) -> None:
        """A negative Ktrans gives a negative time constant, which is an error."""
        t = np.linspace(0.0, 300.0, 61)
        aif = self._biexponential_aif(t / 60.0)

        with pytest.raises(DataValidationError, match="must not be negative"):
            ToftsModel().predict(t, aif, ToftsParams(Ktrans=-0.1, ve=self.VE))

    def test_column_input_keeps_its_shape(self) -> None:
        """Column ``t`` and ``aif`` with one parameter set give a column."""
        t = np.linspace(0.0, 300.0, 61)
        aif = self._biexponential_aif(t / 60.0)
        params = np.array([self.KTRANS, self.VE, self.VP])
        model = ExtendedToftsModel()

        column = model.predict(t[:, np.newaxis], aif[:, np.newaxis], params)

        assert column.shape == (61, 1)
        np.testing.assert_array_equal(column[:, 0], model.predict(t, aif, params))

    def test_batch_matches_single(self) -> None:
        """A batch of voxels gives the curve of each voxel alone."""
        t = np.linspace(0.0, 300.0, 61)
        aif = self._biexponential_aif(t / 60.0)
        params = np.array([[0.05, 0.0, 0.3], [0.2, 0.3, 0.5], [0.0, 0.02, 0.1]])
        model = ExtendedToftsModel()

        batch = model.predict(t[:, np.newaxis], aif[:, np.newaxis], params)

        assert batch.shape == (61, 3)
        for k in range(3):
            np.testing.assert_array_equal(
                batch[:, k], model.predict(t, aif, params[:, k])
            )


class TestPatlakModel:
    """Tests for Patlak model."""

    def test_model_properties(self) -> None:
        """Test model property accessors."""
        model = PatlakModel()
        assert model.name == "Patlak"
        assert "Ktrans" in model.parameters
        assert "vp" in model.parameters
        assert len(model.parameters) == 2

    def test_predict_linear_accumulation(self) -> None:
        """Test Patlak predicts linear accumulation (no backflux)."""
        model = PatlakModel()
        params = PatlakParams(Ktrans=0.1, vp=0.02)

        ct = model.predict(t, aif, params)

        assert ct.shape == t.shape
        # Should show monotonic increase after initial uptake
        # (characteristic of no backflux)
        late_indices = slice(30, 60)
        ct_late = ct[late_indices]
        # Allow for some noise but trend should be non-decreasing
        assert ct_late[-1] >= ct_late[0] * 0.8

    def test_graphical_analysis_initial_guess(self) -> None:
        """Test Patlak graphical analysis for initial guess."""
        model = PatlakModel()

        true_params = PatlakParams(Ktrans=0.15, vp=0.03)
        ct = model.predict(t, aif, true_params)

        guess = model.get_initial_guess(ct, aif, t)

        assert isinstance(guess, PatlakParams)


class TestTwoCompartmentModel:
    """Tests for Two-Compartment Exchange Model (2CXM)."""

    def test_model_properties(self) -> None:
        """Test model property accessors."""
        model = TwoCompartmentModel()
        assert "2CXM" in model.name or "Two-Compartment" in model.name
        assert "Fp" in model.parameters
        assert "PS" in model.parameters
        assert "ve" in model.parameters
        assert "vp" in model.parameters
        assert len(model.parameters) == 4

    def test_parameter_bounds(self) -> None:
        """Test physiological parameter bounds."""
        model = TwoCompartmentModel()
        bounds = model.get_bounds()

        assert bounds["Fp"][0] > 0  # Flow must be positive
        assert bounds["PS"][0] >= 0  # PS=0 is valid (no permeability)
        assert bounds["ve"][1] <= 1.0  # Volume fraction <= 1
        assert bounds["vp"][1] <= 1.0

    def test_predict_near_zero_ps(self) -> None:
        """A PS near 0 gives a finite curve near the PS = 0 curve.

        The slow eigenvalue is then near 0, and the model uses a very large
        time constant for it.
        """
        t = np.linspace(0, 300, 121)
        aif = generate_parker_aif(t)
        model = TwoCompartmentModel()
        ps = np.concatenate([[0.0], 10.0 ** np.arange(-20.0, -8.0)])
        params = np.stack(
            [
                np.full_like(ps, 150.0),
                ps,
                np.full_like(ps, 0.2),
                np.full_like(ps, 0.002),
            ]
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 1/0 at PS = 0
            ct = model.predict(t[:, np.newaxis], aif[:, np.newaxis], params)

        assert np.all(np.isfinite(ct))
        np.testing.assert_allclose(
            ct[:, 1:],
            np.broadcast_to(ct[:, :1], ct[:, 1:].shape),
            rtol=1e-6,
            atol=1e-12,
        )


class TestModelRegistry:
    """Tests for model registry functionality."""

    @pytest.mark.parametrize(
        ("name", "model_class"),
        [
            ("tofts", ToftsModel),
            ("extended_tofts", ExtendedToftsModel),
            ("patlak", PatlakModel),
            ("2cxm", TwoCompartmentModel),
            ("2cum", TwoCompartmentUptakeModel),
        ],
    )
    def test_get_model_by_name(self, name: str, model_class: type) -> None:
        """Test that the registry contains the model and creates it."""
        assert name in DCE_MODELS
        assert name in DCE_MODELS.names()
        assert isinstance(DCE_MODELS.create(name), model_class)


class TestTwoCompartmentUptakeModel:
    """Tests for Two-Compartment Uptake Model (2CUM)."""

    def test_model_properties(self) -> None:
        """Test model property accessors."""
        model = TwoCompartmentUptakeModel()
        assert "2CUM" in model.name or "Uptake" in model.name
        assert model.parameters == ["Fp", "PS", "vp"]
        assert len(model.parameters) == 3

    def test_predict_returns_correct_shape(self) -> None:
        """Test predict returns array with correct shape."""
        model = TwoCompartmentUptakeModel()
        t = np.linspace(0, 300, 100)
        aif = generate_parker_aif(t)
        params = TwoCompartmentUptakeParams(Fp=50.0, PS=5.0, vp=0.02)

        ct = model.predict(t, aif, params)

        assert ct.shape == (100,)

    def test_predict_all_finite(self) -> None:
        """Test predict returns all finite values."""
        model = TwoCompartmentUptakeModel()
        t = np.linspace(0, 300, 100)
        aif = generate_parker_aif(t)
        params = TwoCompartmentUptakeParams(Fp=50.0, PS=5.0, vp=0.02)

        ct = model.predict(t, aif, params)

        assert np.all(np.isfinite(ct))

    def test_parameter_bounds(self) -> None:
        """Test physiological parameter bounds."""
        model = TwoCompartmentUptakeModel()
        bounds = model.get_bounds()

        assert "Fp" in bounds
        assert "PS" in bounds
        assert "vp" in bounds
        for key in ("Fp", "PS", "vp"):
            low, high = bounds[key]
            assert low < high

    def test_get_initial_guess(self) -> None:
        """Test initial parameter estimation."""
        model = TwoCompartmentUptakeModel()

        true_params = TwoCompartmentUptakeParams(Fp=50.0, PS=5.0, vp=0.02)
        ct = model.predict(t, aif, true_params)

        guess = model.get_initial_guess(ct, aif, t)

        assert isinstance(guess, TwoCompartmentUptakeParams)
        assert guess.Fp > 0
        assert guess.PS > 0
        assert guess.vp > 0

    def test_predict_batch_matches_single(self) -> None:
        """Test predict_batch matches per-voxel predict."""
        model = TwoCompartmentUptakeModel()
        params_batch = np.array(
            [
                [50.0, 40.0],  # Fp
                [5.0, 3.0],  # PS
                [0.02, 0.03],  # vp
            ]
        )

        ct_batch = model.predict_batch(t, aif, params_batch, np)

        # Compare with single-voxel predictions
        for v in range(2):
            params_dict = {
                "Fp": params_batch[0, v],
                "PS": params_batch[1, v],
                "vp": params_batch[2, v],
            }
            ct_single = model.predict(t, aif, params_dict)
            np.testing.assert_allclose(ct_batch[:, v], ct_single, rtol=1e-10)


def _cases_are_batchable(cases: list[dict]) -> bool:
    """Return True if all cases share the same time and AIF arrays."""
    ref_t = cases[0]["time"]
    ref_aif = cases[0]["aif"]
    return all(
        np.array_equal(ref_t, c["time"]) and np.array_equal(ref_aif, c["aif"])
        for c in cases[1:]
    )


def _check_case_results(
    case: dict,
    recovered: dict[str, float],
) -> bool:
    """Check if recovered params are within tolerance for a single case."""
    for param_name, true_val in case["true_params"].items():
        if param_name not in recovered:
            continue
        tol = case["tolerances"].get(param_name, {"absolute": 0.1, "relative": 0.1})
        abs_err = abs(recovered[param_name] - true_val)
        rel_err = abs_err / (abs(true_val) + 1e-10)
        if not (abs_err <= tol["absolute"] or rel_err <= tol["relative"]):
            return False
    return True


def _fit_dro_cases(cases: list[dict], model: str, tag: str, **kwargs: Any) -> list:
    """Fit the DRO cases and check each one against its OSIPI tolerances.

    Cases that share the time and AIF are batched into a single ``fit_model()``
    call, as a volume (n_cases, 1, 1, n_time), to avoid per-case GPU overhead.
    """

    def fit(conc_4d: np.ndarray, case: dict) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fit_model(model, conc_4d, case["aif"], case["time"], **kwargs)

    if _cases_are_batchable(cases):
        conc_4d = np.stack([c["concentration"] for c in cases])
        try:
            batch = fit(conc_4d[:, np.newaxis, np.newaxis, :], cases[0])
        except FittingError as e:
            pytest.fail(f"Batched fit_model failed: {e}")
        fits = [(batch, voxel) for voxel in range(len(cases))]
    else:
        fits = []
        for case in cases:
            try:
                fits.append((fit(case["concentration"].reshape(1, 1, 1, -1), case), 0))
            except FittingError:
                fits.append((None, 0))

    recovery_data: list[dict] = []
    for case, (result, voxel) in zip(cases, fits, strict=True):
        maps = {} if result is None else result.parameter_maps
        recovered = {
            name: float(maps[name].values[voxel, 0, 0])
            for name in case["true_params"]
            if name in maps
        }
        case_pass = result is not None and _check_case_results(case, recovered)
        print(f"  [{tag}] {case['label']}: passed={case_pass} got={recovered}")
        recovery_data.append(
            {
                "label": case["label"],
                "true_params": case["true_params"],
                "recovered_params": recovered,
                "passed": case_pass,
            }
        )
    return recovery_data


class TestOSIPIReferenceData:
    """Test models against OSIPI CodeCollection reference data."""

    @pytest.fixture(autouse=True)
    def _load_fixtures(self):
        """Load fixture infrastructure."""
        # Compatibility shim: numpy < 2.0 uses trapz, >= 2.0 uses trapezoid
        if not hasattr(np, "trapezoid"):
            np.trapezoid = np.trapezoid  # type: ignore[attr-defined]

        from tests.fixtures.osipi_codecollection import load_reference

        self.load_reference = load_reference

    @pytest.mark.parametrize(
        "model_name", ["tofts", "extended_tofts", "patlak", "2cxm", "2cum"]
    )
    def test_forward_model_matches_reference(self, model_name, generate_figures):
        """Test that model.predict() matches reference curves."""
        ref = self.load_reference(model_name)
        if ref is None:
            pytest.skip(f"No reference data for {model_name}")

        model = DCE_MODELS.create(model_name)
        cases_data: list[dict] = []

        for case in ref["test_cases"]:
            time = np.array(case["time_seconds"])
            aif = np.array(case["aif"])
            expected = np.array(case["concentration"])
            params = case["params"]

            predicted = model.predict(time, aif, params)

            # Use tight tolerance for forward model (should be exact up to floating point)
            np.testing.assert_allclose(
                predicted,
                expected,
                atol=1e-6,
                rtol=1e-5,
                err_msg=f"Forward model mismatch for {model_name}/{case['name']}",
            )

            cases_data.append(
                {
                    "name": case["name"],
                    "time": time,
                    "aif": aif,
                    "expected": expected,
                    "predicted": predicted,
                    "params": params,
                }
            )

        # Record compliance result
        try:
            from tests.conftest import record_compliance_result

            record_compliance_result(
                f"{model_name}_forward_model",
                True,
                f"{len(ref['test_cases'])} cases within tolerance",
            )
        except ImportError:
            pass

        if generate_figures:
            from pathlib import Path

            from tests.compliance_figures import plot_forward_model

            plot_forward_model(model_name, cases_data, Path("output/compliance"))

    @pytest.mark.parametrize("fitter_name", ["lm", "bayesian"])
    @pytest.mark.parametrize(
        "model_name",
        [
            "tofts",
            "extended_tofts",
            "patlak",
            "2cxm",
            "2cum",
        ],
    )
    def test_osipi_dro_parameter_recovery(
        self, model_name, fitter_name, generate_figures, request
    ):
        """Test parameter recovery against real OSIPI DRO data with noise.

        Uses externally-generated DRO CSV files from the OSIPI CodeCollection
        with known ground-truth parameters and realistic noise levels.
        """
        if model_name == "2cxm" and fitter_name == "bayesian":
            request.node.add_marker(
                pytest.mark.xfail(
                    reason=(
                        "The prior of the Bayesian MAP fitter has its mean at "
                        "the default start values, and it moves the 2CXM "
                        "parameters away from the least-squares minimum"
                    ),
                    strict=False,
                )
            )

        from tests.fixtures.osipi_codecollection.dce_csv_loader import (
            load_osipi_dro,
        )

        cases = load_osipi_dro(model_name)
        if cases is None:
            pytest.skip(f"No OSIPI DRO CSV data for {model_name}")

        DCE_MODELS.create(model_name)
        tag = f"{model_name}/{fitter_name}"

        recovery_data = _fit_dro_cases(cases, model_name, tag, fitter=fitter_name)
        n_fail = sum(not r["passed"] for r in recovery_data)
        n_pass = len(cases) - n_fail
        total = n_pass + n_fail
        try:
            from tests.conftest import record_compliance_result

            record_compliance_result(
                f"{model_name}_dro_recovery_{fitter_name}",
                n_fail == 0,
                f"{n_pass}/{total} cases within OSIPI tolerance",
            )
        except ImportError:
            pass

        if generate_figures:
            from pathlib import Path

            from tests.compliance_figures import plot_osipi_dro_recovery

            plot_osipi_dro_recovery(tag, recovery_data, Path("output/compliance"))

        assert n_fail == 0, (
            f"OSIPI DRO parameter recovery failed for {tag}: "
            f"{n_fail}/{total} cases outside tolerance"
        )

    @pytest.mark.parametrize("fitter_name", ["lm", "bayesian"])
    @pytest.mark.parametrize(
        "model_name",
        [
            "tofts",
            "extended_tofts",
            "patlak",
            "2cxm",
            "2cum",
        ],
    )
    def test_osipi_dro_delay_recovery(
        self, model_name, fitter_name, generate_figures, request
    ):
        """Test delay recovery against OSIPI DRO data with arterial delay.

        For Group B models (Patlak, 2CXM, 2CUM), uses separate delay=5s CSV
        files from the OSIPI CodeCollection. For Group A models (Tofts,
        Extended Tofts), programmatically shifts tissue curves matching the
        OSIPI upstream approach.

        Uses ``fit_delay=True`` and checks both PK parameter and delay
        recovery against OSIPI-defined tolerances.

        References
        ----------
        .. [1] van Houdt PJ et al. MRM 2024;91(5):1774-1786.
               doi:10.1002/mrm.29826
        """
        if model_name == "2cxm" and fitter_name == "bayesian":
            request.node.add_marker(
                pytest.mark.xfail(
                    reason=(
                        "The prior of the Bayesian MAP fitter has its mean at "
                        "the default start values, and it moves the 2CXM "
                        "parameters away from the least-squares minimum"
                    ),
                    strict=False,
                )
            )
        if model_name == "2cum" and fitter_name == "bayesian":
            request.node.add_marker(
                pytest.mark.xfail(
                    reason=(
                        "2CUM + delay = 4 free params; Bayesian MAP prior "
                        "slightly biases Fp for edge case (high Fp, low PS); "
                        "26/27 pass"
                    ),
                    strict=False,
                )
            )

        from tests.fixtures.osipi_codecollection.dce_csv_loader import (
            load_osipi_dro_delay,
        )

        cases = load_osipi_dro_delay(model_name)
        if cases is None:
            pytest.skip(f"No OSIPI delay DRO data for {model_name}")

        DCE_MODELS.create(model_name)
        tag = f"{model_name}+delay/{fitter_name}"

        recovery_data = _fit_dro_cases(
            cases, model_name, tag, fitter=fitter_name, fit_delay=True
        )
        n_fail = sum(not r["passed"] for r in recovery_data)
        n_pass = len(cases) - n_fail
        total = n_pass + n_fail
        try:
            from tests.conftest import record_compliance_result

            record_compliance_result(
                f"{model_name}_dro_delay_recovery_{fitter_name}",
                n_fail == 0,
                f"{n_pass}/{total} cases within OSIPI tolerance",
            )
        except ImportError:
            pass

        if generate_figures:
            from pathlib import Path

            from tests.compliance_figures import (
                plot_delay_aif_comparison,
                plot_osipi_dro_recovery,
            )

            out = Path("output/compliance")
            delay_aif_data = [
                {
                    "label": case["label"],
                    "time": case["time"],
                    "aif": case["aif"],
                    "true_delay": case["true_params"].get("delay", 0.0),
                    "recovered_delay": fit["recovered_params"].get("delay"),
                    "passed": fit["passed"],
                }
                for case, fit in zip(cases, recovery_data, strict=True)
            ]
            plot_delay_aif_comparison(
                tag,
                delay_aif_data,
                out,
            )
            plot_osipi_dro_recovery(
                tag,
                recovery_data,
                out,
            )

        assert n_fail == 0, (
            f"OSIPI DRO delay recovery failed for {tag}: "
            f"{n_fail}/{total} cases outside tolerance"
        )


class TestInitialGuessDefaults:
    """Tests for the default initial-guess methods of BasePerfusionModel."""

    @pytest.mark.parametrize(
        "model_class",
        [
            ToftsModel,
            ExtendedToftsModel,
            TwoCompartmentModel,
            TwoCompartmentUptakeModel,
        ],
    )
    def test_scalar_guess_is_batch_column(self, model_class: type) -> None:
        """The default scalar guess is the batch guess of the one curve."""
        model = model_class()
        ct = 0.3 * aif + 0.01 * np.arange(60) / 60

        guess = model.get_initial_guess(ct, aif, t)
        batch = model.get_initial_guess_batch(ct[:, np.newaxis], aif, t, np)

        assert isinstance(guess, model.params_class)
        np.testing.assert_array_equal(model.params_to_array(guess), batch[:, 0])

    def test_patlak_batch_guess_loops_over_scalar_guess(self) -> None:
        """The default batch guess runs the scalar guess on each voxel."""
        model = PatlakModel()
        ct_batch = np.stack(
            [
                model.predict(t, aif, PatlakParams(Ktrans=k, vp=0.03))
                for k in (0.05, 0.15)
            ],
            axis=1,
        )

        batch = model.get_initial_guess_batch(ct_batch, aif, t, np)

        for v in range(2):
            guess = model.get_initial_guess(ct_batch[:, v], aif, t)
            np.testing.assert_array_equal(batch[:, v], model.params_to_array(guess))

    def test_model_without_any_guess_raises(self) -> None:
        """A model that implements neither guess method raises a clear error."""

        @dataclass
        class _Params(ModelParameters):
            a: float = 0.0

        class _NoGuessModel(BasePerfusionModel[_Params]):
            params_class = _Params

            @property
            def name(self) -> str:
                return "No guess"

            @property
            def parameters(self) -> list[str]:
                return ["a"]

            @property
            def parameter_units(self) -> dict[str, str]:
                return {"a": ""}

            @property
            def reference(self) -> str:
                return "Test model"

            def _predict(self, t: Any, aif: Any, params: Any, xp: Any) -> Any:
                return params[0] * aif

            def get_bounds(self) -> dict[str, tuple[float, float]]:
                return {"a": (0.0, 1.0)}

        model = _NoGuessModel()
        t = np.linspace(0, 300, 10)
        aif = generate_parker_aif(t)
        match = "get_initial_guess or get_initial_guess_batch"
        with pytest.raises(NotImplementedError, match=match):
            model.get_initial_guess(aif, aif, t)
        with pytest.raises(NotImplementedError, match=match):
            model.get_initial_guess_batch(aif[:, np.newaxis], aif, t, np)
