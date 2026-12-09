"""Unit tests for DESPOT1-HIFI T1 mapping (osipy/dce/t1_mapping/hifi.py).

Covers the signal model, the binding adapter (forward model, analytical
Jacobian, initial guess, bounds) and ``compute_t1_hifi``. The forward model is
checked against an independent Bloch recursion and against reference values
generated with SEPAL (see ``scripts/generate_hifi_reference.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting.least_squares import LevenbergMarquardtFitter
from osipy.common.models.fittable import FittableModel
from osipy.common.types import DCEAcquisitionParams, Modality
from osipy.dce.t1_mapping import compute_t1_map
from osipy.dce.t1_mapping.binding import BoundHIFIModel, BoundSPGRModel
from osipy.dce.t1_mapping.hifi import compute_t1_hifi
from osipy.dce.t1_mapping.models import HIFISignalModel, SPGRSignalModel

FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "sepal" / "hifi_reference.json"
)
NAN = float("nan")


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text())


def _protocol_kwargs(protocol: dict[str, list[float | None]]) -> dict[str, Any]:
    """Convert a fixture protocol into ``compute_t1_hifi`` keyword arguments."""

    def arr(key: str) -> np.ndarray:
        return np.array([NAN if v is None else v for v in protocol[key]], dtype=float)

    return {
        "flip_angles": arr("flip_angles_deg"),
        "tr": arr("tr_ms"),
        "ti": arr("ti_ms"),
        "n_readout": arr("n_readout"),
        "recovery_delay": arr("delay_ms"),
        "kspace_centre": arr("kspace_centre"),
    }


def _bound_model(kwargs: dict[str, Any], **extra: Any) -> BoundHIFIModel:
    return BoundHIFIModel(
        HIFISignalModel(),
        np.deg2rad(kwargs["flip_angles"]),
        kwargs["tr"],
        ti=kwargs["ti"],
        n_readout=kwargs["n_readout"],
        recovery_delay=kwargs["recovery_delay"],
        kspace_centre=kwargs["kspace_centre"],
        **extra,
    )


def _params(t1: Any, m0: Any, k_fa: Any) -> np.ndarray:
    t1, m0, k_fa = np.broadcast_arrays(
        np.atleast_1d(np.asarray(t1, dtype=float)),
        np.atleast_1d(np.asarray(m0, dtype=float)),
        np.atleast_1d(np.asarray(k_fa, dtype=float)),
    )
    return np.stack([t1, m0, k_fa])


def _bloch_irspgr(
    t1: float,
    m0: float,
    k_fa: float,
    flip_angle_deg: float,
    esp: float,
    ti: float,
    n_readout: int,
    delay: float,
    kspace_centre: float,
    n_cycles: int = 200,
) -> float:
    """IR-SPGR signal from a pulse-by-pulse recursion (ideal inversion/spoiling).

    Independent of the closed-form expression in ``BoundHIFIModel``: the
    longitudinal magnetization is propagated through inversion, ``ti``,
    ``n_readout`` excitations spaced by ``esp`` and ``delay`` until it repeats.
    """
    beta = np.deg2rad(k_fa * flip_angle_deg)
    centre_index = round(kspace_centre * n_readout)

    def relax(mz: float, duration: float) -> float:
        e = np.exp(-duration / t1)
        return m0 + (mz - m0) * e

    mz = m0
    mz_centre = 0.0
    for _ in range(n_cycles):
        mz = relax(-mz, ti)
        for pulse in range(n_readout):
            if pulse == centre_index:
                mz_centre = mz
            mz = relax(mz * np.cos(beta), esp)
        mz = relax(mz, delay)
    return float(abs(mz_centre) * np.sin(beta))


LINEAR = _protocol_kwargs(
    {
        "flip_angles_deg": [5.0, 5.0, 2.0, 5.0, 12.0],
        "tr_ms": [5.4, 5.4, 5.4, 5.4, 5.4],
        "ti_ms": [168.0, 1068.0, None, None, None],
        "n_readout": [160.0, 160.0, None, None, None],
        "delay_ms": [0.0, 0.0, None, None, None],
        "kspace_centre": [0.5, 0.5, None, None, None],
    }
)

# Centric ordering with a long recovery delay: the magnetization is still
# negative when the centre of k-space is read for the longer T1 values, so the
# magnitude branch of the model is exercised.
NEGATIVE_IR = _protocol_kwargs(
    {
        "flip_angles_deg": [5.0, 5.0, 3.0, 9.0, 15.0],
        "tr_ms": [5.4, 5.4, 5.4, 5.4, 5.4],
        "ti_ms": [350.0, 1500.0, None, None, None],
        "n_readout": [64.0, 64.0, None, None, None],
        "delay_ms": [1500.0, 1500.0, None, None, None],
        "kspace_centre": [0.0, 0.0, None, None, None],
    }
)


class TestHIFISignalModel:
    """Tests for HIFISignalModel properties."""

    def test_properties(self) -> None:
        model = HIFISignalModel()
        assert model.name == "DESPOT1-HIFI"
        assert model.parameters == ["T1", "M0", "k_fa"]
        assert model.parameter_units == {"T1": "ms", "M0": "a.u.", "k_fa": "1"}
        assert "Deoni" in model.reference

    def test_bounds(self) -> None:
        bounds = HIFISignalModel().get_bounds()
        assert set(bounds) == {"T1", "M0", "k_fa"}
        assert bounds["T1"] == (1.0, 10000.0)
        assert bounds["k_fa"][0] > 0


class TestBoundHIFIModelProtocol:
    """BoundHIFIModel satisfies the FittableModel protocol."""

    @pytest.fixture
    def bound_model(self) -> BoundHIFIModel:
        return _bound_model(LINEAR)

    def test_is_fittable_model(self, bound_model: BoundHIFIModel) -> None:
        assert isinstance(bound_model, FittableModel)
        assert bound_model.n_volumes == 5

    def test_predict_array_batch(self, bound_model: BoundHIFIModel) -> None:
        pred = bound_model.predict_array_batch(_params([800, 1500], 1000, 1.0), np)
        assert pred.shape == (5, 2)
        assert np.all(np.isfinite(pred))
        assert np.all(pred >= 0)

    def test_get_initial_guess_batch(self, bound_model: BoundHIFIModel) -> None:
        observed = bound_model.predict_array_batch(_params([800, 1500], 1000, 1.0), np)
        guess = bound_model.get_initial_guess_batch(observed, np)
        assert guess.shape == (3, 2)
        # k_fa = 1 here, so the linear VFA initialisation is already exact
        np.testing.assert_allclose(guess[0], [800, 1500], rtol=1e-6)
        np.testing.assert_allclose(guess[1], 1000, rtol=1e-6)
        np.testing.assert_allclose(guess[2], 1.0)

    def test_compute_jacobian_batch(self, bound_model: BoundHIFIModel) -> None:
        params = _params([800, 1500], 1000, 1.0)
        pred = bound_model.predict_array_batch(params, np)
        jac = bound_model.compute_jacobian_batch(params, pred, np)
        assert jac.shape == (3, 5, 2)
        assert np.all(np.isfinite(jac))

    def test_ensure_device(self, bound_model: BoundHIFIModel) -> None:
        bound_model.ensure_device(np)
        pred = bound_model.predict_array_batch(_params(1000, 1000, 1.0), np)
        assert pred.shape == (5, 1)

    def test_k_fa_bound_keeps_ir_flip_angle_below_90_degrees(self) -> None:
        kwargs = dict(LINEAR)
        kwargs["flip_angles"] = np.array([20.0, 20.0, 2.0, 5.0, 12.0])
        k_lower, k_upper = _bound_model(kwargs).get_bounds()["k_fa"]
        assert k_lower > 0
        assert k_upper * 20.0 < 90.0

    def test_k_fa_bound_set_by_largest_ir_flip_angle(self) -> None:
        # The largest SPGR flip angle (40) must not affect the cap; the
        # largest IR-SPGR flip angle (20) sets it just below 90 / 20.
        kwargs = dict(LINEAR)
        kwargs["flip_angles"] = np.array([10.0, 20.0, 2.0, 5.0, 40.0])
        k_lower, k_upper = _bound_model(kwargs).get_bounds()["k_fa"]
        assert k_lower == HIFISignalModel().get_bounds()["k_fa"][0]
        np.testing.assert_allclose(k_upper, 0.999 * 90.0 / 20.0, rtol=1e-12)

    def test_k_fa_bound_unchanged_without_ir_volumes(self) -> None:
        model = BoundHIFIModel(
            HIFISignalModel(), np.deg2rad([2.0, 5.0, 12.0]), 5.4, fixed={"k_fa": 1.0}
        )
        full = BoundHIFIModel(HIFISignalModel(), np.deg2rad([2.0, 5.0, 12.0]), 5.4)
        assert "k_fa" not in model.get_bounds()
        assert full.get_bounds()["k_fa"] == HIFISignalModel().get_bounds()["k_fa"]


class TestInitialGuess:
    """Starting values for each kind of protocol."""

    def test_unequal_spgr_tr_uses_fallback_t1(self) -> None:
        # The linear VFA estimate needs one TR; with different TRs the
        # starting T1 is the fixed fallback and M0 is scaled to the first
        # SPGR volume.
        kwargs = dict(LINEAR)
        kwargs["tr"] = np.array([5.4, 5.4, 5.4, 6.0, 7.0])
        model = _bound_model(kwargs)
        truth = _params([800.0, 1500.0], 1000.0, 1.0)
        observed = model.predict_array_batch(truth, np)
        guess = model.get_initial_guess_batch(observed, np)
        np.testing.assert_allclose(guess[0], 1000.0)
        np.testing.assert_allclose(guess[2], 1.0)
        at_guess = model.predict_array_batch(guess, np)
        np.testing.assert_allclose(at_guess[2], observed[2], rtol=1e-10)

    def test_single_spgr_volume_uses_fallback_t1(self) -> None:
        keep = np.array([0, 1, 3])
        kwargs = {key: value[keep] for key, value in LINEAR.items()}
        model = _bound_model(kwargs)
        observed = model.predict_array_batch(_params(1500.0, 1000.0, 1.0), np)
        guess = model.get_initial_guess_batch(observed, np)
        np.testing.assert_allclose(guess[0], 1000.0)
        at_guess = model.predict_array_batch(guess, np)
        np.testing.assert_allclose(at_guess[2], observed[2], rtol=1e-10)

    def test_no_spgr_volume_scales_m0_to_first_volume(self) -> None:
        keep = np.array([0, 1])
        kwargs = {key: value[keep] for key, value in LINEAR.items()}
        model = _bound_model(kwargs, fixed={"k_fa": 1.0})
        observed = model.predict_array_batch(np.array([[1500.0], [1000.0]]), np)
        guess = model.get_initial_guess_batch(observed, np)
        assert guess.shape == (2, 1)
        np.testing.assert_allclose(guess[0], 1000.0)
        at_guess = model.predict_array_batch(guess, np)
        np.testing.assert_allclose(at_guess[0], observed[0], rtol=1e-10)

    def test_linear_estimate_is_clipped(self) -> None:
        # A true T1 above the clip must start at the clip, not above it.
        model = _bound_model(LINEAR)
        observed = model.predict_array_batch(_params(9500.0, 1000.0, 1.0), np)
        guess = model.get_initial_guess_batch(observed, np)
        np.testing.assert_allclose(guess[0], 8000.0)

    def test_fixed_k_fa_is_used_in_linear_estimate(self) -> None:
        model = _bound_model(LINEAR, fixed={"k_fa": 0.9})
        truth = np.array([[800.0, 1500.0], [1000.0, 1000.0]])
        observed = model.predict_array_batch(truth, np)
        guess = model.get_initial_guess_batch(observed, np)
        np.testing.assert_allclose(guess, truth, rtol=1e-6)

    def test_fixed_k_fa_removes_free_parameter(self) -> None:
        model = _bound_model(LINEAR, fixed={"k_fa": 0.9})
        assert model.parameters == ["T1", "M0"]
        params = np.array([[1000.0], [1000.0]])
        pred = model.predict_array_batch(params, np)
        expected = _bound_model(LINEAR).predict_array_batch(
            _params(1000, 1000, 0.9), np
        )
        np.testing.assert_allclose(pred, expected)
        assert model.compute_jacobian_batch(params, pred, np).shape == (2, 5, 1)


class TestForwardModel:
    """Forward model against independent references."""

    def test_matches_sepal(self, reference: dict[str, Any]) -> None:
        for name, protocol in reference["protocols"].items():
            model = _bound_model(_protocol_kwargs(protocol))
            cases = [c for c in reference["forward"] if c["protocol"] == name]
            assert cases
            params = _params(
                [c["t1_ms"] for c in cases],
                [c["m0"] for c in cases],
                [c["k_fa"] for c in cases],
            )
            expected = np.array([c["signal"] for c in cases]).T
            pred = model.predict_array_batch(params, np)
            np.testing.assert_allclose(pred, expected, rtol=1e-10)

    @pytest.mark.parametrize(
        ("n_readout", "delay", "kspace_centre"),
        [(160, 0.0, 0.5), (64, 150.0, 0.0), (100, 300.0, 0.25)],
    )
    @pytest.mark.parametrize("t1", [400.0, 1200.0, 3500.0])
    @pytest.mark.parametrize("k_fa", [0.8, 1.0, 1.2])
    def test_irspgr_matches_bloch_recursion(
        self, n_readout: int, delay: float, kspace_centre: float, t1: float, k_fa: float
    ) -> None:
        flip_angle, esp, ti, m0 = 6.0, 5.4, 350.0, 1000.0
        model = BoundHIFIModel(
            HIFISignalModel(),
            np.deg2rad([flip_angle]),
            esp,
            ti=[ti],
            n_readout=[n_readout],
            recovery_delay=[delay],
            kspace_centre=[kspace_centre],
            fixed={"k_fa": k_fa},
        )
        pred = model.predict_array_batch(np.array([[t1], [m0]]), np)[0, 0]
        expected = _bloch_irspgr(
            t1, m0, k_fa, flip_angle, esp, ti, n_readout, delay, kspace_centre
        )
        np.testing.assert_allclose(pred, expected, rtol=1e-9)

    @pytest.mark.parametrize("t1", [1500.0, 2500.0, 4000.0])
    @pytest.mark.parametrize("k_fa", [0.8, 1.0, 1.2])
    def test_negative_magnetization_matches_bloch_recursion(
        self, t1: float, k_fa: float
    ) -> None:
        """Magnitude of a negative IR-SPGR magnetization."""
        flip_angle, esp, ti, m0 = 5.0, 5.4, 350.0, 1000.0
        n_readout, delay, kspace_centre = 64, 1500.0, 0.0
        model = BoundHIFIModel(
            HIFISignalModel(),
            np.deg2rad([flip_angle]),
            esp,
            ti=[ti],
            n_readout=[n_readout],
            recovery_delay=[delay],
            kspace_centre=[kspace_centre],
            fixed={"k_fa": k_fa},
        )
        signed, _, _ = model._unit_signal(
            np.array([t1]), np.array([k_fa]), np, derivatives=False
        )
        assert signed[0, 0] < 0  # the case this test exists for
        pred = model.predict_array_batch(np.array([[t1], [m0]]), np)[0, 0]
        expected = _bloch_irspgr(
            t1, m0, k_fa, flip_angle, esp, ti, n_readout, delay, kspace_centre
        )
        assert pred > 0
        np.testing.assert_allclose(pred, expected, rtol=1e-9)

    def test_spgr_volumes_match_bound_spgr_model(self) -> None:
        flip_angles = np.deg2rad([2.0, 5.0, 12.0])
        hifi = BoundHIFIModel(HIFISignalModel(), flip_angles, 5.4, fixed={"k_fa": 1.0})
        spgr = BoundSPGRModel(SPGRSignalModel(), flip_angles, 5.4)
        params = np.array([[600.0, 1800.0], [1000.0, 2500.0]])
        np.testing.assert_allclose(
            hifi.predict_array_batch(params, np),
            spgr.predict_array_batch(params, np),
            rtol=1e-12,
        )


class TestJacobianAccuracy:
    """Analytical Jacobian against central finite differences."""

    def test_jacobian_matches_finite_differences(
        self, reference: dict[str, Any]
    ) -> None:
        t1, k_fa = np.meshgrid(np.linspace(300, 4000, 9), np.linspace(0.6, 1.4, 7))
        params = _params(t1.ravel(), 5000.0, k_fa.ravel())
        for protocol in reference["protocols"].values():
            model = _bound_model(_protocol_kwargs(protocol))
            pred = model.predict_array_batch(params, np)
            jac = model.compute_jacobian_batch(params, pred, np)
            for p in range(3):
                step = 1e-6 * np.maximum(np.abs(params[p]), 1.0)
                up, down = params.copy(), params.copy()
                up[p] += step
                down[p] -= step
                numeric = (
                    model.predict_array_batch(up, np)
                    - model.predict_array_batch(down, np)
                ) / (2 * step)
                scale = np.abs(numeric).max()
                np.testing.assert_allclose(
                    jac[p], numeric, rtol=1e-4, atol=1e-7 * scale
                )

    def test_jacobian_matches_finite_differences_for_negative_magnetization(
        self,
    ) -> None:
        """The sign factor of the magnitude signal enters the Jacobian."""
        t1, k_fa = np.meshgrid(np.linspace(1200, 4000, 8), np.linspace(0.7, 1.3, 7))
        params = _params(t1.ravel(), 5000.0, k_fa.ravel())
        model = _bound_model(NEGATIVE_IR)
        signed, _, _ = model._unit_signal(params[0], params[2], np, derivatives=False)
        assert (signed[0] < 0).all()
        pred = model.predict_array_batch(params, np)
        jac = model.compute_jacobian_batch(params, pred, np)
        for p in range(3):
            step = 1e-6 * np.maximum(np.abs(params[p]), 1.0)
            up, down = params.copy(), params.copy()
            up[p] += step
            down[p] -= step
            numeric = (
                model.predict_array_batch(up, np) - model.predict_array_batch(down, np)
            ) / (2 * step)
            scale = np.abs(numeric).max()
            np.testing.assert_allclose(jac[p], numeric, rtol=1e-4, atol=1e-7 * scale)


class TestHIFIFitting:
    """End-to-end fitting with compute_t1_hifi."""

    @staticmethod
    def _grid() -> tuple[np.ndarray, np.ndarray]:
        t1, k_fa = np.meshgrid(np.linspace(300, 4000, 13), np.linspace(0.6, 1.4, 9))
        return t1.ravel(), k_fa.ravel()

    @staticmethod
    def _as_image(signal: np.ndarray) -> np.ndarray:
        """(n_volumes, n_voxels) -> (n_voxels, 1, 1, n_volumes)."""
        return signal.T[:, np.newaxis, np.newaxis, :]

    def test_recovers_parameters_noise_free(self, reference: dict[str, Any]) -> None:
        t1, k_fa = self._grid()
        for protocol in reference["protocols"].values():
            kwargs = _protocol_kwargs(protocol)
            signal = _bound_model(kwargs).predict_array_batch(
                _params(t1, 5000.0, k_fa), np
            )
            result = compute_t1_hifi(signal=self._as_image(signal), **kwargs)
            assert result.quality_mask.all()
            np.testing.assert_allclose(result.t1_map.values.ravel(), t1, rtol=1e-3)
            np.testing.assert_allclose(result.b1_map.values.ravel(), k_fa, rtol=1e-3)
            np.testing.assert_allclose(result.m0_map.values.ravel(), 5000.0, rtol=1e-3)
            assert result.t1_map.units == "ms"
            assert result.b1_map.name == "k_fa"

    def test_matches_sepal_fits_on_noisy_data(self, reference: dict[str, Any]) -> None:
        for name, protocol in reference["protocols"].items():
            kwargs = _protocol_kwargs(protocol)
            cases = [c for c in reference["fits"] if c["protocol"] == name]
            assert cases
            signal = np.array([c["signal"] for c in cases]).T
            result = compute_t1_hifi(signal=self._as_image(signal), **kwargs)
            assert result.quality_mask.all()
            np.testing.assert_allclose(
                result.t1_map.values.ravel(), [c["t1_ms"] for c in cases], rtol=1e-3
            )
            np.testing.assert_allclose(
                result.b1_map.values.ravel(), [c["k_fa"] for c in cases], rtol=1e-3
            )
            np.testing.assert_allclose(
                result.m0_map.values.ravel(), [c["m0"] for c in cases], rtol=1e-3
            )

    def test_minimal_protocol_one_ir_two_spgr(self) -> None:
        keep = np.array([0, 2, 4])
        kwargs = {key: value[keep] for key, value in LINEAR.items()}
        t1, k_fa = self._grid()
        signal = _bound_model(kwargs).predict_array_batch(_params(t1, 5000.0, k_fa), np)
        result = compute_t1_hifi(signal=self._as_image(signal), **kwargs)
        assert result.quality_mask.all()
        np.testing.assert_allclose(result.t1_map.values.ravel(), t1, rtol=1e-3)
        np.testing.assert_allclose(result.b1_map.values.ravel(), k_fa, rtol=1e-3)

    def test_fixed_k_fa(self) -> None:
        t1 = np.linspace(300, 4000, 13)
        signal = _bound_model(LINEAR).predict_array_batch(_params(t1, 5000.0, 0.9), np)
        result = compute_t1_hifi(
            signal=self._as_image(signal), fixed_k_fa=0.9, **LINEAR
        )
        assert result.quality_mask.all()
        np.testing.assert_allclose(result.t1_map.values.ravel(), t1, rtol=1e-3)
        np.testing.assert_allclose(result.b1_map.values.ravel(), 0.9)

    def test_uncorrected_flip_angle_biases_t1(self) -> None:
        """Fixing k_fa = 1 on SPGR data with k_fa = 0.9 gives ~k_fa**2 bias."""
        spgr = np.isnan(LINEAR["ti"])
        kwargs = {key: value[spgr] for key, value in LINEAR.items()}
        t1 = np.array([800.0, 1500.0])
        signal = BoundHIFIModel(
            HIFISignalModel(),
            np.deg2rad(kwargs["flip_angles"]),
            kwargs["tr"],
            fixed={"k_fa": 0.9},
        ).predict_array_batch(np.stack([t1, np.full(2, 5000.0)]), np)
        result = compute_t1_hifi(
            signal=self._as_image(signal), fixed_k_fa=1.0, **kwargs
        )
        np.testing.assert_allclose(result.t1_map.values.ravel() / t1, 0.9**2, rtol=0.02)

    def test_float32_fit(self) -> None:
        """The analytical Jacobian keeps the fit usable in single precision."""
        t1, k_fa = self._grid()
        model = _bound_model(LINEAR)
        signal = model.predict_array_batch(_params(t1, 5000.0, k_fa), np)
        fitter = LevenbergMarquardtFitter(max_iterations=200, tolerance=1e-8)
        params, _r2, _converged = fitter.fit_batch(model, signal.astype(np.float32))
        np.testing.assert_allclose(params[0], t1, rtol=1e-2)
        np.testing.assert_allclose(params[2], k_fa, rtol=1e-2)

    def test_dataset_interface_and_registry_dispatch(self) -> None:
        t1 = np.array([700.0, 1300.0, 2400.0])
        k_fa = np.array([0.85, 1.0, 1.2])
        signal = _bound_model(LINEAR).predict_array_batch(_params(t1, 5000.0, k_fa), np)
        dataset = PerfusionDataset(
            data=self._as_image(signal),
            affine=np.diag([2.0, 2.0, 2.0, 1.0]),
            modality=Modality.DCE,
            time_points=np.arange(signal.shape[0], dtype=np.float64),
            acquisition_params=DCEAcquisitionParams(
                tr=5.4, flip_angles=list(LINEAR["flip_angles"])
            ),
        )
        extra = {
            key: LINEAR[key]
            for key in ("ti", "n_readout", "recovery_delay", "kspace_centre")
        }
        result = compute_t1_map(dataset, method="hifi", **extra)
        np.testing.assert_allclose(result.t1_map.values.ravel(), t1, rtol=1e-3)
        np.testing.assert_allclose(result.b1_map.values.ravel(), k_fa, rtol=1e-3)
        np.testing.assert_allclose(result.t1_map.affine, dataset.affine)

    def test_dataset_flip_angles_as_array(self) -> None:
        """Flip angles stored on the dataset as an array are accepted."""
        t1 = np.array([700.0, 1300.0])
        signal = _bound_model(LINEAR).predict_array_batch(_params(t1, 5000.0, 1.0), np)
        dataset = PerfusionDataset(
            data=self._as_image(signal),
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=np.arange(signal.shape[0], dtype=np.float64),
            acquisition_params=DCEAcquisitionParams(
                tr=5.4, flip_angles=LINEAR["flip_angles"]
            ),
        )
        extra = {
            key: LINEAR[key]
            for key in ("ti", "n_readout", "recovery_delay", "kspace_centre")
        }
        result = compute_t1_hifi(dataset, **extra)
        np.testing.assert_allclose(result.t1_map.values.ravel(), t1, rtol=1e-3)

    def test_dataset_without_flip_angles(self) -> None:
        dataset = PerfusionDataset(
            data=np.ones((2, 1, 1, 5)),
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=np.arange(5, dtype=np.float64),
            acquisition_params=DCEAcquisitionParams(tr=5.4),
        )
        with pytest.raises(DataValidationError, match="requires flip_angles and tr"):
            compute_t1_hifi(dataset, ti=LINEAR["ti"])

    def test_mask_and_quality_mask(self) -> None:
        t1 = np.array([700.0, 1300.0, 2400.0, 1000.0])
        signal = _bound_model(LINEAR).predict_array_batch(_params(t1, 5000.0, 1.0), np)
        signal[:, 3] = 0.0  # no signal: must not be reported as a valid fit
        mask = np.array([True, False, True, True]).reshape(4, 1, 1)
        result = compute_t1_hifi(signal=self._as_image(signal), mask=mask, **LINEAR)
        np.testing.assert_array_equal(
            result.quality_mask.ravel(), [True, False, True, False]
        )
        assert np.isnan(result.t1_map.values.ravel()[[1, 3]]).all()
        np.testing.assert_allclose(
            result.t1_map.values.ravel()[[0, 2]], t1[[0, 2]], rtol=1e-3
        )

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_input_is_not_fitted(self, bad: float) -> None:
        """A voxel with a non-finite volume is invalid, not a starting guess."""
        t1 = np.array([1500.0, 1500.0])
        signal = _bound_model(LINEAR).predict_array_batch(_params(t1, 5000.0, 0.9), np)
        signal[1, 0] = bad
        result = compute_t1_hifi(signal=self._as_image(signal), **LINEAR)
        np.testing.assert_array_equal(result.quality_mask.ravel(), [False, True])
        for param_map in (result.t1_map, result.m0_map, result.b1_map):
            assert np.isnan(param_map.values.ravel()[0])
        np.testing.assert_allclose(result.t1_map.values.ravel()[1], 1500.0, rtol=1e-3)
        np.testing.assert_allclose(result.b1_map.values.ravel()[1], 0.9, rtol=1e-3)

    def test_no_fittable_voxels(self) -> None:
        signal = np.full((2, 1, 1, 5), np.nan)
        result = compute_t1_hifi(signal=signal, **LINEAR)
        assert not result.quality_mask.any()
        for param_map in (result.t1_map, result.m0_map, result.b1_map):
            assert param_map.values.shape == (2, 1, 1)
            assert np.isnan(param_map.values).all()

    def test_integer_mask(self) -> None:
        t1 = np.array([700.0, 1300.0])
        signal = _bound_model(LINEAR).predict_array_batch(_params(t1, 5000.0, 1.0), np)
        mask = np.array([1, 0]).reshape(2, 1, 1)
        result = compute_t1_hifi(signal=self._as_image(signal), mask=mask, **LINEAR)
        np.testing.assert_array_equal(result.quality_mask.ravel(), [True, False])

    def test_t1_outside_range_is_invalid_in_every_map(self) -> None:
        """A fit that ends on the T1 bound is rejected and NaN in all maps."""
        t1 = np.array([1500.0, 20000.0])
        signal = _bound_model(LINEAR).predict_array_batch(_params(t1, 5000.0, 1.0), np)
        result = compute_t1_hifi(signal=self._as_image(signal), **LINEAR)
        np.testing.assert_array_equal(result.quality_mask.ravel(), [True, False])
        for param_map in (result.t1_map, result.m0_map, result.b1_map):
            values = param_map.values.ravel()
            assert np.isfinite(values[0])
            assert np.isnan(values[1])
            np.testing.assert_array_equal(param_map.quality_mask, result.quality_mask)

    def test_k_fa_on_bound_is_invalid(self) -> None:
        """A fit that ends on the k_fa bound is rejected, whatever its T1."""
        k_upper = _bound_model(LINEAR).get_bounds()["k_fa"][1]
        k_fa = np.array([1.0, 1.2 * k_upper])
        signal = _bound_model(LINEAR).predict_array_batch(
            _params(800.0, 5000.0, k_fa), np
        )
        result = compute_t1_hifi(signal=self._as_image(signal), **LINEAR)
        np.testing.assert_array_equal(result.quality_mask.ravel(), [True, False])
        assert np.isnan(result.t1_map.values.ravel()[1])
        assert np.isnan(result.b1_map.values.ravel()[1])

    def test_m0_on_bound_is_invalid(self) -> None:
        """A fit that ends on the M0 bound is rejected."""
        m0_upper = HIFISignalModel().get_bounds()["M0"][1]
        m0 = np.array([5000.0, 10.0 * m0_upper])
        signal = _bound_model(LINEAR).predict_array_batch(_params(800.0, m0, 1.0), np)
        result = compute_t1_hifi(signal=self._as_image(signal), **LINEAR)
        np.testing.assert_array_equal(result.quality_mask.ravel(), [True, False])
        assert np.isnan(result.m0_map.values.ravel()[1])

    def test_r2_map(self) -> None:
        """R-squared is reported for every fitted voxel and does not gate it."""
        rng = np.random.default_rng(161)
        t1 = np.array([800.0, 1500.0, 1200.0, 20000.0])
        signal = _bound_model(LINEAR).predict_array_batch(_params(t1, 5000.0, 1.0), np)
        signal[:, 1] += rng.normal(0.0, 20.0, 5)  # a poor fit, still fitted
        signal[0, 2] = np.nan  # not fitted
        result = compute_t1_hifi(signal=self._as_image(signal), **LINEAR)
        r2 = result.r2_map.values.ravel()
        assert result.r2_map.name == "r_squared"
        assert result.r2_map.symbol.isascii()
        np.testing.assert_allclose(r2[0], 1.0, atol=1e-9)
        assert 0.0 < r2[1] < 0.9999
        assert np.isnan(r2[2])
        # Rejected by the quality mask (T1 on its bound) but still reported.
        assert not result.quality_mask.ravel()[3]
        assert np.isfinite(r2[3])
        np.testing.assert_array_equal(
            result.r2_map.quality_mask.ravel(), [True, True, False, True]
        )

    def test_map_metadata(self) -> None:
        signal = _bound_model(LINEAR).predict_array_batch(
            _params(1000.0, 5000.0, 1.0), np
        )
        result = compute_t1_hifi(signal=self._as_image(signal), **LINEAR)
        assert (result.t1_map.name, result.t1_map.units) == ("T1", "ms")
        assert (result.m0_map.name, result.m0_map.units) == ("M0", "a.u.")
        assert (result.b1_map.name, result.b1_map.units) == ("k_fa", "1")
        for param_map in (result.t1_map, result.m0_map, result.b1_map):
            assert param_map.model_name == "DESPOT1-HIFI"
            assert "Deoni" in param_map.literature_reference


class TestHIFIValidation:
    """Input validation."""

    def test_dataset_and_signal_are_exclusive(self) -> None:
        signal = np.ones((2, 2, 2, 5))
        dataset = PerfusionDataset(
            data=signal,
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=np.arange(5, dtype=np.float64),
            acquisition_params=DCEAcquisitionParams(
                tr=5.4, flip_angles=list(LINEAR["flip_angles"])
            ),
        )
        with pytest.raises(DataValidationError, match="not both"):
            compute_t1_hifi(dataset, signal=signal, **LINEAR)

    def test_complex_input_is_rejected(self) -> None:
        with pytest.raises(DataValidationError, match="complex"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 5), dtype=complex), **LINEAR)

    def test_flip_angles_must_be_1d(self) -> None:
        kwargs = dict(LINEAR)
        kwargs["flip_angles"] = LINEAR["flip_angles"].reshape(1, 5)
        with pytest.raises(DataValidationError, match="1D"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 5)), **kwargs)

    @pytest.mark.parametrize("flip_angle", [0.0, -5.0, 180.0, 200.0, np.inf])
    def test_flip_angle_range(self, flip_angle: float) -> None:
        kwargs = dict(LINEAR)
        kwargs["flip_angles"] = np.array([5.0, 5.0, 2.0, 5.0, flip_angle])
        with pytest.raises(DataValidationError, match="flip angles"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 5)), **kwargs)

    def test_ir_flip_angle_must_be_below_90_degrees(self) -> None:
        kwargs = dict(LINEAR)
        kwargs["flip_angles"] = np.array([90.0, 5.0, 2.0, 5.0, 12.0])
        with pytest.raises(DataValidationError, match="below 90"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 5)), **kwargs)

    @pytest.mark.parametrize("tr", [0.0, -5.4, np.inf])
    def test_tr_must_be_positive_and_finite(self, tr: float) -> None:
        kwargs = dict(LINEAR)
        kwargs["tr"] = tr
        with pytest.raises(DataValidationError, match="tr must be"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 5)), **kwargs)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("ti", np.inf),
            ("ti", -1.0),
            ("n_readout", 160.5),
            ("n_readout", 0.0),
            ("recovery_delay", -1.0),
            ("kspace_centre", 1.5),
        ],
    )
    def test_ir_volume_description_is_validated(self, key: str, value: float) -> None:
        kwargs = dict(LINEAR)
        kwargs[key] = LINEAR[key].copy()
        kwargs[key][0] = value
        with pytest.raises(DataValidationError, match="IR-SPGR volumes need"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 5)), **kwargs)

    @pytest.mark.parametrize("fixed_k_fa", [0.0, -1.0, np.nan, np.inf, 18.0])
    def test_fixed_k_fa_must_be_within_bounds(self, fixed_k_fa: float) -> None:
        # LINEAR has 5 degree IR-SPGR readouts, so the cap is just below 18.
        with pytest.raises(DataValidationError, match="fixed k_fa"):
            compute_t1_hifi(
                signal=np.ones((2, 2, 2, 5)), fixed_k_fa=fixed_k_fa, **LINEAR
            )

    def test_requires_data(self) -> None:
        with pytest.raises(DataValidationError, match="dataset or signal"):
            compute_t1_hifi(**LINEAR)

    def test_requires_4d(self) -> None:
        with pytest.raises(DataValidationError, match="4D"):
            compute_t1_hifi(signal=np.ones((2, 2, 2)), **LINEAR)

    def test_volume_count_must_match_flip_angles(self) -> None:
        with pytest.raises(DataValidationError, match="flip angles"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 4)), **LINEAR)

    def test_per_volume_arrays_must_match(self) -> None:
        kwargs = dict(LINEAR)
        kwargs["ti"] = np.array([168.0, NAN])
        with pytest.raises(DataValidationError, match="one value per volume"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 5)), **kwargs)

    def test_free_k_fa_requires_ir_volume(self) -> None:
        with pytest.raises(DataValidationError, match="IR-SPGR"):
            compute_t1_hifi(
                signal=np.ones((2, 2, 2, 3)), flip_angles=[2.0, 5.0, 12.0], tr=5.4
            )

    def test_too_few_volumes(self) -> None:
        keep = np.array([0, 2])
        kwargs = {key: value[keep] for key, value in LINEAR.items()}
        with pytest.raises(DataValidationError, match="cannot determine"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 2)), **kwargs)

    def test_ir_volume_needs_readout_description(self) -> None:
        kwargs = dict(LINEAR)
        kwargs["n_readout"] = None
        with pytest.raises(DataValidationError, match="n_readout"):
            compute_t1_hifi(signal=np.ones((2, 2, 2, 5)), **kwargs)

    def test_mask_shape(self) -> None:
        with pytest.raises(DataValidationError, match="mask shape"):
            compute_t1_hifi(
                signal=np.ones((2, 2, 2, 5)), mask=np.ones((3, 2, 2), bool), **LINEAR
            )
