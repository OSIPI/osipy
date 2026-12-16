"""Integration tests for IVIM pipeline.

Tests the complete IVIM analysis workflow from multi-b-value diffusion
data through parameter estimation for D, D*, and f.

User Story 4: Researcher analyzes multi-b-value diffusion data to separate
true diffusion (D) from pseudo-diffusion (D*) and estimate perfusion
fraction (f) using segmented IVIM fitting.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import LMFitterConfig
from osipy.ivim import (
    IVIM_FITTING_METHODS,
    IVIM_MODELS,
    BayesianFittingConfig,
    FullFittingConfig,
    SegmentedFittingConfig,
    SimplifiedModelConfig,
    fit_ivim,
)
from osipy.ivim.models import IVIMBiexponentialModel
from osipy.ivim.models.binding import BoundIVIMModel
from osipy.pipeline import run_analysis
from osipy.pipeline.ivim_pipeline import IVIMPipeline, IVIMPipelineConfig


@pytest.fixture
def synthetic_ivim_data() -> dict:
    """Create synthetic IVIM data for integration testing."""
    np.random.seed(42)

    # Dimensions
    nx, ny, nz = 16, 16, 4

    # b-values (typical IVIM protocol)
    b_values = np.array([0, 10, 20, 30, 50, 80, 100, 150, 200, 400, 600, 800])

    # Ground truth parameters
    s0_true = np.random.uniform(900, 1100, (nx, ny, nz))
    d_true = np.random.uniform(0.8e-3, 1.5e-3, (nx, ny, nz))  # mm²/s
    d_star_true = np.random.uniform(8e-3, 25e-3, (nx, ny, nz))  # mm²/s
    f_true = np.random.uniform(0.05, 0.25, (nx, ny, nz))

    # Generate signal using bi-exponential model
    # S(b) = S0 × ((1-f) × exp(-b×D) + f × exp(-b×D*))
    signal = np.zeros((nx, ny, nz, len(b_values)))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                s0 = s0_true[i, j, k]
                d = d_true[i, j, k]
                d_star = d_star_true[i, j, k]
                f = f_true[i, j, k]

                s = s0 * (
                    (1 - f) * np.exp(-b_values * d) + f * np.exp(-b_values * d_star)
                )
                signal[i, j, k, :] = s

    # Add Rician noise (approximated as Gaussian for high SNR)
    snr = 50
    noise_std = s0_true.mean() / snr
    signal += np.random.randn(*signal.shape) * noise_std
    signal = np.maximum(signal, 0)  # Ensure non-negative

    mask = np.ones((nx, ny, nz), dtype=bool)

    return {
        "signal": signal,
        "b_values": b_values,
        "s0_true": s0_true,
        "d_true": d_true,
        "d_star_true": d_star_true,
        "f_true": f_true,
        "mask": mask,
        "shape": (nx, ny, nz),
    }


def _fit_subset(data: dict, fitting="segmented"):
    """Fit a small region (for speed). Return the result and the region mask."""
    mask = data["mask"][:4, :4, :2]
    result = fit_ivim(
        signal=data["signal"][:4, :4, :2, :],
        b_values=data["b_values"],
        fitting=fitting,
        mask=mask,
    )
    return result, mask


class TestIVIMPipelineIntegration:
    """Integration tests for IVIM pipeline."""

    @pytest.mark.parametrize(
        "fitting",
        ["segmented", "full", BayesianFittingConfig(compute_uncertainty=True)],
        ids=["segmented", "full", "bayesian"],
    )
    def test_ivim_fitting(self, synthetic_ivim_data: dict, fitting) -> None:
        """Test segmented, simultaneous and Bayesian IVIM fitting."""
        result, _ = _fit_subset(synthetic_ivim_data, fitting)

        # Check all outputs present
        assert result is not None
        assert result.d_map is not None
        assert result.d_star_map is not None
        assert result.f_map is not None
        assert result.quality_mask is not None

    def test_physiological_bounds(self, synthetic_ivim_data: dict) -> None:
        """Test that physiological bounds are applied."""
        result, mask = _fit_subset(synthetic_ivim_data)

        # D should be in physiological range (0-5 x10^-3 mm²/s)
        d_values = result.d_map.values[mask]
        # Values are stored in x10^-3 mm²/s
        assert np.all(d_values >= 0), "D should be non-negative"
        assert np.all(d_values <= 5), "D should be <= 5 x10^-3 mm²/s"

        # f should be 0-1 (or 0-0.5 for strict bounds)
        f_values = result.f_map.values[mask]
        assert np.all(f_values >= 0), "f should be non-negative"
        assert np.all(f_values <= 1), "f should be <= 1"

    def test_full_ivim_pipeline_segmented(self, synthetic_ivim_data: dict) -> None:
        """Test complete IVIM pipeline with segmented fitting."""
        # Step 1: Fit IVIM model
        fitting = SegmentedFittingConfig(
            b_threshold=200.0,  # b-value threshold for the initial estimates
            bounds={
                "D": (0.1e-3, 4.0e-3),
                "D*": (5.0e-3, 100.0e-3),
                "f": (0.0, 0.5),
            },
        )

        result, mask = _fit_subset(synthetic_ivim_data, fitting)

        assert result.d_map is not None, "D map not generated"
        assert result.d_star_map is not None, "D* map not generated"
        assert result.f_map is not None, "f map not generated"

        # Step 2: Check parameter recovery (with tolerance)
        # D should correlate with true values
        d_estimated = result.d_map.values[mask] / 1e3  # Convert to mm²/s
        d_truth = synthetic_ivim_data["d_true"][:4, :4, :2][mask]

        # At least positive correlation
        if np.std(d_estimated) > 0 and np.std(d_truth) > 0:
            corr = np.corrcoef(d_estimated.flatten(), d_truth.flatten())[0, 1]
            assert corr > 0, "D estimates should correlate with truth"

    def test_bi_exponential_model(self) -> None:
        """Test bi-exponential model implementation."""
        model = IVIMBiexponentialModel()

        b_values = np.array([0, 50, 100, 200, 500, 800])
        s0 = 1000.0
        d = 1.0e-3
        d_star = 15.0e-3
        f = 0.1

        params = {"S0": s0, "D": d, "D*": d_star, "f": f}
        signal = model.predict(b_values, params)

        assert len(signal) == len(b_values)
        assert signal[0] == pytest.approx(s0, rel=1e-10)  # At b=0
        assert signal[-1] < signal[0]  # Decay


class TestIVIMOutputValidation:
    """Test IVIM output format and units."""

    def test_d_units(self, synthetic_ivim_data: dict) -> None:
        """Test that D is in correct units (x10^-3 mm²/s)."""
        result, _ = _fit_subset(synthetic_ivim_data)

        # D should be reported in x10^-3 mm²/s
        assert "mm" in result.d_map.units.lower()

    def test_d_star_larger_than_d(self, synthetic_ivim_data: dict) -> None:
        """Test that D* > D (physiological constraint)."""
        result, mask = _fit_subset(synthetic_ivim_data)

        d = result.d_map.values[mask]
        d_star = result.d_star_map.values[mask]

        # D* should generally be larger than D
        # Allow some fitting failures
        ratio_correct = np.sum(d_star > d) / len(d)
        assert ratio_correct > 0.8, "D* should be > D for most voxels"

    def test_f_dimensionless(self, synthetic_ivim_data: dict) -> None:
        """Test that f is dimensionless."""
        result, _ = _fit_subset(synthetic_ivim_data)

        # f should be dimensionless (empty units or "fraction")
        assert result.f_map.units == "" or "fraction" in result.f_map.units.lower()

    def test_parameter_map_structure(self, synthetic_ivim_data: dict) -> None:
        """Test that parameter maps have required structure."""
        result, _ = _fit_subset(synthetic_ivim_data)

        # Check ParameterMap structure
        for param_map in [result.d_map, result.d_star_map, result.f_map]:
            assert hasattr(param_map, "name")
            assert hasattr(param_map, "symbol")
            assert hasattr(param_map, "units")
            assert hasattr(param_map, "values")
            assert hasattr(param_map, "affine")
            assert param_map.affine.shape == (4, 4)


class TestIVIMPipelineRegistryConfig:
    """Tests for the registry-driven IVIM config wiring (config -> pipeline)."""

    @staticmethod
    def _synthetic_biexp(seed: int = 7):
        """Generate a small noisy bi-exponential IVIM dataset."""
        rng = np.random.default_rng(seed)
        b = np.array([0, 10, 20, 30, 50, 80, 100, 150, 200, 400, 600, 800], dtype=float)
        nx, ny, nz = 4, 4, 2
        s0 = rng.uniform(900, 1100, (nx, ny, nz))
        d = rng.uniform(0.8e-3, 1.5e-3, (nx, ny, nz))
        dstar = rng.uniform(8e-3, 25e-3, (nx, ny, nz))
        f = rng.uniform(0.05, 0.25, (nx, ny, nz))
        sig = s0[..., None] * (
            (1 - f[..., None]) * np.exp(-b * d[..., None])
            + f[..., None] * np.exp(-b * dstar[..., None])
        )
        sig = sig + rng.standard_normal(sig.shape) * 5.0
        return sig, b

    def test_simplified_model_selectable_and_fits(self) -> None:
        """The simplified model is selectable via config and produces fits."""
        sig, b = self._synthetic_biexp(seed=11)
        cfg = IVIMPipelineConfig(model="simplified", fitting="segmented")
        result = IVIMPipeline(cfg).run(sig, b)
        qmask = result.fit_result.quality_mask
        assert int(qmask.sum()) > 0
        d_vals = result.fit_result.d_map.values[qmask]
        assert np.all(d_vals > 0)
        # simplified model has no D*; the pipeline still produces a D* map
        # (zeros) so downstream consumers see a uniform interface.
        assert result.fit_result.d_star_map is not None

    def test_all_fitting_methods_run_through_pipeline(self) -> None:
        """segmented / full / bayesian all run via the pipeline config."""
        sig, b = self._synthetic_biexp(seed=3)
        for method in IVIM_FITTING_METHODS.names():
            cfg = IVIMPipelineConfig(fitting=method)
            result = IVIMPipeline(cfg).run(sig, b)
            assert int(result.fit_result.quality_mask.sum()) > 0

    def test_initial_guess_seeds_the_fit(self) -> None:
        """A user initial_guess reaches the optimizer (seeds the starting D/f)."""

        sig, b = self._synthetic_biexp(seed=5)
        guess = {"D": 2.0e-3, "f": 0.3}
        cfg = IVIMPipelineConfig(fitting=SegmentedFittingConfig(initial_guess=guess))

        seen: dict[str, object] = {}
        original_init = BoundIVIMModel.__init__

        def spy_init(self, *args, **kwargs):
            seen["initial_guess"] = kwargs.get("initial_guess")
            return original_init(self, *args, **kwargs)

        with patch.object(BoundIVIMModel, "__init__", spy_init):
            IVIMPipeline(cfg).run(sig, b)

        # The configured initial guess flows through to BoundIVIMModel.
        assert seen.get("initial_guess") == guess

    def test_initial_guess_changes_starting_point(self) -> None:
        """get_initial_guess_batch honors the override in place of data-driven seed."""
        sig, b = self._synthetic_biexp(seed=9)
        obs = sig.reshape(-1, sig.shape[-1]).T  # (n_b, n_voxels)

        model = IVIMBiexponentialModel()
        bm_default = BoundIVIMModel(model, b, b_threshold=200.0)
        bm_override = BoundIVIMModel(
            model, b, b_threshold=200.0, initial_guess={"D": 2.5e-3, "f": 0.33}
        )
        g0 = bm_default.get_initial_guess_batch(obs, np)
        g1 = bm_override.get_initial_guess_batch(obs, np)

        free = bm_default.parameters
        d_idx = free.index("D")
        f_idx = free.index("f")
        assert np.allclose(g1[d_idx, :], 2.5e-3)
        assert np.allclose(g1[f_idx, :], 0.33)
        # Unspecified parameters keep their data-driven guess.
        s0_idx = free.index("S0")
        assert np.allclose(g0[s0_idx, :], g1[s0_idx, :])


class TestIVIMPipelineConfigSelections:
    """``IVIMPipelineConfig`` resolves its selections through the registries."""

    def test_defaults_resolve_to_config_instances(self) -> None:
        config = IVIMPipelineConfig()
        assert config.model == IVIM_MODELS.to_config("biexponential")
        assert config.fitting == SegmentedFittingConfig()
        assert config.fitting.fitter == LMFitterConfig(max_iterations=500)
        assert config.normalize_signal is True

    def test_names_resolve_to_config_instances(self) -> None:
        config = IVIMPipelineConfig(model="simplified", fitting="bayesian")
        assert config.model == SimplifiedModelConfig()
        assert config.fitting == BayesianFittingConfig()

    def test_config_instances_are_kept(self) -> None:
        model = SimplifiedModelConfig(b_threshold=150.0)
        fitting = FullFittingConfig(bounds={"D": (1e-4, 3e-3)})
        config = IVIMPipelineConfig(model=model, fitting=fitting)
        assert config.model is model
        assert config.fitting is fitting

    @pytest.mark.parametrize(
        ("field", "kind"),
        [("model", "IVIM model"), ("fitting", "IVIM fitting method")],
    )
    def test_unknown_name_raises(self, field: str, kind: str) -> None:
        with pytest.raises(DataValidationError, match=f"Unknown {kind} 'nope'"):
            IVIMPipelineConfig(**{field: "nope"})

    @pytest.mark.parametrize("field", ["model", "fitting"])
    def test_wrong_config_type_raises(self, field: str) -> None:
        # A config of the other IVIM registry.
        wrong = (
            SegmentedFittingConfig() if field == "model" else SimplifiedModelConfig()
        )
        with pytest.raises(DataValidationError):
            IVIMPipelineConfig(**{field: wrong})

    @pytest.mark.parametrize("field", ["model", "fitting"])
    def test_mapping_is_rejected(self, field: str) -> None:
        with pytest.raises(TypeError):
            IVIMPipelineConfig(**{field: {"method": "segmented"}})

    @pytest.mark.parametrize(
        "old_field",
        [
            "fitting_method",
            "signal_model",
            "b_threshold",
            "bounds",
            "initial_guess",
            "max_iterations",
            "tolerance",
            "bayesian_params",
            "output_dir",
        ],
    )
    def test_removed_flat_fields_are_rejected(self, old_field: str) -> None:
        with pytest.raises(TypeError):
            IVIMPipelineConfig(**{old_field: None})

    @pytest.mark.parametrize("option", ["bounds", "initial_guess"])
    def test_unknown_parameter_name_raises_when_the_config_is_built(
        self, option: str
    ) -> None:
        value = (2e-3, 0.1) if option == "bounds" else 0.01
        with pytest.raises(DataValidationError, match=r"D_star.*Valid: S0, D, D\*, f"):
            IVIMPipelineConfig(
                fitting=SegmentedFittingConfig(**{option: {"D_star": value}})
            )
        fitting = SegmentedFittingConfig(**{option: {"D*": value}})
        IVIMPipelineConfig(fitting=fitting)
        with pytest.raises(DataValidationError, match="Valid: S0, D, f"):
            IVIMPipelineConfig(model="simplified", fitting=fitting)


class TestIVIMPipelineOptions:
    """An option of the pipeline config changes the pipeline result."""

    @staticmethod
    def _d_map(ivim_dro: dict, **config: object) -> np.ndarray:

        signal = ivim_dro["signal"][8:24, 8:24, :1].astype(float)
        mask = ivim_dro["mask"][8:24, 8:24, :1]
        result = IVIMPipeline(IVIMPipelineConfig(**config)).run(  # type: ignore[arg-type]
            signal, ivim_dro["b_values"].astype(float), mask=mask
        )
        return np.asarray(result.fit_result.d_map.values)

    def test_model_selection(self, ivim_dro: dict) -> None:
        default = self._d_map(ivim_dro)
        assert not np.allclose(default, self._d_map(ivim_dro, model="simplified"))

    def test_model_option(self, ivim_dro: dict) -> None:
        default = self._d_map(ivim_dro, model="simplified")
        changed = self._d_map(ivim_dro, model=SimplifiedModelConfig(b_threshold=50.0))
        assert not np.allclose(default, changed, rtol=1e-3)

    def test_fitting_selection(self, ivim_dro: dict) -> None:
        default = self._d_map(ivim_dro)
        assert not np.array_equal(default, self._d_map(ivim_dro, fitting="full"))
        assert not np.array_equal(default, self._d_map(ivim_dro, fitting="bayesian"))

    def test_nested_fitter_option(self, ivim_dro: dict) -> None:
        default = self._d_map(ivim_dro)
        changed = self._d_map(
            ivim_dro, fitting=SegmentedFittingConfig(fitter={"max_iterations": 2})
        )
        assert not np.allclose(default, changed, rtol=1e-3)

    def test_normalize_signal(self, ivim_dro: dict) -> None:
        signal = 500.0 * ivim_dro["signal"][8:24, 8:24, :1].astype(float)
        b_values = ivim_dro["b_values"].astype(float)
        s0 = {}
        for flag in (True, False):
            config = IVIMPipelineConfig(normalize_signal=flag)
            result = IVIMPipeline(config).run(signal, b_values)
            s0[flag] = float(np.median(result.fit_result.s0_map.values))
        assert s0[True] == pytest.approx(1.0, rel=0.1)
        assert s0[False] == pytest.approx(500.0, rel=0.1)

    def test_run_analysis_accepts_the_selections(self, ivim_dro: dict) -> None:
        signal = ivim_dro["signal"][8:24, 8:24, :1].astype(float)
        mask = ivim_dro["mask"][8:24, 8:24, :1]
        b_values = ivim_dro["b_values"].astype(float)

        def d_map(**kwargs: object) -> np.ndarray:
            result = run_analysis(
                signal, modality="ivim", b_values=b_values, mask=mask, **kwargs
            )
            return np.asarray(result.parameter_maps["D"].values)

        default = d_map()
        np.testing.assert_array_equal(default, self._d_map(ivim_dro))
        np.testing.assert_array_equal(
            d_map(model="simplified", fitting="bayesian"),
            self._d_map(ivim_dro, model="simplified", fitting="bayesian"),
        )
        fitting = FullFittingConfig(fitter={"max_iterations": 2})
        np.testing.assert_array_equal(
            d_map(fitting=fitting), self._d_map(ivim_dro, fitting=fitting)
        )
        assert not np.array_equal(default, d_map(fitting=fitting))
        with pytest.raises(DataValidationError, match="Unknown IVIM model"):
            d_map(model="nope")
