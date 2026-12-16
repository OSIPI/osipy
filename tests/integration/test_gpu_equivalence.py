"""Integration tests for GPU/CPU numerical equivalence.

Tests that GPU-accelerated operations produce numerically equivalent
results to CPU implementations across all modalities.

This test suite verifies:
- GPU array handling (to_gpu, to_numpy)
- DCE T1 mapping GPU equivalence
- DSC deconvolution GPU array handling
- Convolution module GPU support
- Numerical tolerance across operations
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from osipy.common.backend import (
    GPUConfig,
    get_array_module,
    get_backend,
    is_gpu_available,
    set_backend,
    to_gpu,
    to_numpy,
)

# Skip all tests if GPU is not available
pytestmark = pytest.mark.skipif(
    not is_gpu_available(), reason="GPU (CuPy) not available"
)


class TestGPUArrayHandling:
    """Test basic GPU array handling utilities."""

    def test_to_gpu_creates_cupy_array(self):
        """Test that to_gpu creates a CuPy array."""
        import cupy as cp

        data = np.random.randn(100, 100).astype(np.float32)
        gpu_data = to_gpu(data)

        assert isinstance(gpu_data, cp.ndarray)
        assert gpu_data.shape == data.shape
        assert gpu_data.dtype == data.dtype

    def test_to_numpy_from_cupy(self):
        """Test that to_numpy converts CuPy array back to NumPy."""
        import cupy as cp

        gpu_data = cp.random.randn(100, 100).astype(cp.float32)
        cpu_data = to_numpy(gpu_data)

        assert isinstance(cpu_data, np.ndarray)
        assert cpu_data.shape == gpu_data.shape

    def test_to_numpy_passthrough_for_numpy(self):
        """Test that to_numpy returns NumPy arrays unchanged."""
        data = np.random.randn(50, 50)
        result = to_numpy(data)

        assert result is data  # Same object

    def test_get_array_module_numpy(self):
        """Test get_array_module returns numpy for NumPy arrays."""
        data = np.random.randn(10, 10)
        xp = get_array_module(data)

        assert xp is np

    def test_get_array_module_cupy(self):
        """Test get_array_module returns cupy for CuPy arrays."""
        import cupy as cp

        data = cp.random.randn(10, 10)
        xp = get_array_module(data)

        assert xp is cp


class TestDCET1MappingGPUEquivalence:
    """Test DCE T1 mapping GPU/CPU equivalence."""

    @pytest.fixture
    def vfa_data(self):
        """Create synthetic VFA data."""
        np.random.seed(42)
        nx, ny, nz = 16, 16, 4
        n_flip_angles = 5

        # Known T1 values
        t1_true = np.random.uniform(800, 1500, (nx, ny, nz))

        # Flip angles and TR
        flip_angles = np.array([2, 5, 10, 15, 20], dtype=np.float64)
        tr = 5.0  # ms

        # Generate SPGR signal
        signal = np.zeros((nx, ny, nz, n_flip_angles))
        m0 = 1000.0

        for i, fa in enumerate(flip_angles):
            fa_rad = np.radians(fa)
            e1 = np.exp(-tr / t1_true)
            sin_a = np.sin(fa_rad)
            cos_a = np.cos(fa_rad)
            signal[..., i] = m0 * sin_a * (1 - e1) / (1 - e1 * cos_a)

        # Add noise
        signal += np.random.randn(*signal.shape) * 5

        return {
            "signal": signal.astype(np.float64),
            "flip_angles": flip_angles,
            "tr": tr,
            "t1_true": t1_true,
        }

    def test_vfa_t1_gpu_cpu_equivalence(self, vfa_data):
        """Test VFA T1 mapping produces equivalent results on GPU and CPU."""
        from osipy.common.dataset import PerfusionDataset
        from osipy.common.types import DCEAcquisitionParams, Modality
        from osipy.dce.t1_mapping import compute_t1_map

        # Create dataset with CPU data
        # Note: VFA data is 4D but each volume is at different flip angle, not time
        # For T1 mapping, time_points correspond to flip angle acquisitions
        params = DCEAcquisitionParams(
            flip_angles=vfa_data["flip_angles"].tolist(),
            tr=vfa_data["tr"],
        )

        # Time points for VFA (one per flip angle)
        time_points = np.arange(len(vfa_data["flip_angles"]), dtype=np.float64)

        dataset_cpu = PerfusionDataset(
            data=vfa_data["signal"],
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=time_points,
            acquisition_params=params,
        )

        # Compute on CPU
        result_cpu = compute_t1_map(dataset_cpu, method="vfa")
        t1_cpu = result_cpu.t1_map.values

        # Create dataset with GPU data
        gpu_signal = to_gpu(vfa_data["signal"])

        dataset_gpu = PerfusionDataset(
            data=to_numpy(gpu_signal),  # Dataset requires NumPy, GPU accel is internal
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=time_points,
            acquisition_params=params,
        )

        # Force GPU by converting data internally
        dataset_gpu._data = gpu_signal

        # Compute on GPU
        result_gpu = compute_t1_map(dataset_gpu, method="vfa")
        t1_gpu = result_gpu.t1_map.values  # Should be NumPy from to_numpy in function

        # Compare results - should be very close
        valid_mask = np.isfinite(t1_cpu) & np.isfinite(t1_gpu)
        assert_allclose(
            t1_cpu[valid_mask],
            t1_gpu[valid_mask],
            rtol=1e-5,
            atol=1e-3,
            err_msg="VFA T1 GPU/CPU results differ",
        )


class TestDSCDeconvolutionGPUHandling:
    """Test DSC deconvolution GPU array handling."""

    @pytest.fixture
    def dsc_data(self):
        """Create synthetic DSC data."""
        np.random.seed(123)
        n_time = 60
        t = np.linspace(0, 60, n_time)  # seconds

        # Gamma variate AIF
        alpha, beta = 3.0, 0.5
        aif = (t**alpha) * np.exp(-t / beta)
        aif = aif / np.max(aif)

        # Exponential residue function
        residue = np.exp(-t / 5.0)

        # Create tissue concentration via convolution
        dt = t[1] - t[0]
        tissue = np.convolve(aif, residue)[:n_time] * dt

        # Create 4D data (small volume)
        nx, ny, nz = 4, 4, 2
        concentration = np.zeros((nx, ny, nz, n_time))
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    scale = 0.5 + 0.5 * np.random.rand()
                    concentration[i, j, k, :] = tissue * scale

        return {
            "concentration": concentration.astype(np.float64),
            "aif": aif.astype(np.float64),
            "time": t.astype(np.float64),
        }

    def test_svd_deconvolution_accepts_gpu_arrays(self, dsc_data):
        """Test that SVD deconvolution accepts GPU arrays without error."""
        from osipy.dsc.deconvolution import DECONVOLUTION_METHODS

        # Convert to GPU arrays
        gpu_conc = to_gpu(dsc_data["concentration"])
        gpu_aif = to_gpu(dsc_data["aif"])
        gpu_time = to_gpu(dsc_data["time"])

        # Should not raise - GPU arrays handled internally
        deconvolver = DECONVOLUTION_METHODS.create("oSVD")
        result = deconvolver.deconvolve(gpu_conc, gpu_aif, gpu_time)

        # Results should stay on GPU (xp pattern), convert to numpy for validation
        cbf_np = to_numpy(result.cbf)
        mtt_np = to_numpy(result.mtt)
        assert isinstance(cbf_np, np.ndarray)
        assert isinstance(mtt_np, np.ndarray)
        assert cbf_np.shape == dsc_data["concentration"].shape[:-1]

    @pytest.mark.parametrize("method", ["sSVD", "cSVD", "oSVD", "tikhonov"])
    def test_svd_gpu_cpu_results_equivalent(self, dsc_data, method):
        """Test each deconvolver gives same results for GPU and CPU input."""
        from osipy.dsc.deconvolution import DECONVOLUTION_METHODS

        deconvolver = DECONVOLUTION_METHODS.create(method)

        # CPU computation
        result_cpu = deconvolver.deconvolve(
            dsc_data["concentration"],
            dsc_data["aif"],
            dsc_data["time"],
        )

        # GPU input computation
        gpu_conc = to_gpu(dsc_data["concentration"])
        gpu_aif = to_gpu(dsc_data["aif"])
        gpu_time = to_gpu(dsc_data["time"])

        result_gpu = deconvolver.deconvolve(gpu_conc, gpu_aif, gpu_time)

        # GPU SVD (cuSOLVER) and CPU SVD (LAPACK) use different algorithms
        # and parallel reductions, so results differ at ~1e-12 level for
        # well-conditioned matrices. Use rtol=1e-6 for robust comparison.
        assert_allclose(
            result_cpu.cbf,
            to_numpy(result_gpu.cbf),
            rtol=1e-6,
            err_msg="SVD CBF GPU/CPU results differ",
        )
        assert_allclose(
            result_cpu.mtt,
            to_numpy(result_gpu.mtt),
            rtol=1e-6,
            err_msg="SVD MTT GPU/CPU results differ",
        )


class TestDSCLeakageAndNormalizationGPUEquivalence:
    """Leakage correction and normalization give the CPU result on cupy."""

    @pytest.fixture
    def leakage_data(self):
        """Curves with a known leakage, as numpy arrays."""
        rng = np.random.default_rng(11)
        n_time = 60
        time = np.arange(n_time) * 1.5
        shifted = time - 15.0
        aif = np.where(shifted > 0, shifted**3.0 * np.exp(-shifted / 1.5), 0.0)
        aif = aif / aif.max() * 5.0
        aif_integral = np.cumsum(aif) * 1.5
        shape = (8, 8, 4)
        k1 = rng.uniform(0.0, 0.3, shape)
        k2 = rng.uniform(0.0, 0.05, shape)
        delta_r2 = (
            rng.uniform(0.5, 1.0, shape)[..., np.newaxis] * aif
            + k1[..., np.newaxis] * aif
            + k2[..., np.newaxis] * aif_integral
            + rng.normal(0.0, 0.01, (*shape, n_time))
        )
        mask = np.ones(shape, dtype=bool)
        mask[0] = False
        return {"delta_r2": delta_r2, "aif": aif, "time": time, "mask": mask}

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"use_t1_correction": False},
            {"use_t2_correction": False},
            {"fitting_range": (8, 50)},
        ],
        ids=["default", "no_t1", "no_t2", "fitting_range"],
    )
    def test_bsw_gpu_cpu_results_equivalent(self, leakage_data, options):
        import cupy as cp

        from osipy.dsc import BSWConfig, correct_leakage

        method = BSWConfig(**options)
        d = leakage_data
        cpu = correct_leakage(d["delta_r2"], d["aif"], d["time"], d["mask"], method)
        gpu = correct_leakage(
            to_gpu(d["delta_r2"]),
            to_gpu(d["aif"]),
            to_gpu(d["time"]),
            to_gpu(d["mask"]),
            method,
        )

        assert isinstance(gpu.corrected_delta_r2, cp.ndarray)
        assert isinstance(gpu.k1, cp.ndarray)
        for name in ("corrected_delta_r2", "k1", "k2", "reference_curve", "residual"):
            assert_allclose(
                to_numpy(getattr(gpu, name)),
                getattr(cpu, name),
                rtol=1e-9,
                atol=1e-10,
                err_msg=f"BSW {name} GPU/CPU results differ",
            )

    def test_bsw_reference_mask_on_gpu(self, leakage_data):
        from osipy.dsc import correct_leakage

        d = leakage_data
        reference_mask = np.zeros(d["mask"].shape, dtype=bool)
        reference_mask[1:3] = True
        cpu = correct_leakage(
            d["delta_r2"], d["aif"], d["time"], d["mask"], reference_mask=reference_mask
        )
        gpu = correct_leakage(
            to_gpu(d["delta_r2"]),
            to_gpu(d["aif"]),
            to_gpu(d["time"]),
            to_gpu(d["mask"]),
            reference_mask=to_gpu(reference_mask),
        )
        assert_allclose(to_numpy(gpu.k2), cpu.k2, rtol=1e-9, atol=1e-10)

    def test_no_leakage_correction_on_gpu(self, leakage_data):
        import cupy as cp

        from osipy.dsc import correct_leakage

        d = leakage_data
        gpu_delta_r2 = to_gpu(d["delta_r2"])
        gpu = correct_leakage(
            gpu_delta_r2, to_gpu(d["aif"]), to_gpu(d["time"]), method="none"
        )

        assert gpu.corrected_delta_r2 is gpu_delta_r2
        assert isinstance(gpu.k1, cp.ndarray)
        assert isinstance(gpu.k2, cp.ndarray)
        assert gpu.k1.shape == d["mask"].shape
        assert not bool(cp.any(gpu.k1)) and not bool(cp.any(gpu.k2))

    @pytest.mark.parametrize("method", ["mean", "median", "robust_mean"])
    def test_normalizer_gpu_cpu_results_equivalent(self, method):
        from osipy.dsc import NORMALIZATION_METHODS

        rng = np.random.default_rng(5)
        values = rng.lognormal(mean=0.5, sigma=0.6, size=2000)
        normalizer = NORMALIZATION_METHODS.create(method)

        cpu = normalizer.reference_value(values)
        gpu = normalizer.reference_value(to_gpu(values))

        assert isinstance(gpu, float)
        assert gpu == pytest.approx(cpu, rel=1e-12)


class TestConvolutionGPUEquivalence:
    """Test convolution module GPU/CPU equivalence."""

    def test_expconv_gpu_cpu_equivalence(self):
        """Test exponential convolution GPU/CPU equivalence."""
        from osipy.common.convolution import expconv

        np.random.seed(42)
        n = 200
        t = np.linspace(0, 20, n)
        f = np.exp(-t / 3)
        T = 5.0

        # CPU computation
        result_cpu = expconv(f, T, t)

        # GPU computation
        f_gpu = to_gpu(f)
        t_gpu = to_gpu(t)
        result_gpu = expconv(f_gpu, T, t_gpu)

        # Convert result to CPU for comparison
        result_gpu_np = to_numpy(result_gpu)

        assert_allclose(
            result_cpu,
            result_gpu_np,
            rtol=1e-10,
            err_msg="expconv GPU/CPU results differ",
        )

    def test_expconv_batch_gpu_cpu_equivalence(self):
        """Test exponential convolution with an array of time constants."""
        from osipy.common.convolution import expconv

        t = np.linspace(0, 20, 200)
        f = np.exp(-t / 3)
        T = np.array([0.0, 0.5, 5.0, 1e15, np.inf])

        result_cpu = expconv(f, T, t)
        result_gpu = expconv(to_gpu(f), to_gpu(T), to_gpu(t))

        assert_allclose(
            result_cpu,
            to_numpy(result_gpu),
            rtol=1e-10,
            atol=1e-300,
            err_msg="expconv GPU/CPU results differ for an array of T",
        )


class TestFitToftsGPUHandling:
    """Test DCE model prediction with GPU array handling."""

    @pytest.fixture
    def dce_fitting_data(self):
        """Create synthetic DCE data for fitting tests."""
        np.random.seed(42)
        n_time = 60
        t = np.linspace(0, 360, n_time)  # seconds

        # Parker AIF - get concentration array
        from osipy.common.aif.population import ParkerAIF

        parker = ParkerAIF()
        aif_obj = parker(t)
        aif = aif_obj.concentration  # Get the concentration array

        return {
            "aif": aif.astype(np.float64),
            "time": t.astype(np.float64),
        }

    def test_tofts_model_prediction_with_gpu_arrays(self, dce_fitting_data):
        """Test that ToftsModel.predict works with GPU arrays."""
        from osipy.dce.models import ToftsModel

        model = ToftsModel()
        params_arr = np.array([0.1, 0.2])  # [Ktrans, ve]

        # CPU prediction
        ct_cpu = model.predict(
            dce_fitting_data["time"],
            dce_fitting_data["aif"],
            params_arr,
            np,
        )

        # GPU prediction
        import cupy as cp

        gpu_time = to_gpu(dce_fitting_data["time"])
        gpu_aif = to_gpu(dce_fitting_data["aif"])

        ct_gpu = model.predict(gpu_time, gpu_aif, cp.asarray(params_arr), cp)
        ct_gpu_np = to_numpy(ct_gpu)

        # Results should be equivalent
        assert_allclose(
            ct_cpu,
            ct_gpu_np,
            rtol=1e-6,
            err_msg="Tofts model GPU/CPU predictions differ",
        )

    def test_extended_tofts_prediction_with_gpu_arrays(self, dce_fitting_data):
        """Test that ExtendedToftsModel.predict works with GPU arrays."""
        from osipy.dce.models import ExtendedToftsModel

        model = ExtendedToftsModel()
        params_arr = np.array([0.1, 0.2, 0.05])  # [Ktrans, ve, vp]

        # CPU prediction
        ct_cpu = model.predict(
            dce_fitting_data["time"],
            dce_fitting_data["aif"],
            params_arr,
            np,
        )

        # GPU prediction
        import cupy as cp

        gpu_time = to_gpu(dce_fitting_data["time"])
        gpu_aif = to_gpu(dce_fitting_data["aif"])

        ct_gpu = model.predict(gpu_time, gpu_aif, cp.asarray(params_arr), cp)
        ct_gpu_np = to_numpy(ct_gpu)

        # Results should be equivalent
        assert_allclose(
            ct_cpu,
            ct_gpu_np,
            rtol=1e-6,
            err_msg="Extended Tofts model GPU/CPU predictions differ",
        )


class TestASLGPUEquivalence:
    """Test GPU/CPU equivalence of the ASL M0 calibration and difference methods."""

    @pytest.fixture
    def asl_data(self):
        """Interleaved control/label series, M0 image and mask."""
        rng = np.random.default_rng(42)
        shape = (8, 8, 4)
        m0 = rng.uniform(800.0, 1200.0, shape)
        delta_m = rng.uniform(5.0, 15.0, shape)
        n_pairs = 5
        series = np.empty((*shape, 2 * n_pairs))
        for k in range(2 * n_pairs):
            baseline = m0 + 0.3 * k**2 + rng.normal(0.0, 1.0, shape)
            series[..., k] = baseline - (delta_m if k % 2 else 0.0)
        mask = np.ones(shape, dtype=bool)
        mask[:2] = False
        return {
            "series": series,
            "context": ["control", "label"] * n_pairs,
            "m0": m0,
            "delta_m": delta_m,
            "mask": mask,
        }

    @pytest.mark.parametrize("method", ["pairwise", "surround", "mean"])
    def test_difference_method_gpu_cpu_equivalence(self, asl_data, method):
        """Each registered difference method gives equal CPU and GPU results."""
        from osipy.asl import compute_control_label_difference

        result_cpu = compute_control_label_difference(
            asl_data["series"], asl_data["context"], method, mask=asl_data["mask"]
        )
        result_gpu = compute_control_label_difference(
            to_gpu(asl_data["series"]),
            asl_data["context"],
            method,
            mask=to_gpu(asl_data["mask"]),
        )

        assert get_array_module(result_gpu).__name__ == "cupy"
        assert_allclose(
            result_cpu,
            to_numpy(result_gpu),
            rtol=1e-10,
            err_msg=f"Difference method {method} GPU/CPU results differ",
        )

    @pytest.mark.parametrize(
        "config",
        [
            {"method": "single"},
            {"method": "voxelwise", "t2_star_tissue": 50.0, "te_m0": 20.0},
            {"method": "reference_region", "reference_region": "csf"},
            {"method": "reference_region", "reference_region": "white_matter"},
            {"method": "reference_region", "reference_region": "custom"},
        ],
        ids=["single", "voxelwise_t2_star", "ref_csf", "ref_wm", "ref_custom"],
    )
    def test_m0_calibration_gpu_cpu_equivalence(self, asl_data, config):
        """Each registered M0 calibration gives equal CPU and GPU results."""
        from osipy.asl import M0_CALIBRATIONS, apply_m0_calibration

        options = dict(config)
        method = M0_CALIBRATIONS.config_class(options.pop("method"))(**options)

        calibrated_cpu, m0_cpu = apply_m0_calibration(
            asl_data["delta_m"], asl_data["m0"], method, asl_data["mask"]
        )
        calibrated_gpu, m0_gpu = apply_m0_calibration(
            to_gpu(asl_data["delta_m"]),
            to_gpu(asl_data["m0"]),
            method,
            to_gpu(asl_data["mask"]),
        )

        assert get_array_module(calibrated_gpu).__name__ == "cupy"
        assert_allclose(
            calibrated_cpu,
            to_numpy(calibrated_gpu),
            rtol=1e-10,
            err_msg="M0 calibration GPU/CPU calibrated data differ",
        )
        assert_allclose(
            m0_cpu,
            to_numpy(m0_gpu),
            rtol=1e-10,
            err_msg="M0 calibration GPU/CPU corrected M0 differ",
        )


class TestASLSinglePLDGPUEquivalence:
    """Test GPU/CPU equivalence of the ASL single-PLD quantification."""

    @pytest.mark.parametrize("scheme", ["pcasl", "casl", "pasl"])
    @pytest.mark.parametrize("m0_kind", ["image", "scalar"])
    def test_single_pld_gpu_cpu_equivalence(self, scheme, m0_kind):
        """``quantify_cbf`` gives equal CPU and GPU results for each scheme."""
        from osipy.asl import ASLAcquisitionParams, SinglePLDConfig, quantify_cbf

        rng = np.random.default_rng(42)
        shape = (8, 8, 4)
        delta_m = rng.uniform(2.0, 12.0, shape)
        m0_image = rng.uniform(800.0, 1200.0, shape)
        mask = np.ones(shape, dtype=bool)
        mask[:2] = False
        acquisition = ASLAcquisitionParams(
            labeling_type=scheme, pld=2000.0, labeling_duration=1500.0
        )
        method = SinglePLDConfig(t1_blood=1600.0, labeling_efficiency=0.8)

        m0_cpu = m0_image if m0_kind == "image" else 1000.0
        m0_gpu = to_gpu(m0_image) if m0_kind == "image" else 1000.0
        result_cpu = quantify_cbf(delta_m, m0_cpu, acquisition, method, mask)
        result_gpu = quantify_cbf(
            to_gpu(delta_m), m0_gpu, acquisition, method, to_gpu(mask)
        )

        assert np.any(result_cpu.cbf_map.values > 0)
        assert_allclose(
            result_cpu.cbf_map.values,
            to_numpy(result_gpu.cbf_map.values),
            rtol=1e-10,
            err_msg=f"Single-PLD CBF ({scheme}) GPU/CPU results differ",
        )
        np.testing.assert_array_equal(
            result_cpu.quality_mask, to_numpy(result_gpu.quality_mask)
        )


class TestDCERegistryGPUEquivalence:
    """Test GPU/CPU equivalence of the DCE and AIF components, built by config."""

    @pytest.fixture
    def dce_data(self):
        """SPGR signal series, T1 map, VFA stack and time points."""
        rng = np.random.default_rng(42)
        shape = (8, 8, 4)
        n_time = 30
        tr, flip_deg, relaxivity = 5.0, 15.0, 4.5
        t1 = rng.uniform(800.0, 1500.0, shape)
        time = np.linspace(0.0, 290.0, n_time)
        concentration = rng.uniform(0.2, 1.0, shape)[..., np.newaxis] * (
            1.0 - np.exp(-time / 60.0)
        )

        def spgr(r1, angle_deg):
            alpha = np.deg2rad(angle_deg)
            e1 = np.exp(-(tr / 1000.0) * r1)
            return 1000.0 * np.sin(alpha) * (1.0 - e1) / (1.0 - e1 * np.cos(alpha))

        r1_pre = 1000.0 / t1[..., np.newaxis]
        flip_angles = np.array([2.0, 5.0, 10.0, 15.0, 20.0])
        return {
            "signal": spgr(r1_pre + relaxivity * concentration, flip_deg),
            "vfa": spgr(r1_pre, flip_angles),
            "flip_angles": flip_angles,
            "t1": t1,
            "time": time,
            "tr": tr,
            "flip_deg": flip_deg,
            "relaxivity": relaxivity,
        }

    @pytest.mark.parametrize("name", ["spgr", "linear"])
    def test_concentration_model_gpu_cpu_equivalence(self, dce_data, name):
        """Each registered concentration model gives equal CPU and GPU results."""
        from osipy.common.parameter_map import ParameterMap
        from osipy.dce import (
            CONCENTRATION_MODELS,
            DCEAcquisitionParams,
            signal_to_concentration,
        )

        method = CONCENTRATION_MODELS.to_config(name)
        acquisition = DCEAcquisitionParams(
            tr=dce_data["tr"],
            flip_angles=[dce_data["flip_deg"]],
            baseline_frames=1,
            relaxivity=dce_data["relaxivity"],
        )
        t1_map = ParameterMap(
            name="T1", symbol="T1", units="ms", values=dce_data["t1"], affine=np.eye(4)
        )

        result_cpu = signal_to_concentration(
            dce_data["signal"], t1_map, acquisition, method
        )
        result_gpu = signal_to_concentration(
            to_gpu(dce_data["signal"]), t1_map, acquisition, method
        )

        assert get_array_module(result_gpu).__name__ == "cupy"
        assert np.any(result_cpu > 0)
        assert_allclose(
            result_cpu,
            to_numpy(result_gpu),
            rtol=1e-10,
            atol=1e-12,
            err_msg=f"Concentration model {name} GPU/CPU results differ",
        )

    def test_vfa_by_config_gpu_cpu_equivalence(self, dce_data):
        """The VFA method, selected by config, gives equal CPU and GPU T1 maps."""
        from osipy.dce import VFAConfig, compute_t1_map

        method = VFAConfig(fit_method="linear")
        kwargs = {
            "flip_angles": dce_data["flip_angles"].tolist(),
            "tr": dce_data["tr"],
            "method": method,
        }
        result_cpu = compute_t1_map(signal=dce_data["vfa"], **kwargs)
        result_gpu = compute_t1_map(signal=to_gpu(dce_data["vfa"]), **kwargs)

        t1_cpu = result_cpu.t1_map.values
        t1_gpu = to_numpy(result_gpu.t1_map.values)
        assert np.all(np.isfinite(t1_cpu))
        assert_allclose(
            t1_cpu,
            t1_gpu,
            rtol=1e-5,
            atol=1e-3,
            err_msg="VFA T1 (by config) GPU/CPU results differ",
        )
        np.testing.assert_array_equal(
            result_cpu.quality_mask, to_numpy(result_gpu.quality_mask)
        )

    @pytest.mark.parametrize(
        "name", ["fritz_hansen", "georgiou", "mcgrath", "parker", "weinmann"]
    )
    def test_population_aif_source_gpu_cpu_equivalence(self, dce_data, name):
        """The population AIF source gives equal CPU and GPU curves."""
        from osipy.common.aif import (
            AIF_SOURCES,
            POPULATION_AIFS,
            PopulationAIFSourceConfig,
        )

        source = AIF_SOURCES.create(
            PopulationAIFSourceConfig(model=POPULATION_AIFS.to_config(name))
        )
        aif_cpu = source.get_aif(dce_data["signal"], dce_data["time"])
        aif_gpu = source.get_aif(to_gpu(dce_data["signal"]), to_gpu(dce_data["time"]))

        assert get_array_module(aif_gpu.concentration).__name__ == "cupy"
        assert_allclose(
            aif_cpu.concentration,
            to_numpy(aif_gpu.concentration),
            rtol=1e-10,
            atol=1e-12,
            err_msg=f"Population AIF {name} GPU/CPU results differ",
        )


class TestBackendConfiguration:
    """Test backend configuration functionality."""

    def test_force_cpu_mode(self):
        """Test that force_cpu mode works correctly."""
        import cupy as cp

        # Create GPU data
        gpu_data = cp.random.randn(10, 10)

        # Save current config
        original_config = get_backend()

        try:
            # Force CPU mode
            set_backend(GPUConfig(force_cpu=True))

            # to_numpy should still work
            cpu_data = to_numpy(gpu_data)
            assert isinstance(cpu_data, np.ndarray)

            # In force_cpu mode, get_array_module returns numpy
            # This is intentional - it forces all operations to use CPU
            xp = get_array_module(gpu_data)
            assert xp is np  # Force CPU mode returns numpy

        finally:
            # Restore original config
            set_backend(original_config)

    def test_is_gpu_available(self):
        """Test GPU availability check."""
        # Since this test file is skipped if GPU not available,
        # this should always return True here
        assert is_gpu_available() is True
