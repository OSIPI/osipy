"""Integration tests for ASL pipeline.

Tests the complete ASL analysis workflow from labeling difference
computation through CBF quantification and ATT estimation.

User Story 3: MRI physicist processes pCASL data at multiple PLDs
to generate CBF maps in ml/100g/min with ATT estimates.
"""

from __future__ import annotations

from functools import partial
from unittest.mock import patch

import numpy as np
import pytest

from osipy.asl import (
    DIFFERENCE_METHODS,
    ASLAcquisitionParams,
    LabelingType,
    MultiPLDConfig,
    ReferenceRegionM0Config,
    SingleM0Config,
    SinglePLDConfig,
    VoxelwiseM0Config,
    apply_m0_calibration,
    compute_pcasl_difference,
    quantify_cbf,
)
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import LMFitterConfig
from osipy.common.io.metadata.mapper import MetadataMapper
from osipy.common.types import DCEAcquisitionParams, Modality
from osipy.pipeline import run_analysis
from osipy.pipeline.asl_pipeline import ASLPipeline, ASLPipelineConfig
from tests.conftest import generate_asl_multi_pld_signal, generate_asl_single_pld_signal

SUBSET = np.s_[:4, :4, :2]  # A small region, for speed


def _pcasl_delta_m(m0, cbf, pld_s, tau_s=1.8, t1b_s=1.65):
    """Simplified Buxton model, times in seconds.

    ΔM = 2 * M0 * CBF * T1b * α * (1 - exp(-τ/T1b)) * exp(-PLD/T1b) / λ / 6000
    """
    return (
        2
        * m0
        * cbf
        * t1b_s
        * 0.85
        * (1 - np.exp(-tau_s / t1b_s))
        * np.exp(-pld_s / t1b_s)
        / 0.9
        / 6000.0
    )


@pytest.fixture
def synthetic_asl_data() -> dict:
    """Create synthetic single-PLD and multi-PLD pCASL data with noise."""
    np.random.seed(42)

    nx, ny, nz = 16, 16, 4
    cbf_true = np.random.uniform(40, 80, (nx, ny, nz))  # ml/100g/min
    att_true = np.random.uniform(800, 1500, (nx, ny, nz))  # ms
    m0 = np.random.uniform(900, 1100, (nx, ny, nz))
    delta_m = _pcasl_delta_m(m0, cbf_true, pld_s=1.8) + np.random.randn(nx, ny, nz) * 2

    plds = np.array([500, 1000, 1500, 2000, 2500])  # ms
    multi_pld_delta_m = np.zeros((nx, ny, nz, len(plds)))
    for idx, pld_val in enumerate(plds):
        # Modify by ATT (reduced signal if ATT > PLD)
        att_factor = np.clip((pld_val - att_true) / 500.0, 0, 1)
        dm = _pcasl_delta_m(m0, cbf_true, pld_val / 1000.0) * att_factor
        multi_pld_delta_m[..., idx] = dm + np.random.randn(nx, ny, nz) * 1

    return {
        "delta_m": delta_m,
        "multi_pld_delta_m": multi_pld_delta_m,
        "plds": plds,
        "m0": m0,
        "cbf_true": cbf_true,
        "att_true": att_true,
        "mask": np.ones((nx, ny, nz), dtype=bool),
        "pld": 1800.0,  # ms
        "labeling_duration": 1800.0,  # ms
        "t1_blood": 1650.0,  # ms at 3T
        "labeling_efficiency": 0.85,
        "shape": (nx, ny, nz),
    }


def _quantify(data: dict, method, region=np.s_[:], **overrides):
    """Run ``quantify_cbf`` on a region of the synthetic data.

    A ``MultiPLDConfig`` method gets the multi-PLD data and PLDs.
    """
    multi = isinstance(method, MultiPLDConfig)
    kwargs = {
        "delta_m": data["multi_pld_delta_m" if multi else "delta_m"][region],
        "m0": data["m0"][region],
        "mask": data["mask"][region],
        **overrides,
    }
    acquisition = ASLAcquisitionParams(
        pld=list(data["plds"]) if multi else data["pld"],
        labeling_duration=data["labeling_duration"],
    )
    return quantify_cbf(acquisition=acquisition, method=method, **kwargs)


class TestASLPipelineIntegration:
    """Integration tests for ASL pipeline."""

    @pytest.mark.parametrize("n_dynamics", [20], ids=["20_dynamics"])
    def test_difference_computation(self, n_dynamics: int) -> None:
        """Test label-control difference."""
        np.random.seed(42)

        # Create label and control volumes
        shape = (16, 16, 4, n_dynamics)
        control = np.random.uniform(900, 1100, shape)
        label = control - np.random.uniform(5, 20, shape)  # Label has lower signal

        delta_m = compute_pcasl_difference(label=label, control=control)

        assert delta_m is not None
        # The function averages across dynamics, returning 3D
        assert delta_m.shape == shape[:-1]
        # ΔM should be positive (control - label for pCASL)
        assert np.mean(delta_m) > 0

    def test_cbf_quantification_single_pld(self, synthetic_asl_data: dict) -> None:
        """Test single-PLD CBF quantification."""
        config = SinglePLDConfig(
            t1_blood=synthetic_asl_data["t1_blood"],
            labeling_efficiency=synthetic_asl_data["labeling_efficiency"],
        )
        result = _quantify(synthetic_asl_data, config)

        assert result.cbf_map is not None
        assert result.cbf_map.units == "mL/100g/min"

        # CBF should be in physiological range
        cbf_values = result.cbf_map.values[synthetic_asl_data["mask"]]
        assert np.mean(cbf_values) > 0, "Mean CBF should be positive"
        assert np.mean(cbf_values) < 150, "Mean CBF should be < 150 mL/100g/min"

    @pytest.mark.parametrize("config", [MultiPLDConfig()], ids=["defaults"])
    def test_cbf_quantification_multi_pld(
        self, synthetic_asl_data: dict, config: MultiPLDConfig
    ) -> None:
        """Test multi-PLD CBF quantification with ATT estimation."""
        result = _quantify(synthetic_asl_data, config, SUBSET)

        assert result is not None
        assert result.cbf_map is not None, "Multi-PLD CBF failed"
        assert result.att_map is not None, "ATT estimation failed"

    def test_m0_calibration(self, synthetic_asl_data: dict) -> None:
        """Test M0 calibration."""
        m0_image = synthetic_asl_data["m0"]

        calibrated, m0_corrected = apply_m0_calibration(
            asl_data=synthetic_asl_data["delta_m"],
            m0_image=m0_image,
            method=VoxelwiseM0Config(tr_m0=6000.0, t1_tissue=1330.0),
            mask=synthetic_asl_data["mask"],
        )

        assert calibrated.shape == synthetic_asl_data["delta_m"].shape
        assert m0_corrected.shape == m0_image.shape

    def test_full_asl_pipeline_single_pld(self, synthetic_asl_data: dict) -> None:
        """Test complete single-PLD ASL pipeline."""
        # Step 1: M0 calibration
        calibrated, m0_corrected = apply_m0_calibration(
            asl_data=synthetic_asl_data["delta_m"][SUBSET],
            m0_image=synthetic_asl_data["m0"][SUBSET],
        )

        assert calibrated is not None, "M0 calibration failed"

        # Step 2: CBF quantification
        result = _quantify(
            synthetic_asl_data, SinglePLDConfig(), SUBSET, m0=m0_corrected
        )

        assert result.cbf_map is not None, "CBF quantification failed"
        assert result.cbf_map.units == "mL/100g/min"


class TestASLPipelineRegistryConfig:
    """Tests for the registry-driven ASLPipelineConfig wiring."""

    @staticmethod
    def _make_label_control(seed: int = 0):
        """Build averaged label/control 4D stacks from a known pCASL forward model."""
        rng = np.random.default_rng(seed)
        nx, ny, nz = 6, 6, 2
        m0 = rng.uniform(900, 1100, (nx, ny, nz))
        cbf_true = rng.uniform(40, 80, (nx, ny, nz))
        dm = _pcasl_delta_m(m0, cbf_true, pld_s=1.8)
        control = np.repeat((m0 + dm)[..., None], 4, axis=-1)
        label = np.repeat(m0[..., None], 4, axis=-1)
        return label, control, m0

    def test_partition_coefficient_scales_cbf(self) -> None:
        """Doubling the partition coefficient ~doubles CBF (config flows to model)."""
        label, control, m0 = self._make_label_control()
        acquisition = ASLAcquisitionParams(pld=1800.0, labeling_duration=1800.0)

        def run(partition_coefficient: float):
            cfg = ASLPipelineConfig(
                acquisition_params=acquisition,
                quantification=SinglePLDConfig(
                    partition_coefficient=partition_coefficient
                ),
            )
            res = ASLPipeline(cfg).run(label, control, m0)
            mask = res.cbf_result.quality_mask
            return res, float(np.mean(res.cbf_result.cbf_map.values[mask]))

        res_a, cbf_a = run(0.9)
        _, cbf_b = run(1.8)

        assert cbf_a > 0
        assert cbf_b == pytest.approx(2.0 * cbf_a, rel=1e-3)
        assert res_a.att_map is None

    def test_difference_method_routes_through_registry(self) -> None:
        """The configured difference method is built through the difference registry."""
        label, control, m0 = self._make_label_control(seed=1)
        cfg = ASLPipelineConfig(difference=DIFFERENCE_METHODS.to_config("surround"))

        original = DIFFERENCE_METHODS.create
        seen: dict[str, str] = {}

        def spy(choice):
            component = original(choice)
            seen["name"] = component.name
            return component

        with patch.object(DIFFERENCE_METHODS, "create", spy):
            ASLPipeline(cfg).run(label, control, m0)

        assert seen.get("name") == "surround"

    def test_multi_pld_mode_produces_cbf_and_att(self) -> None:
        """Selecting multi_pld gives Buxton fitting with CBF + ATT maps."""
        rng = np.random.default_rng(42)
        nx, ny, nz = 4, 4, 2
        m0 = rng.uniform(900, 1100, (nx, ny, nz))
        cbf_true = rng.uniform(40, 80, (nx, ny, nz))
        att_true = rng.uniform(800, 1500, (nx, ny, nz))
        plds = [500.0, 1000.0, 1500.0, 2000.0, 2500.0]

        # Interleave control/label per PLD: [control, label] * n_plds.
        alt = np.zeros((nx, ny, nz, 2 * len(plds)))
        for i, p in enumerate(plds):
            dm = _pcasl_delta_m(m0, cbf_true, p / 1000.0)
            att_factor = np.clip((p - att_true) / 500.0, 0, 1)
            alt[..., 2 * i] = m0 + dm * att_factor  # control
            alt[..., 2 * i + 1] = m0  # label

        cfg = ASLPipelineConfig(
            acquisition_params=ASLAcquisitionParams(
                pld=plds, labeling_duration=1800.0, label_control_order="control_first"
            ),
            quantification=MultiPLDConfig(),
        )
        result = ASLPipeline(cfg).run_from_alternating(alt, m0)

        assert result.cbf_result.cbf_map is not None
        assert result.cbf_result.cbf_map.units == "mL/100g/min"
        assert result.att_map is not None
        assert "ms" in result.att_map.units.lower()


class TestASLOutputValidation:
    """Test ASL output format and physiological validity."""

    def test_cbf_units(self, synthetic_asl_data: dict) -> None:
        """Test that CBF is in mL/100g/min (ASL Lexicon)."""
        result = quantify_cbf(
            delta_m=synthetic_asl_data["delta_m"][SUBSET],
            m0=synthetic_asl_data["m0"][SUBSET],
            acquisition=ASLAcquisitionParams(),
            method="single_pld",
        )

        assert result.cbf_map.units == "mL/100g/min"

    def test_att_units(self, synthetic_asl_data: dict) -> None:
        """Test that ATT is in milliseconds."""
        result = _quantify(synthetic_asl_data, MultiPLDConfig(), SUBSET, mask=None)

        assert result.att_map is not None
        assert (
            "ms" in result.att_map.units.lower()
            or "millisec" in result.att_map.units.lower()
        )

    def test_cbf_physiological_range(self, synthetic_asl_data: dict) -> None:
        """Test CBF values are in physiological range."""
        result = _quantify(synthetic_asl_data, SinglePLDConfig())

        cbf = result.cbf_map.values[synthetic_asl_data["mask"]]

        # Gray matter CBF: 40-80 ml/100g/min typical
        # Allow wider range for test data
        assert np.percentile(cbf, 5) > -10, "CBF should not be significantly negative"
        assert np.percentile(cbf, 95) < 200, "CBF should be < 200 ml/100g/min"


class TestASLPipelineConfigValidation:
    """Tests for the fields of ASLPipelineConfig."""

    def test_defaults_resolve_to_config_instances(self) -> None:

        config = ASLPipelineConfig()
        assert config.acquisition_params == ASLAcquisitionParams()
        assert config.m0 == SingleM0Config()
        assert config.difference == DIFFERENCE_METHODS.to_config("pairwise")
        assert config.quantification == SinglePLDConfig()

    def test_names_resolve_to_config_instances(self) -> None:

        config = ASLPipelineConfig(
            acquisition_params=ASLAcquisitionParams(pld=[500.0, 1500.0]),
            m0="voxelwise",
            difference="surround",
            quantification="multi_pld",
        )
        assert config.m0 == VoxelwiseM0Config()
        assert config.difference == DIFFERENCE_METHODS.to_config("surround")
        assert config.quantification == MultiPLDConfig()

    @pytest.mark.parametrize("field", ["m0", "difference", "quantification"])
    def test_unknown_name_raises(self, field: str) -> None:

        with pytest.raises(DataValidationError, match="no_such_name"):
            ASLPipelineConfig(**{field: "no_such_name"})

    def test_removed_model_names_are_unknown(self) -> None:
        """The labeling scheme is not a registry entry."""
        for name in ("pcasl_single_pld", "pasl_single_pld", "buxton_multi_pld"):
            with pytest.raises(DataValidationError, match="Unknown ASL quantification"):
                ASLPipelineConfig(quantification=name)

    @pytest.mark.parametrize("field", ["m0", "difference", "quantification"])
    def test_wrong_config_type_raises(self, field: str) -> None:
        """A config of another component type is rejected."""
        wrong = {
            "m0": SinglePLDConfig(),
            "difference": SingleM0Config(),
            "quantification": DIFFERENCE_METHODS.to_config("pairwise"),
        }
        with pytest.raises(DataValidationError):
            ASLPipelineConfig(**{field: wrong[field]})

    @pytest.mark.parametrize("field", ["m0", "difference", "quantification"])
    def test_mapping_is_rejected(self, field: str) -> None:

        with pytest.raises(TypeError, match="name or a MethodConfig"):
            ASLPipelineConfig(**{field: {"method": "single"}})

    def test_wrong_acquisition_class_raises(self) -> None:

        with pytest.raises(DataValidationError, match="ASLAcquisitionParams"):
            ASLPipelineConfig(acquisition_params=DCEAcquisitionParams())

    def test_loader_acquisition_params_are_accepted(self) -> None:
        """The pipeline uses the acquisition class that the loaders produce."""
        params = MetadataMapper(Modality.ASL).map_to_acquisition_params(
            bids_sidecar={"ArterialSpinLabelingType": "PASL", "PostLabelingDelay": 1.5}
        )
        assert isinstance(params, ASLAcquisitionParams)
        assert params.labeling_type is LabelingType.PASL_FAIR
        config = ASLPipelineConfig(acquisition_params=params)
        assert config.acquisition_params is params

    def test_removed_flat_fields_are_rejected(self) -> None:

        for field in ("labeling_type", "pld", "t1_tissue", "label_control_order"):
            with pytest.raises(TypeError, match=field):
                ASLPipelineConfig(**{field: 1800.0})


class TestASLPipelineOptions:
    """Each acquisition field, selection and option reaches its component."""

    @staticmethod
    def _data(seed: int = 5) -> dict:
        """Label/control pairs with a known pCASL signal and a signal drift."""
        rng = np.random.default_rng(seed)
        shape = (6, 6, 2)
        m0 = rng.uniform(900, 1100, shape)
        cbf = rng.uniform(40, 80, shape)
        delta_m = generate_asl_single_pld_signal(cbf, m0)
        n_pairs = 4
        control = np.empty((*shape, n_pairs))
        label = np.empty((*shape, n_pairs))
        for i in range(n_pairs):
            # Control i is volume 2i, label i is volume 2i + 1.
            control[..., i] = m0 + 0.2 * (2 * i) ** 2
            label[..., i] = m0 + 0.2 * (2 * i + 1) ** 2 - delta_m
        return {"label": label, "control": control, "m0": m0, "cbf": cbf}

    @classmethod
    def _cbf(
        cls, m0_input: str = "image", acquisition: dict | None = None, **config_kwargs
    ) -> np.ndarray:

        d = cls._data()
        m0 = d["m0"] if m0_input == "image" else 1000.0
        config = ASLPipelineConfig(
            acquisition_params=ASLAcquisitionParams(**(acquisition or {})),
            **config_kwargs,
        )
        result = ASLPipeline(config).run(d["label"], d["control"], m0)
        return result.cbf_result.cbf_map.values

    @pytest.mark.parametrize("scheme", ["pcasl", "casl", "pasl"])
    def test_single_pld_for_each_labeling_type(self, scheme: str) -> None:

        d = self._data()
        config = ASLPipelineConfig(
            acquisition_params=ASLAcquisitionParams(labeling_type=scheme)
        )
        result = ASLPipeline(config).run(d["label"], d["control"], d["m0"])
        assert result.cbf_result.cbf_map.values.shape == d["cbf"].shape
        assert result.att_map is None
        assert result.config.acquisition_params.labeling_type == LabelingType(scheme)

    @pytest.mark.parametrize(
        ("base", "changed"),
        [
            ({}, {"labeling_type": "pasl"}),
            ({}, {"pld": 2500.0}),
            ({}, {"labeling_duration": 1200.0}),
            (
                {"labeling_type": "pasl"},
                {"labeling_type": "pasl", "bolus_duration": 1000.0},
            ),
        ],
        ids=["labeling_type", "pld", "labeling_duration", "bolus_duration"],
    )
    def test_acquisition_field_changes_cbf(self, base, changed) -> None:
        assert not np.allclose(
            self._cbf(acquisition=base), self._cbf(acquisition=changed), rtol=1e-3
        )

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("t1_blood", 1900.0),
            ("labeling_efficiency", 0.6),
        ],
    )
    def test_quantification_option_changes_cbf(self, option, value) -> None:

        assert not np.allclose(
            self._cbf(),
            self._cbf(quantification=SinglePLDConfig(**{option: value})),
            rtol=1e-3,
        )

    def test_difference_method_changes_cbf(self) -> None:
        assert not np.allclose(
            self._cbf(difference="pairwise"),
            self._cbf(difference="surround"),
            rtol=1e-3,
        )

    def test_m0_option_changes_cbf(self) -> None:

        base = self._cbf()
        assert not np.allclose(
            base, self._cbf(m0=SingleM0Config(tr_m0=2000.0)), rtol=1e-3
        )
        assert not np.allclose(
            base,
            self._cbf(m0=SingleM0Config(t1_tissue=1500.0, tr_m0=2000.0)),
            rtol=1e-3,
        )
        assert not np.allclose(
            base, self._cbf(m0=SingleM0Config(t2_star_tissue=50.0)), rtol=1e-3
        )
        assert not np.allclose(
            self._cbf(m0=SingleM0Config(t2_star_tissue=50.0, te_m0=13.0)),
            self._cbf(m0=SingleM0Config(t2_star_tissue=50.0, te_m0=30.0)),
            rtol=1e-3,
        )

    def test_m0_method_does_not_change_cbf(self) -> None:
        """Known limitation: the pipeline discards the calibrated data.

        The quantification uses only the corrected M0 image, which is the
        same for all methods. Thus the M0 method and ``reference_region``
        do not change CBF.
        """
        single = self._cbf(m0="single")
        np.testing.assert_array_equal(single, self._cbf(m0="voxelwise"))
        np.testing.assert_array_equal(single, self._cbf(m0="reference_region"))
        np.testing.assert_array_equal(
            single,
            self._cbf(m0=ReferenceRegionM0Config(reference_region="white_matter")),
        )

    def test_m0_config_has_no_effect_with_scalar_m0(self) -> None:
        """A scalar M0 has no image to correct, thus no calibration runs."""
        np.testing.assert_array_equal(
            self._cbf(m0_input="scalar"),
            self._cbf(m0_input="scalar", m0=SingleM0Config(tr_m0=2000.0)),
        )

    def test_label_control_order(self) -> None:

        d = self._data()
        interleaved = np.empty((*d["cbf"].shape, 8))
        interleaved[..., 0::2] = d["control"]
        interleaved[..., 1::2] = d["label"]

        def run(order: str) -> np.ndarray:
            config = ASLPipelineConfig(
                acquisition_params=ASLAcquisitionParams(label_control_order=order)
            )
            result = ASLPipeline(config).run_from_alternating(interleaved, d["m0"])
            return result.cbf_result.cbf_map.values

        direct = ASLPipeline().run(d["label"], d["control"], d["m0"])
        np.testing.assert_array_equal(
            run("control_first"), direct.cbf_result.cbf_map.values
        )
        assert np.all(run("control_first") > 0)
        assert np.all(run("label_first") < 0)

    def test_multi_pld_method_keeps_pld_axis_and_returns_att(self) -> None:
        """The pipeline reads the ``multi_pld`` capability of the method class."""
        rng = np.random.default_rng(11)
        shape = (4, 4, 2)
        plds = (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0)
        m0 = rng.uniform(900, 1100, shape)
        cbf = rng.uniform(40, 80, shape)
        att = rng.uniform(900, 1700, shape)
        delta_m = generate_asl_multi_pld_signal(plds, cbf, att, m0)
        control = np.repeat(m0[..., np.newaxis], len(plds), axis=-1)
        label = control - delta_m
        # The pipeline divides the M0 image by 1 - exp(-TR/T1). The test applies
        # the inverse factor first, thus the corrected M0 is the true M0.
        m0_image = m0 * (1.0 - np.exp(-6.0 / 1.33))

        # The default fitter settings do not converge on this data (known
        # limitation), thus the test sets the fitter through the config.
        quantification = MultiPLDConfig(
            fitter=LMFitterConfig(max_iterations=500, tolerance=1e-12)
        )

        def run(**acquisition):
            config = ASLPipelineConfig(
                acquisition_params=ASLAcquisitionParams(pld=plds, **acquisition),
                quantification=quantification,
            )
            return ASLPipeline(config).run(label, control, m0_image)

        result = run()
        assert result.att_map is not None
        assert result.att_map.units == "ms"
        np.testing.assert_allclose(result.cbf_result.cbf_map.values, cbf, rtol=1e-3)
        np.testing.assert_allclose(result.att_map.values, att, rtol=1e-3)

        # The label duration of the acquisition reaches the fit.
        changed = run(labeling_duration=1400.0)
        assert not np.allclose(
            changed.cbf_result.cbf_map.values,
            result.cbf_result.cbf_map.values,
            rtol=1e-3,
        )

        # Known limitation: multi_pld runs the pCASL model for each labeling scheme.
        pasl = run(labeling_type="pasl", bolus_duration=800.0)
        np.testing.assert_array_equal(
            pasl.cbf_result.cbf_map.values, result.cbf_result.cbf_map.values
        )

    def test_method_and_pld_kind_must_agree(self) -> None:
        """The config rejects a method that does not fit the kind of PLD."""
        with pytest.raises(DataValidationError, match="needs a sequence of PLDs"):
            ASLPipelineConfig(quantification="multi_pld")

        plds = ASLAcquisitionParams(pld=[500.0, 1000.0, 1500.0, 2000.0])
        with pytest.raises(DataValidationError, match="needs one PLD"):
            ASLPipelineConfig(acquisition_params=plds)

        config = ASLPipelineConfig(acquisition_params=plds, quantification="multi_pld")
        assert config.acquisition_params is plds

    def test_run_analysis_accepts_the_pipeline_fields(self) -> None:

        d = self._data()
        run = partial(
            run_analysis, d["label"], "asl", control_data=d["control"], m0_data=d["m0"]
        )
        base = run()
        assert set(base.parameter_maps) == {"CBF"}

        changed = {
            "acquisition_params": ASLAcquisitionParams(pld=2500.0),
            "quantification": SinglePLDConfig(t1_blood=1900.0),
            "difference": "surround",
        }
        for field, value in changed.items():
            result = run(**{field: value})
            assert not np.allclose(
                result.parameter_maps["CBF"].values,
                base.parameter_maps["CBF"].values,
                rtol=1e-3,
            )
        with pytest.raises(DataValidationError, match="Unknown M0 calibration"):
            run(m0="single_pld")

        interleaved = np.empty((*d["cbf"].shape, 8))
        interleaved[..., 0::2] = d["control"]
        interleaved[..., 1::2] = d["label"]
        alternating = run_analysis(
            interleaved,
            "asl",
            m0_data=d["m0"],
            acquisition_params=ASLAcquisitionParams(
                label_control_order="control_first"
            ),
        )
        np.testing.assert_array_equal(
            alternating.parameter_maps["CBF"].values, base.parameter_maps["CBF"].values
        )
