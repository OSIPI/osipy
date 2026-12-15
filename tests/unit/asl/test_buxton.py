"""Unit tests for ASL acquisition parameters and quantification methods.

Tests for osipy/asl/acquisition.py and osipy/asl/quantification/ (the
single-PLD method in cbf.py and the multi-PLD method in multi_pld.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from osipy.asl import (
    DIFFERENCE_METHODS,
    QUANTIFICATION_METHODS,
    ASLAcquisitionParams,
    ASLQuantificationResult,
    BaseQuantificationMethod,
    MultiPLDConfig,
    SinglePLDConfig,
    quantify_cbf,
)
from osipy.asl.quantification import (
    SINGLE_PLD_EQUATIONS,
    BoundASLModel,
    BuxtonMultiPLDModel,
    MultiPLDQuantification,
    SinglePLDQuantification,
)
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import (
    BayesianFitterConfig,
    LevenbergMarquardtFitter,
    LMFitterConfig,
)
from osipy.common.types import DCEAcquisitionParams, LabelingType
from osipy.common.validation.comparison import DEFAULT_TOLERANCES
from tests.conftest import (
    generate_asl_multi_pld_signal,
    generate_asl_single_pld_signal,
)

SCHEMES = ["pcasl", "casl", "pasl"]

# The default fitter settings do not converge on M0-normalized multi-PLD data
# (known limitation). These settings converge.
TIGHT_FITTER = LMFitterConfig(max_iterations=500, tolerance=1e-12)
# PLD schedule that samples the arrival, the plateau and the decay of the bolus.
LONG_PLDS = (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0)


def _within_default_tolerance(
    estimate: np.ndarray, truth: np.ndarray, parameter: str
) -> np.ndarray:
    """Apply the OSIPI tolerance rule of ``validate_against_dro``."""
    tolerance = DEFAULT_TOLERANCES[parameter]
    absolute = np.abs(estimate - truth)
    relative = absolute / (np.abs(truth) + 1e-10)
    return (absolute <= tolerance["absolute"]) | (relative <= tolerance["relative"])


class TestASLAcquisitionParams:
    """Tests for ASLAcquisitionParams."""

    def test_defaults(self) -> None:
        acquisition = ASLAcquisitionParams()
        assert acquisition.labeling_type is LabelingType.PCASL
        assert acquisition.pld == 1800.0
        assert acquisition.labeling_duration == 1800.0
        assert acquisition.bolus_duration is None
        assert acquisition.label_control_order == "label_first"
        assert acquisition.is_multi_pld is False

    def test_unknown_labeling_type_raises(self) -> None:
        with pytest.raises(DataValidationError, match="labeling_type"):
            ASLAcquisitionParams(labeling_type="no_such_type")

    @pytest.mark.parametrize("member", list(LabelingType))
    def test_each_labeling_type_is_accepted(self, member) -> None:
        assert ASLAcquisitionParams(labeling_type=member.value).labeling_type is member

    def test_is_the_class_of_common_types(self) -> None:
        # ASL has one acquisition class and one labeling enum.
        import osipy
        import osipy.asl
        from osipy.common import types

        assert osipy.asl.ASLAcquisitionParams is types.ASLAcquisitionParams
        assert osipy.asl.LabelingType is types.LabelingType
        assert not hasattr(osipy.asl, "LabelingScheme")
        assert "LabelingScheme" not in osipy.__all__

    @pytest.mark.parametrize(
        "plds",
        [[500, 1000, 1500], (500.0, 1000.0, 1500.0), np.array([500, 1000, 1500])],
    )
    def test_pld_sequence_is_stored_as_tuple(self, plds) -> None:
        acquisition = ASLAcquisitionParams(pld=plds)
        assert acquisition.pld == (500.0, 1000.0, 1500.0)
        assert acquisition.is_multi_pld is True

    def test_empty_pld_sequence_raises(self) -> None:
        with pytest.raises(DataValidationError, match="pld"):
            ASLAcquisitionParams(pld=[])

    def test_unknown_label_control_order_raises(self) -> None:
        with pytest.raises(DataValidationError, match="label_control_order"):
            ASLAcquisitionParams(label_control_order="control_then_label")

    def test_other_acquisition_class_is_rejected(self) -> None:
        with pytest.raises(DataValidationError, match="ASLAcquisitionParams"):
            quantify_cbf(np.ones((2, 2, 2)), 1000.0, DCEAcquisitionParams())


class TestQuantificationConfigs:
    """Tests for the quantification config models."""

    def test_single_pld_defaults(self) -> None:
        config = SinglePLDConfig()
        assert config.t1_blood == 1650.0  # ms at 3T
        assert config.partition_coefficient == 0.9
        assert config.labeling_efficiency == 0.85

    def test_multi_pld_defaults(self) -> None:
        config = MultiPLDConfig()
        assert config.t1_blood == 1650.0
        assert config.t1_tissue == 1330.0
        assert config.partition_coefficient == 0.9
        assert config.labeling_efficiency == 0.85
        assert config.fitter == LMFitterConfig()

    @pytest.mark.parametrize(
        ("config_cls", "option"),
        [
            # Known limitation: the single-PLD equations have no tissue T1 term,
            # thus the single-PLD method has no t1_tissue option.
            (SinglePLDConfig, "t1_tissue"),
            # Acquisition values are not options of a method.
            (SinglePLDConfig, "pld"),
            (SinglePLDConfig, "labeling_duration"),
            (SinglePLDConfig, "bolus_duration"),
            (SinglePLDConfig, "labeling_type"),
            (MultiPLDConfig, "pld"),
            (MultiPLDConfig, "plds"),
            (MultiPLDConfig, "labeling_duration"),
            (MultiPLDConfig, "labeling_type"),
            # Known limitation: nothing read an ATT model.
            (MultiPLDConfig, "att_model"),
        ],
    )
    def test_key_that_is_not_a_option_is_rejected(self, config_cls, option) -> None:
        with pytest.raises(ValueError, match=option):
            config_cls(**{option: 1000.0})

    def test_nested_fitter_config_from_mapping(self) -> None:
        config = MultiPLDConfig.model_validate(
            {"t1_tissue": 1200.0, "fitter": {"method": "lm", "tolerance": 1e-9}}
        )
        assert config.t1_tissue == 1200.0
        assert config.fitter == LMFitterConfig(tolerance=1e-9)

    def test_nested_fitter_unknown_key_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="no_such_option"):
            MultiPLDConfig.model_validate(
                {"fitter": {"method": "lm", "no_such_option": 1}}
            )


class TestQuantificationRegistry:
    """Tests for the quantification method registry."""

    def test_list(self) -> None:
        assert QUANTIFICATION_METHODS.names() == ["multi_pld", "single_pld"]

    @pytest.mark.parametrize("name", ["multi_pld", "single_pld"])
    def test_get_returns_component(self, name: str) -> None:
        method = QUANTIFICATION_METHODS.create(name)
        assert isinstance(method, BaseQuantificationMethod)
        assert isinstance(method, QUANTIFICATION_METHODS.component_class(name))
        assert method.name == name

    @pytest.mark.parametrize(
        "name", ["no_such_method", "pcasl_single_pld", "buxton_multi_pld"]
    )
    def test_unknown_name_raises(self, name: str) -> None:
        with pytest.raises(
            DataValidationError, match="Unknown ASL quantification method"
        ):
            QUANTIFICATION_METHODS.create(name)
        with pytest.raises(
            DataValidationError, match="Unknown ASL quantification method"
        ):
            quantify_cbf(np.ones((2, 2, 2)), 1000.0, ASLAcquisitionParams(), name)

    def test_quantify_cbf_wrong_config_type_raises(self) -> None:
        with pytest.raises(DataValidationError):
            quantify_cbf(
                np.ones((2, 2, 2)),
                1000.0,
                ASLAcquisitionParams(),
                DIFFERENCE_METHODS.to_config("pairwise"),
            )

    def test_capability(self) -> None:
        assert QUANTIFICATION_METHODS.create("single_pld").multi_pld is False
        assert QUANTIFICATION_METHODS.create("multi_pld").multi_pld is True

    def test_labeling_types_are_equations_of_single_pld(self) -> None:
        assert set(SINGLE_PLD_EQUATIONS) == set(LabelingType) - {LabelingType.VSASL}

    def test_single_pld_config_constructs_method_with_options(self) -> None:
        method = QUANTIFICATION_METHODS.create(
            SinglePLDConfig(
                t1_blood=1600.0, partition_coefficient=0.98, labeling_efficiency=0.8
            )
        )
        assert isinstance(method, SinglePLDQuantification)
        assert method.t1_blood == 1600.0
        assert method.partition_coefficient == 0.98
        assert method.labeling_efficiency == 0.8

    def test_multi_pld_config_constructs_method_with_options(self) -> None:
        fitter = LMFitterConfig(max_iterations=7)
        method = QUANTIFICATION_METHODS.create(
            MultiPLDConfig(
                t1_blood=1600.0,
                t1_tissue=1200.0,
                partition_coefficient=0.98,
                labeling_efficiency=0.8,
                fitter=fitter,
            )
        )
        assert isinstance(method, MultiPLDQuantification)
        assert method.t1_blood == 1600.0
        assert method.t1_tissue == 1200.0
        assert method.partition_coefficient == 0.98
        assert method.labeling_efficiency == 0.8
        assert method.fitter == fitter

    def test_multi_pld_fitter_accepts_name(self) -> None:
        assert (
            MultiPLDQuantification(fitter="bayesian").fitter == BayesianFitterConfig()
        )

    def test_multi_pld_fitter_unknown_name_raises(self) -> None:
        with pytest.raises(DataValidationError, match="Unknown fitter"):
            MultiPLDQuantification(fitter="no_such_fitter")

    def test_bound_model_reads_fixed_values_from_model(self) -> None:
        model = BuxtonMultiPLDModel(plds=[500.0, 1500.0], labeling_duration=1500.0)
        bound = BoundASLModel(model)
        assert bound.parameters == ["CBF", "ATT"]
        np.testing.assert_allclose(bound._plds_s, [0.5, 1.5])
        assert bound._tau_s == 1.5


class TestQuantifyCBF:
    """Tests for quantify_cbf function."""

    @pytest.fixture
    def synthetic_asl_data(self) -> dict:
        """Create synthetic ASL data."""
        np.random.seed(42)

        # Spatial dimensions
        nx, ny, nz = 16, 16, 4

        # Create delta_m with realistic range
        # Typical ASL signal is 0.5-2% of M0
        m0 = 1000.0

        # Expected delta_m for pCASL with standard parameters
        # Using simplified estimation
        delta_m = np.random.uniform(0.005, 0.02, (nx, ny, nz)) * m0

        # Mask
        mask = np.ones((nx, ny, nz), dtype=bool)
        mask[:2, :, :] = False  # Some background

        return {
            "delta_m": delta_m,
            "m0": m0,
            "mask": mask,
            "shape": (nx, ny, nz),
        }

    def test_quantify_cbf_pcasl_scalar_m0(self, synthetic_asl_data: dict) -> None:
        """Test CBF quantification with pCASL and scalar M0."""
        acquisition = ASLAcquisitionParams(
            labeling_type=LabelingType.PCASL, pld=1800.0, labeling_duration=1800.0
        )

        result = quantify_cbf(
            delta_m=synthetic_asl_data["delta_m"],
            m0=synthetic_asl_data["m0"],
            acquisition=acquisition,
            mask=synthetic_asl_data["mask"],
        )

        assert isinstance(result, ASLQuantificationResult)
        assert result.cbf_map is not None
        assert result.cbf_map.units == "mL/100g/min"
        assert result.cbf_map.name == "CBF"
        assert result.quality_mask is not None
        assert result.att_map is None
        assert result.r_squared is None

    def test_quantify_cbf_pcasl_array_m0(self, synthetic_asl_data: dict) -> None:
        """Test CBF quantification with pCASL and array M0."""
        # Create M0 array with spatial variation
        m0_array = np.ones(synthetic_asl_data["shape"]) * 1000
        m0_array += np.random.uniform(-100, 100, synthetic_asl_data["shape"])

        result = quantify_cbf(
            delta_m=synthetic_asl_data["delta_m"],
            m0=m0_array,
            acquisition=ASLAcquisitionParams(pld=1800.0, labeling_duration=1800.0),
            mask=synthetic_asl_data["mask"],
        )

        assert isinstance(result, ASLQuantificationResult)
        assert result.m0_used is not None
        assert result.m0_used.shape == synthetic_asl_data["shape"]

    def test_quantify_cbf_pasl(self, synthetic_asl_data: dict) -> None:
        """Test CBF quantification with PASL."""
        result = quantify_cbf(
            delta_m=synthetic_asl_data["delta_m"],
            m0=synthetic_asl_data["m0"],
            acquisition=ASLAcquisitionParams(
                labeling_type=LabelingType.PASL, pld=1500.0, bolus_duration=700.0
            ),
            method=SinglePLDConfig(labeling_efficiency=0.98),
        )

        assert isinstance(result, ASLQuantificationResult)
        assert result.cbf_map is not None

    def test_quantify_cbf_pasl_default_bolus(self, synthetic_asl_data: dict) -> None:
        """Test PASL quantification without a bolus duration (700 ms is used)."""
        default = quantify_cbf(
            delta_m=synthetic_asl_data["delta_m"],
            m0=synthetic_asl_data["m0"],
            acquisition=ASLAcquisitionParams(labeling_type="pasl", pld=1500.0),
        )
        explicit = quantify_cbf(
            delta_m=synthetic_asl_data["delta_m"],
            m0=synthetic_asl_data["m0"],
            acquisition=ASLAcquisitionParams(
                labeling_type="pasl", pld=1500.0, bolus_duration=700.0
            ),
        )

        assert isinstance(default, ASLQuantificationResult)
        np.testing.assert_array_equal(default.cbf_map.values, explicit.cbf_map.values)

    def test_default_method_is_single_pld(self, synthetic_asl_data: dict) -> None:
        acquisition = ASLAcquisitionParams()
        default = quantify_cbf(
            synthetic_asl_data["delta_m"], synthetic_asl_data["m0"], acquisition
        )
        named = quantify_cbf(
            synthetic_asl_data["delta_m"],
            synthetic_asl_data["m0"],
            acquisition,
            "single_pld",
        )
        np.testing.assert_array_equal(default.cbf_map.values, named.cbf_map.values)

    def test_cbf_units_ml_100g_min(self, synthetic_asl_data: dict) -> None:
        """Test that CBF is in mL/100g/min units (ASL Lexicon)."""
        result = quantify_cbf(
            delta_m=synthetic_asl_data["delta_m"],
            m0=synthetic_asl_data["m0"],
            acquisition=ASLAcquisitionParams(),
        )

        # Scaling factor should be 6000 for mL/100g/min
        assert result.scaling_factor == 6000.0
        assert result.cbf_map.units == "mL/100g/min"

    def test_cbf_reasonable_range(self, synthetic_asl_data: dict) -> None:
        """Test that CBF values are in reasonable physiological range."""
        result = quantify_cbf(
            delta_m=synthetic_asl_data["delta_m"],
            m0=synthetic_asl_data["m0"],
            acquisition=ASLAcquisitionParams(),
            mask=synthetic_asl_data["mask"],
        )

        # Get masked CBF values
        cbf_values = result.cbf_map.values[synthetic_asl_data["mask"]]

        # CBF should generally be in 0-200 ml/100g/min range
        assert np.all(cbf_values >= 0), "CBF should be non-negative"
        assert np.all(cbf_values < 200), "CBF should be < 200 ml/100g/min"

    def test_quality_mask_filters_outliers(self, synthetic_asl_data: dict) -> None:
        """Test that quality mask filters unreasonable values."""
        # Create data with some outliers
        delta_m = synthetic_asl_data["delta_m"].copy()
        delta_m[5, 5, 2] = 0  # Zero signal
        delta_m[6, 6, 2] = -1  # Negative signal

        result = quantify_cbf(
            delta_m=delta_m,
            m0=synthetic_asl_data["m0"],
            acquisition=ASLAcquisitionParams(),
            mask=synthetic_asl_data["mask"],
        )

        # Quality mask should be 3D
        assert result.quality_mask.ndim == 3
        assert not result.quality_mask[5, 5, 2]
        assert not result.quality_mask[6, 6, 2]

    def test_negative_m0_raises_error(self, synthetic_asl_data: dict) -> None:
        """Test that negative M0 raises error."""
        with pytest.raises(DataValidationError, match="M0 must be positive"):
            quantify_cbf(
                delta_m=synthetic_asl_data["delta_m"],
                m0=-1000.0,
                acquisition=ASLAcquisitionParams(),
                mask=synthetic_asl_data["mask"],
            )

    def test_single_pld_rejects_pld_sequence(self, synthetic_asl_data: dict) -> None:
        with pytest.raises(DataValidationError, match="needs one PLD"):
            quantify_cbf(
                synthetic_asl_data["delta_m"],
                synthetic_asl_data["m0"],
                ASLAcquisitionParams(pld=[500.0, 1000.0]),
            )

    def test_cbf_increases_with_delta_m(self) -> None:
        """Test that CBF increases with delta_m."""
        m0 = 1000.0
        acquisition = ASLAcquisitionParams()
        delta_m_low = np.ones((5, 5, 2)) * 10
        delta_m_high = np.ones((5, 5, 2)) * 20

        result_low = quantify_cbf(delta_m_low, m0, acquisition)
        result_high = quantify_cbf(delta_m_high, m0, acquisition)

        cbf_low = np.mean(result_low.cbf_map.values)
        cbf_high = np.mean(result_high.cbf_map.values)

        assert cbf_high > cbf_low, "Higher delta_m should give higher CBF"

    def test_with_mask_zeros_outside(self) -> None:
        """Test that voxels outside the mask are zero."""
        shape = (8, 8, 4)
        delta_m = np.random.rand(*shape) * 40
        m0 = 1000.0

        mask = np.zeros(shape, dtype=bool)
        mask[2:6, 2:6, 1:3] = True

        result = quantify_cbf(delta_m, m0, ASLAcquisitionParams(), mask=mask)

        # Outside mask should be 0
        assert np.all(result.cbf_map.values[~mask] == 0)


class TestSinglePLDOptionsChangeOutput:
    """Each option and each acquisition field changes the CBF of ``single_pld``."""

    DELTA_M = np.full((4, 4, 2), 8.0)
    M0 = 1000.0

    def _cbf(self, config="single_pld", **acquisition) -> np.ndarray:
        result = quantify_cbf(
            self.DELTA_M, self.M0, ASLAcquisitionParams(**acquisition), config
        )
        return result.cbf_map.values

    @pytest.mark.parametrize("scheme", SCHEMES)
    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("t1_blood", 1800.0),
            ("partition_coefficient", 0.98),
            ("labeling_efficiency", 0.7),
        ],
    )
    def test_method_option_changes_cbf(self, scheme, option, value) -> None:
        base = self._cbf(labeling_type=scheme)
        changed = self._cbf(SinglePLDConfig(**{option: value}), labeling_type=scheme)
        assert np.all(base > 0)
        assert not np.allclose(changed, base, rtol=1e-3)

    @pytest.mark.parametrize("scheme", SCHEMES)
    def test_pld_changes_cbf(self, scheme) -> None:
        base = self._cbf(labeling_type=scheme)
        changed = self._cbf(labeling_type=scheme, pld=2200.0)
        assert not np.allclose(changed, base, rtol=1e-3)

    @pytest.mark.parametrize("scheme", ["pcasl", "casl"])
    def test_labeling_duration_changes_continuous_cbf(self, scheme) -> None:
        base = self._cbf(labeling_type=scheme)
        changed = self._cbf(labeling_type=scheme, labeling_duration=1500.0)
        assert not np.allclose(changed, base, rtol=1e-3)

    def test_labeling_duration_is_not_in_the_pasl_equation(self) -> None:
        np.testing.assert_array_equal(
            self._cbf(labeling_type="pasl"),
            self._cbf(labeling_type="pasl", labeling_duration=1500.0),
        )

    def test_bolus_duration_scales_pasl_cbf(self) -> None:
        """CBF is inversely proportional to the bolus duration (TI1)."""
        base = self._cbf(labeling_type="pasl", bolus_duration=700.0)
        changed = self._cbf(labeling_type="pasl", bolus_duration=1400.0)
        np.testing.assert_allclose(changed, base / 2.0, rtol=1e-9)

    @pytest.mark.parametrize("scheme", ["pcasl", "casl"])
    def test_bolus_duration_is_not_in_the_continuous_equation(self, scheme) -> None:
        np.testing.assert_array_equal(
            self._cbf(labeling_type=scheme),
            self._cbf(labeling_type=scheme, bolus_duration=1400.0),
        )

    def test_pcasl_and_casl_give_equal_cbf(self) -> None:
        """Known limitation: pcasl and casl use the same equation."""
        np.testing.assert_array_equal(
            self._cbf(labeling_type="pcasl", pld=2000.0, labeling_duration=1500.0),
            self._cbf(labeling_type="casl", pld=2000.0, labeling_duration=1500.0),
        )

    @pytest.mark.parametrize("flavor", ["pasl_fair", "pasl_epistar", "pasl_picore"])
    def test_pulsed_variants_use_the_pulsed_equation(self, flavor) -> None:
        np.testing.assert_array_equal(
            self._cbf(labeling_type=flavor, bolus_duration=900.0),
            self._cbf(labeling_type="pasl", bolus_duration=900.0),
        )

    def test_vsasl_has_no_single_pld_equation(self) -> None:
        with pytest.raises(DataValidationError, match="no equation for labeling_type"):
            self._cbf(labeling_type="vsasl")

    def test_methods_state_their_labeling_types(self) -> None:
        single = QUANTIFICATION_METHODS.create("single_pld")
        multi = QUANTIFICATION_METHODS.create("multi_pld")
        assert single.labeling_types == frozenset(SINGLE_PLD_EQUATIONS)
        assert LabelingType.VSASL not in multi.labeling_types
        assert LabelingType.PCASL in multi.labeling_types
        assert BaseQuantificationMethod.labeling_types is None

    def test_multi_pld_rejects_vsasl(self) -> None:
        acquisition = ASLAcquisitionParams(labeling_type="vsasl", pld=[500.0, 1500.0])
        ones = np.ones((2, 2, 2, 2))
        with pytest.raises(DataValidationError, match="no equation for labeling_type"):
            QUANTIFICATION_METHODS.create("multi_pld").quantify(ones, 1.0, acquisition)

    @pytest.mark.parametrize(
        ("method", "pld"), [("single_pld", 1800.0), ("multi_pld", [500.0, 1500.0])]
    )
    def test_pipeline_config_rejects_vsasl(self, method, pld) -> None:
        from osipy.pipeline.asl_pipeline import ASLPipelineConfig

        acquisition = ASLAcquisitionParams(labeling_type="vsasl", pld=pld)
        with pytest.raises(DataValidationError, match="no equation for labeling_type"):
            ASLPipelineConfig(acquisition_params=acquisition, quantification=method)

    def test_labeling_type_changes_cbf(self) -> None:
        assert not np.allclose(
            self._cbf(labeling_type="pcasl"),
            self._cbf(labeling_type="pasl"),
            rtol=1e-3,
        )


class TestSinglePLDRecovery:
    """Recovery of the ground-truth CBF of the shared ASL DRO.

    The signal comes from the consensus equation with the DRO parameter maps.
    """

    PLD = 1800.0
    TAU = 1800.0
    T1B = 1650.0
    ALPHA = 0.85
    LAMBDA = 0.9

    @pytest.mark.parametrize("scheme", ["pcasl", "casl"])
    def test_continuous_scheme_recovers_cbf(self, asl_dro, scheme) -> None:
        mask = asl_dro["mask"]
        cbf_true = asl_dro["cbf"].astype(float)
        m0 = np.where(mask, asl_dro["m0"].astype(float), 1.0)

        # Consensus pCASL/CASL equation (Alsop 2015), solved for delta-M.
        delta_m = generate_asl_single_pld_signal(
            cbf_true,
            m0,
            pld=self.PLD,
            labeling_duration=self.TAU,
            t1_blood=self.T1B,
            partition_coefficient=self.LAMBDA,
            labeling_efficiency=self.ALPHA,
        )

        result = quantify_cbf(
            delta_m,
            m0,
            ASLAcquisitionParams(
                labeling_type=scheme, pld=self.PLD, labeling_duration=self.TAU
            ),
            SinglePLDConfig(
                t1_blood=self.T1B,
                partition_coefficient=self.LAMBDA,
                labeling_efficiency=self.ALPHA,
            ),
            mask,
        )

        within = _within_default_tolerance(
            result.cbf_map.values[mask], cbf_true[mask], "CBF_ASL"
        )
        assert within.all()
        np.testing.assert_allclose(
            result.cbf_map.values[mask], cbf_true[mask], rtol=1e-6
        )
        assert result.quality_mask[mask].all()

    def test_pasl_recovers_cbf(self, asl_dro) -> None:
        mask = asl_dro["mask"]
        cbf_true = asl_dro["cbf"].astype(float)
        m0 = np.where(mask, asl_dro["m0"].astype(float), 1.0)
        bolus_duration = 800.0
        alpha = 0.98

        # Consensus PASL (QUIPSS II) equation (Alsop 2015), solved for delta-M.
        delta_m = (
            cbf_true
            * 2.0
            * alpha
            * (bolus_duration / 1000.0)
            * m0
            / (6000.0 * self.LAMBDA * np.exp(self.PLD / self.T1B))
        )

        result = quantify_cbf(
            delta_m,
            m0,
            ASLAcquisitionParams(
                labeling_type="pasl", pld=self.PLD, bolus_duration=bolus_duration
            ),
            SinglePLDConfig(
                t1_blood=self.T1B,
                partition_coefficient=self.LAMBDA,
                labeling_efficiency=alpha,
            ),
            mask,
        )

        within = _within_default_tolerance(
            result.cbf_map.values[mask], cbf_true[mask], "CBF_ASL"
        )
        assert within.all()
        np.testing.assert_allclose(
            result.cbf_map.values[mask], cbf_true[mask], rtol=1e-6
        )


class TestMultiPLD:
    """Tests for the multi-PLD method."""

    @pytest.fixture(scope="class")
    def phantom(self) -> dict:
        """Small phantom with known CBF and ATT and a model-consistent signal."""
        rng = np.random.default_rng(7)
        shape = (4, 4, 2)
        cbf = rng.uniform(30.0, 80.0, shape)
        att_ms = rng.uniform(900.0, 1700.0, shape)
        m0 = rng.uniform(900.0, 1100.0, shape)
        return {
            "cbf": cbf,
            "att_ms": att_ms,
            "m0": m0,
            "delta_m": generate_asl_multi_pld_signal(LONG_PLDS, cbf, att_ms, m0),
            "mask": np.ones(shape, dtype=bool),
        }

    @staticmethod
    def _config(**options) -> MultiPLDConfig:
        options.setdefault("fitter", TIGHT_FITTER)
        return MultiPLDConfig(**options)

    @staticmethod
    def _acquisition(**fields) -> ASLAcquisitionParams:
        fields.setdefault("pld", LONG_PLDS)
        return ASLAcquisitionParams(**fields)

    def _run(self, phantom, config=None, **acquisition) -> ASLQuantificationResult:
        return quantify_cbf(
            phantom["delta_m"],
            phantom["m0"],
            self._acquisition(**acquisition),
            config if config is not None else self._config(),
            phantom["mask"],
        )

    def test_result_content(self, phantom: dict) -> None:
        result = self._run(phantom)
        assert isinstance(result, ASLQuantificationResult)
        assert result.cbf_map.units == "mL/100g/min"
        assert result.att_map is not None
        assert result.att_map.units == "ms"
        assert result.att_map.name == "ATT"
        assert result.r_squared is not None
        assert result.r_squared.shape == phantom["cbf"].shape
        assert result.scaling_factor == 6000.0
        np.testing.assert_array_equal(result.m0_used, phantom["m0"])

    def test_scalar_m0_gives_no_m0_used(self, phantom: dict) -> None:
        result = quantify_cbf(
            phantom["delta_m"], 1000.0, self._acquisition(), self._config()
        )
        assert result.m0_used is None

    def test_pld_count_mismatch_raises(self, phantom: dict) -> None:
        with pytest.raises(DataValidationError, match="number of PLDs"):
            self._run(phantom, pld=LONG_PLDS[:-1])

    def test_scalar_pld_raises(self, phantom: dict) -> None:
        """There is no default PLD list: the acquisition must give the PLDs."""
        with pytest.raises(DataValidationError, match="sequence of PLDs"):
            self._run(phantom, pld=1800.0)
        with pytest.raises(DataValidationError, match="sequence of PLDs"):
            quantify_cbf(
                phantom["delta_m"], phantom["m0"], ASLAcquisitionParams(), "multi_pld"
            )

    @pytest.mark.parametrize(
        ("options", "fields"),
        [
            pytest.param({"t1_blood": 1800.0}, {}, id="t1_blood"),
            pytest.param({"t1_tissue": 1100.0}, {}, id="t1_tissue"),
            pytest.param(
                {"partition_coefficient": 0.7}, {}, id="partition_coefficient"
            ),
            pytest.param({"labeling_efficiency": 0.7}, {}, id="labeling_efficiency"),
            pytest.param({}, {"pld": tuple(p + 200.0 for p in LONG_PLDS)}, id="pld"),
            pytest.param({}, {"labeling_duration": 1500.0}, id="labeling_duration"),
        ],
    )
    def test_method_option_or_acquisition_field_changes_output(
        self, phantom: dict, options, fields
    ) -> None:
        base = self._run(phantom)
        changed = self._run(phantom, self._config(**options), **fields)
        cbf_changed = not np.allclose(
            changed.cbf_map.values, base.cbf_map.values, rtol=1e-3
        )
        att_changed = not np.allclose(
            changed.att_map.values, base.att_map.values, rtol=1e-3
        )
        assert cbf_changed or att_changed

    @pytest.mark.parametrize(
        "fields",
        [
            {"labeling_type": "pasl"},
            {"labeling_type": "casl"},
            {"labeling_type": "pasl", "bolus_duration": 900.0},
        ],
        ids=["pasl", "casl", "pasl_bolus_duration"],
    )
    def test_labeling_type_has_no_effect(self, phantom: dict, fields) -> None:
        """Known limitation: multi_pld runs the pCASL model for each labeling scheme."""
        base = self._run(phantom)
        other = self._run(phantom, **fields)
        np.testing.assert_array_equal(other.cbf_map.values, base.cbf_map.values)
        np.testing.assert_array_equal(other.att_map.values, base.att_map.values)

    def test_fitter_option_changes_output(self, phantom: dict) -> None:
        """The nested fitter config reaches the fitter (GitHub issue #191)."""
        base = self._run(phantom)
        one_iteration = self._run(
            phantom, self._config(fitter=LMFitterConfig(max_iterations=1))
        )
        assert not np.allclose(
            one_iteration.cbf_map.values, base.cbf_map.values, rtol=1e-3
        )

    def test_fitter_tolerance_changes_output(self, phantom: dict) -> None:
        base = self._run(phantom)
        loose = self._run(
            phantom,
            self._config(fitter=LMFitterConfig(max_iterations=500, tolerance=1e-2)),
        )
        assert not np.allclose(loose.cbf_map.values, base.cbf_map.values, rtol=1e-3)

    def test_fitter_selection_changes_output(self, phantom: dict) -> None:
        base = self._run(phantom)
        bayesian = self._run(phantom, self._config(fitter=BayesianFitterConfig()))
        assert bayesian.att_map is not None
        assert not np.array_equal(bayesian.cbf_map.values, base.cbf_map.values)

    def test_fitter_r2_threshold_has_no_effect(self, phantom: dict) -> None:
        """Current behavior: the fitter option ``r2_threshold`` changes nothing.

        ``BaseFitter.fit_image`` passes ``r2_threshold`` to
        ``create_parameter_maps``, which does not apply it, and the quality
        mask of the method has no R-squared term. This is a known
        limitation. A fix changes the quality mask.
        """
        results = [
            self._run(
                phantom,
                self._config(
                    fitter=LMFitterConfig(max_iterations=1, r2_threshold=threshold)
                ),
            )
            for threshold in (0.0, 1.0)
        ]
        assert results[0].r_squared.max() < 1.0
        np.testing.assert_array_equal(results[0].quality_mask, results[1].quality_mask)
        np.testing.assert_array_equal(
            results[0].cbf_map.values, results[1].cbf_map.values
        )

    def test_default_fitter_equals_default_lm_fitter(self, phantom: dict) -> None:
        """The default nested config gives the result of LevenbergMarquardtFitter()."""
        result = self._run(phantom, MultiPLDConfig())

        model = BuxtonMultiPLDModel(plds=LONG_PLDS)
        normalized = phantom["delta_m"] / phantom["m0"][..., np.newaxis]
        maps = LevenbergMarquardtFitter().fit_image(
            model=BoundASLModel(model), data=normalized, mask=phantom["mask"]
        )
        np.testing.assert_array_equal(result.cbf_map.values, maps["CBF"].values)
        np.testing.assert_array_equal(
            result.att_map.values, maps["ATT"].values * 1000.0
        )

    def test_recovers_cbf_and_att(self, asl_dro) -> None:
        """Recover the ground-truth CBF and ATT of the shared ASL DRO.

        The signal comes from the Buxton equations with the DRO parameter
        maps, at the PLDs ``LONG_PLDS``. The default fitter settings do not
        converge on this data (known limitation), thus the test sets the fitter
        through the config (``TIGHT_FITTER``).
        """
        region = (slice(8, 24), slice(8, 24), slice(0, 2))
        mask = asl_dro["mask"][region]
        cbf_true = asl_dro["cbf"][region].astype(float)
        att_true = asl_dro["att"][region].astype(float) * 1000.0  # s to ms
        m0 = np.where(mask, asl_dro["m0"][region].astype(float), 1.0)
        assert mask.sum() > 100

        delta_m = generate_asl_multi_pld_signal(LONG_PLDS, cbf_true, att_true, m0)
        result = quantify_cbf(delta_m, m0, self._acquisition(), self._config(), mask)

        cbf_ok = _within_default_tolerance(
            result.cbf_map.values[mask], cbf_true[mask], "CBF_ASL"
        )
        att_ok = _within_default_tolerance(
            result.att_map.values[mask], att_true[mask], "ATT"
        )
        assert cbf_ok.all()
        assert att_ok.all()
        assert result.quality_mask[mask].all()


class TestLabelingDurationSequence:
    """A labeling duration for each volume gives the result of the one value."""

    def test_single_pld_reads_the_one_duration(self) -> None:
        delta_m = np.full((2, 2, 2), 10.0)
        m0 = np.full((2, 2, 2), 1000.0)
        method = QUANTIFICATION_METHODS.create("single_pld")
        scalar = method.compute_cbf(
            delta_m, m0, ASLAcquisitionParams(labeling_duration=1500.0)
        )
        sequence = method.compute_cbf(
            delta_m, m0, ASLAcquisitionParams(labeling_duration=[0.0, 1500.0, 1500.0])
        )
        default = method.compute_cbf(delta_m, m0, ASLAcquisitionParams())
        np.testing.assert_array_equal(sequence, scalar)
        assert not np.allclose(scalar, default)

    def test_different_durations_fail_at_quantification(self) -> None:
        ones = np.ones((2, 2, 2))
        acquisition = ASLAcquisitionParams(labeling_duration=[1500.0, 1800.0])
        with pytest.raises(DataValidationError, match="one labeling duration"):
            QUANTIFICATION_METHODS.create("single_pld").compute_cbf(
                ones, ones, acquisition
            )


class TestLabelingTypes:
    """Tests for labeling scheme parameters."""

    def test_labeling_type_enum(self) -> None:
        """Test LabelingType enum values."""
        assert LabelingType.PASL.value == "pasl"
        assert LabelingType.CASL.value == "casl"
        assert LabelingType.PCASL.value == "pcasl"
        assert LabelingType.PASL_FAIR.value == "pasl_fair"
        assert LabelingType.VSASL.value == "vsasl"
