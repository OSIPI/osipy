"""Unit tests for osipy.common.types module."""

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.types import (
    AcquisitionParams,
    ASLAcquisitionParams,
    DCEAcquisitionParams,
    DSCAcquisitionParams,
    IVIMAcquisitionParams,
    LabelingType,
)


class TestAcquisitionParams:
    """Tests for AcquisitionParams base class."""

    def test_default_initialization(self) -> None:
        """Test default initialization."""
        params = AcquisitionParams()
        assert params.tr is None
        assert params.te is None
        assert params.field_strength is None


class TestDCEAcquisitionParams:
    """Tests for DCEAcquisitionParams."""

    def test_default_initialization(self) -> None:
        """Test default initialization."""
        params = DCEAcquisitionParams()
        assert params.flip_angles == []
        assert params.baseline_frames == 5
        assert params.temporal_resolution == 1.0
        assert params.relaxivity == 4.5


class TestDSCAcquisitionParams:
    """Tests for DSCAcquisitionParams."""

    def test_default_initialization(self) -> None:
        """Test default initialization."""
        params = DSCAcquisitionParams()
        assert params.baseline_frames == 10


class TestASLAcquisitionParams:
    """Tests for ASLAcquisitionParams."""

    def test_default_initialization(self) -> None:
        """Test default initialization."""
        params = ASLAcquisitionParams()
        assert params.labeling_type == LabelingType.PCASL
        assert params.pld == 1800.0
        assert params.labeling_duration == 1800.0
        assert params.background_suppression is False
        assert params.bs_efficiency == 1.0
        assert params.m0_scale is None
        assert params.bolus_duration is None
        assert params.label_control_order == "label_first"
        assert params.is_multi_pld is False

    def test_with_multi_pld(self) -> None:
        """Test multi-PLD initialization: a PLD sequence is stored as a tuple."""
        params = ASLAcquisitionParams(
            pld=[200, 500, 1000, 1500, 2000],
            labeling_type=LabelingType.PCASL,
        )
        assert params.pld == (200.0, 500.0, 1000.0, 1500.0, 2000.0)
        assert params.is_multi_pld is True

    def test_labeling_type_from_string(self) -> None:
        params = ASLAcquisitionParams(labeling_type="casl")
        assert params.labeling_type is LabelingType.CASL

    def test_labeling_type_members(self) -> None:
        assert [member.value for member in LabelingType] == [
            "pcasl",
            "pasl",
            "casl",
            "pasl_fair",
            "pasl_epistar",
            "pasl_picore",
            "vsasl",
        ]

    def test_invalid_values_raise(self) -> None:
        from osipy.common.exceptions import DataValidationError

        with pytest.raises(DataValidationError, match="labeling_type"):
            ASLAcquisitionParams(labeling_type="no_such_type")
        with pytest.raises(DataValidationError, match="label_control_order"):
            ASLAcquisitionParams(label_control_order="labels_first")
        with pytest.raises(DataValidationError, match="pld"):
            ASLAcquisitionParams(pld=[])

    @pytest.mark.parametrize(
        "pld",
        [
            None,
            "1800",
            True,
            -5.0,
            float("nan"),
            float("inf"),
            [500.0, -1.0],
            [500.0, float("nan")],
            [500.0, "x"],
            np.array([]),
            np.array([[500.0, 1000.0]]),
        ],
    )
    def test_invalid_pld_raises(self, pld) -> None:
        from osipy.common.exceptions import DataValidationError

        with pytest.raises(DataValidationError, match="pld"):
            ASLAcquisitionParams(pld=pld)

    @pytest.mark.parametrize(
        "pld", [2000, 2000.0, np.float32(2000.0), np.int64(2000), np.array(2000.0)]
    )
    def test_scalar_pld_is_stored_as_float(self, pld) -> None:
        params = ASLAcquisitionParams(pld=pld)
        assert type(params.pld) is float
        assert params.pld == 2000.0
        assert params.is_multi_pld is False

    def test_zero_is_accepted_for_pld_and_labeling_duration(self) -> None:
        """BIDS sidecars hold 0 for M0 volumes and for pulsed labeling."""
        params = ASLAcquisitionParams(pld=[0.0, 1800.0], labeling_duration=0.0)
        assert params.pld == (0.0, 1800.0)
        assert params.labeling_duration == 0.0
        assert ASLAcquisitionParams(pld=0.0).pld == 0.0

    def test_sequence_labeling_duration_is_stored_as_tuple(self) -> None:
        """BIDS permits one LabelingDuration for each volume, 0 for an M0 scan."""
        params = ASLAcquisitionParams(labeling_duration=[0, 1800, 1800.0])
        assert params.labeling_duration == (0.0, 1800.0, 1800.0)
        assert params.effective_labeling_duration == 1800.0
        assert ASLAcquisitionParams().effective_labeling_duration == 1800.0
        assert (
            ASLAcquisitionParams(labeling_duration=[0.0]).effective_labeling_duration
            == 0.0
        )

    def test_different_labeling_durations_fail_when_one_value_is_read(self) -> None:
        params = ASLAcquisitionParams(labeling_duration=[0.0, 1500.0, 1800.0])
        with pytest.raises(DataValidationError, match="one labeling duration"):
            _ = params.effective_labeling_duration

    @pytest.mark.parametrize(
        "bad", [[], [1800.0, -1.0], [1800.0, float("nan")], "1800"]
    )
    def test_bad_labeling_duration_is_rejected(self, bad) -> None:
        with pytest.raises(DataValidationError, match="labeling_duration"):
            ASLAcquisitionParams(labeling_duration=bad)

    def test_array_pld_is_stored_as_tuple_of_floats(self) -> None:
        params = ASLAcquisitionParams(pld=np.array([500, 1000], dtype=np.int32))
        assert params.pld == (500.0, 1000.0)
        assert all(type(value) is float for value in params.pld)

    @pytest.mark.parametrize(
        "fields",
        [
            {"labeling_duration": -1.0},
            {"labeling_duration": float("nan")},
            {"labeling_duration": None},
            {"bolus_duration": 0.0},
            {"bolus_duration": float("inf")},
            {"bolus_duration": "700"},
            {"bolus_duration": np.timedelta64(700, "ms")},
            {"labeling_duration": 10**400},
        ],
    )
    def test_invalid_durations_raise(self, fields) -> None:
        from osipy.common.exceptions import DataValidationError

        with pytest.raises(DataValidationError, match="duration"):
            ASLAcquisitionParams(**fields)


class TestIVIMAcquisitionParams:
    """Tests for IVIMAcquisitionParams."""

    def test_default_initialization(self) -> None:
        """Test default initialization."""
        params = IVIMAcquisitionParams()
        np.testing.assert_array_equal(
            params.b_values,
            np.array(
                [0, 10, 20, 40, 80, 110, 140, 170, 200, 300, 400, 500, 600, 700, 800]
            ),
        )

    def test_with_custom_bvalues(self) -> None:
        """Test with custom b-values."""
        b_vals = np.array([0, 10, 20, 50, 100, 200, 400, 800])
        params = IVIMAcquisitionParams(b_values=b_vals)
        np.testing.assert_array_equal(params.b_values, b_vals)


class TestASLPLDAccessors:
    """``ASLAcquisitionParams.plds`` and ``single_pld``."""

    def test_single_delay(self) -> None:
        from osipy.common.types import ASLAcquisitionParams

        params = ASLAcquisitionParams(pld=1500.0)
        assert params.single_pld == 1500.0
        assert params.plds == (1500.0,)

    def test_sequence_of_delays(self) -> None:
        from osipy.common.exceptions import DataValidationError
        from osipy.common.types import ASLAcquisitionParams

        params = ASLAcquisitionParams(pld=[500.0, 1000.0])
        assert params.plds == (500.0, 1000.0)
        with pytest.raises(DataValidationError, match="sequence of 2 PLDs"):
            _ = params.single_pld
