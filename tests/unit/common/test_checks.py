"""Tests for the shared option checks in ``osipy.common.checks``."""

from __future__ import annotations

import numpy as np
import pytest

from osipy.common.checks import (
    check_fraction,
    check_in_validator,
    check_instance,
    check_lower_upper,
    check_parameter_names,
    check_positive,
    is_finite_number,
)
from osipy.common.exceptions import DataValidationError


class TestIsFiniteNumber:
    @pytest.mark.parametrize("value", [1, 0.5, -3.0, np.float32(2.0), np.int64(4)])
    def test_accepts_finite_real_numbers(self, value: object) -> None:
        assert is_finite_number(value)

    @pytest.mark.parametrize(
        "value",
        [True, np.bool_(True), float("nan"), float("inf"), "1", None, 1 + 2j, [1.0]],
    )
    def test_rejects_other_values(self, value: object) -> None:
        assert not is_finite_number(value)

    @pytest.mark.parametrize("value", [np.timedelta64(5, "s"), 10**400])
    def test_rejects_values_without_float_conversion(self, value: object) -> None:
        # math.isfinite raises TypeError or OverflowError for these values.
        assert not is_finite_number(value)


class TestCheckPositive:
    def test_returns_float(self) -> None:
        value = check_positive("option", np.float32(2.0))
        assert value == 2.0
        assert type(value) is float

    @pytest.mark.parametrize("value", [0, -1.0, float("inf"), float("nan"), True, "2"])
    def test_rejects(self, value: object) -> None:
        with pytest.raises(DataValidationError, match="option"):
            check_positive("option", value)


class TestCheckFraction:
    def test_returns_float(self) -> None:
        assert check_fraction("option", 0.2) == 0.2

    @pytest.mark.parametrize("value", [0, 1, 1.5, -0.1, float("nan"), False, "0.2"])
    def test_rejects(self, value: object) -> None:
        with pytest.raises(DataValidationError, match="option"):
            check_fraction("option", value)


class TestCheckBoundPair:
    def test_accepts_ordered_pair(self) -> None:
        check_lower_upper("D", (0.0, 1.0))
        check_lower_upper("D", [1.0, 1.0])

    def test_rejects_wrong_length(self) -> None:
        with pytest.raises(DataValidationError, match=r"must be \[lower, upper\]"):
            check_lower_upper("D", (0.0, 1.0, 2.0))
        with pytest.raises(DataValidationError, match=r"must be \[lower, upper\]"):
            check_lower_upper("D", "ab")

    def test_rejects_reversed_pair(self) -> None:
        with pytest.raises(DataValidationError, match="Lower bound > upper bound"):
            check_lower_upper("D", (2.0, 1.0))

    def test_finite_is_optional(self) -> None:
        with pytest.raises(DataValidationError, match="finite numbers"):
            check_lower_upper("D", (0.0, float("inf")))
        check_lower_upper("D", (0.0, float("inf")), finite=False)


class TestCheckParameterNames:
    def test_accepts_known_names_and_none(self) -> None:
        check_parameter_names("bounds", {"D": 1, "f": 2}, ["S0", "D", "f"])
        check_parameter_names("bounds", None, ["D"])

    def test_message_lists_unknown_and_valid_names(self) -> None:
        with pytest.raises(DataValidationError) as excinfo:
            check_parameter_names("initial_guess", ["x", "D"], ["S0", "D"])
        message = str(excinfo.value)
        assert message.startswith("initial_guess names parameters")
        assert "x" in message
        assert "Valid: S0, D" in message


class TestCheckInstance:
    def test_returns_the_object(self) -> None:
        value = 3
        assert check_instance(value, int, "count") is value

    def test_message_has_label_and_article(self) -> None:
        class Apple:
            pass

        with pytest.raises(DataValidationError, match="count must be a int, got str"):
            check_instance("3", int, "count")
        with pytest.raises(DataValidationError, match="fruit must be an Apple"):
            check_instance(3, Apple, "fruit")


class TestAsValueError:
    def test_returns_the_result(self) -> None:
        assert check_in_validator(check_positive, "option", 2) == 2.0

    def test_changes_the_error_type_and_keeps_the_message(self) -> None:
        with pytest.raises(
            ValueError, match="option must be a number above 0"
        ) as excinfo:
            check_in_validator(check_positive, "option", "2")
        assert not isinstance(excinfo.value, DataValidationError)
        assert isinstance(excinfo.value.__cause__, DataValidationError)

    def test_other_errors_pass_through(self) -> None:
        def boom() -> None:
            raise KeyError("x")

        with pytest.raises(KeyError):
            check_in_validator(boom)
