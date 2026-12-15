"""Shared checks for option values.

A component constructor and a pydantic config validator use the same check,
so that each rule is written one time. The checks raise
``DataValidationError``. A pydantic validator calls a check through
``check_in_validator``, because pydantic needs a ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sized
from numbers import Real
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from osipy.common.exceptions import DataValidationError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def is_finite_number(value: object) -> TypeGuard[float]:
    """Return True if ``value`` is a real number that is not NaN or infinite.

    Parameters
    ----------
    value : object
        Value to test. A boolean is not a number here.

    Returns
    -------
    bool
        True for a finite Python or NumPy real number. False for a value
        that ``math.isfinite`` cannot convert to a float, for example a
        ``numpy.timedelta64`` or an int too large for a float.
    """
    if not _is_real(value):
        return False
    try:
        return math.isfinite(value)
    except (TypeError, OverflowError):
        return False


def check_positive(name: str, value: object) -> float:
    """Return ``value`` as a float if it is finite and above 0.

    Parameters
    ----------
    name : str
        Name of the option for the message.
    value : object
        Value to check.

    Returns
    -------
    float
        The value.

    Raises
    ------
    DataValidationError
        If ``value`` is not a finite number above 0.
    """
    if not _is_real(value):
        msg = f"{name} must be a number above 0, got {value!r}"
        raise DataValidationError(msg)
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        msg = f"{name} must be finite and above 0, got {value!r}"
        raise DataValidationError(msg)
    return number


def check_fraction(name: str, value: object) -> float:
    """Return ``value`` as a float if it is finite and in the interval (0, 1).

    Parameters
    ----------
    name : str
        Name of the option for the message.
    value : object
        Value to check.

    Returns
    -------
    float
        The value.

    Raises
    ------
    DataValidationError
        If ``value`` is not a number between 0 and 1 (exclusive).
    """
    if not _is_real(value):
        msg = f"{name} must be a number between 0 and 1, got {value!r}"
        raise DataValidationError(msg)
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        msg = f"{name} must be between 0 and 1 (exclusive), got {value!r}"
        raise DataValidationError(msg)
    return number


def check_lower_upper(name: str, pair: object, *, finite: bool = True) -> None:
    """Check one ``[lower, upper]`` bound of a parameter.

    Parameters
    ----------
    name : str
        Parameter name for the message.
    pair : object
        The bound.
    finite : bool
        If True, the two values must be finite numbers.

    Raises
    ------
    DataValidationError
        If ``pair`` does not have two items, if ``finite`` is True and a
        value is not a finite number, or if the lower bound is above the
        upper bound.
    """
    if isinstance(pair, str) or not isinstance(pair, Sized) or len(pair) != 2:
        msg = f"Bounds for '{name}' must be [lower, upper], got {pair}"
        raise DataValidationError(msg)
    lower, upper = cast("Any", pair)
    if finite and not (is_finite_number(lower) and is_finite_number(upper)):
        msg = f"Bounds for '{name}' must be finite numbers, got [{lower}, {upper}]"
        raise DataValidationError(msg)
    if lower > upper:
        msg = f"Lower bound > upper bound for '{name}': [{lower}, {upper}]"
        raise DataValidationError(msg)


def check_instance[T](value: object, cls: type[T], label: str) -> T:
    """Return ``value`` if it is an instance of ``cls``.

    Parameters
    ----------
    value : object
        Object to check.
    cls : type[T]
        Class that ``value`` must have.
    label : str
        Name of the value for the message (for example
        ``"acquisition_params"``).

    Returns
    -------
    T
        The same object.

    Raises
    ------
    DataValidationError
        If ``value`` is not an instance of ``cls``.
    """
    if not isinstance(value, cls):
        article = "an" if cls.__name__[:1] in "AEIOU" else "a"
        msg = f"{label} must be {article} {cls.__name__}, got {type(value).__name__}"
        raise DataValidationError(msg)
    return value


def check_parameter_names(
    option: str, names: Iterable[str] | None, parameters: list[str]
) -> None:
    """Check that a per-parameter option names only parameters of the model.

    Parameters
    ----------
    option : str
        Name of the option for the message (for example ``"bounds"``).
    names : Iterable[str] | None
        Parameter names that the option gives, or None.
    parameters : list[str]
        Parameter names of the signal model.

    Raises
    ------
    DataValidationError
        If ``names`` has a name that is not in ``parameters``. The message
        lists the valid names.
    """
    if not names:
        return
    unknown = sorted(set(names) - set(parameters))
    if unknown:
        msg = (
            f"{option} names parameters that the model does not have: "
            f"{', '.join(unknown)}. Valid: {', '.join(parameters)}"
        )
        raise DataValidationError(msg)


def check_in_validator[T](check: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Call a check and change its ``DataValidationError`` into a ``ValueError``.

    Use this in a pydantic validator. Pydantic changes the ``ValueError``
    into a ``ValidationError``.

    Parameters
    ----------
    check : Callable
        A check that raises ``DataValidationError``.
    *args : Any
        Positional arguments for ``check``.
    **kwargs : Any
        Keyword arguments for ``check``.

    Returns
    -------
    T
        The result of ``check``.

    Raises
    ------
    ValueError
        If ``check`` raises ``DataValidationError``. The message is the
        same.
    """
    try:
        return check(*args, **kwargs)
    except DataValidationError as exc:
        raise ValueError(str(exc)) from exc


def _is_real(value: object) -> TypeGuard[Real]:
    """Return True if ``value`` is a Python or NumPy real number, not a bool."""
    return not isinstance(value, bool) and isinstance(value, Real)


__all__ = [
    "check_fraction",
    "check_in_validator",
    "check_instance",
    "check_lower_upper",
    "check_parameter_names",
    "check_positive",
    "is_finite_number",
]
