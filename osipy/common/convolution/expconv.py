"""Exponential convolution functions for pharmacokinetic modeling.

This module implements the recursive formula for the convolution of a signal
with a normalized exponential function. It is the building block of the
compartmental pharmacokinetic models.

GPU/CPU agnostic using the xp array module pattern.

References
----------
Flouri D, Lesnic D, Sourbron SP (2016). Fitting the two-compartment
model in DCE-MRI by linear inversion. Magn Reson Med. 76(3):998-1006.
doi:10.1002/mrm.25991

Attribution
-----------
``expconv`` adapts the recursive exponential-convolution algorithm from
dcmri v0.6.20 (https://github.com/dcmri/dcmri, module
``src/dcmri/utils.py``), licensed under the Apache License, Version 2.0.
Modified: ``t`` is necessary and ``dt`` is removed, batched/GPU array-module
path, checks of ``T`` and ``t``, and a series for small time steps. See the
project NOTICE file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from osipy.common.backend import get_array_module
from osipy.common.exceptions import DataValidationError

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def expconv(
    f: NDArray[np.floating],
    T: float | NDArray[np.floating],
    t: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Convolve a signal with normalized exponential function(s).

    Computes the convolution of Flouri et al. (2016), Eq. A1:

        g(t) = (1/T) * integral_0^t f(u) * exp(-(t-u)/T) du

    The exponential has unit area. Thus ``T * expconv(f, T, t)`` is the
    convolution with ``exp(-t/T)``, and the result goes to ``f`` when ``T``
    goes to 0. The first time point is the exception: there the result is 0
    for each ``T > 0``. The function integrates the exponential exactly and
    interpolates ``f`` linearly between the time points. The time points can
    have a non-uniform spacing.

    Handles both single-voxel (scalar *T*) and batch (array *T*) cases.
    When *T* is an array, every voxel is processed in a single pass
    with the loop running over time points, which is efficient on CPU and GPU.

    Parameters
    ----------
    f : ndarray
        Input signal (e.g., arterial input function).
        Shape ``(n_times,)`` or ``(n_times, 1)`` or
        ``(n_times, n_voxels)``.
    T : float or ndarray
        Time constant(s) of the exponential, in the unit of ``t``.
        Scalar for a single convolution, or array of shape
        ``(n_voxels,)`` for batch convolution. ``T = 0`` returns ``f``.
        An infinite ``T`` returns zeros.
    t : ndarray
        Time points. Shape ``(n_times,)`` or ``(n_times, 1)``. The values
        must increase strictly.

    Returns
    -------
    ndarray
        Convolution result.  The shape of ``f`` for scalar *T*,
        ``(n_times, n_voxels)`` for array *T*.

    Raises
    ------
    DataValidationError
        If ``f`` and ``t`` have different lengths, if ``f`` has more than
        one column and not one column for each value of ``T``, if ``t``
        does not increase strictly, or if a value of ``T`` is negative.

    Notes
    -----
    The recursive algorithm of the Appendix of Flouri et al. (2016) is used.
    With ``x[i] = (t[i+1] - t[i]) / T``:

        g[i+1] = exp(-x[i]) * g[i] + f[i] * E0 + (f[i+1] - f[i]) * E1 / x[i]

    where ``E0 = 1 - exp(-x[i])`` and ``E1 = x[i] - E0``. The linear
    interpolation of ``f`` is the only approximation. For ``x`` below 1e-3,
    the difference ``x - E0`` loses digits, thus ``E1 / x`` comes from the
    series ``x/2 - x**2/6 + x**3/24 - x**4/120``. The limit of 1e-3 is for
    float64 values.

    This is O(n) in computation time, compared to O(n^2) for naive
    numerical integration.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.common.convolution import expconv
    >>> t = np.linspace(0, 10, 101)
    >>> aif = np.exp(-t / 2)  # Input function
    >>> T = 5.0  # Time constant in the unit of t
    >>> result = expconv(aif, T, t)

    References
    ----------
    .. [1] Flouri D, Lesnic D, Sourbron SP (2016). Fitting the
           two-compartment model in DCE-MRI by linear inversion.
           Magn Reson Med. 76(3):998-1006. doi:10.1002/mrm.25991
    """
    xp = get_array_module(f)
    f = xp.asarray(f)
    t_flat = xp.asarray(t).ravel()  # may arrive as (n_time, 1) from batch predict
    n = len(t_flat)

    T_val = xp.asarray(T)
    is_scalar = T_val.ndim == 0
    T_arr = T_val.reshape(-1)  # (n_voxels,)

    f_shape = f.shape
    if is_scalar:
        if f.size != n:
            raise DataValidationError("f and t must have the same length")
        f = f.reshape(n, 1)
    elif f.ndim == 1:
        f = f[:, xp.newaxis]
    if f.shape[0] != n:
        raise DataValidationError("f and t must have the same length")
    if f.shape[1] not in (1, T_arr.shape[0]):
        raise DataValidationError(
            "f must have one column, or one column for each value of T"
        )
    if bool(xp.any(T_arr < 0)):
        raise DataValidationError("T must not be negative")
    dt_arr = t_flat[1:] - t_flat[:-1]
    if not bool(xp.all(dt_arr > 0)):
        raise DataValidationError("t must increase strictly")

    # T = 0 gives the input signal; these columns are replaced at the end.
    is_zero = T_arr == 0
    x = dt_arr[:, xp.newaxis] / xp.where(is_zero, 1.0, T_arr)  # (n-1, n_voxels)
    # The arrays below have the shape (n-1, n_voxels). They are changed in place,
    # because each temporary array of this size costs as much as the arithmetic.
    E0 = xp.expm1(-x)
    xp.negative(E0, out=E0)  # 1 - exp(-x)
    E = 1.0 - E0

    # E1/x = 1 - E0/x loses digits for a small x, thus a series is used there:
    # x/2 - x^2/6 + x^3/24 - x^4/120. The two clamps keep the branch that is
    # not used free of overflow and of 0/0.
    x_small = xp.minimum(x, 1e-3)
    series = x_small / 120.0
    xp.subtract(1.0 / 24.0, series, out=series)
    series *= x_small
    xp.subtract(1.0 / 6.0, series, out=series)
    series *= x_small
    xp.subtract(0.5, series, out=series)
    series *= x_small
    direct = xp.maximum(x, 1e-3)
    xp.divide(E0, direct, out=direct)
    xp.subtract(1.0, direct, out=direct)
    E1_over_x = xp.where(x < 1e-3, series, direct)

    add = f[:-1] * E0 + (f[1:] - f[:-1]) * E1_over_x  # (n-1, n_voxels)

    result = xp.zeros((n, T_arr.shape[0]), dtype=xp.result_type(f.dtype, x.dtype))
    for i in range(n - 1):
        result[i + 1] = E[i] * result[i] + add[i]
    result = xp.where(is_zero, f, result)

    return result.reshape(f_shape) if is_scalar else result
