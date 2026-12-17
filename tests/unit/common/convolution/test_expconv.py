"""Unit tests for exponential convolution functions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from osipy.common.convolution import expconv
from osipy.common.convolution.expconv import _solve_recursion
from osipy.common.exceptions import DataValidationError


class TestExpconv:
    """Tests for expconv() recursive exponential convolution."""

    def test_expconv_empty_input(self):
        """Test expconv with empty arrays."""
        result = expconv(np.array([]), 1.0, np.array([]))
        assert len(result) == 0

    def test_expconv_zero_time_constant_returns_input(self):
        """A zero time constant makes the exponential a delta function."""
        t = np.linspace(0, 10, 101)
        f = np.sin(t) + 2.0

        assert_array_equal(expconv(f, 0.0, t), f)

    def test_expconv_zero_time_constant_in_batch(self):
        """A zero in an array of time constants gives the input in that column."""
        t = np.linspace(0, 10, 101)
        f = np.sin(t) + 2.0

        result = expconv(f, np.array([0.0, 2.0]), t)

        assert_array_equal(result[:, 0], f)
        assert_array_equal(result[:, 1], expconv(f, 2.0, t))

    def test_expconv_small_time_constant_approaches_input(self):
        """The result goes to the input when the time constant goes to zero."""
        t = np.linspace(0, 10, 101)
        f = np.sin(t) + 2.0

        result = expconv(f, 1e-6, t)

        assert_allclose(result[1:], f[1:], rtol=1e-4)

    @pytest.mark.parametrize("T", [-1.0, np.array([2.0, -1.0])])
    def test_expconv_negative_time_constant_raises(self, T):
        """A negative time constant is an error for scalar and array input."""
        t = np.linspace(0, 10, 101)
        f = np.ones_like(t)

        with pytest.raises(DataValidationError, match="must not be negative"):
            expconv(f, T, t)

    @pytest.mark.parametrize(
        "t",
        [[0.0, 1.0, 1.0, 2.0], [0.0, 2.0, 1.0, 3.0], [0.0, np.nan, 2.0, 3.0]],
    )
    def test_expconv_time_must_increase(self, t):
        """Equal, decreasing or NaN time points are an error."""
        with pytest.raises(DataValidationError, match="increase strictly"):
            expconv(np.ones(4), 1.0, np.array(t))

    def test_expconv_mismatched_lengths(self):
        """Test that mismatched lengths raise error."""
        t = np.linspace(0, 10, 101)
        f = np.ones(100)  # Wrong length

        with pytest.raises(DataValidationError, match="same length"):
            expconv(f, 1.0, t)

    def test_expconv_mismatched_lengths_in_batch(self):
        """Mismatched lengths raise an error for an array of time constants."""
        t = np.linspace(0, 10, 101)

        with pytest.raises(DataValidationError, match="same length"):
            expconv(np.ones(100), np.array([1.0, 2.0]), t)

    def test_expconv_infinite_time_constant_returns_zeros(self):
        """The normalized exponential goes to zero for an infinite time constant."""
        t = np.linspace(0, 10, 101)
        f = np.ones_like(t)

        assert_array_equal(expconv(f, np.inf, t), np.zeros_like(t))

    def test_expconv_large_time_constant_gives_integral(self):
        """For a very large T, ``T * expconv`` is the running integral of f.

        2CXM and 2CUM use ``T = 1e15`` for an infinite transit time.
        """
        t = np.linspace(0, 10, 101)
        f = np.exp(-t / 2) + 0.1 * t
        integral = np.concatenate(
            [[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))]
        )

        for T in (1e12, 1e15):
            assert_allclose(T * expconv(f, T, t), integral, rtol=1e-9, atol=1e-12)

    def test_expconv_scalar_equals_batch_column(self):
        """The scalar and the array path give identical values."""
        t = np.linspace(0, 10, 101)
        f = np.exp(-t / 2)
        T = np.array([0.5, 3.0, 40.0])

        batch = expconv(f, T, t)

        assert batch.shape == (101, 3)
        for k, T_k in enumerate(T):
            assert_array_equal(batch[:, k], expconv(f, float(T_k), t))

    def test_expconv_input_shapes(self):
        """``f`` can be (n,), (n, 1), or one column for each voxel."""
        t = np.linspace(0, 10, 101)
        f = np.exp(-t / 2)
        T = np.array([0.5, 3.0])

        expected = expconv(f, T, t)

        assert_array_equal(expconv(f[:, np.newaxis], T, t[:, np.newaxis]), expected)
        assert_array_equal(expconv(np.stack([f, f], axis=1), T, t), expected)
        assert_array_equal(expconv(f[:, np.newaxis], 3.0, t), expected[:, 1:])

    def test_expconv_column_count_mismatch(self):
        """``f`` needs one column or one column for each time constant."""
        t = np.linspace(0, 10, 101)

        with pytest.raises(DataValidationError, match="one column"):
            expconv(np.ones((101, 3)), np.array([1.0, 2.0]), t)

    def test_expconv_single_time_point(self):
        """One time point gives 0 for T > 0 and the input for T = 0."""
        result = expconv(np.array([2.0]), np.array([0.0, 3.0]), np.array([0.0]))

        assert_array_equal(result, [[2.0, 0.0]])

    def test_expconv_empty_input_in_batch(self):
        """Empty arrays give an empty column for each time constant."""
        result = expconv(np.array([]), np.array([1.0, 2.0]), np.array([]))

        assert result.shape == (0, 2)

    def test_expconv_float32_input(self):
        """float32 input gives a float32 result near the float64 result."""
        t = np.linspace(0, 10, 101)
        f = np.exp(-t / 2)

        result = expconv(f.astype(np.float32), np.float32(3.0), t.astype(np.float32))

        assert result.dtype == np.float32
        assert_allclose(result, expconv(f, 3.0, t), rtol=1e-4, atol=1e-6)

    def test_expconv_very_small_time_constant_has_no_warning(self):
        """A very small positive T gives the input after the first point."""
        t = np.linspace(0, 10, 101)
        f = np.sin(t) + 2.0

        result = expconv(f, 1e-300, t)

        assert_allclose(result[1:], f[1:], rtol=1e-12)

    def test_expconv_integer_input(self):
        """An integer signal gives a floating-point result."""
        result = expconv(np.array([5, 4, 3, 6]), 3, np.array([0, 1, 2, 3]))

        assert result.dtype == np.float64
        assert result[1] > 1.0


class TestExpconvFlouri:
    """Tests verifying Flouri et al. (2016) formula implementation."""

    # x = dt / T covers the series branch (x < 1e-3) and the direct branch.
    @pytest.mark.parametrize("T", [0.05, 5.0, 99.0, 101.0, 1e4, 1e8])
    def test_expconv_constant_input_analytical(self, T):
        """A constant input is piecewise linear, thus the result is exact.

        For f(t) = C, the convolution with exp(-t/T)/T is C * (1 - exp(-t/T)).
        """
        t = np.linspace(0, 20, 201)
        C = 2.0

        result = expconv(np.full_like(t, C), T, t)

        assert_allclose(result, -C * np.expm1(-t / T), rtol=1e-12, atol=1e-300)

    @pytest.mark.parametrize("T", [0.05, 5.0, 99.0, 101.0, 1e4])
    def test_expconv_linear_input_analytical(self, T):
        """A linear input is piecewise linear, thus the result is exact.

        For f(t) = a*t, the convolution with exp(-t/T)/T is
        a * (t - T * (1 - exp(-t/T))).
        """
        t = np.linspace(0, 20, 201)
        a = 0.5
        # Series of t - T*(1 - exp(-t/T)) for large T, where the direct form
        # loses digits.
        u = t / T
        analytical = np.where(
            u < 1e-3,
            a * T * u**2 * (0.5 - u / 6 + u**2 / 24 - u**3 / 120),
            a * (t + T * np.expm1(-u)),
        )

        result = expconv(a * t, T, t)

        assert_allclose(result, analytical, rtol=1e-9, atol=1e-300)

    def test_expconv_linear_input_non_uniform_time(self):
        """The result is exact for a linear input on a non-uniform time grid."""
        rng = np.random.default_rng(0)
        t = np.concatenate([[0.0], np.cumsum(rng.uniform(0.05, 3.0, 60))])
        T = 4.0
        a = 0.5

        result = expconv(a * t, T, t)

        assert_allclose(result, a * (t + T * np.expm1(-t / T)), rtol=1e-11, atol=1e-14)

    def test_expconv_exponential_input_converges(self):
        """The error for a curved input falls with the square of the time step.

        For f(t) = exp(-t/T1), the convolution with exp(-t/T2)/T2 is
        T1 * (exp(-t/T1) - exp(-t/T2)) / (T1 - T2).
        """
        T1, T2 = 2.0, 5.0
        errors = []
        for n in (201, 2001):
            t = np.linspace(0, 20, n)
            analytical = T1 * (np.exp(-t / T1) - np.exp(-t / T2)) / (T1 - T2)
            errors.append(np.max(np.abs(expconv(np.exp(-t / T1), T2, t) - analytical)))

        assert errors[0] < 1e-4
        assert errors[1] < 1.1e-2 * errors[0]

    def test_expconv_twice_equals_biexponential(self):
        """Two convolutions equal one convolution with the bi-exponential.

        For f(t) = 1, the convolution with both normalized exponentials is
        1 - (T1 * exp(-t/T1) - T2 * exp(-t/T2)) / (T1 - T2).
        """
        t = np.linspace(0, 30, 3001)
        T1, T2 = 2.0, 5.0
        analytical = 1 - (T1 * np.exp(-t / T1) - T2 * np.exp(-t / T2)) / (T1 - T2)

        result = expconv(expconv(np.ones_like(t), T1, t), T2, t)

        assert_allclose(result, analytical, rtol=1e-5, atol=1e-7)
        assert_allclose(
            expconv(expconv(np.ones_like(t), T2, t), T1, t), result, atol=1e-6
        )

    def test_expconv_preserves_integral(self):
        """The exponential has unit area, thus the integral of f is kept."""
        t = np.linspace(0, 100, 2001)  # Long enough for decay
        f = np.exp(-t / 2)

        result = expconv(f, 5.0, t)

        assert_allclose(np.trapezoid(result, t), np.trapezoid(f, t), rtol=1e-4)

    def test_expconv_matches_dcmri(self):
        """The values equal the documented output of ``dcmri.expconv``.

        The expected values are the examples in the docstring of ``expconv``
        in dcmri 0.6.20 (``src/dcmri/utils.py``), which osipy adapts.
        """
        f = [5, 4, 3, 6]

        assert_allclose(
            expconv(np.array(f), 3, np.array([0, 1, 2, 3])),
            [0.0, 1.26774952, 1.89266305, 2.6553402],
            rtol=1e-8,
        )
        assert_allclose(
            expconv(np.array(f), 3, np.array([0, 2, 4, 6])),
            [0.0, 2.16278873, 2.7866186, 3.70082337],
            rtol=1e-8,
        )
        assert_allclose(
            expconv(np.array(f), 3, np.array([0, 1, 3, 7])),
            [0.0, 1.26774952, 2.32709015, 4.16571645],
            rtol=1e-8,
        )

    @pytest.mark.parametrize("grid", ["uniform", "nonuniform", "long", "two_points"])
    @pytest.mark.parametrize("time_constant", [0.0, 1e-6, 1e-3, 0.1, 1.0, 3.0, 30.0])
    def test_expconv_equals_dcmri_on_time_grids(
        self, grid: str, time_constant: float
    ) -> None:
        """``expconv`` gives the values of ``dcmri.expconv`` 0.6.20.

        osipy adapts dcmri 0.6.20 (see ``NOTICE``), and the dcmri version is
        pinned in the ``dev`` extra. Unlike ``test_expconv_matches_dcmri``,
        this test calls dcmri itself. The two differ only in floating-point
        rounding: the block solver of the recursion sums in another order,
        and osipy computes ``1 - exp(-x)`` with ``expm1``. The range of time
        constants stops at 30 s: when the time constant is much longer than
        the time step, dcmri computes ``1 - exp(-x)`` directly and loses
        digits, and from x = dt / T < 1e-3 osipy also uses a series.
        """
        import dcmri

        rng = np.random.default_rng(153)
        t = {
            "uniform": np.arange(60) * 1.5,
            "nonuniform": np.cumsum(rng.uniform(0.2, 3.0, size=80)),
            "long": np.arange(1321) * 0.5,
            "two_points": np.array([0.0, 1.0]),
        }[grid]
        f = np.abs(rng.normal(size=t.size)) + np.sin(t / 7.0) ** 2

        assert_allclose(
            expconv(f, time_constant, t),
            dcmri.expconv(f, time_constant, t=t),
            rtol=1e-12,
            atol=0.0,
        )


class TestSolveRecursion:
    """The block solver gives the result of a loop over the time steps."""

    @pytest.mark.parametrize(
        "n_steps",
        [0, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 300, 511, 512, 513, 1321, 4097],
    )
    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_agrees_with_the_loop(self, n_steps: int, dtype: type) -> None:
        rng = np.random.default_rng(n_steps)
        decay = rng.uniform(0.0, 1.0, size=(n_steps, 3))
        decay[rng.uniform(size=decay.shape) < 0.1] = 0.0
        decay[rng.uniform(size=decay.shape) < 0.1] = 1.0
        values = rng.normal(size=(n_steps, 3))
        expected = values.copy()
        for i in range(1, n_steps):
            expected[i] += decay[i] * expected[i - 1]

        result = values.astype(dtype)
        _solve_recursion(decay.astype(dtype), result, np)

        assert result.dtype == dtype
        rtol = 1e-12 if dtype is np.float64 else 1e-5
        scale = np.max(np.abs(expected)) if n_steps else 1.0
        np.testing.assert_allclose(result, expected, rtol=0, atol=rtol * scale)

    def test_layout_that_is_not_c_contiguous_raises(self) -> None:
        decay = np.asfortranarray(np.full((40, 3), 0.5))
        values = np.asfortranarray(np.ones((40, 3)))

        with pytest.raises(DataValidationError, match="C-contiguous"):
            _solve_recursion(decay, values, np)

    @pytest.mark.parametrize("n_steps", range(16))
    def test_less_than_two_blocks_is_the_loop(self, n_steps: int) -> None:
        """Below two blocks the solver is the loop: the result is the same bit for bit."""
        rng = np.random.default_rng(n_steps)
        decay = rng.uniform(0.0, 1.0, size=(n_steps, 3))
        values = rng.normal(size=(n_steps, 3))
        expected = values.copy()
        for i in range(1, n_steps):
            expected[i] += decay[i] * expected[i - 1]

        _solve_recursion(decay, values, np)

        np.testing.assert_array_equal(values, expected)

    @pytest.mark.parametrize("n_voxels", [0, 1])
    def test_zero_and_one_voxel(self, n_voxels: int) -> None:
        values = np.ones((40, n_voxels))

        _solve_recursion(np.full((40, n_voxels), 0.5), values, np)

        assert values.shape == (40, n_voxels)
        if n_voxels:
            assert values[-1, 0] == pytest.approx(2.0)

    @pytest.mark.parametrize(
        ("f_dtype", "t_dtype"),
        [
            (np.float64, np.float64),
            (np.float64, np.float32),
            (np.float32, np.float64),
            (np.int64, np.float32),
        ],
    )
    def test_expconv_agrees_with_the_loop_over_time_points(
        self, f_dtype: type, t_dtype: type
    ) -> None:
        """Non-uniform time points and each mix of types, against the loop."""
        rng = np.random.default_rng(3)
        n = 200
        t = np.concatenate([[0.0], np.cumsum(rng.uniform(0.2, 4.0, n - 1))])
        t = t.astype(t_dtype)
        tau = (10.0 ** rng.uniform(-1.0, 3.0, 5)).astype(t_dtype)
        f = (100.0 * rng.uniform(0.0, 5.0, n)).astype(f_dtype)

        result = expconv(f, tau, t)

        # The terms in the result type, with 1 - e0 / x computed directly
        # (expconv uses a series where x is small), then the plain loop
        x = (t[1:] - t[:-1])[:, np.newaxis] / tau
        e0 = -np.expm1(-x)
        column = f[:, np.newaxis]
        add = column[:-1] * e0 + (column[1:] - column[:-1]) * (1.0 - e0 / x)
        expected = np.zeros((n, 5), dtype=result.dtype)
        for i in range(n - 1):
            expected[i + 1] = (1.0 - e0[i]) * expected[i] + add[i]
        assert result.dtype == np.result_type(f_dtype, t_dtype, np.float32)
        rtol = 1e-12 if result.dtype == np.float64 and t_dtype is np.float64 else 2e-5
        np.testing.assert_allclose(
            result, expected, rtol=0, atol=rtol * np.max(np.abs(expected))
        )

    def test_many_time_points_agree_with_the_analytic_curve(self) -> None:
        """A linear signal on 5000 time points: the result is known exactly."""
        t = np.linspace(0.0, 300.0, 5000)
        tau = np.array([0.5, 20.0, 1e4])
        slope = 0.7

        result = expconv(slope * t, tau, t)

        expected = slope * (t[:, np.newaxis] + tau * np.expm1(-t[:, np.newaxis] / tau))
        np.testing.assert_allclose(
            result[:, :2], expected[:, :2], rtol=1e-9, atol=1e-12
        )
        # For a large time constant, expm1 loses digits in this reference
        np.testing.assert_allclose(result[:, 2], expected[:, 2], rtol=1e-6, atol=1e-9)
