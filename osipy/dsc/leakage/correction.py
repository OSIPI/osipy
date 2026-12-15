"""Leakage correction for DSC-MRI (OSIPI: P.LC1.001).

This module implements the Boxerman-Schmainda-Weisskoff (BSW) method
(OSIPI: M.LC1.001) for correcting contrast agent leakage effects in
DSC-MRI. The correction estimates leakage coefficients K1 (OSIPI:
Q.LC1.001) and K2 (OSIPI: Q.LC1.002) to separate intravascular from
extravascular signal contributions.

Each method is a ``BaseLeakageCorrector`` subclass in the
``LEAKAGE_METHODS`` registry, with a ``MethodConfig`` that declares its
options.

GPU/CPU agnostic using the xp array module pattern.
NO scipy dependency.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] Boxerman JL, Schmainda KM, Weisskoff RM (2006). Relative cerebral blood
   volume maps corrected for contrast agent extravasation significantly
   correlate with glioma tumor grade, whereas uncorrected maps do not.
   AJNR Am J Neuroradiol 27(4):859-867.
.. [3] Paulson ES, Schmainda KM (2008). Comparison of dynamic susceptibility-
   weighted contrast-enhanced MR methods: recommendations for measuring
   relative cerebral blood volume in brain tumors. Radiology 249(2):601-613.
.. [4] Dickie BR et al. (2024). A community-endorsed open-source lexicon for
   contrast agent-based perfusion MRI: A consensus guidelines report from the
   ISMRM Open Science Initiative for Perfusion Imaging (OSIPI). Magn Reson Med
   91(5):1761-1773. doi:10.1002/mrm.29840
"""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field, field_validator

from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.checks import check_in_validator
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.dsc.leakage.base import BaseLeakageCorrector, LeakageCorrectionResult
from osipy.dsc.leakage.registry import LEAKAGE_METHODS

if TYPE_CHECKING:
    from numpy.typing import NDArray


class BSWConfig(MethodConfig):
    """Configuration of the BSW leakage correction (``"bsw"``)."""

    method: Literal["bsw"] = "bsw"
    use_t1_correction: bool = Field(
        default=True, description="remove the T1 leakage term (K1)"
    )
    use_t2_correction: bool = Field(
        default=True, description="remove the T2* leakage term (K2)"
    )
    fitting_range: tuple[int, int] | None = Field(
        default=None,
        description=(
            "[first, last) frame of the fit; from 2 frames before the bolus "
            "arrival to the last frame if omitted"
        ),
        examples=[[10, 50]],
    )

    @field_validator("fitting_range")
    @classmethod
    def validate_fitting_range(
        cls, v: tuple[int, int] | None
    ) -> tuple[int, int] | None:
        """Validate that the range obeys ``0 <= first < last``."""
        return check_in_validator(_check_fitting_range, v)


@LEAKAGE_METHODS.register("bsw", config=BSWConfig)
class BSWCorrector(BaseLeakageCorrector):
    """Boxerman-Schmainda-Weisskoff leakage correction (OSIPI: M.LC1.001).

    The method models the difference between the observed delta-R2* and the
    reference tissue curve as a combination of two leakage terms:

        dR2*(t) - dR2*_ref(t) = K1 * Ca(t) + K2 * integral(Ca(tau) dtau)

    where Ca is the AIF. K1 (OSIPI: Q.LC1.001) and K2 (OSIPI: Q.LC1.002)
    come from a linear least-squares fit for each voxel. The corrected curve
    is the observed curve minus the two leakage terms.

    Parameters
    ----------
    use_t1_correction : bool
        If False, K1 is set to 0 after the fit.
    use_t2_correction : bool
        If False, K2 is set to 0 after the fit.
    fitting_range : tuple[int, int] | None
        First frame and end frame (exclusive) of the fit. If None, the fit
        starts 2 frames before the bolus arrival (the first frame where the
        AIF is above 10% of its peak) and ends at the last frame.

    Raises
    ------
    DataValidationError
        If a flag is not a boolean or ``fitting_range`` is not a pair of
        frame indices with ``0 <= first < last``.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Boxerman JL et al. AJNR 2006;27(4):859-867.
    """

    name = "Boxerman-Schmainda-Weisskoff"
    reference = "Boxerman JL et al. AJNR 2006;27(4):859-867."

    def __init__(
        self,
        use_t1_correction: bool = True,
        use_t2_correction: bool = True,
        fitting_range: tuple[int, int] | None = None,
    ) -> None:
        self.use_t1_correction = _check_flag("use_t1_correction", use_t1_correction)
        self.use_t2_correction = _check_flag("use_t2_correction", use_t2_correction)
        self.fitting_range = _check_fitting_range(fitting_range)

    def correct(
        self,
        delta_r2: NDArray[np.floating[Any]],
        aif: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
        reference_mask: NDArray[np.bool_] | None = None,
    ) -> LeakageCorrectionResult:
        """Perform BSW leakage correction (OSIPI: P.LC1.001).

        Parameters
        ----------
        delta_r2 : NDArray[np.floating]
            Uncorrected delta-R2* data, shape (..., n_timepoints).
        aif : NDArray[np.floating]
            Arterial input function (delta-R2* or concentration).
        time : NDArray[np.floating]
            Time points in seconds.
        mask : NDArray[np.bool_] | None
            Brain mask, shape (...). If None, all voxels are used.
        reference_mask : NDArray[np.bool_] | None
            Mask of the reference tissue, shape (...). If None, the
            reference tissue is the voxels of ``mask`` in the lowest
            quartile of peak enhancement (all voxels of ``mask`` if that
            gives fewer than 100 voxels).

        Returns
        -------
        LeakageCorrectionResult
            Corrected delta-R2* and leakage coefficients. Voxels outside
            ``mask`` hold 0.

        Raises
        ------
        DataValidationError
            If the AIF length is not the number of time points, if
            ``fitting_range`` ends after the last frame or holds fewer than
            2 frames, or if ``reference_mask`` has no voxel inside ``mask``.
        """
        xp = get_array_module(delta_r2, aif)

        # Get spatial shape
        spatial_shape = delta_r2.shape[:-1]
        n_timepoints = delta_r2.shape[-1]

        if len(aif) != n_timepoints:
            msg = f"AIF length ({len(aif)}) != time points ({n_timepoints})"
            raise DataValidationError(msg)

        # Create mask if not provided
        if mask is None:
            mask = xp.ones(spatial_shape, dtype=bool)

        # Identify reference tissue (non-enhancing normal brain)
        reference_curve = _compute_reference_curve(delta_r2, mask, reference_mask)

        # Build design matrix for linear regression
        # Model: ΔR2*(t) = K1·Ca(t) + K2·∫Ca(τ)dτ + ref_contribution
        dt = time[1] - time[0] if len(time) > 1 else 1.0

        # Cumulative integral of AIF
        aif_integral = xp.cumsum(aif) * dt

        # Prepare design matrix
        # Column 0: AIF (T1 leakage term)
        # Column 1: AIF integral (T2* leakage term)
        X = xp.column_stack([aif, aif_integral])

        # Flatten spatial dimensions
        flat_delta_r2 = delta_r2.reshape(-1, n_timepoints)
        flat_mask = mask.ravel()

        fit_slice = slice(*self._fit_range(aif, n_timepoints))

        # Vectorized least-squares fitting across all masked voxels
        X_fit = X[fit_slice, :]  # (n_fit, 2)
        # Y: (n_masked_voxels, n_fit_timepoints) — observed minus reference
        Y = (
            flat_delta_r2[flat_mask][:, fit_slice]
            - reference_curve[fit_slice][xp.newaxis, :]
        )

        # Normal equations: coeffs = (X^T X)^-1 X^T Y^T
        # X_fit is the same for all voxels, so pre-compute pseudo-inverse once
        try:
            XtX_inv = xp.linalg.inv(X_fit.T @ X_fit)  # (2, 2)
        except xp.linalg.LinAlgError:
            # Singular matrix — fall back to uncorrected data for masked voxels
            corrected_delta_r2 = xp.copy(delta_r2)
            corrected_delta_r2[~mask] = 0
            return LeakageCorrectionResult(
                corrected_delta_r2=corrected_delta_r2,
                k1=xp.zeros(spatial_shape),
                k2=xp.zeros(spatial_shape),
                reference_curve=reference_curve,
                residual=xp.zeros(spatial_shape),
            )
        pseudo_inv = XtX_inv @ X_fit.T  # (2, n_fit)
        coeffs_all = pseudo_inv @ Y.T  # (2, n_masked_voxels)

        k1_masked = coeffs_all[0, :]
        k2_masked = coeffs_all[1, :]

        # Zero out based on correction settings
        if not self.use_t1_correction:
            k1_masked = xp.zeros_like(k1_masked)
        if not self.use_t2_correction:
            k2_masked = xp.zeros_like(k2_masked)

        # Compute corrected curves for all masked voxels at once
        leakage = (
            k1_masked[:, xp.newaxis] * aif[xp.newaxis, :]
            + k2_masked[:, xp.newaxis] * aif_integral[xp.newaxis, :]
        )
        corrected_masked = flat_delta_r2[flat_mask] - leakage

        # Scatter results back into output arrays
        corrected_flat = xp.zeros_like(flat_delta_r2)
        corrected_flat[flat_mask] = corrected_masked

        # Residual: sum of squared residuals per voxel. The fit residual uses
        # the fitted coefficients, before the flags set K1 or K2 to 0.
        predicted_Y = (X_fit @ coeffs_all).T  # (n_masked, n_fit)

        return LeakageCorrectionResult(
            corrected_delta_r2=corrected_flat.reshape(delta_r2.shape),
            k1=_scatter(k1_masked, flat_mask, spatial_shape, xp),
            k2=_scatter(k2_masked, flat_mask, spatial_shape, xp),
            reference_curve=reference_curve,
            residual=_scatter(
                xp.sum((Y - predicted_Y) ** 2, axis=1), flat_mask, spatial_shape, xp
            ),
        )

    def _fit_range(
        self, aif: NDArray[np.floating[Any]], n_timepoints: int
    ) -> tuple[int, int]:
        """Return the first frame and the end frame (exclusive) of the fit.

        Raises ``DataValidationError`` if ``fitting_range`` ends after the last
        frame or holds fewer than 2 frames.
        """
        if self.fitting_range is not None:
            fit_start, fit_end = self.fitting_range
            if fit_end > n_timepoints:
                msg = (
                    f"fitting_range {self.fitting_range} ends after the last "
                    f"frame (the data have {n_timepoints} time points)"
                )
                raise DataValidationError(msg)
            if fit_end - fit_start < 2:
                msg = (
                    f"fitting_range {self.fitting_range} must hold 2 or more "
                    "frames (the fit has 2 coefficients)"
                )
                raise DataValidationError(msg)
            return fit_start, fit_end
        # Find bolus arrival (when AIF exceeds threshold)
        xp = get_array_module(aif)
        aif_threshold = 0.1 * xp.max(aif)
        arrival_idx = int(to_numpy(xp.argmax(aif > aif_threshold)))
        return max(0, arrival_idx - 2), n_timepoints


@LEAKAGE_METHODS.register("none")
class NoLeakageCorrection(BaseLeakageCorrector):
    """Pass-through method: the data are not corrected.

    Select this method to run a pipeline without leakage correction. K1
    (OSIPI: Q.LC1.001) and K2 (OSIPI: Q.LC1.002) are 0 in all voxels.
    """

    name = "No leakage correction"
    reference = "No literature reference"

    def correct(
        self,
        delta_r2: NDArray[np.floating[Any]],
        aif: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        mask: NDArray[np.bool_] | None = None,
        reference_mask: NDArray[np.bool_] | None = None,
    ) -> LeakageCorrectionResult:
        """Return the data unchanged.

        Parameters
        ----------
        delta_r2 : NDArray[np.floating]
            Delta-R2* data, shape (..., n_timepoints).
        aif : NDArray[np.floating]
            Arterial input function (not used).
        time : NDArray[np.floating]
            Time points in seconds (not used).
        mask : NDArray[np.bool_] | None
            Brain mask (not used).
        reference_mask : NDArray[np.bool_] | None
            Reference tissue mask (not used).

        Returns
        -------
        LeakageCorrectionResult
            ``delta_r2`` itself, K1 and K2 maps of zeros, and no reference
            curve.
        """
        xp = get_array_module(delta_r2)
        spatial_shape = delta_r2.shape[:-1]
        return LeakageCorrectionResult(
            corrected_delta_r2=delta_r2,
            k1=xp.zeros(spatial_shape),
            k2=xp.zeros(spatial_shape),
            reference_curve=None,
            residual=None,
        )


def correct_leakage(
    delta_r2: NDArray[np.floating[Any]],
    aif: NDArray[np.floating[Any]],
    time: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_] | None = None,
    method: str | MethodConfig = "bsw",
    reference_mask: NDArray[np.bool_] | None = None,
) -> LeakageCorrectionResult:
    """Apply leakage correction to DSC-MRI data (OSIPI: P.LC1.001).

    Parameters
    ----------
    delta_r2 : NDArray[np.floating]
        Uncorrected delta-R2* data, shape (..., n_timepoints).
    aif : NDArray[np.floating]
        Arterial input function (delta-R2* or concentration).
    time : NDArray[np.floating]
        Time points in seconds.
    mask : NDArray[np.bool_] | None
        Brain mask, shape (...).
    method : str | MethodConfig
        Leakage correction method from the ``LEAKAGE_METHODS`` registry: a
        name (default settings) or the config of a method, for example
        ``BSWConfig(use_t1_correction=False)``.
    reference_mask : NDArray[np.bool_] | None
        Mask of the reference tissue, shape (...). If None, the method
        selects the reference tissue.

    Returns
    -------
    LeakageCorrectionResult
        Corrected delta-R2* and leakage coefficients.

    Raises
    ------
    DataValidationError
        If ``method`` does not select a registered method, or if the input
        data is invalid.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Dickie BR et al. (2024). A community-endorsed open-source lexicon for
       contrast agent-based perfusion MRI: A consensus guidelines report from
       the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI). Magn
       Reson Med 91(5):1761-1773. doi:10.1002/mrm.29840

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.dsc.leakage import correct_leakage
    >>> delta_r2 = np.random.rand(64, 64, 20, 60) * 10
    >>> aif = np.random.rand(60) * 5
    >>> time = np.linspace(0, 90, 60)
    >>> result = correct_leakage(delta_r2, aif, time)
    """
    corrector = LEAKAGE_METHODS.create(method)
    return corrector.correct(delta_r2, aif, time, mask, reference_mask)


def _check_flag(name: str, value: object) -> bool:
    """Return ``value`` as a bool if it is a boolean (numpy booleans included)."""
    if not isinstance(value, (bool, np.bool_)):
        msg = f"{name} must be True or False, got {value!r}"
        raise DataValidationError(msg)
    return bool(value)


def _check_fitting_range(value: object) -> tuple[int, int] | None:
    """Return ``value`` as a ``(first, last)`` pair of frame indices, or None."""
    if value is None:
        return None
    ok = (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(v, Integral) and not isinstance(v, bool) for v in value)
    )
    if not ok:
        msg = f"fitting_range must be a pair of frame indices, got {value!r}"
        raise DataValidationError(msg)
    first, last = int(value[0]), int(value[1])
    if first < 0 or last <= first:
        msg = f"fitting_range must obey 0 <= first < last, got {value!r}"
        raise DataValidationError(msg)
    return (first, last)


def _compute_reference_curve(
    delta_r2: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_],
    reference_mask: NDArray[np.bool_] | None,
) -> NDArray[np.floating[Any]]:
    """Compute the reference tissue ΔR2* curve.

    If ``reference_mask`` is None, the reference tissue is detected. Raises
    ``DataValidationError`` if ``reference_mask`` has no voxel inside ``mask``.
    """
    xp = get_array_module(delta_r2)
    n_timepoints = delta_r2.shape[-1]

    if reference_mask is not None:
        ref_mask = reference_mask & mask
        if not bool(xp.any(ref_mask)):
            msg = "reference_mask has no voxel inside the brain mask"
            raise DataValidationError(msg)
    else:
        # Reference = masked voxels below the 25th percentile of peak
        # enhancement; use the whole mask if fewer than 100 voxels.
        baseline = xp.mean(delta_r2[..., :5], axis=-1)
        peak = xp.max(delta_r2, axis=-1)
        enhancement = peak - baseline

        # Find low enhancement voxels (likely normal tissue)
        enhancement_threshold = xp.percentile(enhancement[mask], 25)
        ref_mask = (enhancement < enhancement_threshold) & mask

        if xp.sum(ref_mask) < 100:
            ref_mask = mask

    # Average reference curve
    flat_delta_r2 = delta_r2.reshape(-1, n_timepoints)
    flat_ref_mask = ref_mask.ravel()

    ref_curves = flat_delta_r2[flat_ref_mask, :]
    reference_curve: NDArray[np.floating[Any]] = xp.mean(ref_curves, axis=0)

    return reference_curve


def _scatter(
    values: NDArray[np.floating[Any]],
    flat_mask: NDArray[np.bool_],
    shape: tuple[int, ...],
    xp: Any,
) -> NDArray[np.floating[Any]]:
    """Return a map of ``shape`` with ``values`` in the mask and 0 elsewhere."""
    flat = xp.zeros(flat_mask.shape[0])
    flat[flat_mask] = values
    result: NDArray[np.floating[Any]] = flat.reshape(shape)
    return result


__all__ = [
    "BSWConfig",
    "BSWCorrector",
    "NoLeakageCorrection",
    "correct_leakage",
]
