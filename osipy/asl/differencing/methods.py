"""ASL control-label difference methods.

This module computes the difference magnetization (ΔM = control - label)
from raw ASL volumes. Each subtraction method is a ``BaseDifferenceMethod``
subclass in the ``DIFFERENCE_METHODS`` registry.

GPU/CPU agnostic using the xp array module pattern.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Suzuki Y et al. MRM 2024;91(5):1743-1760. doi:10.1002/mrm.29815
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from osipy.asl.differencing.base import BaseDifferenceMethod
from osipy.asl.differencing.registry import (
    DIFFERENCE_METHODS,
)
from osipy.common.backend.array_module import get_array_module
from osipy.common.exceptions import DataValidationError

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig


# ---------------------------------------------------------------------------
# Registered difference methods
# ---------------------------------------------------------------------------


@DIFFERENCE_METHODS.register("pairwise")
class PairwiseDifference(BaseDifferenceMethod):
    """Pair-wise subtraction, then the mean of the pairs.

    The method subtracts label ``i`` from control ``i``. It assumes an
    interleaved acquisition.
    """

    name = "pairwise"
    reference = "No literature reference"

    def compute_difference(
        self,
        asl_data: NDArray[np.floating[Any]],
        control_indices: list[int],
        label_indices: list[int],
    ) -> NDArray[np.floating[Any]]:
        """Subtract each label from the control with the same pair index.

        Pair ``i`` is control ``i`` and label ``i``. A control or a label
        without a partner is not used.

        Parameters
        ----------
        asl_data : NDArray[np.floating]
            Full ASL time series, shape (..., n_volumes).
        control_indices : list[int]
            Position of each control volume in ``asl_data``.
        label_indices : list[int]
            Position of each label volume in ``asl_data``.

        Returns
        -------
        NDArray[np.floating]
            Mean of the pair differences, shape (...).

        Raises
        ------
        DataValidationError
            If there is no control-label pair.
        """
        xp = get_array_module(asl_data)
        n_pairs = min(len(control_indices), len(label_indices))
        if n_pairs == 0:
            msg = "No control-label pairs found"
            raise DataValidationError(msg)
        controls = asl_data[..., control_indices[:n_pairs]]
        labels = asl_data[..., label_indices[:n_pairs]]
        # A C-contiguous operand keeps the summation order of the mean equal to
        # the mean over stacked per-pair differences (bitwise same result).
        differences = xp.ascontiguousarray(controls - labels)
        result: NDArray[np.floating[Any]] = xp.mean(differences, axis=-1)
        return result


@DIFFERENCE_METHODS.register("surround")
class SurroundDifference(BaseDifferenceMethod):
    """Surround subtraction.

    For each label, the method subtracts the label from the mean of the
    adjacent controls (the last control before the label and the first
    control after it).
    """

    name = "surround"
    reference = "No literature reference"

    def compute_difference(
        self,
        asl_data: NDArray[np.floating[Any]],
        control_indices: list[int],
        label_indices: list[int],
    ) -> NDArray[np.floating[Any]]:
        """Subtract each label from the mean of its adjacent controls.

        Parameters
        ----------
        asl_data : NDArray[np.floating]
            Full ASL time series, shape (..., n_volumes).
        control_indices : list[int]
            Position of each control volume in ``asl_data``.
        label_indices : list[int]
            Position of each label volume in ``asl_data``.

        Returns
        -------
        NDArray[np.floating]
            Mean of the differences, shape (...).

        Raises
        ------
        DataValidationError
            If no label has an adjacent control.
        """
        xp = get_array_module(asl_data)
        differences = []

        for label_idx in label_indices:
            prev_controls = [c for c in control_indices if c < label_idx]
            next_controls = [c for c in control_indices if c > label_idx]

            adjacent = []
            if prev_controls:
                adjacent.append(prev_controls[-1])
            if next_controls:
                adjacent.append(next_controls[0])

            if adjacent:
                mean_adjacent_control = xp.mean(asl_data[..., adjacent], axis=-1)
                diff = mean_adjacent_control - asl_data[..., label_idx]
                differences.append(diff)

        if differences:
            result: NDArray[np.floating[Any]] = xp.mean(
                xp.stack(differences, axis=-1), axis=-1
            )
            return result
        msg = "Could not compute surround subtraction"
        raise DataValidationError(msg)


@DIFFERENCE_METHODS.register("mean")
class MeanDifference(BaseDifferenceMethod):
    """Mean subtraction.

    The method subtracts the mean of all labels from the mean of all
    controls.
    """

    name = "mean"
    reference = "No literature reference"

    def compute_difference(
        self,
        asl_data: NDArray[np.floating[Any]],
        control_indices: list[int],
        label_indices: list[int],
    ) -> NDArray[np.floating[Any]]:
        """Subtract the mean label from the mean control.

        Parameters
        ----------
        asl_data : NDArray[np.floating]
            Full ASL time series, shape (..., n_volumes).
        control_indices : list[int]
            Position of each control volume in ``asl_data``.
        label_indices : list[int]
            Position of each label volume in ``asl_data``.

        Returns
        -------
        NDArray[np.floating]
            Mean control minus mean label, shape (...).
        """
        xp = get_array_module(asl_data)
        mean_control = xp.mean(asl_data[..., control_indices], axis=-1)
        mean_label = xp.mean(asl_data[..., label_indices], axis=-1)
        result: NDArray[np.floating[Any]] = mean_control - mean_label
        return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_control_label_difference(
    asl_data: NDArray[np.floating[Any]],
    context: list[str],
    method: str | MethodConfig = "pairwise",
    mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.floating[Any]]:
    """Compute ASL difference from interleaved control/label data.

    Extracts control and label volumes from raw 4D ASL data using the
    aslcontext volume type information and computes ΔM = control - label.

    Parameters
    ----------
    asl_data : NDArray[np.floating]
        Raw 4D ASL timeseries, shape (x, y, z, n_volumes).
    context : list[str]
        Volume types from aslcontext.tsv. Should contain 'control' and 'label'.
        Other types like 'm0scan', 'deltam', 'cbf' are filtered out.
    method : str | MethodConfig, default='pairwise'
        Difference method: a name in the ``DIFFERENCE_METHODS`` registry, or
        the config of a method. The built-in methods are:
        - 'pairwise': Subtract adjacent control-label pairs, then average.
        - 'surround': Average surrounding controls for each label.
        - 'mean': Average all controls and labels separately, then subtract.
    mask : NDArray[np.bool_] | None
        Brain mask. If provided, sets non-brain voxels to 0.

    Returns
    -------
    NDArray[np.floating]
        Difference magnetization (ΔM), shape (x, y, z).

    Raises
    ------
    DataValidationError
        If context length doesn't match data, if no control/label volumes
        are found, or if ``method`` does not select a registered difference
        method.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.asl import compute_control_label_difference
    >>> # Simulated interleaved ASL data
    >>> data = np.random.rand(64, 64, 20, 80) * 1000
    >>> context = ['control', 'label'] * 40
    >>> delta_m = compute_control_label_difference(data, context)
    >>> print(delta_m.shape)  # (64, 64, 20)
    >>> delta_m = compute_control_label_difference(data, context, "surround")

    Notes
    -----
    The context list should match the aslcontext.tsv format:
    - 'control': Control (no labeling) images
    - 'label': Labeled blood images
    - 'm0scan': M0 calibration images (excluded from difference)
    - 'deltam': Already-computed difference images (returned as-is)
    - 'cbf': Already-quantified CBF maps (excluded)
    """
    xp = get_array_module(asl_data)

    # Validate inputs
    if asl_data.ndim != 4:
        msg = f"asl_data must be 4D, got {asl_data.ndim}D"
        raise DataValidationError(msg)

    n_volumes = asl_data.shape[3]
    if len(context) != n_volumes:
        msg = f"Context length ({len(context)}) must match data volumes ({n_volumes})"
        raise DataValidationError(msg)

    # Normalize context to lowercase
    context_lower = [c.lower() for c in context]

    delta_m: NDArray[np.floating[Any]]

    # Check for pre-computed deltam
    if "deltam" in context_lower:
        deltam_indices = [i for i, c in enumerate(context_lower) if c == "deltam"]
        delta_m = asl_data[..., deltam_indices]
        if delta_m.shape[-1] == 1:
            delta_m = delta_m[..., 0]
        else:
            delta_m = xp.mean(delta_m, axis=-1)
        if mask is not None:
            delta_m = xp.where(mask, delta_m, 0)
        return delta_m

    # Find control and label indices
    control_indices = [i for i, c in enumerate(context_lower) if c == "control"]
    label_indices = [i for i, c in enumerate(context_lower) if c == "label"]

    if not control_indices:
        msg = "No 'control' volumes found in context"
        raise DataValidationError(msg)
    if not label_indices:
        msg = "No 'label' volumes found in context"
        raise DataValidationError(msg)

    # Build the selected method through the registry
    difference = DIFFERENCE_METHODS.create(method)
    delta_m = difference.compute_difference(asl_data, control_indices, label_indices)

    # Apply mask if provided
    if mask is not None:
        delta_m = xp.where(mask, delta_m, 0)

    return delta_m


def compute_pcasl_difference(
    label: NDArray[np.floating[Any]],
    control: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.floating[Any]]:
    """Compute ASL difference image (control - label).

    For pCASL/CASL, the difference magnetization is ΔM = M_control - M_label,
    which is positive where there is blood flow (labeled blood reduces signal).

    Parameters
    ----------
    label : NDArray[np.floating]
        Label images, shape (..., n_pairs) or (...,).
    control : NDArray[np.floating]
        Control images, shape (..., n_pairs) or (...,).
    mask : NDArray[np.bool_] | None
        Brain mask for averaging (optional).

    Returns
    -------
    NDArray[np.floating]
        Difference magnetization (ΔM = control - label).
        If multiple pairs, returns mean across pairs.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.asl import compute_pcasl_difference
    >>> control = np.random.rand(64, 64, 20, 10) * 1000 + 100
    >>> label = control - 50  # Simulated signal reduction
    >>> delta_m = compute_pcasl_difference(label, control)
    >>> print(delta_m.shape)  # (64, 64, 20)
    """
    xp = get_array_module(label, control)

    label = xp.asarray(label, dtype=xp.float64)
    control = xp.asarray(control, dtype=xp.float64)

    if label.shape != control.shape:
        msg = f"Label shape {label.shape} must match control shape {control.shape}"
        raise DataValidationError(msg)

    # Compute difference (control - label is positive for perfusion)
    delta_m: NDArray[np.floating[Any]] = control - label

    # If 4D (multiple acquisitions), average across last dimension
    if delta_m.ndim == 4:
        delta_m = xp.mean(delta_m, axis=-1)

    # Apply mask if provided
    if mask is not None:
        delta_m = xp.where(mask, delta_m, 0)

    return delta_m
