"""T1 mapping methods for DCE-MRI.

This module computes T1 relaxation time maps from various acquisition
schemes, estimating native R1 (OSIPI: Q.EL1.001).

Available methods:

- VFA (OSIPI: P.NR2.002): Variable Flip Angle
- Look-Locker (OSIPI: P.NR2.004): Multi-delay inversion recovery

``T1_METHODS`` is the registry of the methods. Use
``T1_METHODS.register`` to add a method, ``T1_METHODS.create`` to make
one, and ``T1_METHODS.names`` to list the names. ``compute_t1_map`` runs the
selected method.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import DataValidationError
from osipy.common.types import DCEAcquisitionParams, Modality
from osipy.dce.t1_mapping.base import BaseT1Method, T1MappingResult
from osipy.dce.t1_mapping.look_locker import LookLockerConfig, LookLockerT1Mapping
from osipy.dce.t1_mapping.registry import (
    T1_METHODS,
)
from osipy.dce.t1_mapping.vfa import VFAConfig, VFAT1Mapping

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.common.config import MethodConfig


def compute_t1_map(
    dataset: PerfusionDataset | None = None,
    method: str | MethodConfig = "vfa",
    *,
    signal: NDArray[np.floating[Any]] | None = None,
    flip_angles: NDArray[np.floating[Any]] | list[float] | None = None,
    tr: float | None = None,
    mask: NDArray[np.bool_] | None = None,
    ti_times: NDArray[np.floating[Any]] | None = None,
) -> T1MappingResult:
    """Compute a T1 map with the selected T1 mapping method.

    This function supports two calling conventions:

    1. With a dataset: ``compute_t1_map(dataset, method)``.
    2. With variable flip angle arrays:
       ``compute_t1_map(signal=..., flip_angles=..., tr=..., method=...)``.
       The function then makes the dataset.

    The computation runs on the device of the input data (NumPy or CuPy).

    Parameters
    ----------
    dataset : PerfusionDataset | None
        Dataset with one volume for each flip angle (VFA) or inversion time
        (Look-Locker) on the last axis. For VFA, ``acquisition_params`` must
        be a ``DCEAcquisitionParams`` with the flip angles
        (OSIPI: Q.MS1.007) and the TR (OSIPI: Q.MS1.006).
    method : str | MethodConfig
        T1 mapping method: a name in the ``T1_METHODS`` registry
        (``"vfa"``, ``"look_locker"``), or the config of a method with its
        options. A name selects the default options.
    signal : NDArray[np.floating] | None
        Variable flip angle signal, shape (nx, ny, nz, n_flip_angles).
        Necessary if ``dataset`` is None.
    flip_angles : NDArray[np.floating] | list[float] | None
        Flip angles (OSIPI: Q.MS1.007) in degrees. Necessary if ``dataset``
        is None.
    tr : float | None
        Repetition time (OSIPI: Q.MS1.006) in milliseconds. Necessary if
        ``dataset`` is None.
    mask : NDArray[np.bool_] | None
        Tissue mask for the array convention. It becomes the
        ``quality_mask`` of the dataset.
    ti_times : NDArray[np.floating] | None
        Inversion times in milliseconds, for a method that accepts them
        (``"look_locker"``). If None, the method reads the inversion times
        from the dataset. A method that does not accept inversion times
        (``"vfa"``) raises ``DataValidationError`` when this argument is
        given.

    Returns
    -------
    T1MappingResult
        Result containing T1 map, M0 map (if the method estimates it), and
        quality mask.

    Raises
    ------
    DataValidationError
        If ``method`` does not select a registered T1 mapping method, if
        ``ti_times`` is given for a method that does not accept inversion
        times, or if the input is not valid or not complete.
    TypeError
        If ``method`` is not a name or a ``MethodConfig``.

    References
    ----------
    .. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
    .. [2] Deoni SCL et al. MRM 2003;49(3):515-526.

    Examples
    --------
    Here ``dataset`` is a ``PerfusionDataset`` with the data
    ``(x, y, z, n_flip)`` and with the flip angles and the TR in its
    ``DCEAcquisitionParams``. ``vfa_data`` is an array ``(x, y, z, 5)``.

    >>> from osipy.dce import VFAConfig, compute_t1_map
    >>> result = compute_t1_map(dataset, method="vfa")
    >>> result = compute_t1_map(
    ...     signal=vfa_data,
    ...     flip_angles=[2, 5, 10, 15, 20],
    ...     tr=5.0,
    ...     method=VFAConfig(fit_method="nonlinear"),
    ... )
    >>> mean_t1 = result.t1_map.statistics()["mean"]  # ms
    """
    t1_method = T1_METHODS.create(method)
    if ti_times is not None and not t1_method.accepts_inversion_times:
        msg = (
            f"T1 mapping method '{t1_method.name}' does not accept inversion "
            "times (ti_times)"
        )
        raise DataValidationError(msg)

    # If individual arrays are given, make a temporary dataset.
    if dataset is None:
        if signal is None or flip_angles is None or tr is None:
            msg = "Either dataset or (signal, flip_angles, tr) must be provided"
            raise DataValidationError(msg)

        acq_params = DCEAcquisitionParams(
            tr=tr,
            flip_angles=flip_angles,  # ty: ignore[invalid-argument-type]  # normalized in __post_init__
        )

        if mask is None:
            spatial_shape = signal.shape[:3]
            mask = np.ones(spatial_shape, dtype=bool)

        # Placeholder time points: the last axis holds flip angles, not time.
        n_volumes = signal.shape[-1] if signal.ndim == 4 else 1
        time_points = np.arange(n_volumes, dtype=np.float64)

        dataset = PerfusionDataset(
            data=signal,
            affine=np.eye(4),
            modality=Modality.DCE,
            time_points=time_points,
            acquisition_params=acq_params,
            quality_mask=mask,
        )

    # Inversion times go only to a method that declares that it accepts
    # them (checked above).
    extra: dict[str, Any] = {}
    if ti_times is not None:
        extra["ti_times"] = ti_times
    return t1_method.compute(dataset, **extra)


__all__ = [
    "T1_METHODS",
    "BaseT1Method",
    "LookLockerConfig",
    "LookLockerT1Mapping",
    "T1MappingResult",
    "VFAConfig",
    "VFAT1Mapping",
    "compute_t1_map",
]
