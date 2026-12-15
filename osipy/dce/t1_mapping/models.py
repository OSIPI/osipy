"""Signal models for T1 mapping.

Provides ``SPGRSignalModel`` (VFA) and ``LookLockerSignalModel`` as
``BaseSignalModel`` subclasses, enabling registry-driven dispatch and
integration with the shared fitting infrastructure.

References
----------
.. [1] Deoni SCL et al. MRM 2003;49(3):515-526.
.. [2] Look DC, Locker DR. Rev Sci Instrum 1970;41:250-251.
"""

from __future__ import annotations

from typing import ClassVar, override

from osipy.common.models.base import BaseSignalModel

T1_RANGE_MS = (1.0, 10000.0)
"""Valid range of T1 and T1* in ms: the fit bounds and the quality limits."""

T1_CLIP_MS = (1.0, 50000.0)
"""Range in ms that the signal equations clip T1 and T1* to, for stable values."""


class SPGRSignalModel(BaseSignalModel):
    """SPGR signal model for VFA T1 mapping.

    S(alpha) = M0 * sin(alpha) * (1 - E1) / (1 - E1 * cos(alpha))

    where E1 = exp(-TR / T1).

    References
    ----------
    .. [1] Deoni SCL et al. MRM 2003;49(3):515-526.
    """

    name = "SPGR"
    reference = "Deoni SCL et al. MRM 2003;49(3):515-526."
    parameters: ClassVar[list[str]] = ["T1", "M0"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {"T1": "ms", "M0": "a.u."}
    """Unit of each parameter."""

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {"T1": T1_RANGE_MS, "M0": (0.0, 1e10)}


class LookLockerSignalModel(BaseSignalModel):
    """Look-Locker inversion recovery signal model.

    S(TI) = A - B * exp(-TI / T1*)

    Model parameters: T1_star (apparent T1 in ms), A (steady-state signal),
    B (signal amplitude).

    References
    ----------
    .. [1] Look DC, Locker DR. Rev Sci Instrum 1970;41:250-251.
    .. [2] Deichmann R, Haase A. J Magn Reson 1992;96:608-612.
    """

    name = "Look-Locker"
    reference = "Look DC, Locker DR. Rev Sci Instrum 1970;41:250-251."
    parameters: ClassVar[list[str]] = ["T1_star", "A", "B"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {
        "T1_star": "ms",
        "A": "a.u.",
        "B": "a.u.",
    }
    """Unit of each parameter."""

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "T1_star": T1_RANGE_MS,
            "A": (-1e10, 1e10),
            "B": (0.0, 1e10),
        }


__all__ = [
    "T1_CLIP_MS",
    "T1_RANGE_MS",
    "LookLockerSignalModel",
    "SPGRSignalModel",
]
