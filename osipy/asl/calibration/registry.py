"""M0 calibration registry for osipy.

``M0_CALIBRATIONS`` is the ``Registry`` of all ``BaseM0Calibration``
subclasses.

Add a component with ``@M0_CALIBRATIONS.register("name")``. Make one with
``M0_CALIBRATIONS.create("name")``. List the names with ``M0_CALIBRATIONS.names()``.
"""

from __future__ import annotations

from osipy.asl.calibration.base import BaseM0Calibration
from osipy.common.registry import Registry

M0_CALIBRATIONS: Registry[BaseM0Calibration] = Registry(
    "M0 calibration", BaseM0Calibration
)
"""Registry of the M0 calibration methods (``BaseM0Calibration`` subclasses).

``M0_CALIBRATIONS.names()`` gives the registered names.
"""

__all__ = [
    "M0_CALIBRATIONS",
]
