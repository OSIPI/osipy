"""Leakage correction method registry for osipy.

``LEAKAGE_METHODS`` is the ``Registry`` of all ``BaseLeakageCorrector``
subclasses.

Add a component with ``@LEAKAGE_METHODS.register("name")``. Make one with
``LEAKAGE_METHODS.create("name")``. List the names with ``LEAKAGE_METHODS.names()``.
"""

from __future__ import annotations

from osipy.common.registry import Registry
from osipy.dsc.leakage.base import BaseLeakageCorrector

LEAKAGE_METHODS: Registry[BaseLeakageCorrector] = Registry(
    "leakage correction method", BaseLeakageCorrector
)
"""Registry of the leakage correction methods (``BaseLeakageCorrector`` subclasses).

``LEAKAGE_METHODS.names()`` gives the registered names.
"""

__all__ = [
    "LEAKAGE_METHODS",
]
