"""ASL quantification method registry for osipy.

``QUANTIFICATION_METHODS`` is the ``Registry`` of all
``BaseQuantificationMethod`` subclasses.

Add a component with ``@QUANTIFICATION_METHODS.register("name")``. Make one with
``QUANTIFICATION_METHODS.create("name")``. List the names with ``QUANTIFICATION_METHODS.names()``.
"""

from __future__ import annotations

from osipy.asl.quantification.base import BaseQuantificationMethod
from osipy.common.registry import Registry

QUANTIFICATION_METHODS: Registry[BaseQuantificationMethod] = Registry(
    "ASL quantification method", BaseQuantificationMethod
)
"""Registry of the ASL quantification methods (``BaseQuantificationMethod`` subclasses).

``QUANTIFICATION_METHODS.names()`` gives the registered names.
"""

__all__ = [
    "QUANTIFICATION_METHODS",
]
