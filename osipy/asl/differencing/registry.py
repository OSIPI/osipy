"""ASL difference method registry for osipy.

``DIFFERENCE_METHODS`` is the ``Registry`` of all ``BaseDifferenceMethod``
subclasses.

Add a component with ``@DIFFERENCE_METHODS.register("name")``. Make one with
``DIFFERENCE_METHODS.create("name")``. List the names with ``DIFFERENCE_METHODS.names()``.
"""

from __future__ import annotations

from osipy.asl.differencing.base import BaseDifferenceMethod
from osipy.common.registry import Registry

DIFFERENCE_METHODS: Registry[BaseDifferenceMethod] = Registry(
    "difference method", BaseDifferenceMethod
)

__all__ = [
    "DIFFERENCE_METHODS",
]
