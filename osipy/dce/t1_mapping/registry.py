"""T1 mapping method registry for osipy.

``T1_METHODS`` is the ``Registry`` of all ``BaseT1Method`` subclasses.

Add a component with ``@T1_METHODS.register("name")``. Make one with
``T1_METHODS.create("name")``. List the names with ``T1_METHODS.names()``.
"""

from __future__ import annotations

from osipy.common.registry import Registry
from osipy.dce.t1_mapping.base import BaseT1Method

T1_METHODS: Registry[BaseT1Method] = Registry("T1 mapping method", BaseT1Method)
"""Registry of the T1 mapping methods (``BaseT1Method`` subclasses).

``T1_METHODS.names()`` gives the registered names.
"""

__all__ = [
    "T1_METHODS",
]
