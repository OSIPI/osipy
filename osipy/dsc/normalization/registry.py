"""Normalization method registry for osipy.

``NORMALIZATION_METHODS`` is the ``Registry`` of all ``BaseNormalizer``
subclasses.

Add a component with ``@NORMALIZATION_METHODS.register("name")``. Make one with
``NORMALIZATION_METHODS.create("name")``. List the names with ``NORMALIZATION_METHODS.names()``.
"""

from __future__ import annotations

from osipy.common.registry import Registry
from osipy.dsc.normalization.base import BaseNormalizer

NORMALIZATION_METHODS: Registry[BaseNormalizer] = Registry(
    "normalization method", BaseNormalizer
)
"""Registry of the normalization methods (``BaseNormalizer`` subclasses).

``NORMALIZATION_METHODS.names()`` gives the registered names.
"""

__all__ = [
    "NORMALIZATION_METHODS",
]
