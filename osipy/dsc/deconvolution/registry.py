"""Deconvolution method registry for osipy.

``DECONVOLUTION_METHODS`` is the ``Registry`` of all ``BaseDeconvolver``
subclasses (``sSVD``, ``cSVD``, ``oSVD``, ``tikhonov``).

Add a component with ``@DECONVOLUTION_METHODS.register("name")``. Make one with
``DECONVOLUTION_METHODS.create("name")``. List the names with ``DECONVOLUTION_METHODS.names()``.

A deconvolver inherits ``BaseFitter``, but it solves the DSC deconvolution
only. Thus it is not in the shared ``FITTERS`` registry, which holds the
fitters for parametric signal models.
"""

from __future__ import annotations

from osipy.common.registry import Registry
from osipy.dsc.deconvolution.base import BaseDeconvolver

DECONVOLUTION_METHODS: Registry[BaseDeconvolver] = Registry(
    "deconvolution method", BaseDeconvolver
)
"""Registry of the DSC deconvolution methods (``BaseDeconvolver`` subclasses).

``DECONVOLUTION_METHODS.names()`` gives the registered names.
"""

__all__ = [
    "DECONVOLUTION_METHODS",
]
