"""Fitter registry for osipy.

``FITTERS`` is the ``Registry`` of the fitters for parametric signal models.
The DSC deconvolution methods are not in this registry. They are in
``osipy.dsc.deconvolution.DECONVOLUTION_METHODS``.

Add a component with ``@FITTERS.register("name")``. Make one with
``FITTERS.create("name")``. List the names with ``FITTERS.names()``.
"""

from __future__ import annotations

from osipy.common.fitting.base import BaseFitter
from osipy.common.registry import Registry

FITTERS: Registry[BaseFitter] = Registry("fitter", BaseFitter)
"""Registry of the fitters for parametric signal models (``BaseFitter`` subclasses).

``FITTERS.names()`` gives the registered names.
"""

__all__ = [
    "FITTERS",
]
