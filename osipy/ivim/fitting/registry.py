"""IVIM fitting method registry for osipy.

``IVIM_FITTING_METHODS`` is the ``Registry`` of all
``BaseIVIMFittingMethod`` subclasses.

Add a component with ``@IVIM_FITTING_METHODS.register("name")``. Make one with
``IVIM_FITTING_METHODS.create("name")``. List the names with ``IVIM_FITTING_METHODS.names()``.

An IVIM fitting method is not a fitter of the ``FITTERS`` registry. A
fitting method holds a fitter as a nested selection.
"""

from __future__ import annotations

from osipy.common.registry import Registry
from osipy.ivim.fitting.base import BaseIVIMFittingMethod

IVIM_FITTING_METHODS: Registry[BaseIVIMFittingMethod] = Registry(
    "IVIM fitting method", BaseIVIMFittingMethod
)
"""Registry of the IVIM fitting methods (``BaseIVIMFittingMethod`` subclasses).

``IVIM_FITTING_METHODS.names()`` gives the registered names.
"""

__all__ = [
    "IVIM_FITTING_METHODS",
]
