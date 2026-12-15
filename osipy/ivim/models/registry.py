"""IVIM signal model registry for osipy.

``IVIM_MODELS`` is the ``Registry`` of all ``IVIMModel`` subclasses.

Add a component with ``@IVIM_MODELS.register("name")``. Make one with
``IVIM_MODELS.create("name")``. List the names with ``IVIM_MODELS.names()``.
"""

from __future__ import annotations

from osipy.common.registry import Registry
from osipy.ivim.models.base import IVIMModel

IVIM_MODELS: Registry[IVIMModel] = Registry("IVIM model", IVIMModel)
"""Registry of the IVIM signal models (``IVIMModel`` subclasses).

``IVIM_MODELS.names()`` gives the registered names.
"""

__all__ = [
    "IVIM_MODELS",
]
