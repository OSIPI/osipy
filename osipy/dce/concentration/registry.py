"""Signal-to-concentration model registry for osipy.

``CONCENTRATION_MODELS`` is the ``Registry`` of all
``BaseConcentrationModel`` subclasses.

Add a component with ``@CONCENTRATION_MODELS.register("name")``. Make one with
``CONCENTRATION_MODELS.create("name")``. List the names with ``CONCENTRATION_MODELS.names()``.
"""

from __future__ import annotations

from osipy.common.registry import Registry
from osipy.dce.concentration.base import BaseConcentrationModel

CONCENTRATION_MODELS: Registry[BaseConcentrationModel] = Registry(
    "concentration model", BaseConcentrationModel
)
"""Registry of the signal-to-concentration models (``BaseConcentrationModel`` subclasses).

``CONCENTRATION_MODELS.names()`` gives the registered names.
"""

__all__ = [
    "CONCENTRATION_MODELS",
]
