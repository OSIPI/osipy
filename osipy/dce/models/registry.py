"""DCE pharmacokinetic model registry for osipy.

``DCE_MODELS`` is the ``Registry`` of all ``BasePerfusionModel`` subclasses.

Add a component with ``@DCE_MODELS.register("name")``. Make one with
``DCE_MODELS.create("name")``. List the names with ``DCE_MODELS.names()``.
"""

from __future__ import annotations

from typing import Any

from osipy.common.registry import Registry
from osipy.dce.models.base import BasePerfusionModel

DCE_MODELS: Registry[BasePerfusionModel[Any]] = Registry(
    "DCE model", BasePerfusionModel
)
"""Registry of the DCE pharmacokinetic models (``BasePerfusionModel`` subclasses).

``DCE_MODELS.names()`` gives the registered names.
"""

__all__ = [
    "DCE_MODELS",
]
