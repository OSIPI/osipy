"""AIF registries for osipy.

This module holds the three registries of the AIF area:

- ``POPULATION_AIFS``: population AIF models (``BaseAIF`` subclasses).
- ``AIF_DETECTORS``: automatic AIF detectors (``BaseAIFDetector``
  subclasses).
- ``AIF_SOURCES``: the ways a pipeline gets its AIF (``BaseAIFSource``
  subclasses).

Add a component with ``@REGISTRY.register("name")``. Make one with
``REGISTRY.create("name")``. List the names with ``REGISTRY.names()``.
"""

from __future__ import annotations

from osipy.common.aif.base import BaseAIF
from osipy.common.aif.base_detector import BaseAIFDetector
from osipy.common.aif.base_source import BaseAIFSource
from osipy.common.registry import Registry

POPULATION_AIFS: Registry[BaseAIF] = Registry("population AIF", BaseAIF)
AIF_DETECTORS: Registry[BaseAIFDetector] = Registry("AIF detector", BaseAIFDetector)
AIF_SOURCES: Registry[BaseAIFSource] = Registry("AIF source", BaseAIFSource)

__all__ = [
    "AIF_DETECTORS",
    "AIF_SOURCES",
    "POPULATION_AIFS",
]
