"""Arterial Input Function handling for osipy.

This module provides classes and functions for working with AIFs,
including population-based models and automatic detection.

The AIF area has three component types. Each one has a registry and a base
class. Use ``REGISTRY.register`` to add a component, ``REGISTRY.create`` to
make one, and ``REGISTRY.names`` to list the names:

- Population AIF model: ``POPULATION_AIFS``, ``BaseAIF``
- AIF detector: ``AIF_DETECTORS``, ``BaseAIFDetector``
- AIF source: ``AIF_SOURCES``, ``BaseAIFSource``
"""

from osipy.common.aif.base import ArterialInputFunction, BaseAIF
from osipy.common.aif.base_detector import BaseAIFDetector
from osipy.common.aif.base_source import BaseAIFSource
from osipy.common.aif.delay import shift_aif
from osipy.common.aif.detection import (
    AIFDetectionResult,
    MultiCriteriaAIFDetector,
    MultiCriteriaAIFDetectorConfig,
    detect_aif,
)
from osipy.common.aif.population import (
    FritzHansenAIF,
    FritzHansenAIFParams,
    GeorgiouAIF,
    GeorgiouAIFParams,
    McGrathAIF,
    McGrathAIFParams,
    ParkerAIF,
    ParkerAIFParams,
    WeinmannAIF,
    WeinmannAIFParams,
)
from osipy.common.aif.registry import (
    AIF_DETECTORS,
    AIF_SOURCES,
    POPULATION_AIFS,
)
from osipy.common.aif.sources import (
    DetectedAIFSource,
    DetectedAIFSourceConfig,
    PopulationAIFSource,
    PopulationAIFSourceConfig,
    ProvidedAIFSource,
)

__all__ = [
    "AIF_DETECTORS",
    "AIF_SOURCES",
    "POPULATION_AIFS",
    "AIFDetectionResult",
    "ArterialInputFunction",
    "BaseAIF",
    "BaseAIFDetector",
    "BaseAIFSource",
    "DetectedAIFSource",
    "DetectedAIFSourceConfig",
    "FritzHansenAIF",
    "FritzHansenAIFParams",
    "GeorgiouAIF",
    "GeorgiouAIFParams",
    "McGrathAIF",
    "McGrathAIFParams",
    "MultiCriteriaAIFDetector",
    "MultiCriteriaAIFDetectorConfig",
    "ParkerAIF",
    "ParkerAIFParams",
    "PopulationAIFSource",
    "PopulationAIFSourceConfig",
    "ProvidedAIFSource",
    "WeinmannAIF",
    "WeinmannAIFParams",
    "detect_aif",
    "shift_aif",
]
