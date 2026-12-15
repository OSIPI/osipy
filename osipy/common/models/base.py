"""Base classes for all osipy components and signal models.

This module provides ``BaseComponent``, the lightweight shared base for
ALL registered osipy components (models, fitters, correctors, detectors),
and ``BaseSignalModel``, the abstract base for parametric forward models.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class BaseComponent(ABC):
    """Shared interface for all registered osipy components.

    Every registered class in osipy — signal models, fitters, leakage
    correctors, normalizers, calibration methods, AIF detectors,
    and AIF models — inherits from this base to guarantee a minimal
    introspection interface.

    A subclass gives ``name`` and ``reference`` as class attributes, or as
    properties when the value depends on the instance.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable component name."""
        ...

    @property
    @abstractmethod
    def reference(self) -> str:
        """Primary literature citation for this component.

        Returns
        -------
        str
            Citation string.
        """
        ...


class BaseSignalModel(BaseComponent):
    """Abstract base class for all parametric signal models.

    All modality-specific signal models (BasePerfusionModel, IVIMModel,
    BuxtonMultiPLDModel) inherit from this class to ensure a consistent
    interface for registry-driven dispatch and fitting.

    A subclass gives ``parameters`` and ``parameter_units`` as class
    attributes, or as properties when the value depends on the instance.
    """

    @property
    @abstractmethod
    def parameters(self) -> list[str]:
        """List of parameter names."""
        ...

    @property
    @abstractmethod
    def parameter_units(self) -> dict[str, str]:
        """Mapping of parameter names to their units.

        Returns
        -------
        dict[str, str]
            Parameter units (e.g., {'Ktrans': '1/min', 've': 'fraction'}).
        """
        ...

    @abstractmethod
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        """Return parameter bounds as {name: (lower, upper)}."""
        ...

    def params_to_array(self, params: Any) -> "NDArray[np.floating[Any]]":
        """Convert parameter dataclass or dict to array.

        Parameters
        ----------
        params : Any
            Parameter dataclass or dict.

        Returns
        -------
        NDArray[np.floating]
            Parameter values in standard order.
        """
        if isinstance(params, dict):
            return np.array([params[p] for p in self.parameters])
        values = []
        for name in self.parameters:
            if hasattr(params, name):
                values.append(getattr(params, name))
            elif hasattr(params, name.lower()):
                values.append(getattr(params, name.lower()))
            else:
                msg = f"Parameter '{name}' not found in {type(params).__name__}"
                raise AttributeError(msg)
        return np.array(values)


__all__ = [
    "BaseComponent",
    "BaseSignalModel",
]
