"""Base classes and dataclasses for Arterial Input Functions.

This module provides the abstract base class for AIF implementations
and the ArterialInputFunction dataclass for storing AIF data.

Population AIF models registered with ``@POPULATION_AIFS.register`` follow the
OSIPI CAPLEX convention for model identification (e.g. M.IC2.001
for the Parker AIF, M.IC2.002 for the Georgiou AIF).

References
----------
.. [1] Parker GJM et al. (2006). Experimentally-derived functional form
   for a population-averaged high-temporal-resolution arterial input
   function for dynamic contrast-enhanced MRI. Magn Reson Med
   56(5):993-1000. doi:10.1002/mrm.21066
.. [2] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [3] Dickie BR et al. A community-endorsed open-source lexicon for
   contrast agent-based perfusion MRI: A consensus guidelines report from
   the ISMRM Open Science Initiative for Perfusion Imaging (OSIPI).
   MRM 2024;91(5):1761-1773. doi:10.1002/mrm.29840
"""

from abc import abstractmethod
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from osipy.common.exceptions import AIFError
from osipy.common.models.base import BaseComponent
from osipy.common.types import AIFType

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class ArterialInputFunction:
    """Container for arterial input function data.

    This dataclass holds the AIF concentration values, timing information,
    and metadata about how the AIF was obtained.

    Attributes
    ----------
    time : NDArray[np.floating]
        Time points in seconds.
    concentration : NDArray[np.floating]
        Concentration values at each time point in mM.
    aif_type : AIFType
        Type of AIF (MEASURED, POPULATION, AUTOMATIC).
    population_model : str | None
        Name of population model if aif_type is POPULATION.
    model_parameters : dict[str, float] | None
        Model-specific parameters if using a population AIF.
    source_roi : NDArray[np.bool_] | None
        ROI mask used for extraction if aif_type is MEASURED.
    extraction_method : str | None
        Method used for extraction ('manual', 'automatic').
    reference : str
        Literature citation for the AIF model or extraction method.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.common.aif.base import ArterialInputFunction
    >>> from osipy.common.types import AIFType
    >>> time = np.linspace(0, 300, 60)
    >>> conc = np.exp(-time / 100) * 5  # Simple exponential decay
    >>> aif = ArterialInputFunction(
    ...     time=time,
    ...     concentration=conc,
    ...     aif_type=AIFType.POPULATION,
    ...     population_model="parker",
    ...     reference="Parker GJM et al. (2006). Magn Reson Med 56(5):993-1000.",
    ... )
    """

    time: "NDArray[np.floating[Any]]"
    concentration: "NDArray[np.floating[Any]]"
    aif_type: AIFType
    population_model: str | None = None
    model_parameters: dict[str, float] | None = field(default_factory=dict)
    source_roi: "NDArray[np.bool_] | None" = None
    extraction_method: str | None = None
    reference: str = ""

    def __post_init__(self) -> None:
        """Validate AIF after initialization."""
        self._validate()

    def _validate(self) -> None:
        """Validate AIF data consistency; raise ``AIFError`` on failure."""
        if len(self.time) != len(self.concentration):
            msg = (
                f"time length ({len(self.time)}) must match "
                f"concentration length ({len(self.concentration)})"
            )
            raise AIFError(msg)

        if len(self.time) == 0:
            msg = "AIF must have at least one time point"
            raise AIFError(msg)

    @property
    def n_timepoints(self) -> int:
        """Return number of time points."""
        return len(self.time)

    @property
    def peak_concentration(self) -> float:
        """Return peak concentration value."""
        return float(np.max(self.concentration))

    @property
    def peak_time(self) -> float:
        """Return time of peak concentration."""
        return float(self.time[np.argmax(self.concentration)])


class BaseAIF(BaseComponent):
    """Abstract base class for arterial input function models.

    All AIF models (population-based or extraction algorithms) must
    inherit from this class and implement the required methods.

    This enables a consistent interface for using different AIF
    sources in pharmacokinetic modeling.

    A model that keeps its parameters in a dataclass sets ``params_class``.
    It then gets ``__init__`` and ``get_parameters`` from this class. A
    model without such a dataclass overrides ``get_parameters``.

    Parameters
    ----------
    params : Any
        Instance of ``params_class`` with the model parameters. If None,
        the model uses ``params_class()``, the published defaults.

    Attributes
    ----------
    params_class : type | None
        Dataclass of the model parameters, or None.
    params : Any
        The model parameters, an instance of ``params_class``.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.common.aif import BaseAIF
    >>> class MyAIF(BaseAIF):
    ...     @property
    ...     def name(self) -> str:
    ...         return "MyAIF"
    ...     @property
    ...     def reference(self) -> str:
    ...         return "Author et al. (2024)"
    ...     def __call__(self, t):
    ...         return np.exp(-t / 100)
    ...     def get_parameters(self):
    ...         return {"tau": 100.0}
    """

    params_class: ClassVar[type[Any] | None] = None
    params: Any

    def __init__(self, params: Any = None) -> None:
        if params is None and self.params_class is not None:
            params = self.params_class()
        self.params = params

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable AIF model name."""
        ...

    @property
    @abstractmethod
    def reference(self) -> str:
        """Literature citation for this AIF model."""
        ...

    @abstractmethod
    def __call__(self, t: "NDArray[np.floating[Any]]") -> ArterialInputFunction:
        """Evaluate AIF at given time points.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds.

        Returns
        -------
        ArterialInputFunction
            The AIF, with the concentration at each time point in mM.
        """
        ...

    def get_parameters(self) -> dict[str, float]:
        """Return current AIF model parameters.

        The default gives the fields of ``params`` in their declaration
        order.

        Returns
        -------
        dict[str, float]
            Parameter names and values.

        Raises
        ------
        NotImplementedError
            If ``params`` is None. A model without a ``params_class``
            must override this method.
        """
        if self.params is None:
            msg = (
                f"{type(self).__name__} has no params: set params_class or "
                "override get_parameters"
            )
            raise NotImplementedError(msg)
        return asdict(self.params)

    def get_concentration(
        self, t: "NDArray[np.floating[Any]]"
    ) -> "NDArray[np.floating[Any]]":
        """Get AIF concentration values at specified time points.

        Parameters
        ----------
        t : NDArray[np.floating]
            Time points in seconds.

        Returns
        -------
        NDArray[np.floating]
            AIF concentration values (mM).
        """
        return self(t).concentration
