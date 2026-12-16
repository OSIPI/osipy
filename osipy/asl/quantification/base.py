"""Base class and result container for ASL quantification methods.

A quantification method is an algorithm that computes CBF from the
difference signal and M0. The values that the acquisition fixes (labeling
type, PLD, labeling duration) come from ``ASLAcquisitionParams``. A method
holds only its assumed constants as options.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Suzuki Y et al. MRM 2024;91(5):1743-1760. doi:10.1002/mrm.29815
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from osipy.common.exceptions import DataValidationError
from osipy.common.models.base import BaseComponent

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from osipy.common.parameter_map import ParameterMap
    from osipy.common.types import ASLAcquisitionParams, LabelingType


@dataclass
class ASLQuantificationResult:
    """Result of ASL quantification.

    Attributes
    ----------
    cbf_map : ParameterMap
        CBF map in mL/100g/min (OSIPI ASL Lexicon).
    quality_mask : NDArray[np.bool_]
        Mask of reliable voxels.
    m0_used : NDArray[np.floating] | None
        M0 values (a.u.) used for calibration. The multi-PLD method sets
        this attribute to None when M0 is a scalar.
    scaling_factor : float
        Conversion factor used.
    att_map : ParameterMap | None
        Arterial transit time (ATT) map in ms (OSIPI ASL Lexicon). None for
        a method that does not estimate ATT.
    r_squared : NDArray[np.floating] | None
        Goodness of fit (R-squared) map. None for a method that does no fit.
    """

    cbf_map: ParameterMap
    quality_mask: NDArray[np.bool_]
    m0_used: NDArray[np.floating[Any]] | None = None
    scaling_factor: float = 1.0
    att_map: ParameterMap | None = None
    r_squared: NDArray[np.floating[Any]] | None = None


class BaseQuantificationMethod(BaseComponent):
    """Abstract base class for ASL quantification methods.

    A method holds its assumed constants (for example ``t1_blood``) as
    constructor parameters. A subclass implements ``quantify()``.

    Attributes
    ----------
    multi_pld : bool
        Declared capability of the method class. If True, ``quantify()``
        needs one difference image for each PLD on the last axis of
        ``delta_m``, and the acquisition must give a sequence of PLDs. If
        False, ``quantify()`` needs one difference image without a PLD axis.
        The ASL pipeline reads this attribute to decide if it keeps the PLD
        axis.
    labeling_types : frozenset[LabelingType] | None
        Declared capability of the method class: the labeling types that
        the method has an equation for. None means each labeling type. The
        ASL pipeline config and the CLI config read it through
        ``check_labeling_type()`` before the data is loaded.
    """

    multi_pld: ClassVar[bool] = False
    labeling_types: ClassVar[frozenset[LabelingType] | None] = None

    @classmethod
    def check_labeling_type(cls, labeling_type: LabelingType, name: str) -> None:
        """Raise an error if the method has no equation for a labeling type.

        Parameters
        ----------
        labeling_type : LabelingType
            Labeling type of the acquisition.
        name : str
            Registry name of the method, for the error message.

        Raises
        ------
        DataValidationError
            If ``labeling_type`` is not a supported labeling type.
        """
        supported = cls.labeling_types
        if supported is None or labeling_type in supported:
            return
        valid = ", ".join(sorted(member.value for member in supported))
        msg = (
            f"{name} has no equation for labeling_type "
            f"'{labeling_type.value}'. Valid: {valid}"
        )
        raise DataValidationError(msg)

    @abstractmethod
    def quantify(
        self,
        delta_m: NDArray[np.floating[Any]],
        m0: NDArray[np.floating[Any]] | float,
        acquisition: ASLAcquisitionParams,
        mask: NDArray[np.bool_] | None = None,
    ) -> ASLQuantificationResult:
        """Quantify CBF from the difference signal and M0.

        Parameters
        ----------
        delta_m : NDArray[np.floating]
            Difference magnetization (control minus label). The shape is
            (...) for a single-PLD method and (..., n_plds) for a method
            with ``multi_pld = True``.
        m0 : NDArray[np.floating] | float
            Equilibrium magnetization (M0, a.u.). A single value or an
            array with the spatial shape of ``delta_m``.
        acquisition : ASLAcquisitionParams
            Acquisition parameters (labeling type, PLD, labeling duration,
            bolus duration).
        mask : NDArray[np.bool_] | None
            Brain mask. If None, all voxels are used.

        Returns
        -------
        ASLQuantificationResult
            CBF map in mL/100g/min and quality mask. A method that
            estimates ATT also sets ``att_map`` (ms).
        """
        ...
