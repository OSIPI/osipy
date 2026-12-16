"""Single-PLD ASL CBF quantification.

This module implements absolute CBF quantification from ASL difference
images using the single-compartment kinetic model recommended by the
ISMRM Perfusion Study Group. Parameter naming follows the OSIPI ASL
Lexicon conventions.

The method ``single_pld`` is in the ``QUANTIFICATION_METHODS`` registry.
It applies the equation for the labeling type of the acquisition. The
mapping ``SINGLE_PLD_EQUATIONS`` holds one equation for each labeling
scheme. A labeling type is a property of the data and is not a registry
entry.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Alsop DC et al. (2015). Recommended implementation of arterial
   spin-labeled perfusion MRI for clinical applications: A consensus of
   the ISMRM Perfusion Study Group and the European Consortium for ASL
   in Dementia. Magn Reson Med 73(1):102-116. doi:10.1002/mrm.25197.
   PMC4190138.
.. [3] Buxton RB et al. (1998). A general kinetic model for quantitative
   perfusion imaging with arterial spin labeling.
   Magn Reson Med 40(3):383-396.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from pydantic import Field

from osipy.asl.acquisition import check_acquisition
from osipy.asl.quantification.base import (
    ASLQuantificationResult,
    BaseQuantificationMethod,
)
from osipy.asl.quantification.registry import (
    QUANTIFICATION_METHODS,
)
from osipy.common.backend.array_module import get_array_module
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import ASLAcquisitionParams, LabelingType

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


class SinglePLDConfig(MethodConfig):
    """Configuration of the single-PLD quantification (``"single_pld"``)."""

    method: Literal["single_pld"] = "single_pld"
    t1_blood: float = Field(
        default=1650.0, gt=0.0, description="ms, longitudinal relaxation time of blood"
    )
    partition_coefficient: float = Field(
        default=0.9, gt=0.0, description="blood-brain partition coefficient (mL/g)"
    )
    labeling_efficiency: float = Field(
        default=0.85, gt=0.0, le=1.0, description="labeling efficiency (0 to 1)"
    )


# ---------------------------------------------------------------------------
# Single-PLD equations, one for each labeling type
# ---------------------------------------------------------------------------


def _cbf_continuous(
    delta_m: NDArray[np.floating[Any]],
    m0: NDArray[np.floating[Any]],
    acquisition: ASLAcquisitionParams,
    method: SinglePLDQuantification,
) -> NDArray[np.floating[Any]]:
    """Compute CBF with the pCASL/CASL equation.

    pCASL/CASL CBF equation:

        CBF = (6000 × λ × ΔM × exp(PLD/T1b)) / (2 × α × T1b × M0 × (1 - exp(-τ/T1b)))
    """
    xp = get_array_module(delta_m, m0)

    # Convert times to seconds
    pld_s = acquisition.single_pld / 1000.0
    tau_s = acquisition.effective_labeling_duration / 1000.0
    t1b_s = method.t1_blood / 1000.0

    alpha = method.labeling_efficiency
    lam = method.partition_coefficient

    # Scaling factor (6000 for ml/100g/min)
    scale = 6000.0

    numerator = scale * lam * delta_m * xp.exp(pld_s / t1b_s)
    denominator = 2 * alpha * t1b_s * m0 * (1 - xp.exp(-tau_s / t1b_s))

    cbf = numerator / (denominator + 1e-10)

    cbf = xp.where(~xp.isfinite(cbf), 0.0, cbf)

    result: NDArray[np.floating[Any]] = cbf
    return result


def _cbf_pulsed(
    delta_m: NDArray[np.floating[Any]],
    m0: NDArray[np.floating[Any]],
    acquisition: ASLAcquisitionParams,
    method: SinglePLDQuantification,
) -> NDArray[np.floating[Any]]:
    """Compute CBF with the PASL (QUIPSS II) equation.

    PASL CBF equation (with QUIPSS II):

        CBF = (6000 × λ × ΔM × exp(TI/T1b)) / (2 × α × TI1 × M0)
    """
    xp = get_array_module(delta_m, m0)

    # For PASL, use PLD as TI (time from labeling to acquisition)
    ti_s = acquisition.single_pld / 1000.0
    t1b_s = method.t1_blood / 1000.0

    # Bolus duration (TI1 for QUIPSS)
    ti1_s = (
        acquisition.bolus_duration / 1000.0
        if acquisition.bolus_duration is not None
        else 0.7
    )

    alpha = method.labeling_efficiency
    lam = method.partition_coefficient
    scale = 6000.0

    numerator = scale * lam * delta_m * xp.exp(ti_s / t1b_s)
    denominator = 2 * alpha * ti1_s * m0

    cbf = numerator / (denominator + 1e-10)

    cbf = xp.where(~xp.isfinite(cbf), 0.0, cbf)

    result: NDArray[np.floating[Any]] = cbf
    return result


#: Single-PLD CBF equation for each labeling type of the acquisition.
#: To support a new labeling type, add its equation here. ``VSASL`` has no
#: single-PLD equation.
SINGLE_PLD_EQUATIONS: dict[
    LabelingType,
    Callable[
        [
            NDArray[np.floating[Any]],
            NDArray[np.floating[Any]],
            ASLAcquisitionParams,
            SinglePLDQuantification,
        ],
        NDArray[np.floating[Any]],
    ],
] = {
    LabelingType.PCASL: _cbf_continuous,
    LabelingType.CASL: _cbf_continuous,
    LabelingType.PASL: _cbf_pulsed,
    LabelingType.PASL_FAIR: _cbf_pulsed,
    LabelingType.PASL_EPISTAR: _cbf_pulsed,
    LabelingType.PASL_PICORE: _cbf_pulsed,
}


# ---------------------------------------------------------------------------
# Registered quantification method
# ---------------------------------------------------------------------------


@QUANTIFICATION_METHODS.register("single_pld", config=SinglePLDConfig)
class SinglePLDQuantification(BaseQuantificationMethod):
    """Single-PLD CBF quantification (OSIPI ASL Lexicon).

    Implements the ISMRM consensus equations. The method applies the
    equation for the labeling type of the acquisition (pCASL and CASL
    use the same equation, PASL uses the QUIPSS II equation). Returns CBF
    in mL/100g/min per the OSIPI ASL Lexicon.

    Parameters
    ----------
    t1_blood : float
        T1 of arterial blood in milliseconds.
    partition_coefficient : float
        Blood-brain partition coefficient (λ) in mL/g.
    labeling_efficiency : float
        Labeling efficiency (α). The default is the same for each labeling
        scheme.

    References
    ----------
    .. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
    .. [2] Alsop DC et al. MRM 2015;73(1):102-116.
    """

    labeling_types: ClassVar[frozenset[LabelingType] | None] = frozenset(
        SINGLE_PLD_EQUATIONS
    )
    name = "single_pld"
    reference = "Alsop DC et al. MRM 2015;73(1):102-116."

    def __init__(
        self,
        t1_blood: float = 1650.0,
        partition_coefficient: float = 0.9,
        labeling_efficiency: float = 0.85,
    ) -> None:
        self.t1_blood = t1_blood
        self.partition_coefficient = partition_coefficient
        self.labeling_efficiency = labeling_efficiency

    def compute_cbf(
        self,
        delta_m: NDArray[np.floating[Any]],
        m0: NDArray[np.floating[Any]],
        acquisition: ASLAcquisitionParams,
    ) -> NDArray[np.floating[Any]]:
        """Compute CBF with the equation of the labeling type.

        Parameters
        ----------
        delta_m : NDArray[np.floating]
            Difference magnetization (control minus label).
        m0 : NDArray[np.floating]
            Equilibrium magnetization (M0, a.u.), same shape as ``delta_m``.
        acquisition : ASLAcquisitionParams
            Acquisition parameters with one PLD.

        Returns
        -------
        NDArray[np.floating]
            CBF in mL/100g/min. Non-finite values are set to 0.

        Raises
        ------
        DataValidationError
            If the acquisition has a sequence of PLDs, or if there is no
            equation for its labeling type.
        """
        check_acquisition(acquisition)
        if acquisition.is_multi_pld:
            msg = (
                "single_pld needs one PLD, but the acquisition has a sequence "
                f"of {len(acquisition.plds)} PLDs"
            )
            raise DataValidationError(msg)
        self.check_labeling_type(acquisition.labeling_type, "single_pld")
        equation = SINGLE_PLD_EQUATIONS[acquisition.labeling_type]
        return equation(delta_m, m0, acquisition, self)

    def quantify(
        self,
        delta_m: NDArray[np.floating[Any]],
        m0: NDArray[np.floating[Any]] | float,
        acquisition: ASLAcquisitionParams,
        mask: NDArray[np.bool_] | None = None,
    ) -> ASLQuantificationResult:
        """Quantify CBF from one difference image and M0.

        Parameters
        ----------
        delta_m : NDArray[np.floating]
            Difference magnetization (control minus label), shape (...).
        m0 : NDArray[np.floating] | float
            Equilibrium magnetization (M0, a.u.). A single value or an
            array that matches the shape of ``delta_m``.
        acquisition : ASLAcquisitionParams
            Acquisition parameters with one PLD.
        mask : NDArray[np.bool_] | None
            Brain mask. If None, all voxels are used.

        Returns
        -------
        ASLQuantificationResult
            CBF map (mL/100g/min) and quality mask. A voxel is in the
            quality mask if it is in the mask and 0 < CBF < 200. The
            limit of 200 is a value of osipy with no literature source.

        Raises
        ------
        DataValidationError
            If M0 is not positive for all voxels in the mask, or if the
            acquisition has a sequence of PLDs.
        """
        xp = get_array_module(delta_m)

        spatial_shape = delta_m.shape
        if mask is None:
            mask = xp.ones(spatial_shape, dtype=bool)

        if np.isscalar(m0):
            m0_array = xp.full(spatial_shape, m0)
        else:
            m0_array = xp.asarray(m0)
            if m0_array.shape != spatial_shape:
                m0_array = xp.broadcast_to(m0_array, spatial_shape).copy()

        if xp.any(m0_array[mask] <= 0):
            msg = "M0 must be positive for all brain voxels"
            raise DataValidationError(msg)

        cbf = self.compute_cbf(delta_m, m0_array, acquisition)

        cbf = xp.where(mask, cbf, 0)

        # Quality mask. The upper limit is an osipy value (no literature source).
        quality_mask = mask & (cbf > 0) & (cbf < 200)

        # Make the shape 3D
        if cbf.ndim == 2:
            cbf = cbf[..., np.newaxis]
            quality_mask = quality_mask[..., np.newaxis]

        cbf_map = ParameterMap(
            name="CBF",
            symbol="CBF",
            units="mL/100g/min",
            values=cbf,
            affine=np.eye(4),
            quality_mask=quality_mask,
        )

        return ASLQuantificationResult(
            cbf_map=cbf_map,
            quality_mask=quality_mask,
            m0_used=m0_array,
            scaling_factor=6000.0,  # Factor for ml/100g/min conversion
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def quantify_cbf(
    delta_m: NDArray[np.floating[Any]],
    m0: NDArray[np.floating[Any]] | float,
    acquisition: ASLAcquisitionParams,
    method: str | MethodConfig = "single_pld",
    mask: NDArray[np.bool_] | None = None,
) -> ASLQuantificationResult:
    """Quantify absolute CBF from ASL difference images.

    Builds the selected method through the ``QUANTIFICATION_METHODS``
    registry and calls its ``quantify()`` method. CBF is returned in
    mL/100g/min per the OSIPI ASL Lexicon.

    The method ``"single_pld"`` uses the single-compartment model from the
    ISMRM consensus, with the equation for the labeling type of the
    acquisition.

    For pCASL/CASL:

        CBF = (6000 * lambda * DeltaM * exp(PLD/T1b)) /
              (2 * alpha * T1b * M0 * (1 - exp(-tau/T1b)))

    For PASL:

        CBF = (6000 * lambda * DeltaM * exp(TI/T1b)) /
              (2 * alpha * TI1 * M0)

    The method ``"multi_pld"`` fits the Buxton general kinetic model and
    also returns the ATT map (ms).

    Parameters
    ----------
    delta_m : NDArray[np.floating]
        Difference magnetization (control - label). The shape is (...) for
        ``"single_pld"`` and (..., n_plds) for ``"multi_pld"``.
    m0 : NDArray[np.floating] | float
        Equilibrium magnetization (M0, a.u.) from calibration.
        Either a single value or array matching delta_m spatial shape.
    acquisition : ASLAcquisitionParams
        Acquisition parameters: labeling type, PLD (one value, or a
        sequence for ``"multi_pld"``), labeling duration and bolus duration.
    method : str | MethodConfig
        Quantification method: a name in the ``QUANTIFICATION_METHODS``
        registry (``"single_pld"``, ``"multi_pld"``), or the config of a
        method with its options. A name selects the default options.
    mask : NDArray[np.bool_] | None
        Brain mask.

    Returns
    -------
    ASLQuantificationResult
        CBF map (mL/100g/min) and quality metrics. ``att_map`` (ms) is set
        for a method that estimates ATT.

    Raises
    ------
    DataValidationError
        If ``method`` does not select a registered method, if
        ``acquisition`` is not an ``ASLAcquisitionParams``, or if
        the method rejects the data.

    Examples
    --------
    >>> import numpy as np
    >>> from osipy.asl import ASLAcquisitionParams, SinglePLDConfig, quantify_cbf
    >>> delta_m = np.random.rand(8, 8, 4) * 100
    >>> m0 = 1000.0
    >>> acquisition = ASLAcquisitionParams(
    ...     labeling_type="pcasl", pld=1800.0, labeling_duration=1800.0
    ... )
    >>> result = quantify_cbf(delta_m, m0, acquisition)
    >>> result = quantify_cbf(
    ...     delta_m, m0, acquisition, SinglePLDConfig(t1_blood=1600.0)
    ... )

    References
    ----------
    .. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
    """
    check_acquisition(acquisition)
    quantification = QUANTIFICATION_METHODS.create(method)
    return quantification.quantify(delta_m, m0, acquisition, mask)
