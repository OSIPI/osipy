"""Multi-PLD ASL quantification with ATT estimation.

This module implements CBF and ATT (arterial transit time) estimation
from multi-PLD ASL data using the Buxton general kinetic model.
Parameter naming follows the OSIPI ASL Lexicon conventions: CBF in
mL/100g/min and ATT in ms.

The method ``multi_pld`` is in the ``QUANTIFICATION_METHODS`` registry. Its
config declares the assumed constants and a nested ``fitter`` config. The
PLDs and the labeling duration come from the acquisition parameters.

GPU/CPU agnostic using the xp array module pattern.

References
----------
.. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [2] Buxton RB et al. (1998). A general kinetic model for quantitative
   perfusion imaging with arterial spin labeling.
   Magn Reson Med 40(3):383-396.
.. [3] Dai W et al. (2012). Reduced resolution transit delay prescan for
   quantitative continuous arterial spin labeling perfusion imaging.
   Magn Reson Med 67(5):1252-1265.
.. [4] Suzuki Y et al. (2024). ASL lexicon and reporting recommendations: A
   consensus report from the ISMRM Open Science Initiative for Perfusion
   Imaging (OSIPI). MRM 91(5):1743-1760.
.. [5] Alsop DC et al. (2015). Recommended implementation of arterial
   spin-labeled perfusion MRI for clinical applications: A consensus of
   the ISMRM Perfusion Study Group and the European Consortium for ASL
   in Dementia. Magn Reson Med 73(1):102-116. doi:10.1002/mrm.25197
   Source of the defaults of the labeling duration (Table 1) and of
   ``t1_blood``, ``partition_coefficient`` and ``labeling_efficiency``
   (Table 3).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal, override

import numpy as np
from pydantic import Field

from osipy.asl.acquisition import check_acquisition
from osipy.asl.quantification.base import (
    ASLQuantificationResult,
    BaseQuantificationMethod,
)
from osipy.asl.quantification.binding import BoundASLModel
from osipy.asl.quantification.registry import QUANTIFICATION_METHODS
from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.config import MethodConfig
from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import DEFAULT_FITTER, FITTERS
from osipy.common.models.base import BaseSignalModel
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import LabelingType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from osipy.common.types import ASLAcquisitionParams


class MultiPLDConfig(MethodConfig):
    """Configuration of the multi-PLD quantification (``"multi_pld"``)."""

    method: Literal["multi_pld"] = "multi_pld"
    t1_blood: float = Field(
        default=1650.0, gt=0.0, description="ms, longitudinal relaxation time of blood"
    )
    t1_tissue: float = Field(
        default=1330.0, gt=0.0, description="ms, longitudinal relaxation time of tissue"
    )
    partition_coefficient: float = Field(
        default=0.9, gt=0.0, description="blood-brain partition coefficient (mL/g)"
    )
    labeling_efficiency: float = Field(
        default=0.85, gt=0.0, le=1.0, description="labeling efficiency (0 to 1)"
    )
    fitter: MethodConfig = FITTERS.choice(
        default=DEFAULT_FITTER,
        description="fitter for the CBF and ATT estimation + parameters",
    )


# ---------------------------------------------------------------------------
# Buxton signal model
# ---------------------------------------------------------------------------


class BuxtonMultiPLDModel(BaseSignalModel):
    """Buxton general kinetic model (pCASL form) with its fixed values.

    The fit parameters are CBF (mL/100g/min) and ATT (seconds).
    ``BoundASLModel`` wraps this model for the shared fitters.

    Parameters
    ----------
    plds : Sequence[float]
        Post-labeling delays in milliseconds.
    labeling_duration : float
        Labeling duration in milliseconds.
    t1_blood : float
        T1 of arterial blood in milliseconds.
    t1_tissue : float
        T1 of gray matter tissue in milliseconds.
    partition_coefficient : float
        Blood-brain partition coefficient in mL/g.
    labeling_efficiency : float
        Labeling efficiency.

    Notes
    -----
    The defaults of ``labeling_duration``, ``t1_blood``,
    ``partition_coefficient`` and ``labeling_efficiency`` (the PCASL
    value) are from [3]_, Tables 1 and 3. The default of ``t1_tissue``
    is near the gray matter T1 at 3 T of [4]_, 1331 ms. The fit bounds
    (CBF 0 to 200 mL/100g/min, ATT 0.1 to 5 s) are values of osipy with
    no literature source.

    References
    ----------
    .. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
    .. [2] Buxton RB et al. MRM 1998;40(3):383-396.
    .. [3] Alsop DC et al. MRM 2015;73(1):102-116.
    .. [4] Wansapura JP et al. J Magn Reson Imaging 1999;9(4):531-538.
    """

    name = "buxton_multi_pld"
    reference = "Buxton RB et al. MRM 1998;40(3):383-396."
    parameters: ClassVar[list[str]] = ["CBF", "ATT"]
    """Parameter names, in the order of the parameter arrays."""
    parameter_units: ClassVar[dict[str, str]] = {"CBF": "mL/100g/min", "ATT": "s"}
    """Unit of each parameter."""

    def __init__(
        self,
        plds: Sequence[float],
        labeling_duration: float = 1800.0,
        t1_blood: float = 1650.0,
        t1_tissue: float = 1330.0,
        partition_coefficient: float = 0.9,
        labeling_efficiency: float = 0.85,
    ) -> None:
        self.plds: NDArray[np.floating[Any]] = np.asarray(plds, dtype=float)
        self.labeling_duration = labeling_duration
        self.t1_blood = t1_blood
        self.t1_tissue = t1_tissue
        self.partition_coefficient = partition_coefficient
        self.labeling_efficiency = labeling_efficiency

    @override
    def get_bounds(self) -> dict[str, tuple[float, float]]:
        return {"CBF": (0.0, 200.0), "ATT": (0.1, 5.0)}


# ---------------------------------------------------------------------------
# Registered quantification method
# ---------------------------------------------------------------------------


@QUANTIFICATION_METHODS.register("multi_pld", config=MultiPLDConfig)
class MultiPLDQuantification(BaseQuantificationMethod):
    """Multi-PLD CBF and ATT estimation with the Buxton kinetic model.

    Estimates CBF (mL/100g/min) and ATT (ms) from multi-PLD ASL data with
    a voxel-wise fit of the Buxton general kinetic model.

    The method uses the pCASL form of the model for each labeling type.
    It does not read ``labeling_type`` or ``bolus_duration`` of the
    acquisition. This is a known limitation: PASL and CASL data get the
    pCASL model.

    Parameters
    ----------
    t1_blood : float
        T1 of arterial blood in milliseconds.
    t1_tissue : float
        T1 of gray matter tissue in milliseconds.
    partition_coefficient : float
        Blood-brain partition coefficient in mL/g.
    labeling_efficiency : float
        Labeling efficiency.
    fitter : str | MethodConfig
        Fitter for the voxel-wise fit: a name in the ``FITTERS`` registry,
        or the config of a fitter with its options.

    Raises
    ------
    DataValidationError
        If ``fitter`` does not select a registered fitter.

    Notes
    -----
    The defaults of ``t1_blood``, ``partition_coefficient`` and
    ``labeling_efficiency`` (the PCASL value) are from [3]_, Table 3.
    The default of ``t1_tissue`` is near the gray matter T1 at 3 T of
    [4]_, 1331 ms. The fit bounds, the limits of the ATT start value
    (0.3 to 3 s) and the limits of the quality mask are values of osipy
    with no literature source. The CBF start value, 60 mL/100g/min, is
    the typical human CBF of [2]_ (p. 388).

    References
    ----------
    .. [1] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
    .. [2] Buxton RB et al. MRM 1998;40(3):383-396.
    .. [3] Alsop DC et al. MRM 2015;73(1):102-116.
    .. [4] Wansapura JP et al. J Magn Reson Imaging 1999;9(4):531-538.
    """

    multi_pld: ClassVar[bool] = True
    # The model is the continuous-labeling form. Pulsed data also get this
    # form (known limitation, see the class docstring). Velocity-selective
    # labeling has no arterial transit time in this sense and is rejected.
    labeling_types: ClassVar[frozenset[LabelingType] | None] = frozenset(
        {
            LabelingType.PCASL,
            LabelingType.CASL,
            LabelingType.PASL,
            LabelingType.PASL_FAIR,
            LabelingType.PASL_EPISTAR,
            LabelingType.PASL_PICORE,
        }
    )
    name = "multi_pld"
    reference = "Buxton RB et al. MRM 1998;40(3):383-396."

    def __init__(
        self,
        t1_blood: float = 1650.0,
        t1_tissue: float = 1330.0,
        partition_coefficient: float = 0.9,
        labeling_efficiency: float = 0.85,
        fitter: str | MethodConfig = DEFAULT_FITTER,
    ) -> None:
        self.t1_blood = t1_blood
        self.t1_tissue = t1_tissue
        self.partition_coefficient = partition_coefficient
        self.labeling_efficiency = labeling_efficiency
        self.fitter = FITTERS.to_config(fitter, default=DEFAULT_FITTER)

    def quantify(
        self,
        delta_m: NDArray[np.floating[Any]],
        m0: NDArray[np.floating[Any]] | float,
        acquisition: ASLAcquisitionParams,
        mask: NDArray[np.bool_] | None = None,
    ) -> ASLQuantificationResult:
        """Quantify CBF and ATT from multi-PLD ASL data.

        Uses voxel-wise fitting of the Buxton general kinetic model
        to simultaneously estimate CBF and ATT via ``fit_image()``.
        Output units follow the OSIPI ASL Lexicon: CBF in mL/100g/min,
        ATT in ms.

        Parameters
        ----------
        delta_m : NDArray[np.floating]
            Difference magnetization at each PLD, shape (..., n_plds).
            Last dimension corresponds to PLDs.
        m0 : NDArray[np.floating] | float
            Equilibrium magnetization (M0, a.u.) from calibration.
        acquisition : ASLAcquisitionParams
            Acquisition parameters. ``pld`` must be a sequence with one
            value for each volume on the last axis of ``delta_m``.
        mask : NDArray[np.bool_] | None
            Brain mask.

        Returns
        -------
        ASLQuantificationResult
            CBF map (mL/100g/min), ATT map (ms), quality mask and
            R-squared map. A voxel is in the quality mask if it was fit,
            0 < CBF < 200 and 100 < ATT < 4000. ``m0_used`` is the M0
            array, or None when ``m0`` is a scalar.

        Raises
        ------
        DataValidationError
            If ``pld`` of the acquisition is not a sequence, if the last
            dimension of ``delta_m`` does not match the number of PLDs, or
            if ``delta_m`` has more than 3 spatial dimensions.
        """
        check_acquisition(acquisition)
        self.check_labeling_type(acquisition.labeling_type, "multi_pld")
        if not acquisition.is_multi_pld:
            msg = (
                "multi_pld needs a sequence of PLDs in the acquisition "
                f"parameters, got pld={acquisition.pld!r}"
            )
            raise DataValidationError(msg)
        model = BuxtonMultiPLDModel(
            plds=acquisition.plds,
            labeling_duration=acquisition.effective_labeling_duration,
            t1_blood=self.t1_blood,
            t1_tissue=self.t1_tissue,
            partition_coefficient=self.partition_coefficient,
            labeling_efficiency=self.labeling_efficiency,
        )

        xp = get_array_module(delta_m)

        n_plds = len(model.plds)
        if delta_m.shape[-1] != n_plds:
            msg = (
                f"Last dimension of delta_m ({delta_m.shape[-1]}) "
                f"must match number of PLDs ({n_plds})"
            )
            raise DataValidationError(msg)

        spatial_shape = delta_m.shape[:-1]

        m0_is_scalar = np.isscalar(m0)
        if m0_is_scalar:
            m0_array = xp.full(spatial_shape, m0, dtype=float)
        else:
            m0_array = xp.asarray(m0)

        # Normalize delta-M by M0 so the BoundASLModel (which predicts with
        # unit M0) can be compared directly to observed data.
        m0_safe = xp.maximum(m0_array, 1e-10)
        normalized = delta_m / m0_safe[..., xp.newaxis]

        n_spatial = len(spatial_shape)
        if n_spatial not in (1, 2, 3):
            msg = f"Invalid delta_m shape: {delta_m.shape}"
            raise DataValidationError(msg)

        # fit_image takes 3D volumes. It handles the GPU transfer, thus the
        # data go to it as numpy arrays.
        data_4d = to_numpy(_to_3d(normalized, n_spatial))
        if mask is None:
            mask_3d = np.ones(data_4d.shape[:3], dtype=bool)
        else:
            mask_3d = _to_3d(to_numpy(mask), n_spatial)

        fitter = FITTERS.create(self.fitter)
        param_maps = fitter.fit_image(
            model=BoundASLModel(model), data=data_4d, mask=mask_3d
        )

        cbf_data = param_maps["CBF"].values
        # The model fits ATT in seconds. OSIPI reports ATT in ms.
        att_data = param_maps["ATT"].values * 1000.0
        r2_data = param_maps["r_squared"].values
        quality_mask = _quality_mask(param_maps["CBF"].quality_mask, cbf_data, att_data)

        # The maps keep their 3D shape, which ParameterMap needs. The R-squared
        # map gets the spatial shape of delta_m. 1D data also give 1D maps,
        # which ParameterMap rejects below.
        r2_data = r2_data.reshape(spatial_shape)
        if n_spatial == 1:
            cbf_data = cbf_data.reshape(spatial_shape)
            att_data = att_data.reshape(spatial_shape)
            quality_mask = quality_mask.reshape(spatial_shape)

        affine = np.eye(4)

        cbf_map = ParameterMap(
            name="CBF",
            symbol="CBF",
            units="mL/100g/min",
            values=cbf_data,
            affine=affine,
            quality_mask=quality_mask,
        )

        att_map = ParameterMap(
            name="ATT",
            symbol="ATT",
            units="ms",
            values=att_data,
            affine=affine,
            quality_mask=quality_mask,
        )

        return ASLQuantificationResult(
            cbf_map=cbf_map,
            quality_mask=quality_mask,
            m0_used=None if m0_is_scalar else m0_array,
            scaling_factor=6000.0,
            att_map=att_map,
            r_squared=r2_data,
        )


def _to_3d(array: NDArray[Any], n_spatial: int) -> NDArray[Any]:
    """Add axes of length 1 after the ``n_spatial`` spatial axes.

    The result has 3 spatial axes, followed by the other axes of ``array``.
    """
    shape = array.shape
    singletons = (1,) * (3 - n_spatial)
    return array.reshape(*shape[:n_spatial], *singletons, *shape[n_spatial:])


def _quality_mask(
    fit_quality: NDArray[np.bool_],
    cbf: NDArray[np.floating[Any]],
    att_ms: NDArray[np.floating[Any]],
) -> NDArray[np.bool_]:
    """Return the fit voxels with 0 < CBF < 200 and 100 ms < ATT < 4000 ms."""
    return fit_quality & (cbf > 0) & (cbf < 200) & (att_ms > 100) & (att_ms < 4000)
