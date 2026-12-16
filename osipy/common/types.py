"""Core type definitions for osipy.

This module defines enumerations and base dataclasses used across all
perfusion modality modules. Acquisition parameter names follow MRI
conventions and OSIPI lexicon definitions where applicable.

References
----------
.. [1] OSIPI CAPLEX, https://osipi.github.io/OSIPI_CAPLEX/
.. [2] OSIPI ASL Lexicon, https://osipi.github.io/ASL-Lexicon/
.. [3] Dickie BR et al. A community-endorsed open-source lexicon for contrast
   agent-based perfusion MRI: A consensus guidelines report from the ISMRM Open
   Science Initiative for Perfusion Imaging (OSIPI). MRM 2024;91(5):1761-1773.
   doi:10.1002/mrm.29840
.. [4] Suzuki Y et al. MRM 2024;91(5):1743-1760. doi:10.1002/mrm.29815
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from osipy.common.checks import is_finite_number
from osipy.common.exceptions import DataValidationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class Modality(Enum):
    """Perfusion imaging modality.

    Attributes
    ----------
    DCE : str
        Dynamic Contrast-Enhanced MRI.
    DSC : str
        Dynamic Susceptibility Contrast MRI.
    ASL : str
        Arterial Spin Labeling.
    IVIM : str
        Intravoxel Incoherent Motion.
    """

    DCE = "dce"
    DSC = "dsc"
    ASL = "asl"
    IVIM = "ivim"


class LabelingType(Enum):
    """ASL labeling scheme type.

    Attributes
    ----------
    PCASL : str
        Pseudo-continuous Arterial Spin Labeling.
    PASL : str
        Pulsed Arterial Spin Labeling (no specific labeling variant).
    CASL : str
        Continuous Arterial Spin Labeling.
    PASL_FAIR : str
        Pulsed ASL with Flow-sensitive Alternating Inversion Recovery.
    PASL_EPISTAR : str
        Pulsed ASL with Echo Planar Imaging and Signal Targeting with
        Alternating Radiofrequency.
    PASL_PICORE : str
        Pulsed ASL with Proximal Inversion with Control for Off-Resonance Effects.
    VSASL : str
        Velocity-Selective Arterial Spin Labeling.

    References
    ----------
    Alsop DC et al. (2015). Recommended implementation of arterial
    spin-labeled perfusion MRI for clinical applications: A consensus of
    the ISMRM Perfusion Study Group and the European Consortium for ASL
    in Dementia. Magn Reson Med 73(1):102-116. doi:10.1002/mrm.25197
    """

    PCASL = "pcasl"
    PASL = "pasl"
    CASL = "casl"
    PASL_FAIR = "pasl_fair"
    PASL_EPISTAR = "pasl_epistar"
    PASL_PICORE = "pasl_picore"
    VSASL = "vsasl"


class AIFType(Enum):
    """Arterial Input Function type.

    Attributes
    ----------
    MEASURED : str
        AIF extracted from image data.
    POPULATION : str
        Published population-based AIF model.
    AUTOMATIC : str
        Automatically detected from image data.
    """

    MEASURED = "measured"
    POPULATION = "population"
    AUTOMATIC = "automatic"


@dataclass
class AcquisitionParams:
    """Base acquisition parameters common to all modalities.

    Attributes
    ----------
    tr : float | None
        Repetition time in milliseconds.
    te : float | None
        Echo time in milliseconds.
    flip_angle : float | None
        Flip angle in degrees.
    field_strength : float | None
        Magnetic field strength in Tesla.
    """

    tr: float | None = None
    te: float | None = None
    flip_angle: float | None = None
    field_strength: float | None = None


@dataclass
class DCEAcquisitionParams(AcquisitionParams):
    """DCE-MRI specific acquisition parameters.

    Attributes
    ----------
    flip_angles : list[float]
        Flip angles for variable flip angle T1 mapping in degrees.
    baseline_frames : int
        Number of pre-contrast frames for baseline calculation.
    temporal_resolution : float
        Time between dynamic acquisitions in seconds.
    relaxivity : float
        Contrast agent relaxivity in mM⁻¹s⁻¹. Default is 4.5, matching
        Gd-DTPA r1 in water at 3T (Sasaki et al.,
        Magn Reson Med Sci 2005;4(3):145-149, PMID 16462135: 4.50 in
        distilled water at 24.5 degrees C).
        In vivo (plasma) r1 at 3T is lower (Pintaske et al.,
        Invest Radiol 2006;41:213, PMID 16481903, direction only, no
        absolute value in abstract; Rohrer et al., Invest Radiol
        2005;40:715, PMID 16230904). For agent-specific accuracy on
        in-vivo DCE, override with a plasma- and agent-specific value.
    t1_assumed : float | None
        Assumed pre-contrast T1 value in milliseconds when T1 mapping
        data is unavailable. If None, a measured T1 map is required for
        signal-to-concentration conversion. Typical values at 3T
        (Wansapura et al., JMRI 1999;9(4):531-538, PMID 10232510 for brain;
        Lu et al., MRM 2004;52(3):679-682, PMID 15334591 for blood):

        - Brain white matter: ~832 ms
        - Brain gray matter: ~1331 ms
        - Blood: ~1664 ms arterial (Hct 0.42); ISMRM ASL consensus
          1650 ms (Alsop et al., MRM 2015;73(1):102-116, PMC4190138)

    References
    ----------
    Tofts PS (1997). Modeling tracer kinetics in dynamic Gd-DTPA MR imaging.
    JMRI 7(1):91-101. doi:10.1002/jmri.1880070113
    Dickie BR et al. MRM 2024;91(5):1761. doi:10.1002/mrm.29840 (CAPLEX).
    """

    flip_angles: list[float] = field(default_factory=list)
    baseline_frames: int = 5
    temporal_resolution: float = 1.0
    relaxivity: float = 4.5
    t1_assumed: float | None = None

    def __post_init__(self) -> None:
        """Normalize flip_angles into a validated list[float]."""
        self.flip_angles = self._normalize_flip_angles(self.flip_angles)

    @staticmethod
    def _normalize_flip_angles(
        value: "Sequence[float] | NDArray[np.floating[Any]] | None",
    ) -> list[float]:
        """Convert flip_angles input to a validated list[float].

        Raises ``DataValidationError`` if ``value`` is None, a scalar, not
        convertible to floats, not 1-D, or holds a NaN or infinite value.
        """
        if value is None:
            msg = "flip_angles cannot be None"
            raise DataValidationError(msg)

        if isinstance(value, (int, float)):
            msg = (
                f"flip_angles must be a sequence of floats, got a single "
                f"scalar value: {value!r}"
            )
            raise DataValidationError(msg)

        try:
            arr = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            msg = f"flip_angles must be convertible to a list of floats: {exc}"
            raise DataValidationError(msg) from exc

        if arr.ndim != 1:
            msg = f"flip_angles must be a 1D sequence, got shape {arr.shape}"
            raise DataValidationError(msg)

        if arr.size > 0 and not np.all(np.isfinite(arr)):
            msg = "flip_angles contains NaN or infinite values"
            raise DataValidationError(msg)

        result: list[float] = arr.tolist()
        return result


@dataclass
class DSCAcquisitionParams(AcquisitionParams):
    """DSC-MRI specific acquisition parameters.

    Attributes
    ----------
    baseline_frames : int
        Number of pre-bolus frames for baseline calculation.

    Notes
    -----
    The `te` parameter from the base class is required for ΔR2* calculation.

    References
    ----------
    Ostergaard L, Weisskoff RM, Chesler DA, Gyldensted C, Rosen BR. (1996).
    High resolution measurement of cerebral blood flow using intravascular
    tracer bolus passages. Part I: Mathematical approach and statistical
    analysis. Magn Reson Med 36(5):715-725. doi:10.1002/mrm.1910360510
    """

    baseline_frames: int = 10


#: Valid values of ``ASLAcquisitionParams.label_control_order``.
LABEL_CONTROL_ORDERS = ("label_first", "control_first")


def _duration_or_sequence(name: str, value: object) -> float | tuple[float, ...]:
    """Return a duration, or a tuple of durations for a 1-D sequence.

    Raises ``DataValidationError`` if the value is not a number or a
    non-empty 1-D sequence of numbers that are finite and not below 0.
    """
    if isinstance(value, (list, tuple, np.ndarray)) and np.ndim(value) != 0:
        values = list(value)
        if not values:
            msg = f"{name} must be one number or a sequence with one or more numbers"
            raise DataValidationError(msg)
        return tuple(_finite_duration(name, item, allow_zero=True) for item in values)
    return _finite_duration(name, value, allow_zero=True)


def _finite_duration(name: str, value: object, *, allow_zero: bool = False) -> float:
    """Return ``value`` as a float if it is a finite real number above 0.

    A numpy scalar and a 0-d array are accepted. ``None``, a string, a
    boolean and a sequence are rejected, with ``DataValidationError``.
    ``name`` is the field name for the error message.

    If ``allow_zero`` is True, 0 is accepted. BIDS sidecars hold 0 in
    ``PostLabelingDelay`` for M0 volumes and in ``LabelingDuration`` for
    pulsed labeling.
    """
    number = (
        value.item() if isinstance(value, np.ndarray) and value.ndim == 0 else value
    )
    if not is_finite_number(number) or (number < 0 if allow_zero else number <= 0):
        limit = "0 or above" if allow_zero else "above 0"
        msg = f"{name} must be a finite number {limit}, got {value!r}"
        raise DataValidationError(msg)
    return float(number)


@dataclass
class ASLAcquisitionParams(AcquisitionParams):
    """ASL specific acquisition parameters.

    The data loaders fill this class from the metadata of the data. The ASL
    pipeline and the ASL quantification methods read the acquisition values
    from it.

    Attributes
    ----------
    labeling_type : LabelingType
        ASL labeling scheme. A string with the enum value (for example
        ``"pcasl"``) is converted.
    pld : float | tuple[float, ...]
        Post-labeling delay(s) in milliseconds, finite and above 0. One
        value for single-PLD data. For multi-PLD data, a sequence with one
        value for each difference image (each label/control pair), stored
        as a tuple of floats. For pulsed labeling, the single-PLD
        quantification uses this value as the inversion time (TI).
    labeling_duration : float | tuple[float, ...]
        Labeling duration in milliseconds (pCASL and CASL), finite and not
        below 0. One value, or a sequence with one value for each volume,
        stored as a tuple of floats. A BIDS sidecar holds a sequence when
        the volumes have different durations, with 0 for each M0 volume.
        The quantification methods read ``effective_labeling_duration``.
    background_suppression : bool
        Whether background suppression was applied. Metadata only: no
        osipy computation reads this value.
    bs_efficiency : float
        Background suppression efficiency factor (0 to 1). Metadata only:
        no osipy computation reads this value.
    m0_scale : float | None
        M0 calibration scaling value. Metadata only: no osipy computation
        reads this value.
    bolus_duration : float | None
        Bolus duration (TI1 for QUIPSS II) in milliseconds, for pulsed
        labeling, finite and above 0. If None, the pulsed single-PLD
        equation uses 700 ms.
    label_control_order : str
        Order of the volumes in interleaved data: ``"label_first"`` or
        ``"control_first"``.

    Raises
    ------
    DataValidationError
        If ``labeling_type`` or ``label_control_order`` is not a valid
        value, if ``pld`` or ``labeling_duration`` is not a number or a
        non-empty 1-D sequence of numbers, if one of them holds a value that
        is not finite or is below 0, or if ``bolus_duration`` is not finite
        or not above 0.

    References
    ----------
    Alsop DC et al. (2015). Recommended implementation of arterial
    spin-labeled perfusion MRI for clinical applications: A consensus of
    the ISMRM Perfusion Study Group and the European Consortium for ASL
    in Dementia. Magn Reson Med 73(1):102-116. doi:10.1002/mrm.25197
    """

    labeling_type: LabelingType = LabelingType.PCASL
    pld: "float | Sequence[float]" = 1800.0
    labeling_duration: "float | Sequence[float]" = 1800.0
    background_suppression: bool = False
    bs_efficiency: float = 1.0
    m0_scale: float | None = None
    bolus_duration: float | None = None
    label_control_order: str = "label_first"

    def __post_init__(self) -> None:
        """Validate the fields and normalize their types."""
        # A caller can pass the enum value as a string.
        labeling: object = self.labeling_type
        if not isinstance(labeling, LabelingType):
            try:
                self.labeling_type = LabelingType(labeling)
            except ValueError:
                valid = ", ".join(member.value for member in LabelingType)
                msg = f"Unknown labeling_type '{labeling}'. Valid: {valid}"
                raise DataValidationError(msg) from None

        # A sequence of PLDs has one value for each difference image. A
        # sequence of labeling durations has one value for each volume.
        self.pld = _duration_or_sequence("pld", self.pld)
        self.labeling_duration = _duration_or_sequence(
            "labeling_duration", self.labeling_duration
        )
        if self.bolus_duration is not None:
            self.bolus_duration = _finite_duration(
                "bolus_duration", self.bolus_duration
            )

        if self.label_control_order not in LABEL_CONTROL_ORDERS:
            valid = ", ".join(LABEL_CONTROL_ORDERS)
            msg = (
                f"Unknown label_control_order '{self.label_control_order}'. "
                f"Valid: {valid}"
            )
            raise DataValidationError(msg)

    @property
    def is_multi_pld(self) -> bool:
        """True if ``pld`` holds a sequence of delays."""
        return isinstance(self.pld, tuple)

    @property
    def plds(self) -> tuple[float, ...]:
        """Return the delays of ``pld`` in ms as a tuple.

        A single delay gives a tuple with one value.
        """
        pld: Any = self.pld
        return pld if isinstance(pld, tuple) else (float(pld),)

    @property
    def single_pld(self) -> float:
        """Return the one delay of ``pld`` in ms.

        Raises
        ------
        DataValidationError
            If ``pld`` holds a sequence of delays.
        """
        pld: Any = self.pld
        if isinstance(pld, tuple):
            msg = f"The acquisition has a sequence of {len(pld)} PLDs, not one PLD"
            raise DataValidationError(msg)
        return float(pld)

    @property
    def effective_labeling_duration(self) -> float:
        """Return the one labeling duration of the labeled volumes, in ms.

        For a sequence, the values of 0 (M0 volumes) are ignored and the
        other values must be equal.

        Raises
        ------
        DataValidationError
            If the sequence holds more than one value above 0. The
            quantification methods need one labeling duration.
        """
        duration: Any = self.labeling_duration
        if not isinstance(duration, tuple):
            return float(duration)
        distinct = sorted({value for value in duration if value > 0})
        if len(distinct) > 1:
            msg = (
                "The quantification methods need one labeling duration, but "
                f"labeling_duration holds {len(distinct)} different values "
                f"above 0: {distinct}"
            )
            raise DataValidationError(msg)
        return distinct[0] if distinct else 0.0


def _get_default_ivim_b_values() -> list[int]:
    """Get default IVIM b-values from the canonical defaults module.

    Uses a lazy import to avoid circular dependency (defaults.py imports Modality).
    """
    from osipy.common.io.metadata.defaults import DEFAULT_IVIM_PARAMS

    return list(DEFAULT_IVIM_PARAMS["b_values"])


@dataclass
class IVIMAcquisitionParams(AcquisitionParams):
    """IVIM specific acquisition parameters.

    Attributes
    ----------
    b_values : NDArray[np.floating]
        Array of b-values in s/mm².

    References
    ----------
    Le Bihan D, Breton E, Lallemand D, Aubin ML, Vignaud J, Laval-Jeantet M
    (1988). Separation of diffusion and perfusion in intravoxel incoherent
    motion MR imaging. Radiology 168(2):497-505.
    doi:10.1148/radiology.168.2.3393671
    """

    b_values: "NDArray[np.floating[Any]]" = field(
        default_factory=lambda: np.array(_get_default_ivim_b_values())
    )


AnyAcquisitionParams = (
    AcquisitionParams
    | DCEAcquisitionParams
    | DSCAcquisitionParams
    | ASLAcquisitionParams
    | IVIMAcquisitionParams
)
