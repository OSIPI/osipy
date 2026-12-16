"""BIDS I/O for osipy.

This module provides functions for loading and exporting perfusion
data in BIDS-compliant format, including ASL-BIDS input support.

References
----------
BIDS Specification: https://bids-specification.readthedocs.io/
BIDS Derivatives: https://bids-specification.readthedocs.io/en/stable/derivatives/
ASL-BIDS: https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#arterial-spin-labeling-perfusion-data
"""

import csv
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import nibabel as nib
import numpy as np

from osipy._version import __version__
from osipy.common.dataset import PerfusionDataset
from osipy.common.exceptions import IOError as OsipyIOError
from osipy.common.io._sidecar import read_sidecar, sidecar_path_for
from osipy.common.io.metadata.mapper import MetadataMapper
from osipy.common.parameter_map import ParameterMap
from osipy.common.types import Modality

if TYPE_CHECKING:
    from nibabel.spatialimages import SpatialImage

logger = logging.getLogger(__name__)


def export_bids(
    parameter_maps: dict[str, ParameterMap],
    output_dir: str | Path,
    subject_id: str,
    session_id: str | None = None,
    metadata: dict | None = None,
) -> Path:
    """Export parameter maps in BIDS derivatives format.

    Parameters
    ----------
    parameter_maps : dict[str, ParameterMap]
        Parameter maps to export, keyed by parameter name.
    output_dir : str | Path
        BIDS derivatives root directory.
    subject_id : str
        Subject identifier (without 'sub-' prefix).
    session_id : str | None
        Session identifier (without 'ses-' prefix), optional.
    metadata : dict | None
        Additional metadata for sidecar JSON files.

    Returns
    -------
    Path
        Path to created subject directory.

    Raises
    ------
    IOError
        If parameter_maps is empty or subject_id is empty.

    Examples
    --------
    Here ``ktrans_map`` and ``ve_map`` are ``ParameterMap`` objects.

    >>> from osipy.common.io.bids import export_bids
    >>> results = {"Ktrans": ktrans_map, "ve": ve_map}
    >>> path = export_bids(results, "derivatives/osipy", "01")
    >>> print(path.as_posix())
    derivatives/osipy/sub-01/perf

    Notes
    -----
    Creates the following structure:
    ```
    derivatives/osipy/
    ├── dataset_description.json
    └── sub-XX/
        └── [ses-XX/]
            └── perf/
                ├── sub-XX_Ktrans.nii.gz
                ├── sub-XX_ve.nii.gz
                └── sub-XX_perf.json
    ```
    """
    if not parameter_maps:
        msg = "parameter_maps cannot be empty"
        raise OsipyIOError(msg)

    if not subject_id:
        msg = "subject_id cannot be empty"
        raise OsipyIOError(msg)

    output_dir = Path(output_dir)

    dataset_desc_path = output_dir / "dataset_description.json"
    if not dataset_desc_path.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
        dataset_description = {
            "Name": "osipy perfusion analysis",
            "BIDSVersion": "1.9.0",
            "DatasetType": "derivative",
            "GeneratedBy": [
                {
                    "Name": "osipy",
                    "Version": __version__,
                    "CodeURL": "https://github.com/OSIPI/osipy",
                }
            ],
        }
        with dataset_desc_path.open("w", encoding="utf-8") as f:
            json.dump(dataset_description, f, indent=2)

    perf_dir = _subject_dir(output_dir, subject_id, session_id) / "perf"
    perf_dir.mkdir(parents=True, exist_ok=True)
    prefix = _entity_prefix(subject_id, session_id, run=None)

    for param_name, param_map in parameter_maps.items():
        nifti_img = nib.Nifti1Image(
            param_map.values.astype(np.float32),
            param_map.affine,
        )

        # NIfTI intent_name only supports ASCII, so encode/decode to sanitize
        intent_name = f"{param_name} ({param_map.units})"
        intent_name_ascii = intent_name.encode("ascii", errors="replace").decode(
            "ascii"
        )
        nifti_img.header.set_intent(
            "none",
            name=intent_name_ascii[:16],  # NIfTI intent_name max 16 chars
        )

        filename = f"{prefix}_{param_name}.nii.gz"
        nifti_path = perf_dir / filename
        nib.save(nifti_img, nifti_path)

        logger.info(f"Exported {param_name} to {nifti_path}")

    sidecar = {
        "Description": "Perfusion parameter maps from osipy analysis",
        "GeneratedBy": {
            "Name": "osipy",
            "Version": __version__,
        },
        "Timestamp": datetime.now(UTC).isoformat(),
        "Parameters": {},
    }

    for param_name, param_map in parameter_maps.items():
        sidecar["Parameters"][param_name] = {
            "Units": param_map.units,
            "Model": param_map.model_name,
            "FittingMethod": param_map.fitting_method,
            "Reference": param_map.literature_reference,
            "ValidFraction": param_map.valid_fraction,
            "Statistics": param_map.statistics(),
        }

    if metadata:
        sidecar.update(metadata)

    sidecar_path = perf_dir / f"{prefix}_perf.json"
    with sidecar_path.open("w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2)

    logger.info(f"Exported {len(parameter_maps)} parameter maps to {perf_dir}")

    return perf_dir


def load_bids(
    bids_dir: str | Path,
    subject: str,
    modality: Modality = Modality.ASL,
    session: str | None = None,
    run: int | None = None,
    interactive: bool = True,
) -> PerfusionDataset:
    """Load perfusion data from a BIDS dataset.

    Parameters
    ----------
    bids_dir : str | Path
        Path to BIDS dataset root directory.
    subject : str
        Subject ID (without 'sub-' prefix).
    modality : Modality, default=Modality.ASL
        Perfusion modality to load.
    session : str | None
        Session ID (without 'ses-' prefix), optional.
    run : int | None
        Run number, optional.
    interactive : bool, default=True
        Whether to prompt for missing required parameters.

    Returns
    -------
    PerfusionDataset
        Loaded perfusion data with metadata.

    Raises
    ------
    FileNotFoundError
        If BIDS directory or required files not found.
    IOError
        If BIDS dataset structure is invalid.

    Examples
    --------
    This example needs a BIDS folder ``bids_dataset/`` that has the ASL
    series of subject ``01`` and its sidecar. The shape is that of the file.

    >>> from osipy.common.io.bids import load_bids
    >>> from osipy.common.types import Modality
    >>> dataset = load_bids("bids_dataset/", "01", Modality.ASL)
    >>> print(dataset.shape)
    (64, 64, 24, 80)

    """
    bids_dir = Path(bids_dir)

    if not bids_dir.exists():
        msg = f"BIDS directory not found: {bids_dir}"
        raise FileNotFoundError(msg)

    dataset_desc = bids_dir / "dataset_description.json"
    if not dataset_desc.exists():
        logger.warning("Missing dataset_description.json - may not be valid BIDS")

    subject_dir = _subject_dir(bids_dir, subject, session)
    if not subject_dir.exists():
        msg = f"Subject directory not found: {subject_dir}"
        raise FileNotFoundError(msg)

    data_dir = _data_dir(subject_dir, modality)
    if not data_dir.exists():
        msg = f"Data directory not found: {data_dir}"
        raise FileNotFoundError(msg)

    nifti_file, sidecar_file = _find_bids_files(
        data_dir, subject, session, modality, run
    )

    sidecar: dict[str, Any] = {}
    if sidecar_file and sidecar_file.exists():
        sidecar = read_sidecar(sidecar_file)
    else:
        logger.warning(f"No sidecar JSON found for {nifti_file}")

    # load_bids reads the NIfTI file itself and does not call load_nifti,
    # because its rules differ: it does not check the number of dimensions
    # or for non-finite values, it reads the TR as seconds with no unit
    # guess and no header fallback (see _time_points), and it always runs
    # the metadata mapper. Unifying the two loaders changes results.
    nifti_img = cast("SpatialImage", nib.load(nifti_file))
    data = np.asarray(nifti_img.dataobj, dtype=np.float64)
    affine = nifti_img.affine

    time_points = None
    if data.ndim == 4:
        time_points = _time_points(data.shape[3], sidecar)

    mapper = MetadataMapper(modality, interactive=interactive)
    acquisition_params = mapper.map_to_acquisition_params(bids_sidecar=sidecar)

    return PerfusionDataset(
        data=data,
        affine=affine,
        modality=modality,
        time_points=time_points,
        acquisition_params=acquisition_params,
        source_path=nifti_file,
        source_format="bids",
    )


def load_bids_with_m0(
    bids_dir: str | Path,
    subject: str,
    session: str | None = None,
    run: int | None = None,
    interactive: bool = True,
) -> tuple[PerfusionDataset, PerfusionDataset | None]:
    """Load ASL data with separate M0 calibration scan from BIDS.

    Parameters
    ----------
    bids_dir : str | Path
        Path to BIDS dataset root directory.
    subject : str
        Subject ID (without 'sub-' prefix).
    session : str | None
        Session ID (without 'ses-' prefix), optional.
    run : int | None
        Run number, optional.
    interactive : bool, default=True
        Whether to prompt for missing required parameters.

    Returns
    -------
    tuple[PerfusionDataset, PerfusionDataset | None]
        Tuple of (ASL data, M0 calibration data).
        M0 is None if not found.

    Examples
    --------
    This example needs a BIDS folder ``bids_dataset/`` that has the ASL
    series of subject ``01``. The M0 scan is optional.

    >>> from osipy.common.io import load_bids_with_m0
    >>> asl_data, m0_data = load_bids_with_m0("bids_dataset/", "01")
    >>> has_m0 = m0_data is not None

    Notes
    -----
    BIDS ASL M0 scans can be:

    - Separate file: `*_m0scan.nii.gz`
    - Included in ASL timeseries (indicated by M0Type in sidecar)
    """
    bids_dir = Path(bids_dir)

    asl_dataset = load_bids(bids_dir, subject, Modality.ASL, session, run, interactive)

    m0_dataset = None
    m0_file = _find_file(
        _asl_search_dirs(_subject_dir(bids_dir, subject, session)),
        subject,
        _entity_prefix(subject, session, run),
        "_m0scan.nii*",
    )

    if m0_file is not None:
        m0_img = cast("SpatialImage", nib.load(m0_file))
        m0_data = np.asarray(m0_img.dataobj, dtype=np.float64)

        # Handle 4D M0 data (e.g., multiple averages)
        # Average along 4th dimension to create 3D volume
        if m0_data.ndim == 4:
            logger.info(f"M0 scan is 4D with shape {m0_data.shape}, averaging")
            m0_data = m0_data.mean(axis=-1)

        m0_dataset = PerfusionDataset(
            data=m0_data,
            affine=m0_img.affine,
            modality=Modality.ASL,
            time_points=None,
            acquisition_params=asl_dataset.acquisition_params,
            source_path=m0_file,
            source_format="bids",
        )
        logger.info(f"Loaded M0 calibration scan: {m0_file}")
    else:
        logger.info("No separate M0 scan found")

    return asl_dataset, m0_dataset


def load_asl_context(
    bids_dir: str | Path,
    subject: str,
    session: str | None = None,
    run: int | None = None,
) -> list[str]:
    """Load ASL context (control/label order) from BIDS.

    Parameters
    ----------
    bids_dir : str | Path
        Path to BIDS dataset root directory.
    subject : str
        Subject ID (without 'sub-' prefix).
    session : str | None
        Session ID, optional.
    run : int | None
        Run number, optional.

    Returns
    -------
    list[str]
        List of volume types: 'control', 'label', 'm0scan', 'cbf', 'deltam'.

    Examples
    --------
    This example needs a BIDS folder ``bids_dataset/`` that has the file
    ``sub-01/perf/sub-01_aslcontext.tsv``.

    >>> from osipy.common.io import load_asl_context
    >>> context = load_asl_context("bids_dataset/", "01")
    >>> print(context[:4])
    ['control', 'label', 'control', 'label']

    Notes
    -----
    The aslcontext.tsv file is required by BIDS ASL and indicates
    the type of each volume in the ASL timeseries.
    """
    subject_dir = _subject_dir(Path(bids_dir), subject, session)
    context_file = _find_file(
        _asl_search_dirs(subject_dir),
        subject,
        _entity_prefix(subject, session, run),
        "_aslcontext.tsv",
    )
    if context_file is None:
        msg = f"ASL context file not found in {subject_dir / 'perf'}"
        raise FileNotFoundError(msg)

    return _parse_asl_context(context_file)


def _find_bids_files(
    data_dir: Path,
    subject: str,
    session: str | None,
    modality: Modality,
    run: int | None,
) -> tuple[Path, Path | None]:
    """Find the BIDS NIfTI file and its sidecar JSON (None if absent).

    ``data_dir`` is the data type directory (perf/, dwi/, func/).
    """
    suffix_map = {
        Modality.ASL: "_asl",
        Modality.IVIM: "_dwi",
        Modality.DCE: "_perf",
        Modality.DSC: "_perf",
    }
    suffix = suffix_map.get(modality, "_perf")

    nifti_file = _find_file(
        [data_dir], subject, _entity_prefix(subject, session, run), f"{suffix}.nii*"
    )
    if nifti_file is None:
        msg = f"No {modality.value} NIfTI files found in {data_dir}"
        raise FileNotFoundError(msg)

    sidecar_file = sidecar_path_for(nifti_file)
    return nifti_file, sidecar_file if sidecar_file.exists() else None


def _subject_dir(root: Path, subject: str, session: str | None) -> Path:
    """Return ``root/sub-<subject>[/ses-<session>]``."""
    subject_dir = root / f"sub-{subject}"
    if session:
        subject_dir = subject_dir / f"ses-{session}"
    return subject_dir


def _entity_prefix(subject: str, session: str | None, run: int | None) -> str:
    """Return the BIDS file name prefix ``sub-<subject>[_ses-<session>][_run-<NN>]``."""
    prefix = f"sub-{subject}"
    if session:
        prefix = f"{prefix}_ses-{session}"
    if run:
        prefix = f"{prefix}_run-{run:02d}"
    return prefix


def _data_dir(subject_dir: Path, modality: Modality) -> Path:
    """Return the directory that holds the data of a modality.

    ASL data is in ``perf/``, IVIM data in ``dwi/``, and DCE/DSC data in
    ``perf/`` or ``func/``. If that directory does not exist, the data is
    taken to be directly in the subject directory.
    """
    if modality == Modality.ASL:
        candidates = [subject_dir / "perf"]
    elif modality == Modality.IVIM:
        candidates = [subject_dir / "dwi"]
    else:
        candidates = [subject_dir / "perf", subject_dir / "func"]
    return next((d for d in candidates if d.exists()), subject_dir)


def _asl_search_dirs(subject_dir: Path) -> list[Path]:
    """Return the directories to search for ASL side files (M0, context)."""
    perf_dir = subject_dir / "perf"
    return [perf_dir, subject_dir] if perf_dir.exists() else [subject_dir]


def _find_file(
    search_dirs: list[Path], subject: str, prefix: str, suffix: str
) -> Path | None:
    """Find the first BIDS file that matches a prefix and a suffix.

    Each directory is searched in turn for ``<prefix>*<suffix>``. If there is
    no match, the search is done again with only the subject entity, which
    ignores the session and the run. A ``.nii.gz`` match is preferred.

    ``subject`` has no 'sub-' prefix, ``prefix`` comes from
    :func:`_entity_prefix`, and ``suffix`` is a glob suffix, for example
    ``"_m0scan.nii*"``.
    """
    for search_dir in search_dirs:
        matches = list(search_dir.glob(f"{prefix}*{suffix}"))
        if not matches:
            matches = list(search_dir.glob(f"sub-{subject}*{suffix}"))
        if matches:
            return next((f for f in matches if f.name.endswith(".nii.gz")), matches[0])
    return None


def _time_points(n_volumes: int, sidecar: dict[str, Any]) -> np.ndarray:
    """Build the time vector of a 4D BIDS file from the sidecar TR, in seconds."""
    tr = sidecar.get("RepetitionTimePreparation") or sidecar.get("RepetitionTime")
    if tr:
        # BIDS stores TR in seconds
        return np.arange(n_volumes) * float(tr)
    return np.arange(n_volumes, dtype=np.float64)


def _parse_asl_context(context_file: Path) -> list[str]:
    """Return the volume types listed in an aslcontext.tsv file."""
    context: list[str] = []

    with context_file.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            volume_type = row.get("volume_type", "").lower()
            context.append(volume_type)

    return context


def is_bids_dataset(path: str | Path) -> bool:
    """Check if a path is a valid BIDS dataset.

    Parameters
    ----------
    path : str | Path
        Path to check.

    Returns
    -------
    bool
        True if path appears to be a BIDS dataset.
    """
    path = Path(path)
    if not path.is_dir():
        return False

    return (path / "dataset_description.json").exists()
