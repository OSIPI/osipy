"""Pipeline runner for YAML-configured execution.

Orchestrates data loading, pipeline execution, and result saving
based on validated YAML configuration.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from osipy.common.exceptions import DataValidationError, FittingError

if TYPE_CHECKING:
    from nibabel.spatialimages import SpatialImage
    from numpy.typing import NDArray

    from osipy.cli.config import DCEPipelineYAML, PipelineConfig
    from osipy.common.config import MethodConfig
    from osipy.common.types import Modality
    from osipy.pipeline.dce_pipeline import DCEPipelineConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_pipeline(
    config: PipelineConfig,
    data_path: str | Path,
    output_dir: str | Path | None = None,
) -> None:
    """Run a modality pipeline from YAML configuration.

    Parameters
    ----------
    config : PipelineConfig
        Validated pipeline configuration.
    data_path : str or Path
        Path to input data (NIfTI file or directory).
    output_dir : str or Path or None
        Output directory. If None, defaults to ``{data_path}/osipy_output``
        when *data_path* is a directory, or ``{data_path_parent}/osipy_output``
        when *data_path* is a file.
    """
    data_path = Path(data_path)
    if not data_path.exists():
        msg = f"Data path not found: {data_path}"
        raise FileNotFoundError(msg)

    if output_dir is not None:
        out = Path(output_dir)
    elif data_path.is_dir():
        out = data_path / "osipy_output"
    else:
        out = data_path.parent / "osipy_output"
    out.mkdir(parents=True, exist_ok=True)

    if config.backend.force_cpu:
        from osipy.common.backend import GPUConfig, set_backend

        set_backend(GPUConfig(force_cpu=True))
        logger.info("Forced CPU execution")

    from osipy.cli.config import _MODALITY_PIPELINE_MODELS

    logger.info("Running %s pipeline...", config.modality.upper())
    t_start = time.perf_counter()
    _MODALITY_PIPELINE_MODELS[config.modality].run(config, data_path, out)
    elapsed = time.perf_counter() - t_start

    _save_metadata(config, data_path, out, elapsed_seconds=elapsed)
    logger.info("Results saved to %s", out)
    logger.info("Total pipeline time: %.1f s", elapsed)


# ---------------------------------------------------------------------------
# Path / mask helpers
# ---------------------------------------------------------------------------


def _data_base_dir(data_path: Path) -> Path:
    """Return the directory for the relative paths of the ``data`` block.

    It is ``data_path`` when that is a directory (BIDS or DICOM input),
    and the directory of the file when ``data_path`` is a file.
    """
    return data_path if data_path.is_dir() else data_path.parent


def _resolve_path(relative: str, base_dir: Path) -> Path:
    """Resolve a data file path relative to *base_dir*."""
    p = Path(relative)
    if p.is_absolute():
        return p
    return base_dir / p


def _load_mask(mask_path: str | None, base_dir: Path) -> NDArray[np.bool_] | None:
    """Load mask file if specified."""
    if mask_path is None:
        return None
    import nibabel as nib

    path = _resolve_path(mask_path, base_dir)
    if not path.exists():
        logger.warning("Mask file not found: %s", path)
        return None
    img = cast("SpatialImage", nib.load(path))
    return np.asarray(img.dataobj, dtype=bool)


def _load_aif(
    aif_file: str | None, aif_config: MethodConfig, base_dir: Path
) -> NDArray[np.floating[Any]] | None:
    """Load the AIF of ``data.aif_file`` for an AIF source that needs it.

    A ``.npy`` file is read with ``numpy.load``, each other file as text
    with ``numpy.loadtxt``. ``base_dir`` is the directory for a relative
    path. Returns the AIF concentration values in mM, one for each time
    point, or None when no file is given.

    Raises ``DataValidationError`` if the file is given with a source that
    does not take a provided AIF, if the file does not exist, or if the
    content is not a 1-D array of finite numbers.
    """
    if aif_file is None:
        return None
    from osipy.common.aif import AIF_SOURCES

    if not AIF_SOURCES.component_class(aif_config).needs_provided_aif:
        msg = (
            "data.aif_file is set, but the AIF source is "
            f"'{aif_config.method}'. "
            "Set pipeline.aif.method to 'provided' or remove data.aif_file."
        )
        raise DataValidationError(msg)
    path = _resolve_path(aif_file, base_dir)
    if not path.exists():
        msg = f"AIF file not found: {path}"
        raise DataValidationError(msg)
    try:
        if path.suffix == ".npy":
            values = np.load(path, allow_pickle=False)
        else:
            values = np.loadtxt(path)
    except ValueError as exc:
        msg = f"Cannot read AIF file {path}: {exc}"
        raise DataValidationError(msg) from exc
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        msg = (
            f"AIF file {path} must hold a 1-D array of finite numbers, "
            f"got shape {values.shape}"
        )
        raise DataValidationError(msg)
    return values


def _load_nifti_array(
    file_path: str, base_dir: Path
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]] | None:
    """Load a NIfTI file as (data, affine), returning None when absent."""
    import nibabel as nib

    path = _resolve_path(file_path, base_dir)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return None
    img = cast("SpatialImage", nib.load(path))
    return np.asarray(img.dataobj, dtype=np.float64), np.asarray(
        img.affine, dtype=np.float64
    )


def _load_data(config: PipelineConfig, data_path: Path, modality: Modality) -> Any:
    """Load data using the appropriate loader for *data_path*.

    Dispatches directly to :func:`load_nifti`, :func:`load_bids`, or the
    new :func:`discover_dicom` + :func:`load_dicom_series` stack. Picks
    the best-matching series when discovery returns more than one
    candidate (prefers the first ``dynamic`` or ``dynamic_frame`` group).
    ``config`` provides ``data.format``, ``data.subject`` and
    ``data.session``.

    Raises ``DataValidationError`` if the format is BIDS and
    ``data.subject`` is not set, if the format is not known, or if a DICOM
    directory has no series.
    """
    fmt = config.data.format
    if fmt == "auto":
        fmt = _detect_format(data_path)

    if fmt == "nifti":
        from osipy.common.io.nifti import load_nifti

        return load_nifti(data_path, modality=modality)

    if fmt == "bids":
        from osipy.common.io.bids import load_bids

        if config.data.subject is None:
            msg = "subject is required for BIDS format"
            raise DataValidationError(msg)
        return load_bids(
            data_path,
            subject=config.data.subject,
            session=config.data.session,
            modality=modality,
            interactive=False,
        )

    if fmt == "dicom":
        from osipy.common.io.discovery import discover_dicom, load_dicom_series

        series_list = discover_dicom(data_path)
        chosen = _select_dataset_series(series_list)
        return load_dicom_series(chosen, modality=modality)

    msg = f"Unknown data format: {fmt}"
    raise DataValidationError(msg)


def _detect_format(path: Path) -> str:
    """Detect whether *path* points at NIfTI, DICOM, or BIDS data."""
    if path.is_file():
        if path.name.endswith((".nii", ".nii.gz")):
            return "nifti"
        return "dicom"
    if (path / "dataset_description.json").exists():
        return "bids"
    if any(p.name.endswith((".nii", ".nii.gz")) for p in path.iterdir() if p.is_file()):
        return "nifti"
    return "dicom"


def _largest_dynamic_frame_group(series_list: list[Any]) -> list[Any] | None:
    """Return the largest ``dynamic_frame`` group, or None when there is none.

    A group holds the series with one ``group_key``: one 3D series for each
    time point.
    """
    from collections import defaultdict

    groups: dict[str, list[Any]] = defaultdict(list)
    for s in series_list:
        if s.role_hint == "dynamic_frame" and s.group_key:
            groups[s.group_key].append(s)
    if not groups:
        return None
    return max(groups.values(), key=len)


def _select_dataset_series(series_list: list[Any]) -> Any:
    """Pick the series (or group) to load from a discovery result.

    Preference order:

    * largest ``dynamic_frame`` group (stacked as 4D multi-series)
    * first ``dynamic`` series
    * first ``t1_look_locker`` series
    * single imaged series if nothing better matches

    This rule is for the generic loader. ``_discover_dce_dicom`` has its
    own rule for the dynamic series of DCE data with VFA data: it prefers
    a ``dynamic`` series to a ``dynamic_frame`` group.
    """
    if not series_list:
        msg = "discover_dicom returned no series"
        raise DataValidationError(msg)

    frames = _largest_dynamic_frame_group(series_list)
    if frames is not None:
        return frames

    for s in series_list:
        if s.role_hint == "dynamic":
            return s

    for s in series_list:
        if s.role_hint == "t1_look_locker":
            return s

    imaged = [s for s in series_list if s.role_hint != "unknown"]
    if imaged:
        return imaged[0]
    return series_list[0]


# ---------------------------------------------------------------------------
# Output statistics
# ---------------------------------------------------------------------------


def _log_parameter_stats(
    parameter_maps: dict[str, Any],
    quality_mask: NDArray[np.bool_] | None,
    elapsed: float,
) -> None:
    """Log summary statistics for computed parameter maps.

    ``elapsed`` is the time of the fitting/computation step in seconds.
    """
    from osipy.common.parameter_map import ParameterMap

    if quality_mask is not None:
        total = int(quality_mask.size)
        valid = int(np.sum(quality_mask))
        logger.info(
            "Quality: %d / %d voxels valid (%.1f%%)",
            valid,
            total,
            100.0 * valid / max(total, 1),
        )

    logger.info("Parameter statistics (valid voxels only):")
    for _name, pmap in parameter_maps.items():
        if not isinstance(pmap, ParameterMap):
            continue
        stats = pmap.statistics()
        logger.info(
            "  %-10s  mean=%.4g  std=%.4g  min=%.4g  max=%.4g  median=%.4g  [%s]",
            pmap.name,
            stats["mean"],
            stats["std"],
            stats["min"],
            stats["max"],
            stats["median"],
            pmap.units,
        )

    logger.info("Computation time: %.2f s", elapsed)


# ---------------------------------------------------------------------------
# Per-modality handlers
# ---------------------------------------------------------------------------


def _discover_dce_dicom(data_path: Path) -> tuple[list[Any], Any] | None:
    """Discover VFA + dynamic series for DCE pipelines.

    Runs :func:`discover_dicom`, then extracts:

    * the list of VFA single-flip series (role ``vfa``), sorted by FA;
    * the dynamic dataset: either a single ``dynamic`` series (all
      timepoints in one ``SeriesInstanceUID``) or a ``dynamic_frame``
      cluster (one 3D series per timepoint, accumulated into a list).

    Returns ``None`` when the discovery result does not contain both a
    VFA group and a dynamic series, so the caller can fall through to
    the generic loader (which handles NIfTI / single-series DICOM).
    """
    from osipy.common.io.discovery import discover_dicom

    if not data_path.is_dir():
        return None

    series_list = discover_dicom(data_path)
    if not series_list:
        return None

    # The dynamic series of DCE data with VFA data: the first ``dynamic``
    # series, else the largest ``dynamic_frame`` group. This is the opposite
    # of the rule of ``_select_dataset_series`` for the generic loader.
    dce_series: Any | None = None
    for s in series_list:
        if s.role_hint == "dynamic":
            dce_series = s
            break
    if dce_series is None:
        dce_series = _largest_dynamic_frame_group(series_list)
    if dce_series is None:
        return None

    # Discovery already restricts ``role_hint == "vfa"`` to coherent
    # same-shape clusters with distinct flip angles, so no further
    # filtering is needed here.
    vfa = sorted(
        (s for s in series_list if s.role_hint == "vfa"),
        key=lambda s: s.flip_angle if s.flip_angle is not None else 0.0,
    )

    if not vfa:
        return None

    vfa_desc = ", ".join(f"{s.flip_angle:.0f}°" for s in vfa)
    if isinstance(dce_series, list):
        dyn_label = f"{len(dce_series)} frames @ {dce_series[0].description!r}"
    else:
        dyn_label = (
            f"{dce_series.n_temporal_positions} TPIs @ {dce_series.description!r}"
        )
    logger.info("DCE discovery: VFA (%s) + dynamic (%s)", vfa_desc, dyn_label)
    return vfa, dce_series


def _report_and_save(
    parameter_maps: dict[str, Any],
    quality_mask: NDArray[np.bool_] | None,
    elapsed: float,
    output_dir: Path,
    affine: NDArray[np.floating[Any]] | None,
    *,
    require_valid: bool = True,
) -> None:
    """Log the statistics of the parameter maps, then save the maps.

    Raises ``FittingError`` and saves nothing if no voxel is valid. With
    ``require_valid=False``, the function saves the maps in that case.
    """
    _log_parameter_stats(parameter_maps, quality_mask, elapsed)
    if require_valid and quality_mask is not None and not np.any(quality_mask):
        msg = (
            "No voxel has a valid result, thus no map is saved. "
            "Check the acquisition settings and the mask."
        )
        raise FittingError(msg)
    logger.info("Saving results...")
    _save_results(parameter_maps, quality_mask, output_dir, affine)


def _fit_dce_and_save(
    pipeline_cfg: DCEPipelineConfig,
    output_dir: Path,
    affine: NDArray[np.floating[Any]] | None,
    **run_kwargs: Any,
) -> None:
    """Run the DCE pipeline, then log the statistics and save the maps.

    ``run_kwargs`` are the arguments of ``DCEPipeline.run``.
    """
    from osipy.pipeline.dce_pipeline import DCEPipeline

    pipeline = DCEPipeline(pipeline_cfg)
    t_fit = time.perf_counter()
    result = pipeline.run(**run_kwargs)
    elapsed_fit = time.perf_counter() - t_fit
    _report_and_save(
        result.parameter_maps,
        result.fit_result.quality_mask,
        elapsed_fit,
        output_dir,
        affine,
    )


def _run_dce(config: PipelineConfig, data_path: Path, output_dir: Path) -> None:
    from osipy.cli.config import DCEPipelineYAML
    from osipy.common.types import DCEAcquisitionParams, Modality

    mc = DCEPipelineYAML(**config.pipeline)
    base_dir = _data_base_dir(data_path)

    # Try VFA-aware DCE discovery first. Falls through for NIfTI inputs or
    # DICOM directories with no VFA companion.
    discovered = _discover_dce_dicom(data_path)

    if discovered is not None:
        _run_dce_from_dicom(config, mc, discovered, data_path, output_dir)
        return

    # Fall back to generic loader for NIfTI / BIDS / simple DICOM
    dataset = _load_data(config, data_path, Modality.DCE)
    affine = dataset.affine
    mask = _load_mask(config.data.mask, base_dir)

    t1_map = None
    if config.data.t1_map is not None:
        loaded = _load_nifti_array(config.data.t1_map, base_dir)
        if loaded is not None:
            from osipy.common.parameter_map import ParameterMap

            t1_data, _ = loaded
            t1_map = ParameterMap(
                name="T1",
                symbol="T1",
                units="ms",
                values=t1_data,
                affine=affine,
            )

    acq = mc.acquisition
    has_t1 = t1_map is not None or acq.t1_assumed is not None
    if config.data.content == "signal" and not has_t1:
        msg = (
            "The DCE pipeline converts signal to concentration and needs a T1 "
            "value. Set 'data.t1_map' or 'pipeline.acquisition.t1_assumed'. "
            "If the file holds concentration, set 'data.content: concentration'."
        )
        raise DataValidationError(msg)
    if config.data.content == "concentration" and has_t1:
        msg = (
            "'data.content' is 'concentration', thus the run does no conversion. "
            "Remove 'data.t1_map' and 'pipeline.acquisition.t1_assumed'."
        )
        raise DataValidationError(msg)

    # Build acquisition params.
    # Prefer DICOM-detected TR / flip angle over config values; the config
    # values act as fallbacks for when metadata is missing.
    detected = dataset.acquisition_params  # from DICOM / NIfTI headers
    detected_tr = getattr(detected, "tr", None) if detected else None
    tr_value = detected_tr if detected_tr is not None else acq.tr

    # For the dynamic flip angle, check DICOM metadata first.  The
    # config flip_angles list is intended for VFA T1 mapping, so we
    # should NOT use it as the dynamic FA.  Only fall back to
    # config flip_angles when nothing was detected.
    detected_fa = getattr(detected, "flip_angle", None) if detected else None
    flip_angles_value = (
        [detected_fa] if detected_fa is not None else (acq.flip_angles or [])
    )

    if detected_tr is not None and detected_tr != acq.tr:
        logger.info(
            "Using DICOM-detected TR=%.2f ms (config had %.2f ms)",
            detected_tr,
            acq.tr if acq.tr is not None else 0,
        )
    if detected_fa is not None:
        logger.info("Using DICOM-detected flip angle=%.1f°", detected_fa)

    acq_params = DCEAcquisitionParams(
        tr=tr_value,
        flip_angles=flip_angles_value,
        baseline_frames=acq.baseline_frames,
        relaxivity=acq.relaxivity,
        t1_assumed=acq.t1_assumed,
    )

    pipeline_cfg = mc.to_pipeline_config(acq_params)

    time_array = dataset.time_points
    if time_array is None:
        tr_sec = (acq.tr / 1000.0) if acq.tr is not None else 1.0
        time_array = np.arange(dataset.data.shape[-1]) * tr_sec

    _fit_dce_and_save(
        pipeline_cfg,
        output_dir,
        affine,
        dce_data=dataset,
        time=time_array,
        t1_map=t1_map,
        aif=_load_aif(config.data.aif_file, mc.aif, base_dir),
        mask=mask,
    )


def _run_dce_from_dicom(
    config: PipelineConfig,
    mc: DCEPipelineYAML,
    discovered: tuple[list[Any], Any],
    data_path: Path,
    output_dir: Path,
) -> None:
    """Run DCE pipeline from discovered DICOM VFA + perfusion series.

    ``discovered`` is ``(vfa_series_sorted_by_flip_angle, dce_series)``
    where ``dce_series`` is either a single :class:`SeriesInfo` whose
    ``SeriesInstanceUID`` already contains every timepoint, or a list
    of per-timepoint :class:`SeriesInfo` objects (one 3D series per
    dynamic frame), which ``load_dicom_series`` stacks into 4D. The
    function loads both, then delegates fitting to :class:`DCEPipeline`
    so that the DICOM entry shares one code path with the NIfTI/YAML
    entry.
    """
    from osipy.common.io.discovery import load_dicom_series
    from osipy.common.types import DCEAcquisitionParams, Modality
    from osipy.dce import T1_METHODS

    vfa_series, dce_series = discovered
    acq = mc.acquisition

    # ---- Step 1: Load VFA stack ----
    logger.info("[Step 1] Loading VFA data (%d flip angles)...", len(vfa_series))
    vfa_dataset = load_dicom_series(vfa_series, modality=Modality.DCE)
    vfa_flip_angles = vfa_dataset.acquisition_params.flip_angles  # ty: ignore[missing-attribute]
    vfa_tr = vfa_dataset.acquisition_params.tr
    if vfa_tr is None:
        msg = "VFA series has no RepetitionTime in its acquisition params"
        raise DataValidationError(msg)
    logger.info(
        "  VFA shape: %s, flip angles: %s, TR: %.1f ms",
        vfa_dataset.data.shape,
        vfa_flip_angles,
        vfa_tr,
    )

    # ---- Step 2: Load perfusion data ----
    logger.info("[Step 2] Loading perfusion data...")
    dce_dataset = load_dicom_series(dce_series, modality=Modality.DCE)
    time_seconds = dce_dataset.time_points
    if time_seconds is None:
        msg = "DCE series has no time points"
        raise DataValidationError(msg)
    dce_acq = dce_dataset.acquisition_params
    temporal_resolution = (
        float(np.mean(np.diff(time_seconds))) if len(time_seconds) >= 2 else 1.0
    )
    logger.info(
        "  DCE shape: %s, time: %.1f-%.1f s (dt=%.2f s)",
        dce_dataset.data.shape,
        time_seconds[0],
        time_seconds[-1],
        temporal_resolution,
    )

    affine = dce_dataset.affine
    mask = _load_mask(config.data.mask, _data_base_dir(data_path))

    # ---- Build pipeline config and run ----
    dce_acq_params = DCEAcquisitionParams(
        tr=dce_acq.tr,
        te=dce_acq.te,
        flip_angles=[dce_acq.flip_angle] if dce_acq.flip_angle is not None else [],
        temporal_resolution=temporal_resolution,
        relaxivity=acq.relaxivity,
        field_strength=dce_acq.field_strength
        if dce_acq.field_strength is not None
        else 1.5,
        baseline_frames=acq.baseline_frames,
    )

    # The discovered T1 data is a variable flip angle stack. A configured T1
    # mapping method that does not take such a stack is replaced with the
    # default VFA method.
    t1_cfg = mc.t1_mapping
    if not T1_METHODS.component_class(t1_cfg).needs_flip_angles:
        t1_name = t1_cfg.method
        t1_cfg = T1_METHODS.to_config("vfa")
        logger.warning(
            "T1 mapping method '%s' cannot use the discovered variable flip "
            "angle data. Using '%s' with default settings instead.",
            t1_name,
            t1_cfg.method,
        )

    pipeline_cfg = mc.to_pipeline_config(dce_acq_params, t1_mapping=t1_cfg)

    logger.info(
        "[Step 3-6] Running DCE pipeline (%s model)...",
        mc.model.method,
    )
    _fit_dce_and_save(
        pipeline_cfg,
        output_dir,
        affine,
        dce_data=dce_dataset,
        time=time_seconds,
        t1_data=vfa_dataset,
        flip_angles=vfa_flip_angles,
        tr=vfa_tr,
        aif=_load_aif(config.data.aif_file, mc.aif, _data_base_dir(data_path)),
        mask=mask,
    )


def _run_dsc(config: PipelineConfig, data_path: Path, output_dir: Path) -> None:
    from osipy.cli.config import DSCPipelineYAML
    from osipy.common.types import Modality
    from osipy.pipeline.dsc_pipeline import DSCPipeline

    mc = DSCPipelineYAML(**config.pipeline)
    base_dir = _data_base_dir(data_path)

    dataset = _load_data(config, data_path, Modality.DSC)
    affine = dataset.affine
    mask = _load_mask(config.data.mask, base_dir)

    time_array = dataset.time_points
    if time_array is None:
        time_array = np.arange(dataset.data.shape[-1], dtype=np.float64)

    pipeline = DSCPipeline(mc.to_pipeline_config())
    t_fit = time.perf_counter()
    result = pipeline.run(dsc_signal=dataset, time=time_array, mask=mask)
    elapsed_fit = time.perf_counter() - t_fit

    _report_and_save(
        result.parameter_maps,
        result.perfusion_maps.quality_mask,
        elapsed_fit,
        output_dir,
        affine,
    )


def _run_asl(config: PipelineConfig, data_path: Path, output_dir: Path) -> None:
    from osipy.cli.config import ASLPipelineYAML
    from osipy.common.types import Modality
    from osipy.pipeline.asl_pipeline import ASLPipeline

    mc = ASLPipelineYAML(**config.pipeline)
    base_dir = _data_base_dir(data_path)

    dataset = _load_data(config, data_path, Modality.ASL)
    affine = dataset.affine
    mask = _load_mask(config.data.mask, base_dir)

    m0: NDArray[np.floating[Any]] | float
    if config.data.m0_data is not None:
        loaded = _load_nifti_array(config.data.m0_data, base_dir)
        if loaded is not None:
            m0 = loaded[0]
        else:
            m0 = 1.0
            logger.warning("M0 data not found, using M0=1.0")
    else:
        m0 = 1.0
        logger.warning("No M0 data specified, using M0=1.0")

    pipeline = ASLPipeline(mc.to_pipeline_config())
    t_fit = time.perf_counter()
    result = pipeline.run_from_alternating(
        asl_data=dataset.data,
        m0_data=m0,
        mask=mask,
    )
    elapsed_fit = time.perf_counter() - t_fit

    _report_and_save(
        result.parameter_maps,
        result.cbf_result.quality_mask,
        elapsed_fit,
        output_dir,
        affine,
        # Without an M0 image the CBF is relative, and the quality mask,
        # which is a range of absolute CBF, has no valid voxel.
        require_valid=config.data.m0_data is not None,
    )


def _run_ivim(config: PipelineConfig, data_path: Path, output_dir: Path) -> None:
    from osipy.cli.config import IVIMPipelineYAML
    from osipy.common.types import Modality
    from osipy.pipeline.ivim_pipeline import IVIMPipeline

    mc = IVIMPipelineYAML(**config.pipeline)
    base_dir = _data_base_dir(data_path)

    dataset = _load_data(config, data_path, Modality.IVIM)
    affine = dataset.affine
    mask = _load_mask(config.data.mask, base_dir)

    # Get b-values from config or file
    b_values: NDArray[np.floating[Any]] | None = None
    if config.data.b_values is not None:
        b_values = np.array(config.data.b_values, dtype=np.float64)
    elif config.data.b_values_file is not None:
        bval_path = _resolve_path(config.data.b_values_file, base_dir)
        if bval_path.exists():
            b_values = np.loadtxt(bval_path, dtype=np.float64).ravel()
        else:
            logger.warning("b-values file not found: %s", bval_path)

    if b_values is None and hasattr(dataset, "acquisition_params"):
        acq_params = dataset.acquisition_params
        if acq_params is not None and hasattr(acq_params, "b_values"):
            b_values = np.asarray(acq_params.b_values, dtype=np.float64)
            logger.info(
                "Using b-values from loaded metadata (%d values)", len(b_values)
            )

    if b_values is None:
        msg = (
            "b-values must be provided via 'data.b_values', 'data.b_values_file' "
            "or the JSON sidecar (key 'bValues' or 'DiffusionBValue')"
        )
        raise DataValidationError(msg)

    pipeline = IVIMPipeline(mc.to_pipeline_config())
    t_fit = time.perf_counter()
    result = pipeline.run(dwi_data=dataset, b_values=b_values, mask=mask)
    elapsed_fit = time.perf_counter() - t_fit

    _report_and_save(
        result.parameter_maps,
        result.fit_result.quality_mask,
        elapsed_fit,
        output_dir,
        affine,
    )


# ---------------------------------------------------------------------------
# Result saving helpers
# ---------------------------------------------------------------------------


def _save_results(
    parameter_maps: dict[str, Any],
    quality_mask: NDArray[np.bool_] | None,
    output_dir: Path,
    affine: NDArray[np.floating[Any]] | None = None,
) -> None:
    """Save parameter maps and quality mask as NIfTI files.

    The file name of a map is its key in lower case, with ``*`` written as
    ``_star`` (for example ``D*`` gives ``d_star.nii.gz``).
    """
    from osipy.common.io.nifti import save_nifti

    for name, pmap in parameter_maps.items():
        filename = f"{name.lower().replace('*', '_star')}.nii.gz"
        filepath = output_dir / filename
        save_nifti(pmap, filepath, affine=affine)
        logger.info("  Saved %s -> %s", name, filepath)

    if quality_mask is not None:
        save_nifti(
            quality_mask.astype(np.uint8),
            output_dir / "quality_mask.nii.gz",
            affine=affine,
        )
        logger.info("  Saved quality_mask -> %s", output_dir / "quality_mask.nii.gz")


def _save_metadata(
    config: PipelineConfig,
    data_path: Path,
    output_dir: Path,
    *,
    elapsed_seconds: float | None = None,
) -> None:
    """Save run metadata as JSON."""
    from osipy._version import __version__

    metadata: dict[str, Any] = {
        "osipy_version": __version__,
        "modality": config.modality,
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "data_path": str(data_path),
        "config": config.model_dump(),
    }
    if elapsed_seconds is not None:
        metadata["elapsed_seconds"] = round(elapsed_seconds, 2)
    meta_path = output_dir / "osipy_run.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info("  Saved metadata -> %s", meta_path)
