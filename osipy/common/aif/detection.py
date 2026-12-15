"""Automatic arterial input function detection.

This module implements automatic AIF detection from DCE-MRI data using
signal characteristics to identify vascular voxels.

The detector uses NumPy functions. The connected-component labeling
converts its input to NumPy. There is no scipy dependency: this module
implements the smoothing and the labeling.

References
----------
Mouridsen K et al. (2006). Automatic selection of arterial input function
using cluster analysis. Magn Reson Med 55(3):524-531.

Peruzzo D et al. (2011). Automatic selection of arterial input function
on dynamic contrast-enhanced MR images. Comput Methods Programs Biomed
104(3):e148-e157.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import Field

from osipy.common.aif.base import ArterialInputFunction
from osipy.common.aif.base_detector import BaseAIFDetector
from osipy.common.aif.registry import AIF_DETECTORS
from osipy.common.backend.array_module import get_array_module, to_numpy
from osipy.common.config import MethodConfig
from osipy.common.exceptions import AIFError
from osipy.common.types import AIFType

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.common.dataset import PerfusionDataset

# Baseline windows, in frames from the start of the series. The voxel score,
# the voxel FWHM and the quality score use different windows. A change of
# one window changes the selected voxels or the quality score.
# Baseline of the voxel score: the first 5 frames, at most a quarter of the
# series.
_SCORE_BASELINE_FRAMES = 5
# Short baseline, shared by the voxel FWHM and the quality score: the first
# 3 frames.
_SHORT_BASELINE_FRAMES = 3
# Noise estimate of the quality score: the first 5 frames.
_NOISE_FRAMES = 5


class MultiCriteriaAIFDetectorConfig(MethodConfig):
    """Configuration of the multi-criteria AIF detector (``"multi_criteria"``)."""

    method: Literal["multi_criteria"] = "multi_criteria"
    min_peak_enhancement: float = Field(
        default=3.0,
        gt=0.0,
        description="minimum ratio of the peak signal to the baseline signal",
    )
    max_fwhm: float = Field(
        default=15.0,
        gt=0.0,
        description="s, maximum full width at half maximum of the peak",
    )
    n_candidates: int = Field(
        default=100, gt=0, description="number of candidate voxels to consider"
    )
    cluster_size: int = Field(
        default=3, gt=0, description="minimum number of voxels in the AIF region"
    )
    smoothing_sigma: float = Field(
        default=0.5,
        ge=0.0,
        description="standard deviation of the Gaussian smoothing, in samples",
    )


@dataclass
class AIFDetectionResult:
    """Result of automatic AIF detection.

    Attributes
    ----------
    aif : ArterialInputFunction
        Detected arterial input function.
    voxel_mask : NDArray
        Binary mask of voxels used for AIF.
    voxel_indices : list
        List of (x, y, z) indices of selected voxels.
    quality_score : float
        Quality metric for the detected AIF (0-1).
    detection_params : dict[str, Any]
        Option values of the detector that made the result.
    """

    aif: ArterialInputFunction
    voxel_mask: NDArray[np.bool_]
    voxel_indices: list[tuple[int, int, int]] = field(default_factory=list)
    quality_score: float = 0.0
    detection_params: dict[str, Any] = field(default_factory=dict)


@AIF_DETECTORS.register("multi_criteria", config=MultiCriteriaAIFDetectorConfig)
class MultiCriteriaAIFDetector(BaseAIFDetector):
    """Multi-criteria AIF detection algorithm.

    The detector gives each voxel a score from three criteria: a high peak
    enhancement, an early time to peak and a narrow peak (short FWHM). It
    then selects the best connected cluster of high-score voxels and uses
    the mean curve of that cluster as the AIF.

    Parameters
    ----------
    min_peak_enhancement : float
        Minimum ratio of the peak signal to the baseline signal.
    max_fwhm : float
        Maximum full width at half maximum of the peak in seconds.
    n_candidates : int
        Number of candidate voxels to consider.
    cluster_size : int
        Minimum number of voxels in the AIF region.
    smoothing_sigma : float
        Standard deviation of the Gaussian smoothing of the AIF curve, in
        samples. The value 0 gives no smoothing.

    References
    ----------
    Peruzzo D et al. (2011). Automatic selection of arterial input function
    on dynamic contrast-enhanced MR images. Comput Methods Programs Biomed
    104(3):e148-e157.
    """

    name = "Multi-criteria AIF"
    reference = "Peruzzo D et al. Comput Methods Programs Biomed 2011;104(3):e148-e157."

    def __init__(
        self,
        min_peak_enhancement: float = 3.0,
        max_fwhm: float = 15.0,
        n_candidates: int = 100,
        cluster_size: int = 3,
        smoothing_sigma: float = 0.5,
    ) -> None:
        self.min_peak_enhancement = min_peak_enhancement
        self.max_fwhm = max_fwhm
        self.n_candidates = n_candidates
        self.cluster_size = cluster_size
        self.smoothing_sigma = smoothing_sigma

    def get_parameters(self) -> dict[str, Any]:
        """Return the option values of the detector.

        Returns
        -------
        dict[str, Any]
            Option names and values.
        """
        return {
            "min_peak_enhancement": self.min_peak_enhancement,
            "max_fwhm": self.max_fwhm,
            "n_candidates": self.n_candidates,
            "cluster_size": self.cluster_size,
            "smoothing_sigma": self.smoothing_sigma,
        }

    def detect(
        self,
        dataset: PerfusionDataset,
        roi_mask: NDArray[np.bool_] | None = None,
    ) -> AIFDetectionResult:
        """Detect the AIF with the multi-criteria approach.

        Parameters
        ----------
        dataset : PerfusionDataset
            DCE-MRI dataset with shape (x, y, z, t) or (x, y, t).
        roi_mask : NDArray[np.bool_] | None
            Region of interest mask to restrict the search.

        Returns
        -------
        AIFDetectionResult
            Detection result with AIF and quality metrics.

        Raises
        ------
        AIFError
            If the data shape is not valid or too few voxels pass the
            criteria.
        """
        data = dataset.data

        # Handle 3D vs 4D data
        if data.ndim == 3:
            # (x, y, t) -> add z dimension
            data = data[:, :, np.newaxis, :]
            spatial_shape = data.shape[:3]
            has_z_axis = False
        elif data.ndim == 4:
            spatial_shape = data.shape[:3]
            has_z_axis = True
        else:
            msg = f"Invalid data shape: {data.shape}. Expected 3D or 4D."
            raise AIFError(msg)

        n_timepoints = data.shape[-1]

        # Get time vector
        if dataset.time_points is not None:
            time = dataset.time_points
        else:
            # Assume uniform sampling
            tr = dataset.acquisition_params.tr if dataset.acquisition_params else 1.0
            time = np.arange(n_timepoints) * tr

        # Create or validate ROI mask
        if roi_mask is not None:
            if roi_mask.ndim == 2:
                roi_mask = roi_mask[:, :, np.newaxis]
            search_mask = roi_mask.astype(bool)
        else:
            search_mask = np.ones(spatial_shape, dtype=bool)

        # Flatten spatial dimensions for analysis
        flat_data = data.reshape(-1, n_timepoints)

        scores = self._score_voxels(flat_data, time, search_mask.ravel())
        final_mask = self._select_aif_voxels(scores, spatial_shape)
        return self._build_result(flat_data, time, final_mask, has_z_axis)

    def _score_voxels(
        self,
        flat_data: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        flat_mask: NDArray[np.bool_],
    ) -> NDArray[np.floating[Any]]:
        """Give each voxel a score from its enhancement, arrival and width.

        ``flat_data`` has the shape (n_voxels, n_timepoints), ``flat_mask``
        and the scores (n_voxels,). ``time`` is in seconds. A voxel outside
        the search mask or below a minimum criterion has the score 0. Raises
        ``AIFError`` if fewer than ``cluster_size`` voxels pass the criteria.
        """
        n_timepoints = flat_data.shape[1]

        # Compute signal characteristics for each voxel
        baseline_indices = slice(0, min(_SCORE_BASELINE_FRAMES, n_timepoints // 4))

        # Baseline signal
        baseline = np.mean(flat_data[:, baseline_indices], axis=1)
        baseline = np.maximum(baseline, 1e-10)  # Avoid division by zero

        # Peak enhancement
        peak_signal = np.max(flat_data, axis=1)
        enhancement_ratio = peak_signal / baseline

        # Time to peak (arrival time proxy)
        time_to_peak = np.argmax(flat_data, axis=1).astype(float)

        # Full-width at half-maximum
        fwhm = _compute_fwhm(flat_data, time)

        # Score voxels based on arterial characteristics
        # High enhancement score
        enhancement_score = np.clip(enhancement_ratio / self.min_peak_enhancement, 0, 2)

        # Early arrival score (lower is better)
        arrival_score = 1.0 - (time_to_peak / n_timepoints)

        # Narrow width score (lower FWHM is better)
        width_score = np.clip(1.0 - (fwhm / self.max_fwhm), 0, 1)

        # Combined score
        scores = enhancement_score * arrival_score * width_score

        # Apply mask
        scores[~flat_mask] = 0

        # Filter by minimum criteria
        valid_mask = (
            (enhancement_ratio >= self.min_peak_enhancement)
            & (fwhm <= self.max_fwhm)
            & flat_mask
        )
        scores[~valid_mask] = 0

        if np.sum(valid_mask) < self.cluster_size:
            msg = (
                f"Insufficient valid voxels for AIF detection. "
                f"Found {np.sum(valid_mask)}, need {self.cluster_size}."
            )
            raise AIFError(msg)
        return scores

    def _select_aif_voxels(
        self,
        scores: NDArray[np.floating[Any]],
        spatial_shape: tuple[int, ...],
    ) -> NDArray[np.bool_]:
        """Select the connected cluster of candidates with the best mean score.

        ``scores`` has the shape (n_voxels,). The result is the mask of the
        AIF voxels, shape ``spatial_shape`` (x, y, z). If no cluster has
        ``cluster_size`` voxels, the mask holds the ``cluster_size``
        candidates with the highest scores. Raises ``AIFError`` if fewer
        than ``cluster_size`` candidates have a positive score.
        """
        # Select top candidates
        candidate_indices = np.argsort(scores)[::-1][: self.n_candidates]
        candidate_indices = candidate_indices[scores[candidate_indices] > 0]

        if len(candidate_indices) < self.cluster_size:
            msg = "Not enough high-scoring candidates for AIF."
            raise AIFError(msg)

        # Spatial clustering: find connected components
        candidate_mask = np.zeros(spatial_shape, dtype=bool)
        candidate_mask[np.unravel_index(candidate_indices, spatial_shape)] = True

        # Label connected components using xp-compatible implementation
        labeled_array, n_clusters = _label_connected_components(candidate_mask)

        # Find best cluster
        best_cluster = None
        best_cluster_score = 0

        for cluster_id in range(1, n_clusters + 1):
            cluster_mask = labeled_array == cluster_id
            cluster_size = np.sum(cluster_mask)

            if cluster_size >= self.cluster_size:
                cluster_indices = np.where(cluster_mask.ravel())[0]
                cluster_score = np.mean(scores[cluster_indices])

                if cluster_score > best_cluster_score:
                    best_cluster_score = cluster_score
                    best_cluster = cluster_id

        if best_cluster is None:
            # Fall back to top individual voxels
            selected_indices = candidate_indices[: self.cluster_size]
            final_mask = np.zeros(spatial_shape, dtype=bool)
            final_mask[np.unravel_index(selected_indices, spatial_shape)] = True
            return final_mask
        return labeled_array == best_cluster

    def _build_result(
        self,
        flat_data: NDArray[np.floating[Any]],
        time: NDArray[np.floating[Any]],
        final_mask: NDArray[np.bool_],
        has_z_axis: bool,
    ) -> AIFDetectionResult:
        """Average the AIF voxels into the AIF and make the result.

        ``flat_data`` has the shape (n_voxels, n_timepoints), ``final_mask``
        (x, y, z). ``time`` is in seconds. If ``has_z_axis`` is False (the
        input data has no z axis), the output mask has the shape (x, y).
        """
        # Extract and average AIF from selected voxels
        final_indices = np.where(final_mask.ravel())[0]
        aif_signals = flat_data[final_indices, :]
        mean_aif = np.mean(aif_signals, axis=0)

        # Apply light smoothing if requested
        if self.smoothing_sigma > 0:
            mean_aif = _smooth_aif_curve(mean_aif, self.smoothing_sigma)

        # Compute quality score
        quality_score = _compute_aif_quality(
            mean_aif, time, self.min_peak_enhancement, self.max_fwhm
        )

        # Build voxel index list
        coords = np.unravel_index(final_indices, final_mask.shape)
        voxel_list = [(int(x), int(y), int(z)) for x, y, z in zip(*coords, strict=True)]

        output_mask = final_mask if has_z_axis else final_mask[:, :, 0]

        aif = ArterialInputFunction(
            time=time,
            concentration=mean_aif,
            aif_type=AIFType.AUTOMATIC,
            source_roi=output_mask,
            extraction_method=self.name,
        )

        return AIFDetectionResult(
            aif=aif,
            voxel_mask=output_mask,
            voxel_indices=voxel_list,
            quality_score=quality_score,
            detection_params=self.get_parameters(),
        )


def detect_aif(
    dataset: PerfusionDataset,
    detector: str | MethodConfig = "multi_criteria",
    roi_mask: NDArray[np.bool_] | None = None,
) -> AIFDetectionResult:
    """Automatically detect the AIF from DCE-MRI data.

    Parameters
    ----------
    dataset : PerfusionDataset
        DCE-MRI dataset with shape (x, y, z, t) or (x, y, t).
    detector : str | MethodConfig
        AIF detector: a name in the ``AIF_DETECTORS`` registry
        (``"multi_criteria"``), or the config of a detector with its options.
        A name selects the default options.
    roi_mask : NDArray[np.bool_] | None
        Region of interest mask to restrict the search.

    Returns
    -------
    AIFDetectionResult
        Detection result with AIF and quality metrics.

    Raises
    ------
    DataValidationError
        If ``detector`` does not select a registered AIF detector.
    TypeError
        If ``detector`` is not a name or a ``MethodConfig``.
    AIFError
        If AIF detection fails.

    Examples
    --------
    >>> from osipy.common.aif import MultiCriteriaAIFDetectorConfig, detect_aif
    >>> result = detect_aif(dataset)
    >>> result = detect_aif(
    ...     dataset, MultiCriteriaAIFDetectorConfig(min_peak_enhancement=5.0)
    ... )
    """
    return AIF_DETECTORS.create(detector).detect(dataset, roi_mask=roi_mask)


def _compute_fwhm(
    data: NDArray[np.floating[Any]], time: NDArray[np.floating[Any]]
) -> NDArray[np.floating[Any]]:
    """Compute full-width at half-maximum for each voxel.

    ``data`` has the shape (n_voxels, n_timepoints).
    """
    n_voxels, n_timepoints = data.shape
    fwhm = np.full(n_voxels, np.inf)

    # Baseline
    baseline = np.mean(data[:, :_SHORT_BASELINE_FRAMES], axis=1, keepdims=True)
    data_centered = data - baseline

    # Peak value and index
    peak_values = np.max(data_centered, axis=1)
    peak_indices = np.argmax(data_centered, axis=1)

    half_max = peak_values / 2

    for i in range(n_voxels):
        if peak_values[i] <= 0:
            continue

        signal = data_centered[i, :]
        hm = half_max[i]
        peak_idx = peak_indices[i]

        # Find left crossing
        left_idx = peak_idx
        for j in range(peak_idx, -1, -1):
            if signal[j] <= hm:
                left_idx = j
                break

        # Find right crossing
        right_idx = peak_idx
        for j in range(peak_idx, n_timepoints):
            if signal[j] <= hm:
                right_idx = j
                break

        if right_idx > left_idx:
            fwhm[i] = time[right_idx] - time[left_idx]

    return fwhm


def _compute_aif_quality(
    aif: NDArray[np.floating[Any]],
    time: NDArray[np.floating[Any]],
    min_peak_enhancement: float,
    max_fwhm: float,
) -> float:
    """Compute quality score for detected AIF, between 0 and 1.

    ``min_peak_enhancement`` is the minimum ratio of the peak signal to the
    baseline signal. ``max_fwhm`` is the maximum full width at half maximum
    in seconds.
    """
    # Baseline
    baseline = np.mean(aif[:_SHORT_BASELINE_FRAMES])
    baseline = max(baseline, 1e-10)

    # Enhancement ratio
    peak = np.max(aif)
    enhancement = peak / baseline

    # FWHM
    half_max = (peak + baseline) / 2
    above_half = aif >= half_max
    if np.any(above_half):
        indices = np.where(above_half)[0]
        fwhm = time[indices[-1]] - time[indices[0]]
    else:
        fwhm = np.inf

    # Score components
    enhancement_quality = min(enhancement / min_peak_enhancement, 1.0)
    width_quality = max(1.0 - fwhm / max_fwhm, 0.0) if fwhm < np.inf else 0.0

    # SNR estimate
    noise_std = np.std(aif[:_NOISE_FRAMES])
    snr = (peak - baseline) / max(noise_std, 1e-10)
    snr_quality = min(snr / 10, 1.0)

    # Combined quality
    quality = (enhancement_quality + width_quality + snr_quality) / 3

    return float(np.clip(quality, 0, 1))


def _label_connected_components(
    mask: NDArray[np.bool_],
) -> tuple[NDArray[np.int32], int]:
    """Label connected components in a binary mask.

    XP-compatible implementation without scipy. Returns the labeled array,
    where each component has a unique integer, and the number of components.
    """
    xp = get_array_module(mask)

    # Use numpy for connected component labeling (CPU operation)
    # This is acceptable since AIF detection is a small operation
    mask_np = to_numpy(mask)
    labeled = np.zeros_like(mask_np, dtype=np.int32)
    current_label = 0

    # 3D 6-connectivity or 2D 4-connectivity flood fill
    neighbors: list[tuple[int, ...]]
    if mask_np.ndim == 3:
        neighbors = [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ]
    else:
        neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    # Simple flood fill algorithm
    for idx in np.ndindex(mask_np.shape):
        if mask_np[idx] and labeled[idx] == 0:
            current_label += 1
            _flood_fill(mask_np, labeled, idx, current_label, neighbors)

    return xp.asarray(labeled), current_label


def _flood_fill(
    mask: NDArray[np.bool_],
    labeled: NDArray[np.int32],
    start: tuple[int, ...],
    label: int,
    neighbors: list[tuple[int, ...]],
) -> None:
    """Flood fill to label connected component.

    ``labeled`` is modified in place. ``neighbors`` holds the index offsets
    for connectivity.
    """
    stack = [start]
    shape = mask.shape
    ndim = len(shape)

    while stack:
        current = stack.pop()
        if labeled[current] != 0:
            continue
        labeled[current] = label

        for offset in neighbors:
            neighbor = tuple(current[i] + offset[i] for i in range(ndim))
            if (
                all(0 <= neighbor[i] < shape[i] for i in range(ndim))
                and mask[neighbor]
                and labeled[neighbor] == 0
            ):
                stack.append(neighbor)


def _smooth_aif_curve(
    signal: NDArray[np.floating[Any]],
    sigma: float,
) -> NDArray[np.floating[Any]]:
    """Smooth the AIF curve with a 1D Gaussian kernel.

    XP-compatible implementation without scipy. This filter is not the same
    as ``scipy.ndimage.gaussian_filter1d``: the kernel has
    ``max(3, int(6 * sigma) | 1)`` samples, and the padding mirrors the
    signal without the edge sample (``numpy.pad`` mode ``"reflect"``). Do
    not replace it with another Gaussian filter: the AIF values would
    change.
    """
    xp = get_array_module(signal)

    # Create Gaussian kernel
    # Kernel size should be at least 6*sigma to capture most of the Gaussian
    kernel_size = max(3, int(6 * sigma) | 1)  # Ensure odd
    half_size = kernel_size // 2

    x = xp.arange(-half_size, half_size + 1, dtype=signal.dtype)
    kernel = xp.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / xp.sum(kernel)

    # Pad signal for convolution
    padded = xp.pad(signal, half_size, mode="reflect")

    # Convolve
    n = len(signal)
    result: NDArray[np.floating[Any]] = xp.zeros(n, dtype=signal.dtype)
    for i in range(n):
        result[i] = xp.sum(padded[i : i + kernel_size] * kernel)

    return result
