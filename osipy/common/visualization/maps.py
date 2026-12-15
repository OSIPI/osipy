"""Parameter map visualization functions.

This module provides functions for visualizing perfusion parameter maps.
"""

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from osipy.common.exceptions import DataValidationError

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from osipy.common.parameter_map import ParameterMap


def plot_parameter_map(
    parameter_map: "ParameterMap | NDArray[np.floating[Any]]",
    slice_idx: int | None = None,
    axis: int = 2,
    orientation: str | None = None,
    title: str | None = None,
    colormap: str = "viridis",
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    mask: "NDArray[np.bool_] | None" = None,
    show_mask: bool = False,
    show_colorbar: bool = True,
    underlay: "NDArray[np.floating[Any]] | None" = None,
    alpha: float = 1.0,
    ax: Any | None = None,
    figsize: tuple[float, float] = (8, 6),
) -> Any:
    """Plot a 2D slice of a parameter map.

    Parameters
    ----------
    parameter_map : ParameterMap or NDArray
        Parameter map to visualize.
    slice_idx : int, optional
        Slice index to display. If None, uses middle slice.
    axis : int
        Axis perpendicular to the slice (0, 1, or 2).
    orientation : str, optional
        Orientation name: "axial", "coronal", or "sagittal".
        If provided, overrides axis parameter.
    title : str, optional
        Plot title. Uses parameter name if not provided.
    colormap : str
        Matplotlib colormap name.
    cmap : str, optional
        Alias for colormap (for compatibility).
    vmin, vmax : float, optional
        Color scale limits.
    mask : NDArray, optional
        Mask to apply (show only masked region).
    show_mask : bool
        Whether to show quality mask from ParameterMap.
    show_colorbar : bool
        Whether to show colorbar.
    underlay : NDArray, optional
        Anatomical underlay image.
    alpha : float
        Transparency for overlay (when underlay is provided).
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. Creates new figure if None.
    figsize : tuple
        Figure size if creating new figure.

    Returns
    -------
    matplotlib.figure.Figure
        The figure with the plot. If ``ax`` is given, this is ``ax.figure``.

    Raises
    ------
    DataValidationError
        If the data is not 2D or 3D.
    """
    # Handle cmap alias
    if cmap is not None:
        colormap = cmap

    # Handle orientation -> axis mapping
    if orientation is not None:
        orientation_map = {"axial": 2, "coronal": 1, "sagittal": 0}
        axis = orientation_map.get(orientation.lower(), 2)

    # Extract data and metadata
    from osipy.common.parameter_map import ParameterMap

    if isinstance(parameter_map, ParameterMap):
        data = parameter_map.values
        default_title = f"{parameter_map.name}"
        if parameter_map.units:
            default_title += f" ({parameter_map.units})"
        quality_mask = parameter_map.quality_mask if show_mask else None
    else:
        data = parameter_map
        default_title = "Parameter Map"
        quality_mask = None

    title = title or default_title

    # Take the slice of 3D data. 2D data is already a slice.
    slice_data, mask_slice, underlay_slice, quality_mask_slice = (
        data,
        mask,
        underlay,
        quality_mask,
    )
    if data.ndim == 3:
        if slice_idx is None:
            slice_idx = data.shape[axis] // 2
        slice_data = np.take(data, slice_idx, axis=axis)
        mask_slice = _take_slice(mask, slice_idx, axis)
        underlay_slice = _take_slice(underlay, slice_idx, axis)
        quality_mask_slice = _take_slice(quality_mask, slice_idx, axis)
    elif data.ndim != 2:
        msg = f"Cannot plot {data.ndim}D data"
        raise DataValidationError(msg)

    # Apply mask
    if mask_slice is not None:
        slice_data = np.where(mask_slice, slice_data, np.nan)

    # Create figure if needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Plot underlay first if provided
    if underlay_slice is not None:
        ax.imshow(
            underlay_slice.T,
            origin="lower",
            cmap="gray",
            interpolation="nearest",
        )

    # Plot parameter map
    im = ax.imshow(
        slice_data.T,
        origin="lower",
        cmap=colormap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        alpha=alpha if underlay_slice is not None else 1.0,
    )

    # Overlay quality mask contour if requested
    if quality_mask_slice is not None and show_mask:
        ax.contour(
            quality_mask_slice.T,
            levels=[0.5],
            colors=["red"],
            linewidths=[1.5],
            origin="lower",
        )

    ax.set_title(title)
    ax.axis("off")

    if show_colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax)

    return fig


def _take_slice(
    array: "NDArray[Any] | None", slice_idx: int, axis: int
) -> "NDArray[Any] | None":
    """Return the 2D slice ``slice_idx`` of a 3D array along ``axis``."""
    return None if array is None else np.take(array, slice_idx, axis=axis)
