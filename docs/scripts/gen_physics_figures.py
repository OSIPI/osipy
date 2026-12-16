"""Generate the MR physics figures of the explanation pages.

Run this script to write all figures to ``docs/assets/figures/``:

    python docs/scripts/gen_physics_figures.py

All figures have one style, so that they look the same on each page:

- SVG with a transparent background and dark lines. The stylesheet
  (``docs/stylesheets/extra.css``) inverts the lightness in the dark color
  scheme, thus one file is sufficient for the two schemes.
- One width (``WIDTH`` inches) and one base font size (11 pt, with 10 pt
  for secondary text), thus the text has the same size in each figure.
- No title in the image. The page gives the caption.
- One meaning for each color: red is blood, blue is tissue, orange marks a
  quantity that the figure defines, and dark gray is all that remains (axes,
  measured signal, readout). Secondary text is a lighter gray.

The style is applied when this module is imported.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIGURES_DIR = Path(__file__).resolve().parents[1] / "assets" / "figures"

#: Width of each figure in inches.
WIDTH = 7.0
#: Schematics use a grid of this many units for each inch.
UNITS_PER_INCH = 2.0

BLOOD = "#C62828"
TISSUE = "#1565C0"
MARK = "#E65100"
INK = "#263238"
MUTED = "#607D8B"

STYLE = {
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "lines.linewidth": 2.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": 1.0,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "mathtext.default": "regular",
    # Text as paths: the figure does not depend on the fonts of the reader.
    "svg.fonttype": "path",
    # A fixed salt gives the same file for the same figure.
    "svg.hashsalt": "osipy",
}
plt.rcParams.update(STYLE)


def _save(fig: plt.Figure, name: str) -> None:
    """Write ``name``.svg with a transparent background and no date."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.svg"
    fig.savefig(path, transparent=True, metadata={"Date": None})
    plt.close(fig)
    print(f"  saved {path.relative_to(FIGURES_DIR.parents[2])}")


def _plot(height: float) -> tuple[plt.Figure, plt.Axes]:
    """Make a figure with one data axis."""
    return plt.subplots(figsize=(WIDTH, height), layout="constrained")


def _schematic(height: float, bottom: float = 0.0) -> tuple[plt.Figure, plt.Axes]:
    """Make a figure with one drawing axis that fills it.

    The axis is ``WIDTH * UNITS_PER_INCH`` units wide, with an equal scale
    in x and y. The y axis starts at ``bottom``.
    """
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH * UNITS_PER_INCH)
    ax.set_ylim(bottom, bottom + height * UNITS_PER_INCH)
    ax.axis("off")
    return fig, ax


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    color: str,
    *,
    fill: bool = True,
) -> None:
    """Draw a rounded box with a light fill of its edge color."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=0.15",
            linewidth=1.5,
            edgecolor=color,
            facecolor=to_rgba(color, 0.12) if fill else "none",
        )
    )


def _arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    *,
    style: str = "-|>",
    linewidth: float = 1.8,
) -> None:
    """Draw an arrow from ``start`` to ``end`` (``style='<|-|>'`` for a span)."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=14,
            linewidth=linewidth,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def _gamma_variate(
    t: np.ndarray, arrival: float, alpha: float, beta: float
) -> np.ndarray:
    """Return a gamma-variate bolus with a peak of 1 that starts at ``arrival``."""
    shifted = np.clip(t - arrival, 0.0, None)
    bolus = shifted**alpha * np.exp(-shifted / beta)
    return bolus / bolus.max()


# ---------------------------------------------------------------------------
# ASL
# ---------------------------------------------------------------------------


def gen_asl_labeling_process() -> None:
    """Labeled arterial blood flows from the labeling plane to the tissue."""
    fig, ax = _schematic(2.35, bottom=0.5)
    artery_low, artery_high = 2.3, 3.1
    plane_x, tissue_x = 3.0, 9.4

    # Artery: the labeled blood is dark. The blood before the labeling plane
    # and ahead of the labeled blood is light.
    ax.fill_between(
        [0.4, tissue_x], artery_low, artery_high, color=BLOOD, alpha=0.12, linewidth=0
    )
    ax.fill_between(
        [plane_x, tissue_x - 1.6],
        artery_low,
        artery_high,
        color=BLOOD,
        alpha=0.55,
        linewidth=0,
    )
    for y in (artery_low, artery_high):
        ax.plot([0.4, tissue_x], [y, y], color=BLOOD, linewidth=1.2)
    ax.text(1.55, 3.3, "Arterial blood", ha="center", va="bottom", color=BLOOD)
    ax.text(5.4, 3.3, "Labeled blood", ha="center", va="bottom", color=BLOOD)
    _arrow(ax, (tissue_x - 1.4, 2.7), (tissue_x - 0.15, 2.7), BLOOD)

    # Labeling plane
    ax.plot([plane_x, plane_x], [1.7, 4.0], color=INK, linewidth=2.2, linestyle="--")
    ax.text(plane_x, 4.9, "Labeling plane", ha="center", va="center", weight="bold")
    ax.text(
        plane_x,
        4.4,
        "RF pulses invert $M_z$",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=10,
    )

    # Imaging region
    _box(ax, tissue_x, 1.2, 4.1, 3.0, TISSUE)
    ax.text(
        tissue_x + 2.05, 4.9, "Imaging region", ha="center", va="center", weight="bold"
    )
    ax.text(tissue_x + 2.05, 3.1, "Tissue", ha="center", va="center", color=TISSUE)
    ax.text(
        tissue_x + 2.05,
        2.3,
        "Labeled blood changes\nthe signal of the image",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=10,
    )

    # Transit time
    _arrow(ax, (plane_x, 1.35), (tissue_x, 1.35), MARK, style="<|-|>", linewidth=1.4)
    ax.text(
        (plane_x + tissue_x) / 2,
        0.85,
        "Arterial transit time",
        ha="center",
        va="center",
        color=MARK,
    )
    _save(fig, "asl_labeling_process")


def gen_asl_pld_timeline() -> None:
    """Timing of one ASL acquisition: labeling, post-labeling delay, readout."""
    fig, ax = _schematic(1.65, bottom=0.4)
    start, label_end, readout, end = 1.2, 5.6, 9.6, 12.4
    low, high = 1.7, 2.7
    middle = (low + high) / 2

    _box(ax, start, low, label_end - start, high - low, BLOOD)
    ax.text((start + label_end) / 2, middle, "Labeling", ha="center", va="center")
    _box(ax, readout, low, end - readout, high - low, INK)
    ax.text((readout + end) / 2, middle, "Readout", ha="center", va="center")

    # Durations
    for x0, x1, label in (
        (start, label_end, r"Labeling duration $\tau$"),
        (label_end, readout, "Post-labeling delay (PLD)"),
    ):
        _arrow(ax, (x0, 3.05), (x1, 3.05), MARK, style="<|-|>", linewidth=1.4)
        ax.text((x0 + x1) / 2, 3.25, label, ha="center", va="bottom", color=MARK)

    # Time axis
    _arrow(ax, (0.6, 1.2), (13.2, 1.2), INK, linewidth=1.0)
    ax.text(13.3, 1.2, "Time", ha="left", va="center", fontsize=10)
    for x, label in ((start, "0"), (label_end, r"$\tau$"), (readout, r"$\tau$ + PLD")):
        ax.plot([x, x], [1.05, 1.35], color=INK, linewidth=1.0)
        ax.text(x, 0.9, label, ha="center", va="top", fontsize=10)
    _save(fig, "asl_pld_timeline")


# ---------------------------------------------------------------------------
# DSC
# ---------------------------------------------------------------------------


def gen_dsc_signal_drop() -> None:
    """Signal of one voxel while the contrast bolus passes."""
    t = np.linspace(0, 60, 300)
    arrival, passage = 20.0, 20.0
    baseline = 1000.0
    # S(t) = S0 * exp(-TE * r2* * C(t)), with TE * r2* * max(C) = 0.5
    signal = baseline * np.exp(-0.5 * _gamma_variate(t, arrival, 3.0, 1.5))

    fig, ax = _plot(3.4)
    ax.axvspan(0, arrival, color=MUTED, alpha=0.10, linewidth=0)
    ax.axvspan(arrival, arrival + passage, color=BLOOD, alpha=0.10, linewidth=0)
    ax.plot(t, signal, color=INK)
    ax.text(arrival / 2, 1150, "Baseline", ha="center", va="center", color=MUTED)
    ax.text(
        arrival + passage / 2,
        1150,
        "Bolus passage",
        ha="center",
        va="center",
        color=BLOOD,
    )

    lowest = int(np.argmin(signal))
    ax.annotate(
        "Signal drop\n" + r"($\Delta R_2^*$ effect)",
        xy=(t[lowest] + 0.6, signal[lowest] + 15),
        xytext=(t[lowest] + 13, signal[lowest] + 230),
        color=MUTED,
        fontsize=10,
        va="center",
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.2},
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Signal (a.u.)")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1250)
    _save(fig, "dsc_signal_drop")


def gen_dsc_residue_function() -> None:
    """Residue function with the mean transit time as the area below it."""
    mtt = 4.0
    t = np.linspace(0, 20, 200)
    residue = np.exp(-t / mtt)

    fig, ax = _plot(3.4)
    ax.fill_between(t, residue, color=TISSUE, alpha=0.12, linewidth=0)
    ax.plot(t, residue, color=TISSUE)
    ax.plot(0, 1.0, "o", color=TISSUE, markersize=7, clip_on=False, zorder=5)
    ax.text(0.6, 1.0, "$R(0) = 1$", va="center", color=TISSUE)
    ax.annotate(
        f"Area below $R(t)$ = MTT = {mtt:.0f} s",
        xy=(2.2, 0.22),
        xytext=(6.5, 0.55),
        color=MARK,
        va="center",
        arrowprops={"arrowstyle": "->", "color": MARK, "lw": 1.2},
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$R(t)$")
    ax.set_xlim(0, t[-1])
    ax.set_xticks(np.arange(0, 21, 5))
    ax.set_ylim(0, 1.1)
    _save(fig, "dsc_residue_function")


def gen_dsc_bolus_delay() -> None:
    """Arterial input and a tissue curve that arrives later."""
    t = np.linspace(0, 50, 300)
    # The caption in docs/explanation/dsc-deconvolution.md gives this delay.
    arrival, delay = 10.0, 6.0
    aif = _gamma_variate(t, arrival, 3.0, 1.5)
    # The tissue curve is delayed, lower and wider than the arterial input.
    tissue = 0.7 * _gamma_variate(t, arrival + delay, 3.5, 1.8)

    fig, ax = _plot(3.4)
    for curve, color, label in (
        (aif, BLOOD, "Arterial input (AIF)"),
        (tissue, TISSUE, "Tissue"),
    ):
        ax.fill_between(t, curve, color=color, alpha=0.12, linewidth=0)
        ax.plot(t, curve, color=color, label=label)
    for x in (arrival, arrival + delay):
        ax.plot([x, x], [0, 1.12], color=MUTED, linewidth=1.0, linestyle=":")
    _arrow(
        ax, (arrival, 1.12), (arrival + delay, 1.12), MARK, style="<|-|>", linewidth=1.4
    )
    ax.text(
        arrival + delay / 2,
        1.17,
        f"Delay = {delay:.0f} s",
        ha="center",
        va="bottom",
        color=MARK,
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Concentration (a.u.)")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 1.32)
    ax.legend(loc="upper right")
    _save(fig, "dsc_bolus_delay")


# ---------------------------------------------------------------------------
# IVIM
# ---------------------------------------------------------------------------


def gen_ivim_compartments() -> None:
    """One voxel with diffusion in tissue and flow in capillaries."""
    fig, ax = _schematic(2.95, bottom=0.2)
    ax.text(0.5, 5.8, "Voxel", ha="left", va="center", color=MUTED)
    _box(ax, 0.5, 1.6, 13.0, 3.9, INK, fill=False)
    _box(ax, 0.9, 1.95, 5.95, 3.2, TISSUE)
    _box(ax, 7.15, 1.95, 5.95, 3.2, BLOOD)

    # Tissue: random walks with short steps
    rng = np.random.default_rng(7)
    for x0, y0 in ((2.0, 4.2), (3.9, 3.0), (5.6, 4.2), (2.4, 3.3), (5.5, 2.8)):
        steps = rng.normal(scale=0.045, size=(80, 2))
        path = np.array([x0, y0]) + np.cumsum(steps, axis=0)
        ax.plot(path[:, 0], path[:, 1], color=TISSUE, linewidth=1.0)
        ax.plot(x0, y0, "o", color=TISSUE, markersize=4)

    # Blood: capillary segments with flow in many directions
    capillaries = (
        (8.3, 4.3, 25),
        (10.2, 4.4, -20),
        (12.0, 4.0, 70),
        (8.6, 2.9, -55),
        (10.4, 2.9, 10),
        (12.1, 2.7, -30),
    )
    for x0, y0, angle in capillaries:
        half = 0.65 * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        tail, head = np.array([x0, y0]) - half, np.array([x0, y0]) + half
        ax.plot(
            [tail[0], head[0]],
            [tail[1], head[1]],
            color=BLOOD,
            alpha=0.25,
            linewidth=9,
            solid_capstyle="round",
        )
        _arrow(ax, (tail[0], tail[1]), (head[0], head[1]), BLOOD, linewidth=1.2)

    for x, color, name, text in (
        (3.875, TISSUE, "Tissue water", "diffusion $D$, signal fraction $1 - f$"),
        (
            10.125,
            BLOOD,
            "Blood in capillaries",
            "pseudo-diffusion $D^*$, signal fraction $f$",
        ),
    ):
        ax.text(x, 1.1, name, ha="center", va="center", color=color, weight="bold")
        ax.text(x, 0.55, text, ha="center", va="center", color=MUTED, fontsize=10)
    _save(fig, "ivim_compartments")


def gen_ivim_signal_decay() -> None:
    """Bi-exponential IVIM signal and its two components against the b-value.

    S / S0 = f * exp(-b * D*) + (1 - f) * exp(-b * D)
    """
    b = np.linspace(0, 800, 500)
    diffusion = 1.0e-3  # D, mm^2/s
    pseudo_diffusion = 15.0e-3  # D*, mm^2/s
    fraction = 0.15  # f
    blood = fraction * np.exp(-b * pseudo_diffusion)
    tissue = (1 - fraction) * np.exp(-b * diffusion)

    fig, ax = _plot(3.6)
    ax.axvspan(0, 100, color=BLOOD, alpha=0.10, linewidth=0)
    ax.axvspan(200, 800, color=TISSUE, alpha=0.10, linewidth=0)
    ax.semilogy(b, blood + tissue, color=INK, label="Total signal", zorder=3)
    ax.semilogy(
        b,
        tissue,
        "--",
        color=TISSUE,
        linewidth=1.6,
        label=r"Diffusion: $(1 - f) \cdot e^{-bD}$",
    )
    ax.semilogy(
        b,
        blood,
        "--",
        color=BLOOD,
        linewidth=1.6,
        label=r"Perfusion: $f \cdot e^{-bD^*}$",
    )
    for x, color, label in (
        (50, BLOOD, "Perfusion\nsensitive"),
        (500, TISSUE, "Diffusion\ndominated"),
    ):
        # Above the axis, at the center of the band
        ax.text(
            x,
            1.02,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            color=color,
            fontsize=10,
        )
    ax.text(
        0.98,
        0.05,
        f"$D$ = {diffusion * 1e3:.1f} $\\times 10^{{-3}}$ mm$^2$/s\n"
        f"$D^*$ = {pseudo_diffusion * 1e3:.0f} $\\times 10^{{-3}}$ mm$^2$/s\n"
        f"$f$ = {fraction:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=MUTED,
        fontsize=10,
    )
    ax.set_xlabel("b-value (s/mm$^2$)")
    ax.set_ylabel("$S / S_0$")
    ax.set_xlim(0, 800)
    ax.set_ylim(0.02, 1.2)
    ax.legend(loc="center right")
    _save(fig, "ivim_signal_decay")


# ---------------------------------------------------------------------------
# DCE
# ---------------------------------------------------------------------------


def gen_dce_compartments() -> None:
    """Plasma and EES compartments of a voxel, with the arterial input."""
    fig, ax = _schematic(2.8, bottom=0.5)
    ax.text(3.3, 5.8, "Tissue voxel", ha="left", va="center", color=MUTED)
    _box(ax, 3.3, 0.7, 10.2, 4.8, INK, fill=False)
    low, height, width = 1.3, 3.6, 3.7
    plasma_x, ees_x = 3.9, 9.2
    middle = low + height / 2

    for x, color, name, symbol, volume in (
        (plasma_x, BLOOD, "Blood plasma", "$C_p(t)$", "volume fraction $v_p$"),
        (ees_x, TISSUE, "EES", "$C_e(t)$", "volume fraction $v_e$"),
    ):
        _box(ax, x, low, width, height, color)
        center = x + width / 2
        ax.text(center, 4.3, name, ha="center", va="center", color=color, weight="bold")
        ax.text(center, middle, symbol, ha="center", va="center", fontsize=14)
        ax.text(center, 1.9, volume, ha="center", va="center", color=MUTED, fontsize=10)

    # Arterial input
    _arrow(ax, (0.5, middle), (plasma_x - 0.1, middle), BLOOD, linewidth=2.2)
    ax.text(2.0, middle + 0.3, "Arterial input", ha="center", va="bottom", color=BLOOD)
    ax.text(2.0, middle - 0.3, "(AIF)", ha="center", va="top", color=BLOOD)

    # Exchange between the compartments
    gap_start, gap_end = plasma_x + width + 0.15, ees_x - 0.15
    gap_center = (gap_start + gap_end) / 2
    _arrow(ax, (gap_start, middle + 0.45), (gap_end, middle + 0.45), INK)
    ax.text(gap_center, middle + 0.65, "$K^{trans}$", ha="center", va="bottom")
    _arrow(ax, (gap_end, middle - 0.45), (gap_start, middle - 0.45), INK)
    ax.text(gap_center, middle - 0.65, "$k_{ep}$", ha="center", va="top")
    _save(fig, "dce_compartments")


def main() -> None:
    """Write all figures."""
    print("Generating physics figures ...")
    gen_asl_labeling_process()
    gen_asl_pld_timeline()
    gen_dsc_signal_drop()
    gen_dsc_residue_function()
    gen_dsc_bolus_delay()
    gen_ivim_compartments()
    gen_ivim_signal_decay()
    gen_dce_compartments()
    print("Done.")


if __name__ == "__main__":
    main()
