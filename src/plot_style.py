"""
Unified manuscript plotting style for clean, printable journal figures.

Goals
-----
- Standardize fonts, font sizes, line widths, and colors
- Standardize export settings to reduce layout drift after LaTeX composition
- Provide stable panel labels (a/b/c/d) that do not collide with subplot text

Conventions
-----------
- Avoid seaborn to keep dependencies minimal and behavior predictable
- Offer both global rcParams and an optional rc_context wrapper
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import os
from pathlib import Path
from typing import Dict, Iterator, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager as fm


# Okabe-Ito color-blind-safe palette recommended for journal figures.
OKABE_ITO: Dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "gray": "#777777",
}


@dataclass(frozen=True)
class PaperStyle:
    # Sizes are calibrated for readability after LaTeX embedding.
    # Typical usage:
    # - Half-width subplot: inserted at ~0.48\linewidth (about 3.1 in)
    # - Full-width panel: inserted at ~\linewidth (about 6.5 in)
    # Match script-level figsize to the final embedded width so text is not over-shrunk.
    #
    # 2024-12 adjustment: smaller text to reduce crowding in half-width figures.
    font_size: float = 11.0          # Base text size: 12 -> 11
    axes_labelsize: float = 12.0     # Axis labels: 14 -> 12
    axes_titlesize: float = 11.0     # Title size: 14 -> 11 (independent control)
    tick_labelsize: float = 10.0     # Tick labels: 11 -> 10
    # Journal legends are commonly set to about 80-90% of body text size.
    legend_fontsize: float = 9.0     # Unchanged
    axes_linewidth: float = 1.2
    lines_linewidth: float = 2.4
    lines_markersize: float = 5.5
    figure_dpi: int = 150
    savefig_dpi: int = 300


FIGSIZE_FULL: tuple[float, float] = (6.5, 4.0)
"""Figure size for full-width panels (close to \\linewidth in LaTeX)."""

FIGSIZE_HALF: tuple[float, float] = (3.2, 2.45)
"""Figure size for half-width panels (close to 0.48\\linewidth in LaTeX)."""


def _resolve_times_font() -> tuple[str, list[str]]:
    """
    Prefer Times New Roman when Windows font files are available under WSL;
    otherwise fall back to STIXGeneral.
    """

    times_paths = [
        Path("/mnt/c/Windows/Fonts/times.ttf"),
        Path("/mnt/c/Windows/Fonts/timesbd.ttf"),
        Path("/mnt/c/Windows/Fonts/timesi.ttf"),
        Path("/mnt/c/Windows/Fonts/timesbi.ttf"),
    ]
    if any(p.exists() for p in times_paths):
        for p in times_paths:
            if p.exists():
                fm.fontManager.addfont(str(p))
        return "Times New Roman", ["Times New Roman"]
    return "STIXGeneral", ["STIXGeneral", "DejaVu Serif"]


def paper_rcparams(style: PaperStyle | None = None) -> Dict[str, object]:
    style = style or PaperStyle()
    font_family, serif_fallback = _resolve_times_font()

    # Limit BLAS threads to reduce noise in WSL/container environments.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    return {
        "font.family": font_family,
        "font.serif": serif_fallback,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.grid": False,
        "axes.linewidth": style.axes_linewidth,
        "lines.linewidth": style.lines_linewidth,
        "lines.markersize": style.lines_markersize,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "font.size": style.font_size,
        "axes.titlesize": style.axes_titlesize,
        "axes.labelsize": style.axes_labelsize,
        "xtick.labelsize": style.tick_labelsize,
        "ytick.labelsize": style.tick_labelsize,
        "legend.fontsize": style.legend_fontsize,
        # Avoid Type3 fonts for Overleaf and print-friendly PDF output.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": style.figure_dpi,
        "savefig.dpi": style.savefig_dpi,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    }


@contextmanager
def paper_style(style: PaperStyle | None = None) -> Iterator[None]:
    """Enable the unified paper style within a ``with`` block."""

    with mpl.rc_context(paper_rcparams(style=style)):
        yield


def save_figure(
    fig: mpl.figure.Figure,
    out_path: str | Path,
    *,
    dpi: Optional[int] = None,
) -> None:
    """
    Unified save helper. Avoid ``bbox_inches='tight'`` so that changing text
    elements do not shift the bounding box and break LaTeX panel alignment.
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)


def despine(ax: mpl.axes.Axes) -> None:
    """Lightly remove the top and right spines for a journal-style plot."""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def apply_paper_style(style: PaperStyle | None = None) -> None:
    """Apply the paper style to global rcParams for script-driven plotting."""

    mpl.rcParams.update(paper_rcparams(style=style))


def add_panel_label(
    ax: mpl.axes.Axes,
    label: str,
    *,
    # Anchor at the axes upper-left corner and use point offsets for stable placement.
    x: float = 0.0,
    y: float = 1.0,
    dx: float = -42.0,
    dy: float = 4.0,
    fontsize: float | None = None,
) -> mpl.text.Text:
    """
    Add a panel label (a/b/c/d) just outside the upper-left corner of an axes.

    Design principles
    -----------------
    - Use axes-fraction coordinates as the anchor: by default ``(x, y) = (0, 1)``
      corresponds to the upper-left corner of the plotting area.
    - Apply a fixed offset in points: the default is 42 pt left and 4 pt up.
      This keeps the label clear of varying y-axis tick widths.
    """

    t = ax.annotate(
        str(label),
        xy=(x, y),
        xycoords="axes fraction",
        xytext=(dx, dy),
        textcoords="offset points",
        ha="left",
        va="top",
        fontweight="bold",
        fontsize=fontsize or float(mpl.rcParams.get("axes.labelsize", 12.0)),
        color="black",
        annotation_clip=False,
    )
    t.set_path_effects([pe.withStroke(linewidth=3.0, foreground="white")])
    return t
