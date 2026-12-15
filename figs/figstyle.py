"""Matplotlib style for the AutoInspect figures.

Kept deliberately small and dependency-free so the release can be redistributed
under the repository's MIT licence. Import from a figure script that runs with
`figs/` on `sys.path`, or as `from .figstyle import ...` from a module.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Final printed widths in inches. Build at the size the figure will be printed
# at; rescaling in LaTeX rescales the text with it.
COLUMN = 3.25  # one column of a two-column paper
TEXT = 5.5  # text width of a single-column paper
WIDE = 6.75  # both columns of a two-column paper (figure*)

# Okabe-Ito: distinguishable under common forms of colour blindness and in
# greyscale print. Ordered so the first series are furthest apart.
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "cyan": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}
CYCLE = [PALETTE[k] for k in ("blue", "orange", "green", "red", "purple", "cyan")]

# Reference elements are grey, never a palette colour.
BASELINE = "#7F7F7F"
MUTED = "#CFCFCF"

SANS = [
    "Helvetica Neue", "Helvetica", "Arial",
    "TeX Gyre Heros", "Nimbus Sans", "Liberation Sans",
    "DejaVu Sans",
]
SERIF = ["STIXGeneral", "TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "DejaVu Serif"]


def use_style(family: str = "sans") -> None:
    """Apply the house rcParams. Call once, before creating any figure."""
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "serif" if family == "serif" else "sans-serif",
        "font.serif": SERIF,
        "font.sans-serif": SANS,
        "mathtext.fontset": "stix" if family == "serif" else "stixsans",
        # arXiv rejects Type 3 fonts; 42 embeds TrueType outlines.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "figure.dpi": 200,
        "savefig.dpi": 600,
        "savefig.transparent": False,
        "axes.prop_cycle": mpl.cycler(color=CYCLE),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.3,
    })


def figure_grid(nrows: int = 1, ncols: int = 2, width: float = TEXT,
                ratio: float = 0.4, **kwargs):
    """A panel grid at a final printed size, sharing one constrained layout."""
    return plt.subplots(nrows, ncols, figsize=(width, width * ratio),
                        layout="constrained", **kwargs)


def panel_labels(axes, labels=None, weight: str = "bold", pad: float = 2.0) -> None:
    """Label panels (a), (b), ... above each axes' top-left corner."""
    flat = np.ravel(np.asarray(axes, dtype=object)).tolist()
    labels = labels or [f"({chr(ord('a') + i)})" for i in range(len(flat))]
    for ax, text in zip(flat, labels):
        ax.annotate(
            text,
            xy=(0, 1), xycoords="axes fraction",
            xytext=(0, pad), textcoords="offset points",
            ha="left", va="bottom", fontweight=weight,
            fontsize=mpl.rcParams["axes.labelsize"],
        )


def save(fig, stem: str, formats=("pdf", "svg"), close: bool = True) -> list[str]:
    """Write `stem.pdf` for LaTeX and `stem.svg` for preview."""
    paths = []
    for ext in formats:
        path = f"{stem}.{ext}"
        fig.savefig(path, format=ext)
        paths.append(path)
    if close:
        plt.close(fig)
    return paths
