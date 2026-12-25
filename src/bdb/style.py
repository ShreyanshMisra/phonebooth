"""Locked Research / Academic Monograph theme shared by every static figure.

Warm paper canvas, crisp white axes, cobalt primary signal, rust warnings,
and ochre iso-force callouts. Import as ``phonebooth.style``.
"""

from pathlib import Path

import matplotlib
from matplotlib import font_manager

FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"


def _register_fonts():
    """Register the bundled open-source Google Fonts TTFs with matplotlib."""
    if FONT_DIR.is_dir():
        for ttf in sorted(FONT_DIR.glob("*.ttf")):
            font_manager.fontManager.addfont(str(ttf))


_register_fonts()

PALETTE = {
    "paper": "#FAF9F6",
    "panel": "#FFFFFF",
    "ink": "#181B20",
    "muted": "#555E6B",
    "grid": "#E3E6EB",
    "cobalt": "#1B4F72",
    "cobalt_bright": "#2563EB",
    "rust": "#B93829",
    "ochre": "#B7791F",
    "slate_light": "#CBD5E1",
}

SERIF = ["Source Serif 4", "Georgia", "DejaVu Serif"]
SANS = ["IBM Plex Sans", "DejaVu Sans"]
MONO = ["IBM Plex Mono", "DejaVu Sans Mono"]


def apply_academic_style():
    """Configure matplotlib.rcParams for the monograph look."""
    p = PALETTE
    matplotlib.rcParams.update(
        {
            "figure.facecolor": p["paper"],
            "axes.facecolor": p["panel"],
            "savefig.facecolor": p["paper"],
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
            "figure.dpi": 100,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.linewidth": 0.8,
            "axes.edgecolor": p["muted"],
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": p["grid"],
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "text.color": p["ink"],
            "axes.labelcolor": p["muted"],
            "xtick.color": p["muted"],
            "ytick.color": p["muted"],
            "font.family": "sans-serif",
            "font.sans-serif": SANS,
            "font.serif": SERIF,
            "font.monospace": MONO,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
        }
    )


def add_editorial_header(fig, title, subtitle):
    """Left-aligned serif title with a muted sans subtitle."""
    p = PALETTE
    fig.text(
        0.01,
        0.97,
        title,
        ha="left",
        va="top",
        fontsize=15,
        fontfamily=SERIF,
        fontweight="bold",
        color=p["ink"],
    )
    fig.text(
        0.01,
        0.925,
        subtitle,
        ha="left",
        va="top",
        fontsize=10,
        fontfamily=SANS,
        color=p["muted"],
    )


def add_source_footer(fig, text):
    """Subtle bottom-left footnote."""
    fig.text(
        0.01,
        0.01,
        text,
        ha="left",
        va="bottom",
        fontsize=8,
        fontfamily=SANS,
        color=PALETTE["muted"],
    )
