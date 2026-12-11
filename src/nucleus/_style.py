"""Shared matplotlib style for every figure written by nucleus.

Font: Carlito (metric-compatible with Calibri), falling back to Calibri,
then Liberation Sans / DejaVu Sans if neither is installed. TrueType
fonts are embedded as Type 42 so the PDFs stay editable and searchable.

Figure sizes are bounded by an A4 page with 2 cm margins:
    portrait  usable area  ~ 6.7 x 10.1 in
    landscape usable area  ~ 10.1 x 6.7 in
No single figure produced by the pipeline exceeds these.
"""

from __future__ import annotations

import glob
import os
import warnings

import matplotlib as mpl

# Figures are only ever written to files: never open a window.
mpl.use("Agg")

from matplotlib import font_manager

# Carlito Regular/Bold (SIL Open Font License) ship with the package so the
# figures look the same on a cluster node without system fonts.
_BUNDLED_FONT_DIR = os.path.join(os.path.dirname(__file__), "fonts")

FONT_STACK = ["Carlito", "Calibri", "Liberation Sans", "DejaVu Sans"]

# A4 = 8.27 x 11.69 in; 2 cm margins on every side.
A4_PORTRAIT_W = 6.7
A4_PORTRAIT_H = 10.1
A4_LANDSCAPE_W = 10.1
A4_LANDSCAPE_H = 6.7

# Per-figure sizes (inches), all inside the A4 bounds above.
MAP_FIGSIZE = (6.7, 6.0)        # square heatmap + colorbar, portrait width
PS_FIGSIZE = (5.0, 3.8)         # single P(s) panel
COMPARE_FIGSIZE = (10.1, 6.5)   # 2 x 3 comparison, landscape

_applied = False


def _register_bundled_fonts() -> None:
    for path in glob.glob(os.path.join(_BUNDLED_FONT_DIR, "*.ttf")):
        try:
            font_manager.fontManager.addfont(path)
        except Exception:  # unreadable file: fall through to system fonts
            pass


def resolved_font() -> str:
    """Return the first font of FONT_STACK that matplotlib can find."""
    _register_bundled_fonts()
    for name in FONT_STACK:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "sans-serif"


def apply_style() -> None:
    """Set the rcParams once per process. Safe to call from every plot."""
    global _applied
    if _applied:
        return
    _applied = True

    font = resolved_font()
    if font != FONT_STACK[0]:
        warnings.warn(
            f"[style] font '{FONT_STACK[0]}' not found; figures use '{font}'. "
            f"The bundled copy in {_BUNDLED_FONT_DIR} could not be loaded.",
            stacklevel=2,
        )

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.it": f"{font}:italic",
        "mathtext.bf": f"{font}:bold",
        "mathtext.cal": font,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 11,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.3,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })
