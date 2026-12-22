"""Shared look for all paper figures (journal style: sans-serif type, bold panel letters,
bold panel titles, shaded "sphere" markers, light dotted guides).

Use in every figure script:
    import look
    look.style()            # before any plt.figure
    look.panel(ax, "a")     # bold panel letter
    look.gloss(fig)         # just before saving: shade every marker
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.transforms as mt
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

SANS = ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]


def style(base=7.0):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": SANS,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "mathtext.sf": "Liberation Sans",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": True,
            "font.size": base,
            "axes.labelsize": base,
            "axes.titlesize": base + 0.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": base - 0.5,
            "ytick.labelsize": base - 0.5,
            "legend.fontsize": base - 0.5,
            "legend.edgecolor": "0.75",
            "legend.fancybox": False,
            "legend.framealpha": 1.0,
            "patch.linewidth": 0.6,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "0.15",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "grid.color": "0.82",
            "grid.linestyle": ":",
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def panel(ax, letter, x=-0.10, y=1.04, size=9.0, **kw):
    """Bold lower-case panel letter at the top left of `ax` (axes coordinates)."""
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=size,
        fontweight="bold",
        **kw,
    )


def _dark(c, f=0.55):
    r, g, b, a = to_rgba(c)
    return (r * f, g * f, b * f, a)


def _skip(m):
    return m in (None, "None", "none", "", " ", ",", ".", "|", "_", "+", "x", "1", "2", "3", "4")


def gloss(fig, shine=0.6, scale=0.42):
    """Give every filled marker a darker rim and a small white highlight (sphere look)."""
    for ax in fig.axes:
        for ln in list(ax.lines):
            m, ms = ln.get_marker(), ln.get_markersize()
            fc = ln.get_markerfacecolor()
            if _skip(m) or ms < 2.5 or fc in ("none", "None") or to_rgba(fc)[3] == 0:
                continue
            ln.set_markeredgecolor(_dark(fc))
            ln.set_markeredgewidth(0.45)
            d = 0.17 * ms / 72
            off = mt.ScaledTranslation(-d, d, fig.dpi_scale_trans)
            x, y = ln.get_data()
            h = Line2D(
                x,
                y,
                ls="none",
                marker=m,
                ms=ms * scale,
                mfc=(1, 1, 1, shine),
                mec="none",
                transform=ln.get_transform() + off,
                zorder=ln.get_zorder() + 0.01,
            )
            h.set_clip_on(ln.get_clip_on())
            ax.add_artist(h)
            if ln.get_clip_on():
                h.set_clip_path(ax.patch)
        for co in list(ax.collections):
            if type(co) is not PathCollection or len(co.get_offsets()) == 0:
                continue
            fcs = co.get_facecolors()
            if len(fcs) == 0 or all(f[3] == 0 for f in fcs):
                continue
            co.set_edgecolors([_dark(f) for f in fcs])
            co.set_linewidths(0.45)
            sz = co.get_sizes()
            ms = float(sz.mean()) ** 0.5 if len(sz) else 5.0
            if ms < 2.5:
                continue
            d = 0.17 * ms / 72
            off = mt.ScaledTranslation(-d, d, fig.dpi_scale_trans)
            h = PathCollection(
                co.get_paths(),
                sizes=sz * scale**2,
                offsets=co.get_offsets(),
                offset_transform=co.get_offset_transform() + off,
                facecolors=(1, 1, 1, shine),
                edgecolors="none",
                transform=co.get_transform(),
                zorder=co.get_zorder() + 0.01,
            )
            h.set_clip_on(co.get_clip_on())
            ax.add_collection(h, autolim=False)
            if co.get_clip_on():
                h.set_clip_path(ax.patch)
