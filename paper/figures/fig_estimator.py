# ruff: noqa
"""Generate the conceptual GKPTune estimator diagram.
The displayed bit strings and likelihood/posterior maps are illustrative.
Requires NumPy and Matplotlib. Outputs PDF and PNG beside this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update(
    {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.7}
)
fig = plt.figure(figsize=(7.15, 2.58), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 715)
ax.set_ylim(0, 258)
ax.axis("off")
navy = "#18384B"
blue = "#28799B"
teal = "#237C68"
light = "#E9F1F4"
grey = "#536470"
border = "#BECBD0"


def txt(x, y, s, fs=8, c=navy, ha="left", w="normal"):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va="center", weight=w)


def arrow(x1, y1, x2, y2, color=grey):
    ax.add_patch(
        FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1, color=color)
    )


# headings
txt(13, 240, "(a)  Reset record", 9, w="bold")
txt(252, 240, "(b)  Likelihood scores", 9, w="bold")
txt(500, 240, "(c)  Bayesian update", 9, w="bold")
# Group 6-bit strings with labeled cycle brackets
x0 = 19
cw = 23
gap = 4
pairgap = 8
xs = [x0 + j * (cw + gap) + (j // 2) * pairgap for j in range(6)]
for i in range(3):
    l = xs[2 * i]
    r = xs[2 * i + 1] + cw
    txt((l + r) / 2, 215, f"Cycle {i + 1}", 7, ha="center")
    ax.plot([l, l, r, r], [207, 210, 210, 207], lw=0.6, c=grey)
for k, row in enumerate([[0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1]]):
    y = 184 - k * 25
    for j, v in enumerate(row):
        ax.add_patch(
            FancyBboxPatch(
                (xs[j], y - 9),
                cw,
                18,
                boxstyle="round,pad=0,rounding_size=2",
                fc=blue if v else light,
                ec=border,
                lw=0.6,
            )
        )
        txt(xs[j] + cw / 2, y, "−1" if v else "+1", 7.5, "white" if v else navy, "center", w="bold")
txt(103, 113, "…", 12, ha="center")
txt(103, 95, "250 windows per block", 7.5, ha="center", w="bold")
txt(103, 83, "Count the 64 possible patterns", 7, ha="center")
ax.add_patch(Rectangle((20, 64), 10, 9, fc=light, ec=border, lw=0.6))
txt(34, 68, "No click", 6.7)
ax.add_patch(Rectangle((100, 64), 10, 9, fc=blue, ec=border, lw=0.6))
txt(114, 68, "Click", 6.7)
# (b) left: stack of the 64 stored pattern maps (illustrative), right: combined likelihood score
lcmap = LinearSegmentedColormap.from_list("likelihood", ["#EDF3F6", "#9CC5D7", "#28799B"])
sn, ss = 7, 6.5  # cells per side, cell size of the small pattern maps
sx, sy = 246, 104  # lower-left corner of the back map
peaks = [(1.2, 4.8), (5.2, 0.9), (3.3, 3.0)]  # back to front, different pattern maps
for d, (pi, pj) in enumerate(peaks):
    ox, oy = sx + d * 7, sy + (2 - d) * 7
    for i in range(sn):
        for j in range(sn):
            v = np.exp(-((i - pi) ** 2 / 4.5 + (j - pj) ** 2 / 4.5))
            ax.add_patch(
                Rectangle(
                    (ox + i * ss, oy + j * ss), ss, ss, fc=lcmap(0.85 * v), ec="white", lw=0.5
                )
            )
    ax.add_patch(Rectangle((ox, oy), sn * ss, sn * ss, fill=False, ec=border, lw=0.6))
txt(sx + 29, 182, "64 pattern maps", 6.8, ha="center")
txt(sx + 29, 172, "(one per pattern)", 6.3, ha="center", c=grey)
txt(sx + 29, 92, "Pattern 1 ... 64", 6.3, ha="center", c=grey)
arrow(sx + 64, 149, sx + 122, 149)
txt(sx + 90, 139, "Count-weighted", 5.5, ha="center")
txt(sx + 90, 130, "likelihood", 5.5, ha="center")
gx = 384
gy = 91
step = 13
n = 7
for i in range(n):
    for j in range(n):
        v = np.exp(-((i - 4.5) ** 2 / 4.8 + (j - 2.3) ** 2 / 3.6))
        ax.add_patch(
            Rectangle((gx + i * step, gy + j * step), step, step, fc=lcmap(v), ec="white", lw=0.8)
        )
w = n * step
arrow(gx - 4, gy - 3, gx - 4, gy + w + 6)
arrow(gx - 5, gy - 4, gx + w + 7, gy - 4)
txt(gx + w / 2, 71, "Detuning", 7.5, ha="center")
ax.text(
    gx - 9,
    gy + w / 2,
    "Drive scale",
    fontsize=7.5,
    rotation=90,
    ha="center",
    va="center",
    color=navy,
)
txt(gx + w / 2, 200, "Combined score", 6.8, ha="center")
txt(366, 58, "One set per noise scale and applied dither", 6.8, ha="center", c=grey)
# relationship a to b
arrow(207, 149, 241, 149)
txt(224, 161, "Count", 6.5, ha="center")
# Bayesian update grid and previous prior
px = 540
py = 91
# normalized heatmap schematic, avoid quantitative value, ideal maximum at i4 j2
cmap = LinearSegmentedColormap.from_list("prob", ["#EDF4F2", "#8BCABB", "#237C68"])
for i in range(n):
    for j in range(n):
        v = np.exp(-((i - 4.0) ** 2 / 2.6 + (j - 2.0) ** 2 / 1.9))
        ax.add_patch(
            Rectangle((px + i * step, py + j * step), step, step, fc=cmap(v), ec="white", lw=0.8)
        )
ax.add_patch(Rectangle((px + 4 * step, py + 2 * step), step, step, fill=False, ec=navy, lw=1.5))
txt(px + 4.5 * step, py + 2.5 * step, "×", 11, "white", "center", w="bold")
arrow(px - 4, py - 3, px - 4, py + n * step + 6)
arrow(px - 5, py - 4, px + n * step + 7, py - 4)
txt(px + 59, 71, "Detuning", 7.5, ha="center")
ax.text(
    px - 17, py + 59, "Drive scale", fontsize=7.5, rotation=90, ha="center", va="center", color=navy
)
txt(px + 59, 58, "Posterior probability", 6.8, ha="center", c=grey)
txt(px + 59, 218, "Previous belief × likelihood", 7, ha="center")
arrow(482, 149, 518, 149)
txt(500, 159, "Update", 7, ha="center")
# bottom output

ax.add_patch(
    FancyBboxPatch(
        (506, 10), 200, 29, boxstyle="round,pad=0,rounding_size=3", fc="#E6F4EF", ec=teal, lw=0.7
    )
)
txt(606, 29, "Posterior maximum", 7, ha="center", w="bold", c=teal)
txt(606, 19, "Updated detuning estimate", 7, ha="center", c=teal)
# explanatory note
txt(14, 24, "Illustrative records and probability grids", 6.8, c=grey)
out = Path(__file__).resolve().parent.parent
fig.savefig(out / "fig_estimator.pdf", bbox_inches=None)
