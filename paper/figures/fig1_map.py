"""Fig. 1 of the paper: six-axis capability radar of related work and this work.

Each axis scores what a study demonstrates (0, 1, 2), not how well; the caption says so.
Six axes so that the strengths of other studies show too (scale, model-free tuning, logical gain).
  Drift estimation:      0 none, 1 drift compensated without an estimate, 2 physical parameter
  Pulse synthesis:       0 existing settings tuned, 1 circuit parameters output, 2 new waveforms
  Continuous QEC:        0 QEC paused, 1 fresh runs per update, 2 the same QEC keeps running
  Logical gain:          0 not shown, 1 partial (proxy or some regimes), 2 clear logical gain
  Control knobs tuned:   0 one quantity, 1 a few (<= ~15), 2 many (> 100)
  Model-free:            0 needs a physical model, 2 no model needed
Outlines are closed Catmull-Rom curves through the scores (they pass exactly through each score).
Citation numbers are read from paper/main.aux if present, else from cite_numbers.json.
Placements follow the authors' reading of the cited papers.
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / "figures"))
import look  # noqa: E402

look.style(7.0)


AXES = [
    "Drift\nestimation",
    "Pulse\nsynthesis",
    "Continuous\nQEC",
    "Logical\ngain",
    "Control knobs\ntuned",
    "Model-free",
]
# key, label, scores (AXES order), colour
STUDIES = [
    ("Fluhmann2019", r"Fl$\ddot{\rm u}$hmann", [2, 0, 0, 0, 0, 0], "#9E9E9E"),
    ("Kelly2016", "Kelly", [1, 0, 1, 1, 1, 2], "#5B8DB8"),
    ("Sivak2025RL", "Sivak", [1, 0, 1, 2, 2, 2], "#8E7CC3"),
    ("Magann2026", "Magann", [1, 0, 2, 1, 1, 2], "#6CC3D5"),
    ("Puviani2025", "Puviani", [0, 1, 2, 2, 1, 0], "#E39B6B"),
]
OURS = [2, 2, 2, 1, 0, 0]
GREEN = "#1B7F4B"
R0 = 0.45  # radius of score 0
N = len(AXES)
ANG = np.pi / 2 - np.arange(N) * 2 * np.pi / N


def cite_numbers():
    aux = PAPER / "main.aux"
    if not aux.exists():  # no LaTeX build here: use the reference numbers of the paper
        return json.loads((Path(__file__).resolve().parent / "cite_numbers.json").read_text())
    return dict(re.findall(r"\\bibcite\{([^}]+)\}\{(\d+)\}", aux.read_text()))


def smooth(scores, jitter=0.0, k=24, tension=0.0):
    """Closed Catmull-Rom curve through the score points."""
    r = R0 + np.asarray(scores, float) + jitter
    p = np.c_[r * np.cos(ANG), r * np.sin(ANG)]
    out = []
    for i in range(N):
        p0, p1, p2, p3 = p[i - 1], p[i], p[(i + 1) % N], p[(i + 2) % N]
        m1, m2 = tension * (p2 - p0), tension * (p3 - p1)
        t = np.linspace(0, 1, k, endpoint=False)[:, None]
        h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
        h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
        out.append(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2)
    c = np.vstack(out + [p[:1]])
    return c[:, 0], c[:, 1], p


def main():
    num = cite_numbers()
    fig, ax = plt.subplots(figsize=(3.45, 3.55))
    ax.set_aspect("equal")
    ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 361)
    for lev in (0, 1, 2):
        r = R0 + lev
        ax.plot(r * np.cos(th), r * np.sin(th), color="#E3E3E3", lw=0.6, zorder=0)
    rmax = R0 + 2
    for a, lab in zip(ANG, AXES, strict=True):
        ax.plot([0, rmax * np.cos(a)], [0, rmax * np.sin(a)], color="#E3E3E3", lw=0.6, zorder=0)
        ax.text(
            (rmax + 1.2) * np.cos(a),
            (rmax + 0.62) * np.sin(a),
            lab,
            ha="center",
            va="center",
            fontsize=6.2,
            color="#333333",
            linespacing=1.05,
            bbox={
                "boxstyle": "round,pad=0.35,rounding_size=0.6",
                "fc": "#F4F7FA",
                "ec": "#C9D3DD",
                "lw": 0.6,
            },
        )
    for i, (key, lab, sc, col) in enumerate(STUDIES):
        x, y, _ = smooth(sc, jitter=0.04 * (i - 2))
        ax.fill(x, y, color=col, alpha=0.07, lw=0, zorder=1)
        ax.plot(
            x,
            y,
            color=col,
            lw=0.9,
            alpha=0.85,
            label=f"{lab} [{num[key]}]",
            zorder=2,
            solid_joinstyle="round",
        )
    x, y, p = smooth(OURS)
    ax.fill(x, y, color=GREEN, alpha=0.22, lw=0, zorder=3)
    ax.plot(
        x, y, color=GREEN, lw=2.0, label="GKPTune (this work)", zorder=4, solid_joinstyle="round"
    )
    ax.plot(p[:, 0], p[:, 1], "o", ms=3.8, color=GREEN, zorder=5)
    lim = rmax + 1.6
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim + 0.1, lim - 0.05)
    leg = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=2,
        frameon=False,
        fontsize=6.2,
        handlelength=1.6,
        columnspacing=1.1,
        handletextpad=0.4,
    )
    for t in leg.get_texts():
        if t.get_text().startswith("GKPTune"):
            t.set_fontweight("bold")
            t.set_color(GREEN)
    look.gloss(fig)
    fig.savefig(PAPER / "fig1_map.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(PAPER / "fig1_map.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("saved", PAPER / "fig1_map.pdf")


main()
