# ruff: noqa: E501
"""Robustness figure: fixed pulse vs regenerated pulse under a drive-scale or detuning
change (closed, full multi-ion model, uni_v5 last + 20 refinement steps, 6 points per gate).

Data: analysis/robust_v5/data/rob5_compact.json (analysis/robust_v5/summarize.py). Writes paper/fig_robust.pdf/png and paper/figures/numbers_fig_robust.md.

    .venv/bin/python paper/figures/fig_robust.py [--form r20|raw]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import look  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGDIR = Path(__file__).resolve().parent
PAPER = FIGDIR.parent
ROOT = PAPER.parent
SRC = ROOT / "analysis/robust_v5/data/rob5_compact.json"
FULL_W = 7.16
GREEN, BLUE, LAVENDER, ORANGE, GRAY = "#1B7F4B", "#5B8DB8", "#8E7CC3", "#E39B6B", "#555555"
GATES = ("CD", "CDB", "CR", "CS")
GNAME = {"CD": "Small CD", "CDB": "Large CD", "CR": "CR", "CS": "CS"}
CASES = {
    "nominal": dict(color=LAVENDER, label="nominal pulse, nominal hardware"),
    "fixed": dict(color=ORANGE, label="same pulse, changed hardware"),
    "regen": dict(color=GREEN, label="new pulse for the changed hardware"),
}
YMIN = 1e-6


def style():
    look.style(8.0)


def inf(F):
    return np.maximum(1.0 - np.asarray(F, float), YMIN)


def series(r, kind, form):
    s = r["scans"][kind]
    e = np.r_[np.asarray(s["e"], float), 0.0]
    o = np.argsort(e)
    f0 = r["nominal"][form]
    fixed = np.r_[s["fixed"][form], f0][o]
    regen = np.r_[s["regen"][form], f0][o]
    ok = np.r_[s["in_range"], True][o]
    return e[o], fixed, regen, ok, f0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--form", default="r20", choices=("r20", "raw"))
    a = ap.parse_args()
    style()
    D = json.loads(SRC.read_text())["points"]
    fig, axs = plt.subplots(2, 4, figsize=(FULL_W, 3.3), sharey=True)
    num = [f"# numbers_fig_robust ({'+ 20 refinement steps' if a.form == 'r20' else 'raw model'})\n",
           f"Source: `{SRC.relative_to(ROOT)}` (analysis/robust_v5). Closed, full multi-ion model, "
           "hidden error, 6 points per gate. Detuning scored in the true motional frame. Thin lines = single points, "
           "thick = median over points; hollow marker = told input outside the trained range (case 3 only).\n"]  # fmt: skip
    for i, (kind, xl) in enumerate(
        (("drive", "drive-scale error (%)"), ("delta", "detuning error (%)"))
    ):
        for j, g in enumerate(GATES):
            ax = axs[i, j]
            rs = [r for r in D.values() if r["gate"] == g and r["scans"].get(kind, {}).get("e")]
            allf, allr, alln = [], [], []
            for r in rs:
                e, fx, rg, ok, f0 = series(r, kind, a.form)
                ax.plot(e, inf(fx), color=CASES["fixed"]["color"], lw=0.5, alpha=0.45)
                ax.plot(e, inf(rg), color=CASES["regen"]["color"], lw=0.5, alpha=0.45)
                if (~ok).any():
                    ax.plot(e[~ok], inf(rg[~ok]), ls="none", marker="o", ms=2.6, mfc="white",
                            mec=CASES["regen"]["color"], mew=0.6)  # fmt: skip
                allf.append(fx)
                allr.append(np.where(ok, rg, np.nan))
                alln.append(f0)
                num.append(f"- {kind} {g} {r['id']}: e % {[float(v) for v in np.round(e, 4)]}; 1-F fixed {[f'{v:.2e}' for v in 1 - fx]}; "
                           f"1-F regen {[f'{v:.2e}' for v in 1 - rg]}; in range {list(map(bool, ok))}")  # fmt: skip
            if not rs:
                continue
            ax.plot(e, inf(np.median(allf, 0)), color=CASES["fixed"]["color"], lw=1.6)
            # median only where all points have an in-range value (no change of point set along the curve)
            ax.plot(e, inf(np.median(allr, 0)), color=CASES["regen"]["color"], lw=1.6)
            ax.axhline(
                max(1 - float(np.median(alln)), YMIN),
                color=CASES["nominal"]["color"],
                lw=1.1,
                ls="--",
            )
            ax.axhline(0.01, color=GRAY, lw=0.6, ls=":")
            ax.set_yscale("log")
            if kind == "delta":
                ax.set_xscale("symlog", linthresh=0.1, linscale=0.3)
                ax.set_xticks([-2, -0.5, 0, 0.5, 2])
                ax.set_xticklabels(["$-2$", "$-0.5$", "0", "0.5", "2"])
                ax.set_xticks([-1, -0.25, -0.1, 0.1, 0.25, 1], minor=True)
                ax.xaxis.set_minor_formatter(plt.NullFormatter())
            else:
                ax.set_xticks([-5, -2, 0, 2, 5])
                ax.set_xticklabels(["$-5$", "$-2$", "0", "2", "5"])
            ax.set_xlabel(xl)
            if i == 0:
                ax.set_title(GNAME[g])
            if j == 0:
                ax.set_ylabel("gate infidelity $1-F$")
    axs[0, 0].set_ylim(YMIN * 0.7, 1.0)
    h = [
        plt.Line2D([], [], color=c["color"], lw=1.6, ls="--" if k == "nominal" else "-")
        for k, c in CASES.items()
    ]
    h.append(plt.Line2D([], [], ls="none", marker="o", ms=3, mfc="white", mec=GREEN, mew=0.6))
    h.append(plt.Line2D([], [], color=GRAY, lw=0.6, ls=":"))
    fig.legend(h, [c["label"] for c in CASES.values()] + ["told input outside trained range", "$F = 0.99$"], loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, -0.06))  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=0.8, w_pad=0.6)
    stem = "fig_robust" if a.form == "r20" else "fig_robust_raw"
    look.gloss(fig)
    fig.savefig(PAPER / f"{stem}.pdf")
    fig.savefig(PAPER / f"{stem}.png", dpi=300)
    plt.close(fig)
    (FIGDIR / f"numbers_{stem}.md").write_text("\n".join(num) + "\n")
    print("wrote", PAPER / f"{stem}.pdf")


if __name__ == "__main__":
    main()
