# ruff: noqa: E501
"""Sec. V main figure and the appendix table, both from paper/figures/main_results.json.

(a) mean logical error per cycle (log axis) for GKPTune and periodic lab recalibration,
joined per operating condition; (b) R = eps_periodic / eps_ours with its 90 % paired bootstrap
interval, vertical line at 1. Rows grouped by run length. Missing values (null) are left blank and
marked "pending". Also writes paper/tab_main.tex (the appendix table) from the same data.

    .venv/bin/python paper/figures/fig_main.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import look  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
TABLE = r"""\begin{table*}[t]
  \caption{Logical error per cycle $\bar\epsilon_L$ ($\times10^{-3}$), averaged over test states and 30 paired
  test seeds. For each operating condition, the periodic recalibration interval was selected on tuning
  seeds 100--103. Lab scores count logical error during error correction only, without a cost for pauses.
  The filtered lab splits the same dead time into probes of the listed length. $R_{\rm p}$ and
  $R_{\rm f}$ are the mean over seeds of the periodic method and of the filtered lab, divided by the mean
  over seeds of GKPTune, so $R>1$ means a lower logical error for GKPTune. The 90\,\%
  bootstrap intervals resample matched seeds across methods.}
  \label{tab:main}
  \centering
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{lcccccccccccc}
    \hline
    Duration & $k$ & Accuracy & Interval & Probe & GKPTune & SPSA & Periodic & Filtered & Fixed & Oracle & $R_{\rm p}$ [90\,\%] & $R_{\rm f}$ [90\,\%] \\
    & & (Hz) & (s) & (s) & & & & lab & & & & \\
    \hline
    @@ROWS@@
    \hline
  \end{tabular}
\end{table*}"""
GREEN, BLUE, GRAY, LAV = "#111111", "#0072B2", "#888888", "#E69F00"
look.style(8.0)


def fmt(x, nd=4):
    return "--" if x is None else f"{x:.{nd}g}"


def label(r):
    iv = "--" if r["interval"] is None else f"{r['interval']} s"
    kk = "no noise" if r["k"] == "0" else f"$k$ = {r['k']}"
    return f"{r['dur']}, {kk}, {r['acc']} Hz, {iv}"


def main():
    rows = json.loads((HERE / "main_results.json").read_text())["rows"]
    n = len(rows)
    # y positions with a gap between the 10-min and 1-h groups (top to bottom)
    y, pos = [], 0.0
    for i, r in enumerate(rows):
        if i and r["dur"] != rows[i - 1]["dur"]:
            pos += 0.8
        y.append(-pos)
        pos += 1.0
    y = np.array(y)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.16, 3.0), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]}
    )
    for yi, r in zip(y, rows, strict=True):
        o = r["ours"] * 1e-3
        p = None if r["periodic"] is None else r["periodic"] * 1e-3
        if p is not None:
            a.plot([o, p], [yi, yi], color=GRAY, lw=0.7, zorder=1)
            a.plot(p, yi, "o", color=BLUE, ms=5, zorder=2)
        a.plot(r["filt"] * 1e-3, yi, "D", color=LAV, ms=4.2, zorder=2)
        a.plot(o, yi, "o", color=GREEN, ms=5, zorder=3)
        b.errorbar(
            r["Rf"], yi - 0.2, xerr=[[r["Rf"] - r["Rf_lo"]], [r["Rf_hi"] - r["Rf"]]],
            fmt="D", color=LAV, ms=3.8, elinewidth=0.9, capsize=2,
        )  # fmt: skip
        if r["R"] is not None:
            b.errorbar(
                r["R"], yi + 0.2, xerr=[[r["R"] - r["R_lo"]], [r["R_hi"] - r["R"]]],
                fmt="o", color=BLUE, ms=4.5, elinewidth=0.9, capsize=2,
            )  # fmt: skip
        else:
            b.text(1.0, yi, "pending", ha="center", va="center", color=GRAY, fontsize=7.8)
    a.set_xscale("log")
    a.set_xlabel(r"logical error per cycle $\bar\epsilon_L$")
    a.set_yticks(y)
    a.set_yticklabels([label(r) for r in rows])
    a.plot([], [], "o", color=GREEN, ms=5, mec="#000000", mew=0.45, label="GKPTune")
    a.plot([], [], "o", color=BLUE, ms=5, mec="#004A75", mew=0.45, label="periodic lab")
    a.plot([], [], "D", color=LAV, ms=4.2, mec="#9A6A00", mew=0.45, label="filtered lab")
    a.legend(
        frameon=True,
        loc="upper center",
        fontsize=8.0,
        ncol=3,
        columnspacing=1.0,
        handletextpad=0.2,
        bbox_to_anchor=(0.5, 1.22),
    )
    look.panel(a, "a", x=-0.02, y=1.03)
    b.axvline(1.0, color=GRAY, lw=0.8, ls="--")
    b.set_xscale("log")
    b.set_xlabel(r"$R=\bar\epsilon_{L,\rm lab}/\bar\epsilon_{L,\rm GKPTune}$ (90 % CI)")
    look.panel(b, "b", x=-0.02, y=1.03)
    b.plot([], [], "o", color=BLUE, ms=5, mec="#004A75", mew=0.45, label=r"$R_{\rm p}$ (periodic lab)")
    b.plot([], [], "D", color=LAV, ms=4.2, mec="#9A6A00", mew=0.45, label=r"$R_{\rm f}$ (filtered lab)")
    b.legend(
        frameon=True,
        loc="upper center",
        fontsize=8.0,
        ncol=2,
        columnspacing=1.0,
        handletextpad=0.2,
        bbox_to_anchor=(0.5, 1.22),
    )
    lo = min(
        [r["R_lo"] for r in rows if r["R_lo"] is not None] + [r["Rf_lo"] for r in rows] + [0.8]
    )
    hi = max([r["R_hi"] for r in rows if r["R_hi"] is not None] + [1.5])
    b.set_xlim(lo / 1.1, hi * 1.1)
    ticks = [t for t in (0.5, 0.8, 1, 1.5, 2, 3, 5, 10, 20) if lo / 1.1 <= t <= hi * 1.1]
    b.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    b.text(0.02, 1.03, "lab lower error", transform=b.transAxes, fontsize=7.2, color=GRAY)
    b.text(
        0.98,
        1.03,
        "GKPTune lower error",
        transform=b.transAxes,
        fontsize=7.2,
        color=GRAY,
        ha="right",
    )
    for ax in (a, b):
        ax.grid(axis="x")
    fig.tight_layout(pad=0.3)
    look.gloss(fig)
    fig.savefig(PAPER / "fig_main.pdf")
    fig.savefig(PAPER / "fig_main.png", dpi=300)
    # table rows from the same data
    lines = []
    for i, r in enumerate(rows):
        if i and r["dur"] != rows[i - 1]["dur"]:
            lines.append("    \\hline")
        iv = "--" if r["interval"] is None else str(r["interval"])
        rr = "--" if r["R"] is None else f"{r['R']:.3g} [{r['R_lo']:.3g}, {r['R_hi']:.3g}]"
        rf = f"{r['Rf']:.3g} [{r['Rf_lo']:.3g}, {r['Rf_hi']:.3g}]"
        lines.append(
            f"    {r['dur']} & {r['k']} & {r['acc']} & {iv} & {r['filt_probe']:g} & {fmt(r['ours'])} & {fmt(r['spsa'])}"
            f" & {fmt(r['periodic'])} & {fmt(r['filt'])} & {fmt(r['fixed'])} & {fmt(r['oracle'])} & {rr} & {rf} \\\\"
        )
    table = TABLE.replace("@@ROWS@@", "\n".join(lines).strip())
    (PAPER / "tab_main.tex").write_text(
        "% generated by paper/figures/fig_main.py from main_results.json\n" + table + "\n"
    )
    print(f"saved {PAPER / 'fig_main.pdf'} and tab_main.tex ({n} rows)")


main()
