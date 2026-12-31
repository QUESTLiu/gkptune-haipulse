# ruff: noqa: E501
"""App. B: time to the target fidelity for the first pulse on a new trap (fresh-trap benchmark).

Closed, calibrated eta, Omega, delta given (told = true), 12 fresh axial traps (N 2-4) per gate,
seed 20261204 (analysis/speed_final/points.json). Model + refinement vs random-start GRAPE, on the
GPU (NVIDIA RTX 4060 Ti, one run per GPU) and on one CPU core (AMD EPYC 9115, 16 runs per node).
Clock: effective-model build + loss compilation included for both methods (model load excluded).
Time to target = first time the method's own effective-model F reaches the target; the crossing
pulse counts only if its full-model F >= target - 2e-4 (make_final.t_cross). Targets F 0.999
(large CD 0.99). Caps: GPU model 10 min, GRAPE 20 min; CPU model 30 min, GRAPE 2 h.
Source table: analysis/figures_paper/final/numbers_speed.md, scenario (i).

    .venv/bin/python paper/figures/fig_synth_ttt.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import synth_common as S

CAPS = {("gpu", "net"): 600, ("gpu", "grape"): 1200, ("cpu", "net"): 1800, ("cpu", "grape"): 7200}


def collect(SF):
    out = {}
    for dev in ("gpu", "cpu"):
        for g in S.GATES:
            tg = S.TARGET[g]
            ids = sorted(i for i, p in SF.MAIN.items() if p["gate"] == g)
            for arm in ("net", "grape"):
                t = [SF.t_cross(SF.run(dev, arm, pid), tg, SF.judge(pid), dev, arm) for pid in ids]
                out[(dev, g, arm)] = np.array(t, float)
    return out


def main():
    S.style()
    SF = S.speed_final()
    T = collect(SF)
    N = S.Numbers(
        "fig_synth_ttt",
        "Closed, told hw, 12 fresh traps per gate; time to target (median over reached / reached "
        "count). Check against analysis/figures_paper/final/numbers_speed.md scenario (i).",
    )
    fig, axs = plt.subplots(1, 2, figsize=(S.COL_W, 2.55), sharey=True)
    lo, hi = 3.0, 7200 * 6.0
    for ax, dev in zip(axs, ("gpu", "cpu"), strict=True):
        ynr = 7200 * 1.55  # row for 'not reached'
        ax.axhspan(7200 * 1.2, hi, color="0.93", zorder=0, lw=0)
        for c, g in enumerate(S.GATES):
            for j, (arm, key) in enumerate((("net", "refined"), ("grape", "grape"))):
                t = T[(dev, g, arm)]
                if np.isnan(t).any():
                    raise SystemExit(f"missing run {dev} {g} {arm}")
                st = S.METHOD[key]
                x = (
                    c
                    + (j - 0.5) * 0.36
                    + np.random.default_rng(c * 7 + j).uniform(-0.07, 0.07, len(t))
                )
                ok = np.isfinite(t)
                ax.scatter(x[ok], t[ok], s=7, color=st["color"], marker=st["marker"], lw=0.3,
                           edgecolor="k", zorder=3, label=st["label"] if c == 0 else None)  # fmt: skip
                ax.scatter(x[~ok], np.full((~ok).sum(), ynr), s=7, color=st["color"],
                           marker=st["marker"], lw=0.3, edgecolor="k", zorder=3, alpha=0.6)  # fmt: skip
                if ok.sum() * 2 > len(t):  # median over all (not reached = inf) is finite
                    med = np.median(t)
                    ax.plot([c + (j - 0.5) * 0.36 - 0.13, c + (j - 0.5) * 0.36 + 0.13], [med] * 2,
                            color="k", lw=0.8, zorder=4)  # fmt: skip
                else:
                    med = np.inf
                ax.text(c + (j - 0.5) * 0.36, lo * 1.12, f"{ok.sum()}", ha="center", va="bottom",
                        fontsize=6.6, color=st["color"])  # fmt: skip
                N.add(f"{dev} {S.GNAME[g]} {st['label']}: reached / median time (all 12, inf = not reached) / max reached",
                      f"{ok.sum()}/{len(t)}, {S.fmt_t(med)}, {S.fmt_t(t[ok].max()) if ok.any() else '-'}",
                      f"run_{dev}/{arm}/<pid>.json + judge (make_final.t_cross, target {S.TARGET[g]})")  # fmt: skip
        ax.text(3.6, 7200 * 3.8, "not reached", fontsize=6.6, color=S.GRAY, ha="right", va="center")
        S.time_axis(ax, lo, hi)
        ax.set_xticks(range(4), [S.GSHORT[g] for g in S.GATES])
        ax.set_xlim(-0.55, 3.65)
        ax.set_title(S.HW[dev], fontsize=8.0)
    axs[0].set_ylabel("time to target fidelity")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0, 1, 0.9))
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7.0, handletextpad=0.2,
               columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    S.save(fig, "fig_synth_ttt")
    N.note("Small numbers at the bottom: instances reaching the target within the cap (of 12). "
           "Bars: median over all 12 (drawn only when more than half reached).")  # fmt: skip
    N.write()


if __name__ == "__main__":
    main()
