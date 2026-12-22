# ruff: noqa: E501
"""Sec. III, Table I as a figure: full-model gate infidelity on 12 fresh trap instances per gate family.

Closed, calibrated eta, Omega, delta given to every method (told = true), axial chains N 2-4 never
used in training (analysis/speed_final/points.json, seed 20261204), all pulses scored in the full
multi-ion model (judge files). Methods (GPU runs, NVIDIA RTX 4060 Ti):
  raw      one forward pass of the synthesizer (uni_v5 last.pkl), judge label gpu/net/step0
  refined  best pulse of model + refinement within 10 min, judge label gpu/net/final
  GRAPE    best random-start GRAPE pulse within 20 min, judge label gpu/grape/final
  --steps  adds + 5 / + 20 refinement steps (gpu/net/step5, step20; a run that stopped earlier
           uses its final pulse, as make_final.closed_table)
Source table: analysis/figures_paper/final/numbers_speed.md "Closed fidelity vs GRAPE".

    .venv/bin/python paper/figures/fig_synth_fid.py [--steps] [--column]
"""

from __future__ import annotations

import argparse

import numpy as np
import synth_common as S

FLOOR = 1e-5


def collect(SF, labels):
    data = {}
    for g in S.GATES:
        ids = sorted(i for i, p in SF.MAIN.items() if p["gate"] == g)
        for key, lab in labels:
            F = []
            for pid in ids:
                J = SF.judge(pid)
                q = SF.full_of(J, lab)
                if q is None and lab.endswith(("step5", "step20")):
                    q = SF.full_of(J, "gpu/net/final")
                if q is None:
                    raise SystemExit(f"missing {lab} for {pid}")
                F.append(q["F_full"])
            data[(g, key)] = np.array(F)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", action="store_true", help="also show + 5 / + 20 refinement steps")
    ap.add_argument("--column", action="store_true", help="column width (2 x 2 panels)")
    a = ap.parse_args()
    S.style()
    SF = S.speed_final()
    labels = [("raw", "gpu/net/step0")]
    if a.steps:
        labels += [("r5", "gpu/net/step5"), ("r20", "gpu/net/step20")]
    labels += [("refined", "gpu/net/final"), ("grape", "gpu/grape/final")]
    style = dict(S.METHOD)
    style["r5"] = dict(color=S.GREEN, marker="v", label="+ 5 steps")
    style["r20"] = dict(color=S.GREEN, marker="P", label="+ 20 steps")
    tick = {
        "raw": "Raw",
        "r5": "+5",
        "r20": "+20",
        "refined": "Refined",
        "grape": "GRAPE",
    }
    if a.steps:
        tick.update(refined="Ref.", grape="GRAPE")
    data = collect(SF, labels)
    stem = "fig_synth_fid" + ("_steps" if a.steps else "") + ("_col" if a.column else "")
    N = S.Numbers(
        stem,
        "Closed, calibrated eta, Omega, delta given, 12 fresh axial traps (N 2-4) per gate, full "
        "multi-ion model, GPU runs. Values: min / median F and count reaching the target "
        "(F >= 0.999, large CD 0.99). Check against analysis/figures_paper/final/numbers_speed.md "
        "'Closed fidelity vs GRAPE'.",
    )
    import matplotlib.pyplot as plt

    if a.column:
        fig, axs = plt.subplots(2, 2, figsize=(S.COL_W, 3.3), sharey=True)
        axs = axs.ravel()
    else:
        fig, axs = plt.subplots(1, 4, figsize=(S.FULL_W, 2.05), sharey=True)
    rng = np.random.default_rng(1)
    for ax, g in zip(axs, S.GATES, strict=True):
        tg = S.TARGET[g]
        ax.axhline(1 - tg, color=S.GRAY, lw=0.6, ls="--", zorder=0)
        xs = {}
        for j, (key, lab) in enumerate(labels):
            F = data[(g, key)]
            y = np.clip(1 - F, FLOOR, 1)
            jit = rng.uniform(-0.12, 0.12, len(y))
            xs[key] = j + jit
            st = style[key]
            ax.scatter(j + jit, y, s=9, color=st["color"], marker=st["marker"], lw=0.3,
                       edgecolor="k", alpha=0.85, zorder=3)  # fmt: skip
            med = np.median(F)
            ax.plot([j - 0.28, j + 0.28], [1 - med] * 2, color="k", lw=0.9, zorder=4)
            n_ok = int(np.sum(tg <= F))
            ax.text(j, 1.6, f"{n_ok}/{len(F)}", ha="center", va="bottom", fontsize=7.2,
                    color=st["color"])  # fmt: skip
            N.add(f"{S.GNAME[g]}, {tick[key]}: min / median F, reached {tg}",
                  f"{F.min():.5f} / {med:.5f}, {n_ok}/{len(F)}", f"judge/<pid>.json label {lab}")  # fmt: skip
        # pair lines raw -> refined (same instance)
        if "refined" in xs and not a.steps:
            for i in range(len(xs["raw"])):
                ax.plot([xs["raw"][i], xs["refined"][i]],
                        [max(1 - data[(g, "raw")][i], FLOOR), max(1 - data[(g, "refined")][i], FLOOR)],
                        color=S.GRAY, lw=0.3, alpha=0.5, zorder=1)  # fmt: skip
        ax.set_yscale("log")
        ax.set_ylim(0.6 * FLOOR, 4.5)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_xticks(range(len(labels)), [tick[k] for k, _ in labels])
        ax.set_title(S.GNAME[g], pad=9)
    for i, ax in enumerate(axs):
        if (not a.column and i == 0) or (a.column and i % 2 == 0):
            ax.set_ylabel(r"$1-F$ (full multi-ion model)")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    S.save(fig, stem)
    N.note("Numbers above the columns: instances with F >= target (dashed line: 0.999, large CD 0.99). Bars: medians. "
           "Gray lines join the raw and refined pulse of the same instance.")  # fmt: skip
    N.write()


if __name__ == "__main__":
    main()
