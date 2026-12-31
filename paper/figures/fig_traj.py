"""Sec. V trajectory figure: simulator ground-truth slow detuning drift vs the controller's
detuning estimate during one 1-h run per noise level (k = 1 and k = 0.3, lab calibration accuracy
20 Hz, controller oursF).

Seed selection rule (fixed before plotting): for each of the 30 test seeds, compute the median over
time t >= 60 s of the ABSOLUTE detuning error |delta_hat(t) - delta_true(t)| (log samples every
10 s); rank the seeds by this value (ties broken by the lower seed number) and take the 15th of 30
(the lower of the two middle ranks). Each panel selects its seed independently.
Data: data/gkp_full_test/long/runs/<PANELS>/oursF_*.json
(log sampled every 10 s: t, slow = (eta*Omega, delta drift in Hz), told = applied estimate).

    .venv/bin/python paper/figures/fig_traj.py [out.pdf]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import os

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import look  # noqa: E402

ROOT = DATA_DIR / "gkp_full_test/long/runs"
PANELS = (
    ("k1_m2_e0.03_eth20_t3600_pm12", "$k = 1$"),
    ("k0.3_m1.5_e0.03_eth20_t3600_pm12", "$k = 0.3$"),
)
OUT = Path(__file__).resolve().parents[1] / "fig_traj.pdf"
GREEN, GRAY, BLUE = "#1B7F4B", "#555555", "#5B8DB8"
look.style(8.0)


def load(run: Path):
    runs = {}
    for f in sorted(run.glob("oursF_*.json")):
        r = json.loads(f.read_text())
        if r["seed"] < 30:
            lg = r["log"]
            t = np.asarray(lg["t"], float)
            runs[r["seed"]] = (t, np.asarray(lg["slow"])[:, 1], np.asarray(lg["told"])[:, 1])
    return runs


def pick(runs):
    med = {}
    for s, (t, tru, est) in runs.items():
        sel = t >= 60
        med[s] = float(np.median(np.abs(est[sel] - tru[sel])))
    order = sorted(med, key=lambda s: (med[s], s))
    return order[(len(order) - 1) // 2], med


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.75), sharex=True)
    for ax, (name, title), let in zip(axs, PANELS, "ab", strict=True):
        runs = load(ROOT / name)
        if len(runs) != 30:
            raise SystemExit(f"{name}: expected 30 test seeds, found {len(runs)}")
        s, med = pick(runs)
        t, tru, est = runs[s]
        ax.axhline(0, color="#D55E00", lw=1.1, ls=(0, (5, 3)), zorder=3, label="initial calibration")
        ax.plot(t / 60, tru, color="#2F3E5C", lw=1.3, label="true drift")
        ax.plot(t / 60, est, color=GREEN, lw=0.8, label=r"estimate $\hat\delta$")
        ax.set_ylabel(r"$\delta/2\pi$ drift (Hz)")
        ax.text(0.01, 0.97, f"{title}, seed {s}", transform=ax.transAxes, va="top", fontsize=8.0)
        look.panel(ax, let, x=-0.16, y=0.98)
        ax.grid(axis="y")
        print(f"{name}: seed {s}, median |error| after 1 min {med[s]:.1f} Hz")
    axs[-1].set_xlabel("time (min)")
    axs[-1].set_xlim(0, 60)
    h, l = axs[1].get_legend_handles_labels()
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.95))
    fig.legend(h, l, frameon=False, fontsize=7.2, loc="upper center", ncol=3, columnspacing=0.9,
               handlelength=1.8, bbox_to_anchor=(0.5, 1.0))
    look.gloss(fig)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"saved {out}")


main()
