# ruff: noqa: E501
"""App. B: example waveforms of the synthesizer (raw model output) and of plain piecewise-constant GRAPE
(200 slots, no smoothing; analysis/speed_final/pwc_grape), one per gate family, on one fresh trap of the benchmark.

Trap s00 of analysis/speed_final/points.json (axial, N = 2, never used in training). Rule: s00 and
s08 are the only traps where random-start GRAPE found a pulse with full-model F >= 0.99 for all four
gates (needed to show a GRAPE waveform for the large CD); s00 is shown because its large CD
(beta = 1.23) is close to the GKP value 1.258.
Pulses (stored coefficients, no new optimisation): raw = step-0 snapshot of run_gpu/net/<pid>.json (float32
copy of start_coef = the uni_v5 last.pkl forward pass at the point's calibration); refined = best_coef of the same run;
GRAPE = best_coef of run_gpu/grape/<pid>.json. Full-model F from judge/<pid>.json (labels
gpu/net/step0, gpu/net/final, gpu/grape/final); the script checks that each plotted coefficient set
is the one the judge scored. The plotted drive is the physical one: s_om x command, per-tone limit
1.7 rad/us (spd.afun_s).
Plotted: CD and large CD: real and imaginary part of Omega_{+1}(t) = 2 A_{+1}(t) (A_{-1} = -A_{+1}*);
CS: the same in the frame rotating at 2 delta; CR: the two real tone amplitudes Omega_{+1}, Omega_{-1}.

    .venv/bin/python paper/figures/fig_synth_pulses.py [--check-net]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import synth_common as S

TRAP = "s00"
CAP = 1.7  # rad/us per tone


def wave(spd, gate, coef, p):
    tr = spd.TR.Trap.from_dict(p["trap"])
    t = np.linspace(0, p["T"], 2001)
    A = spd.afun_s(gate, np.asarray(coef, float), p["T"], tr.delta, p["s_om"])(t)
    if gate == "CR":
        return t, 2 * A[:, 0].real, 2 * A[:, 1].real
    z = 2 * A[:, 0]
    if gate == "CS":
        z = z * np.exp(2j * tr.delta * t)
    return t, z.real, z.imag


PWC = S.ROOT / "analysis/speed_final/pwc_grape/out"


def pwc_wave(gate, pid, N):
    """Plain piecewise-constant GRAPE (200 slots, no basis, no smoothing): physical Omega per slot."""
    d = json.loads((PWC / f"{pid}.json").read_text())
    om = np.asarray(d["Omega_re"]) + 1j * np.asarray(d["Omega_im"])
    n = om.shape[0]
    t = np.arange(n + 1) * d["slot_us"]
    v = np.vstack([om, om[-1:]])  # repeat the last slot for steps-post
    if gate == "CR":
        y1, y2 = v[:, 0].real, v[:, 1].real
    else:
        y1, y2 = v[:, 0].real, v[:, 0].imag
    N.add(
        f"{pid} plain piecewise GRAPE: slots, eff F, full F",
        f"{n}, {d['F_eff64']:.5f}, {d['F_full']:.4f}",
        f"analysis/speed_final/pwc_grape/out/{pid}.json",
    )
    return t, y1, y2, d["F_full"]


def eff_pwc(pid):
    return json.loads((PWC / f"{pid}.json").read_text())["F_eff64"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-net", action="store_true", help="re-run the net forward (CPU)")
    a = ap.parse_args()
    os.environ.setdefault("SPD_CKPT", str(S.ROOT / "checkpoints/fno/uni_v5/last.pkl"))
    sys.path.insert(0, str(S.ROOT / "analysis/speed_final"))
    import spd

    S.style()
    SF = S.speed_final()
    N = S.Numbers(
        "fig_synth_pulses",
        f"Closed, told hw, trap {TRAP} (axial N 2, fresh). Full-model F from the judge; peak = max "
        "physical tone Rabi frequency (rad/us).",
    )
    fig, axs = plt.subplots(2, 4, figsize=(S.FULL_W, 3.0), sharex="col")
    for c, g in enumerate(S.GATES):
        pid = f"{TRAP}_{g}"
        p = SF.MAIN[pid]
        J = SF.judge(pid)
        rn, rg = SF.run("gpu", "net", pid), SF.run("gpu", "grape", pid)
        if "last.pkl" not in rn["ckpt"]:
            raise SystemExit(f"{pid}: net run used {rn['ckpt']}")
        # raw = step-0 snapshot (the float32 copy of start_coef that the judge scored)
        pulses = {
            "raw": rn["snaps"]["0"]["coef"],
            "refined": rn["best_coef"],
            "grape": rg["best_coef"],
        }
        d32 = np.abs(np.asarray(rn["snaps"]["0"]["coef"]) - np.asarray(rn["start_coef"])).max()
        N.add(f"{pid}: step-0 snapshot vs start_coef max |diff|", f"{d32:.1e}", "run_gpu/net")
        labs = {"raw": "gpu/net/step0", "refined": "gpu/net/final", "grape": "gpu/grape/final"}
        F = {}
        for k, cf in pulses.items():
            key = spd.ckey(cf)
            if labs[k] not in J["labels"].get(key, []):
                raise SystemExit(f"{pid} {k}: coefficients not the judged {labs[k]}")
            F[k] = J["res"][key]["F_full"]
        if a.check_net:
            call = spd.net_fn()
            tr = spd.TR.Trap.from_dict(p["trap"])
            cnew, _, _ = call(p, tr, spd.GOF[g])
            d = np.abs(np.asarray(cnew) - np.asarray(rn["start_coef"])).max()
            print(f"{pid}: net forward vs stored start_coef max |diff| {d:.2e}")
            N.add(f"{pid} net forward re-run vs stored raw coefficients", f"{d:.1e}", spd.CKPT)
        par = {"CR": r"\theta", "CD": r"\beta", "CDB": r"\beta", "CS": "r"}[g]
        sl = 1.7 * min(1.0, p["s_om"])
        for r, k in enumerate(("raw", "grape")):
            ax = axs[r, c]
            if k == "grape":
                t, y1, y2, F[k] = pwc_wave(g, pid, N)
                step = "post"
            else:
                t, y1, y2 = wave(spd, g, pulses[k], p)
                step = None
            if g == "CR":
                l1, l2 = r"$\Omega_{+1}$ (blue tone)", r"$\Omega_{-1}$ (red tone)"
            else:
                l1, l2 = r"Re $\Omega_{+1}$", r"Im $\Omega_{+1}$"
            ax.axhline(0, color="0.8", lw=0.5, zorder=0)
            for y, col in ((y1, S.BLUE), (y2, S.LAVENDER)):
                ax.fill_between(t, 0, y, color=col, alpha=0.13, lw=0, zorder=1, step=step)
            ax.plot(
                t,
                y1,
                color=S.BLUE,
                lw=0.8 if step else 1.1,
                label=l1,
                zorder=3,
                drawstyle="steps-post" if step else "default",
            )
            ax.plot(
                t,
                y2,
                color=S.LAVENDER,
                lw=0.8 if step else 1.1,
                label=l2,
                zorder=2,
                drawstyle="steps-post" if step else "default",
            )
            for sg in (1, -1):
                ax.axhspan(sg * CAP, sg * 3.0, color="0.92", lw=0, zorder=0)
                ax.axhline(sg * CAP, color=S.GRAY, lw=0.5, ls=(0, (3, 2)), zorder=0)
            ax.set_ylim(-2.45, 2.45)
            ax.set_xlim(0, p["T"])
            ax.set_yticks([-1.7, 0, 1.7], ["$-1.7$", "0", "1.7"])
            pk = float(np.max(np.hypot(y1, y2) if g != "CR" else np.maximum(abs(y1), abs(y2))))
            mcol = S.BLUE if k == "raw" else S.ORANGE
            ax.text(
                0.97 if k == "raw" else 0.03,
                0.965 if k == "raw" else 0.035,
                f"raw $F = {F[k]:.5f}$"
                if k == "raw"
                else f"$F = {F[k]:.2f}$  (eff. {eff_pwc(pid):.4f})",
                transform=ax.transAxes,
                fontsize=7.0,
                va="top" if k == "raw" else "bottom",
                ha="right" if k == "raw" else "left",
                color="white",
                zorder=5,
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.35", fc=mcol, ec="none"),
            )
            if k == "raw":
                ax.text(
                    0.97,
                    0.035,
                    f"refined $F = {F['refined']:.5f}$",
                    transform=ax.transAxes,
                    fontsize=7.0,
                    va="bottom",
                    ha="right",
                    color="white",
                    zorder=5,
                    bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.35", fc=S.GREEN, ec="none"),
                )
            N.add(
                f"{pid} {k}: full-model F, peak tone Rabi (rad/us)",
                f"{F[k]:.5f}, {pk:.2f}",
                f"judge/{pid}.json {labs[k]}" if k == "raw" else f"pwc_grape/out/{pid}.json",
            )
            if r == 0:
                ax.set_title(
                    f"{S.GNAME[g]}\n${par} = {p['x']:.2f}$, $T = {p['T']:.0f}\\,\\mu$s",
                    fontsize=8.0,
                    linespacing=1.3,
                    y=1.04,
                )
            S.look.panel(ax, "abcdefgh"[r * 4 + c], x=-0.06, y=1.0, size=8)
            if r == 1:
                ax.set_xlabel(r"time ($\mu$s)")
            if c == 0:
                ax.set_ylabel(r"drive (rad/$\mu$s)")
                ax.text(
                    -0.52,
                    0.5,
                    "model (raw)" if r == 0 else "plain GRAPE (200 slots)",
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color=S.BLUE if r == 0 else S.ORANGE,
                )
            if r == 0:
                N.add(f"{pid}: told s_om, physical limit per tone", f"{p['s_om']:.3f}, {sl:.2f}",
                      "points.json")  # fmt: skip
        # refined vs raw: how much the waveform moved
        _, a1, a2 = wave(spd, g, pulses["raw"], p)
        _, b1, b2 = wave(spd, g, pulses["refined"], p)
        rel = np.max(np.hypot(a1 - b1, a2 - b2)) / np.max(np.hypot(a1, a2))
        N.add(f"{pid}: max |refined - raw| / max |raw|", f"{rel:.3f}", "computed from coefficients")
    h = [
        plt.Line2D([], [], color=S.BLUE, lw=1.4),
        plt.Line2D([], [], color=S.LAVENDER, lw=1.4),
        plt.Rectangle((0, 0), 1, 1, fc="0.92", ec=S.GRAY, lw=0.5, ls=(0, (3, 2))),
    ]
    fig.legend(
        h,
        [
            r"Re $\Omega_{+1}$  (CR: blue tone $\Omega_{+1}$)",
            r"Im $\Omega_{+1}$  (CR: red tone $\Omega_{-1}$)",
            "beyond the amplitude cap (1.7 rad/$\\mu$s)",
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.07),
        frameon=True,
        fontsize=7.6,
        handlelength=1.6,
        columnspacing=1.8,
    )
    fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.6)
    S.save(fig, "fig_synth_pulses")
    N.note("Dashed: per-tone limit 1.7 rad/us (physical drive = s_om x command, so the reachable "
           "peak is 1.7 min(1, s_om)).")  # fmt: skip
    N.write()


if __name__ == "__main__":
    main()
