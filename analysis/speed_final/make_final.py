# ruff: noqa: E501
"""Tables + figures for the final speed study and the final paper figures (uni_v5).

Reads $SPD_DATA (default data/speed_final): run_{gpu,cpu}/{arm}/{pid}.json, judge/{pid}.json,
thr/<gate>/*.json, fin/{open,rob}/*.json. Writes into analysis/figures_paper/final/:
  numbers_speed.md, speed_compact.json, Fspeed_anytime.{png,pdf}, Fspeed_time_to_target.{png,pdf},
  Fspeed_recal.{png,pdf}, Ffinal_closed.{png,pdf}, Ffinal_open.{png,pdf}, Ffinal_robust.{png,pdf}

    .venv/bin/python analysis/speed_final/make_final.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get("SPD_DATA", DATA_DIR / "speed_final"))
OUT = ROOT / "analysis/figures_paper/final"
PTS = json.loads((HERE / "points.json").read_text())
MAIN = {p["id"]: p for p in PTS["points"]}
RC = {p["id"]: p for p in PTS["rc"]}
GATES = ("CD", "CDB", "CR", "CS")
GNAME = {"CD": "small CD", "CDB": "big CD", "CR": "CR", "CS": "CS"}
TG = {"CD": (0.99, 0.999), "CDB": (0.99, 0.995), "CR": (0.99, 0.999), "CS": (0.99, 0.999)}
COL = {"net": "#1f77b4", "grape": "#d62728", "rc_net": "#1f77b4", "rc_warm": "#ff7f0e"}
LINES = []


def jl(p):
    return json.loads(Path(p).read_text())


def run(dev, arm, pid):
    f = DATA / f"run_{dev}" / f"{arm}/{pid}.json"
    return jl(f) if f.exists() else None


def judge(pid):
    f = DATA / "judge" / f"{pid}.json"
    return jl(f) if f.exists() else None


def full_of(J, label):
    """Full-model F of the pulse with this label (None if not judged)."""
    if J is None:
        return None
    for k, labs in J["labels"].items():
        if label in labs and k in J["res"]:
            return J["res"][k]
    return None


def fmt(v, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{d}f}"


def ft(t):
    if t is None or not np.isfinite(t):
        return "not reached"
    if t < 1:
        return f"{t * 1e3:.0f} ms" if t < 0.1 else f"{t:.2f} s"
    if t < 120:
        return f"{t:.1f} s"
    if t < 7200:
        return f"{t / 60:.1f} min"
    return f"{t / 3600:.1f} h"


def md(*rows):
    LINES.append("| " + " | ".join(str(x) for x in rows[0]) + " |")
    LINES.append("|" + "---|" * len(rows[0]))
    for r in rows[1:]:
        LINES.append("| " + " | ".join(str(x) for x in r) + " |")
    LINES.append("")


# ----------------------------------------------------------------------------- scenario (i)
def t_cross(r, tg, J=None, dev="gpu", arm="net", full_ok=True):
    """Time the arm's own eff F first reached tg (inf if never). If full_ok, the crossing pulse must
    also have full-model F >= tg - 2e-4 (else the next crossing level that passes; else inf)."""
    if r is None:
        return np.nan
    c = r["cross"].get(str(tg))
    if c is None:
        return np.inf
    if full_ok and J is not None:
        q = full_of(J, f"{dev}/{arm}/cross{tg}")
        if q is not None and q["F_full"] < tg - 2e-4:
            # the crossing pulse fails in the full model: use the first higher crossing that passes
            for t2 in (0.995, 0.999, 0.9995):
                if t2 > tg and str(t2) in r["cross"]:
                    q2 = full_of(J, f"{dev}/{arm}/cross{t2}")
                    if q2 is not None and q2["F_full"] >= tg - 2e-4:
                        return r["cross"][str(t2)]["t"]
            return np.inf
    return c["t"]


def scen1():
    LINES.append(
        "## Scenario (i): first pulse on a new trap (closed, told hw incl. told Omega, full multi-ion model judge)\n"
    )
    LINES.append(
        "48 fresh points (12 new axial traps N 2-4, seed 20261204; one point per gate per trap; told s_om U[0.85, 1.15]). "
        "net = uni_v5 forward + refine rule (eff model); random-start GRAPE = random smooth starts, Adam 0.03 cosine, 1500 steps per start. "
        "Clock: eff-model build + loss jit included for both; the net load + jit (once per process) is excluded and reported. "
        "Time to target = first time the method's own complex64 eff F reaches it (the method knows it then); the crossing pulse is "
        "re-scored in the full model and counts only if full F >= target - 2e-4 (so 'reached 0.999' = full F >= 0.9988; this tolerance is used more by GRAPE than by the net). 'not reached' within the cap = inf. "
        "GPU caps: net 10 min, GRAPE 20 min; CPU (1 core, 16 runs per node) caps: net 30 min, GRAPE 2 h (unequal, in GRAPE's favour). "
        "The one small-CD point random-start GRAPE misses at 0.999 (s11_CD, T 11 us) is eff-model error near the cap: its own eff F reached 0.9995, full model 0.9978-0.9983. "
        "Setup (eff build + loss jit, first_eval - raw_ready, all 48 points) is 5.3-14.4 s on the GPU (median ~9 s; 5-11 s was ~p10-p90) and 7.5-65 s on one CPU core; the net forward median is 1.8 ms on the GPU and 2.9 ms on the CPU (runs without the first jit in the clock), so a verified pulse is NOT a 1 ms result.\n"
    )
    comp = {}
    for dev in ("gpu", "cpu"):
        rows = [("gate", "target", "net reached", "net median / max time", "random-start GRAPE reached", "random-start GRAPE median / max time",
                 "ratio GRAPE / net (median, both reached)", "random-start GRAPE faster on")]  # fmt: skip
        for g in GATES:
            ids = [i for i, p in MAIN.items() if p["gate"] == g]
            for tg in TG[g]:
                tn, tgr = [], []
                for pid in ids:
                    J = judge(pid)
                    tn.append(t_cross(run(dev, "net", pid), tg, J, dev, "net"))
                    tgr.append(t_cross(run(dev, "grape", pid), tg, J, dev, "grape"))
                tn, tgr = np.array(tn, float), np.array(tgr, float)
                ok = np.isfinite(tn) & np.isfinite(tgr)
                have = ~np.isnan(tn) & ~np.isnan(tgr)
                ratio = np.median(tgr[ok] / tn[ok]) if ok.any() else np.nan
                faster = int(np.sum(tgr[have] < tn[have]))
                rows.append((GNAME[g], tg, f"{int(np.isfinite(tn).sum())}/{int((~np.isnan(tn)).sum())}",
                             f"{ft(np.nanmedian(np.where(np.isnan(tn), np.nan, tn)))} / {ft(np.nanmax(np.where(np.isnan(tn), np.nan, tn)) if (~np.isnan(tn)).any() else np.nan)}",
                             f"{int(np.isfinite(tgr).sum())}/{int((~np.isnan(tgr)).sum())}",
                             f"{ft(np.nanmedian(np.where(np.isnan(tgr), np.nan, tgr)))} / {ft(np.nanmax(np.where(np.isnan(tgr), np.nan, tgr)) if (~np.isnan(tgr)).any() else np.nan)}",
                             fmt(ratio, 1) + f" (n {int(ok.sum())})", f"{faster}/{int(have.sum())}"))  # fmt: skip
                comp[(dev, g, tg)] = dict(net=tn.tolist(), grape=tgr.tolist())
        LINES.append(f"### {dev.upper()} ({hwname(dev)})\n")
        md(*rows)
    return comp


def hwname(dev):
    for f in (DATA / f"run_{dev}").glob("*/*.json"):
        return jl(f)["hw"]
    return "?"


def closed_table():
    """Full-model F per method at fixed effort (GPU runs)."""
    LINES.append(
        "## Closed fidelity vs GRAPE (same 48 fresh points, full multi-ion model, GPU runs)\n"
    )
    LINES.append("raw = net alone; + 5 / + 20 = refine steps; net + refine (cap) = best pulse of the net arm at its 10 min GPU cap; "
                 "GRAPE = best of random-start GRAPE within 20 min GPU. Worst / median / share >= 0.99 / >= 0.999.\n")  # fmt: skip
    rows = [
        (
            "gate",
            "method",
            "n",
            "worst F",
            "median F",
            ">= 0.99",
            ">= 0.999",
            "peak max (rad/us)",
            "slots at cap (max)",
            "jump/peak (median)",
        )
    ]
    data = {}
    for g in GATES:
        ids = [i for i, p in MAIN.items() if p["gate"] == g]
        for lab, name in (("gpu/net/step0", "raw"), ("gpu/net/step5", "+ 5"), ("gpu/net/step20", "+ 20"),
                          ("gpu/net/final", "net + refine (cap)"), ("gpu/grape/final", "random-start GRAPE")):  # fmt: skip
            F, pk, at, jp = [], [], [], []
            for pid in ids:
                J = judge(pid)
                q = full_of(J, lab)
                if q is None and lab.endswith(
                    ("step5", "step20")
                ):  # run stopped before: final = best so far
                    q = full_of(J, "gpu/net/final")
                if q is None:
                    continue
                F.append(q["F_full"])
                pk.append(q["peak"])
                at.append(q.get("at_cap", np.nan))
                jp.append(q.get("jump", np.nan))
            data[(g, name)] = F
            if not F:
                continue
            F = np.array(F)
            rows.append((GNAME[g], name, len(F), fmt(F.min(), 5), fmt(np.median(F), 5), f"{np.mean(F >= 0.99):.0%}",
                         f"{np.mean(F >= 0.999):.0%}", fmt(max(pk), 2), f"{np.nanmax(at):.0%}", fmt(np.nanmedian(jp), 3)))  # fmt: skip
    md(*rows)
    # reach filter for the band gates
    rows = [
        (
            "gate",
            "points with a reachable linear-solve pulse (eff F >= 0.98 big CD / 0.99, peak <= 1.7)",
            "raw worst F on reachable",
            "raw worst F on the rest",
        )
    ]
    for g in ("CD", "CDB", "CS"):
        ids = [i for i, p in MAIN.items() if p["gate"] == g]
        rr, ru = [], []
        for pid in ids:
            J = judge(pid)
            if J is None or J.get("reach") is None:
                continue
            q = full_of(J, "gpu/net/step0")
            if q is None:
                continue
            thr = 0.98 if g == "CDB" else 0.99
            ok = (
                J["reach"]["F_eff64"] >= thr
                and J["reach"]["peak_cmd"] <= 1.7 * min(1.0, MAIN[pid]["s_om"]) * 1.0001
            )
            (rr if ok else ru).append(q["F_full"])
        rows.append(
            (
                GNAME[g],
                f"{len(rr)}/{len(rr) + len(ru)}",
                fmt(min(rr), 5) if rr else "-",
                fmt(min(ru), 5) if ru else "-",
            )
        )
    LINES.append(
        "Reach filter (only to separate unreachable points; the linear solve is not a baseline in the paper):\n"
    )
    md(*rows)
    return data


def raw_ckpts():
    LINES.append("## uni_v5 checkpoint check: raw net, best vs last (fresh points, full model)\n")
    LINES.append(
        "Disclosure: this comparison uses the same 48 test points. The choice of last (step 5000) rests on the training "
        "validation log (step 5000 >= step 2000 on every metric except the big-CD s_om 0.85 reach-min, which is one long-T point); "
        "with 2 candidates the bias from this check is small.\n"
    )
    rows = [("gate", "checkpoint", "n", "worst F", "median F", ">= 0.99")]
    for g in GATES:
        ids = [i for i, p in MAIN.items() if p["gate"] == g]
        for tag in sorted({f.parent.name for f in (DATA / "run_raw").glob("*/*.json")}):
            F = [full_of(judge(pid), f"raw_{tag}") for pid in ids]
            F = np.array([q["F_full"] for q in F if q is not None])
            if len(F):
                rows.append(
                    (
                        GNAME[g],
                        tag,
                        len(F),
                        fmt(F.min(), 5),
                        fmt(np.median(F), 5),
                        f"{np.mean(F >= 0.99):.0%}",
                    )
                )
    md(*rows)


def fig_anytime():
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.2), sharey="row")
    for r_, dev in enumerate(("gpu", "cpu")):
        for c_, g in enumerate(GATES):
            ax = axs[r_, c_]
            ids = [i for i, p in MAIN.items() if p["gate"] == g]
            grid = np.logspace(-3, np.log10(7200 if dev == "cpu" else 1200), 200)
            for arm in ("net", "grape"):
                M = []
                for pid in ids:
                    r = run(dev, arm, pid)
                    if r is None:
                        continue
                    t = np.array([q[0] for q in r["log"]])
                    F = np.array([q[1] for q in r["log"]])
                    F = np.maximum.accumulate(np.where(np.isfinite(F), F, 0))
                    v = np.array([F[t <= x].max() if (t <= x).any() else 0.0 for x in grid])
                    # (curves start when the method knows its F: the net's raw pulse exists at ~ms, its
                    # F is known after the eff build + first evaluation)
                    # after the run ends (cap or early stop) it keeps its final best F
                    v = np.where(grid > r["t_end"], F[-1] if len(F) else 0.0, v)
                    M.append(v)
                if not M:
                    continue
                M = np.clip(1 - np.array(M), 1e-5, 1)
                lab = "uni_v5 + refine" if arm == "net" else "random-start GRAPE"
                ax.plot(grid, np.median(M, 0), color=COL[arm], label=lab + " median")
                ax.plot(grid, M.max(0), color=COL[arm], ls=":", lw=1, label=lab + " worst")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 1.2)
            ax.axhline(1e-3, color="0.7", lw=0.6)
            ax.axhline(1e-2, color="0.7", lw=0.6)
            ax.set_title(f"{GNAME[g]}, {dev.upper()}", fontsize=9)
            if r_ == 1:
                ax.set_xlabel("wall time (s), build + jit included")
            if c_ == 0:
                ax.set_ylabel("1 - F (eff model)")
    axs[0, 0].legend(fontsize=6, loc="lower left")
    fig.suptitle(
        "First pulse on a new trap: 12 fresh traps per gate, closed, told η, Ω, δ (eff-model F; crossings re-checked in the full model)",
        fontsize=9,
    )
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"Fspeed_anytime.{e}", dpi=200)
    plt.close(fig)


def fig_ttt(comp):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, dev in zip(axs, ("gpu", "cpu"), strict=True):
        cap = 7200 if dev == "cpu" else 1200
        xs, lab = 0, []
        for g in GATES:
            for tg in TG[g]:
                d = comp.get((dev, g, tg))
                if d is None:
                    continue
                for j, arm in enumerate(("net", "grape")):
                    v = np.array(d[arm], float)
                    v = v[~np.isnan(v)]
                    y = np.where(np.isfinite(v), v, cap * 2.5)
                    xx = (
                        xs
                        + (j - 0.5) * 0.35
                        + np.random.default_rng(0).uniform(-0.08, 0.08, len(y))
                    )
                    ax.scatter(
                        xx,
                        y,
                        s=9,
                        color=COL[arm],
                        alpha=0.8,
                        label=("uni_v5 + refine" if arm == "net" else "random-start GRAPE")
                        if xs == 0
                        else None,
                    )
                lab.append(f"{GNAME[g]}\n{tg}")
                xs += 1
        ax.axhline(cap * 2.5, color="0.6", lw=0.6, ls="--")
        ax.text(
            xs - 0.5, cap * 2.5, "not reached", fontsize=6, va="bottom", ha="right", color="0.4"
        )
        ax.set_yscale("log")
        ax.set_xticks(range(xs))
        ax.set_xticklabels(lab, fontsize=6.5)
        ax.set_ylabel("time to target F (s), full-model checked")
        ax.set_title(f"{dev.upper()} ({hwname(dev)})", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"Fspeed_time_to_target.{e}", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- scenario (ii)
def scen2():
    LINES.append(
        "## Scenario (ii): recalibration after drift (closed, told new calibration, full model)\n"
    )
    LINES.append("3 traps (N 2, 3, 4) x 4 gates x 5 drifts. Old pulse = best pulse found at the old calibration (scenario (i), GPU, any arm). "
                 "rc_warm = GRAPE warm-started from the unchanged old pulse (old coefficients reused as they are, also after a T change: no rescaling with the gate time), same optimiser as the refine rule; rc_net = uni_v5 at the new calibration + refine rule. n = 3 per row. "
                 "Target: F 0.999 (big CD 0.995), or the old pulse's own F at the old calibration minus 1e-4 if that is lower ('back to old quality'). "
                 "Do nothing = the old pulse at the new calibration.\n")  # fmt: skip
    out = {}
    for dev in ("gpu", "cpu"):
        rows = [("drift", "gate", "n", "do nothing F (worst / median)", "net raw F (worst / median)", "warm GRAPE: time to target (median / max), reached",
                 "net + refine: time (median / max), reached", "net faster on")]  # fmt: skip
        for dk in ("small", "om", "eta", "del", "T"):
            for g in GATES:
                ids = [i for i, p in RC.items() if p["drift"] == dk and p["gate"] == g]
                dn, nr, tw, tn = [], [], [], []
                for pid in ids:
                    J = judge(pid)
                    rw, rn = run(dev, "rc_warm", pid), run(dev, "rc_net", pid)
                    if rw is None or rn is None:
                        continue
                    q = full_of(J, "old")
                    if q is not None:
                        dn.append(q["F_full"])
                    q = full_of(J, "gpu/rc_net/step0") if dev == "gpu" else None
                    if q is not None:
                        nr.append(q["F_full"])
                    tg = 0.995 if g == "CDB" else 0.999
                    tg_eff = min(tg, rw.get("old_F_eff32", 1.0) - 1e-4)
                    lv = max(
                        [x for x in (0.99, 0.995, 0.999, 0.9995) if x <= tg_eff + 1e-12],
                        default=0.99,
                    )
                    tw.append(t_cross(rw, lv, J, dev, "rc_warm"))
                    tn.append(t_cross(rn, lv, J, dev, "rc_net"))
                if not tw:
                    continue
                tw, tn = np.array(tw), np.array(tn)
                both = ~np.isnan(tw) & ~np.isnan(tn)
                rows.append((dk, GNAME[g], len(tw), f"{fmt(min(dn) if dn else None)} / {fmt(np.median(dn) if dn else None)}",
                             f"{fmt(min(nr) if nr else None)} / {fmt(np.median(nr) if nr else None)}",
                             f"{ft(np.median(tw))} / {ft(np.max(tw))}, {int(np.isfinite(tw).sum())}/{len(tw)}",
                             f"{ft(np.median(tn))} / {ft(np.max(tn))}, {int(np.isfinite(tn).sum())}/{len(tn)}",
                             f"{int(np.sum(tn[both] < tw[both]))}/{int(both.sum())}"))  # fmt: skip
                out[(dev, dk, g)] = dict(warm=tw.tolist(), net=tn.tolist(), dn=dn)
        LINES.append(f"### {dev.upper()}\n")
        md(*rows)
    return out


def fig_recal(out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, dev in zip(axs, ("gpu", "cpu"), strict=True):
        cap = 1800 if dev == "cpu" else 300
        xs, lab = 0, []
        for dk in ("small", "om", "eta", "del", "T"):
            for g in GATES:
                d = out.get((dev, dk, g))
                if d is None:
                    continue
                for j, arm in enumerate(("warm", "net")):
                    v = np.array(d[arm], float)
                    y = np.where(np.isfinite(v), v, cap * 2.5)
                    ax.scatter(np.full(len(y), xs + (j - 0.5) * 0.3), y, s=10,
                               color=COL["rc_warm" if arm == "warm" else "rc_net"],
                               label=("GRAPE warm from the unchanged old pulse" if arm == "warm" else "uni_v5 + refine") if xs == 0 else None)  # fmt: skip
                lab.append(f"{dk}\n{GNAME[g]}")
                xs += 1
        ax.axhline(cap * 2.5, color="0.6", ls="--", lw=0.6)
        ax.set_yscale("log")
        ax.set_xticks(range(xs))
        ax.set_xticklabels(lab, fontsize=5, rotation=90)
        ax.set_ylabel("time back to target (s)")
        ax.set_title(f"recalibration, {dev.upper()}", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"Fspeed_recal.{e}", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- scenario (iii)
def scen3():
    LINES.append(
        "## Scenario (iii): throughput, many parameter sets on one trap (closed, told hw; EFF MODEL ONLY, no full-model judge)\n"
    )
    rows = [("gate", "device", "sets", "net batch call (all sets)", "net load + first jit", "raw: median eff F, >= target",
             "verify per set (median)", "net + refine to target: reached, total time", "GRAPE: sets run, reached, median time per set",
             "GRAPE time for all sets (estimate = median x sets)")]  # fmt: skip
    for g in GATES:
        for dev in ("gpu", "cpu"):
            fb = DATA / "thr" / g / f"net_batch_{dev}.json"
            if not fb.exists():
                continue
            B = jl(fb)
            nets = [jl(f) for f in sorted((DATA / "thr" / g).glob(f"set*_net_{dev}.json"))]
            grs = [jl(f) for f in sorted((DATA / "thr" / g).glob(f"set*_grape_{dev}.json"))]
            tgt = 0.995 if g == "CDB" else 0.999
            Fr = np.array([q["F_raw"] for q in nets])
            th = np.array([q["t_hit"] if q["t_hit"] is not None else np.inf for q in nets])
            tt = np.array([q["t_total"] for q in nets])
            gh = np.array([q["t_hit"] if q["t_hit"] is not None else np.inf for q in grs])
            rows.append((GNAME[g], dev, B["nset"], ft(B["t_batch"]), ft(B["t_load_first_jit"] + B["t_batch_jit"]),
                         f"{fmt(np.median(Fr))}, {np.mean(Fr >= tgt):.0%}", ft(np.median([q['t_verify'] for q in nets])),
                         f"{int(np.isfinite(th).sum())}/{len(th)}, {ft(tt.sum())}",
                         f"{len(gh)}, {int(np.isfinite(gh).sum())}, {ft(np.median(gh)) if len(gh) else '-'}",
                         ft(np.median(gh) * B['nset']) if len(gh) else "-"))  # fmt: skip
    md(*rows)
    LINES.append(
        "All sets lie on one trap (s04); targets are eff complex64 F >= 0.999 (big CD 0.995). Budgets differ: the net stops "
        "after 100 refine steps, GRAPE after 600 s per set, so 'reached' counts of the net are cap-limited. GRAPE ran on 8 sets; "
        "its time for all sets = median x sets, a LOWER bound where not every set reached (unreached sets would take longer than the cap).\n"
    )


# ----------------------------------------------------------------------------- open / robust
def fin_open():
    recs = [
        jl(f)
        for f in sorted((DATA / "fin/open").glob("*.json"))
        if not f.name.endswith("part.json")
    ]
    if not recs:
        return
    LINES.append("## Open (ETH noise x k, eff model), uni_v5 (fin.py)\n")
    rows = [
        (
            "gate",
            "n",
            "k",
            "raw",
            "+ 20 (closed)",
            "net + refine cap (closed)",
            "GRAPE closed",
            "open refine 5",
            "open refine 20",
            "open GRAPE (best of starts)",
            "gap open GRAPE - open refine 20 (max)",
        )
    ]
    for g in GATES:
        R = [r for r in recs if r["gate"] == g]
        if not R:
            continue
        for k in ("0.3", "1.0", "3.0"):

            def col(name, R=R, k=k):
                v = [r["F"][name][k] for r in R if name in r["F"]]
                return f"{fmt(min(v))} / {fmt(np.median(v))}" if v else "-"

            gap = [r["F"]["ogrape"][k] - r["F"].get("o20", r["F"].get("o5"))[k] for r in R]
            rows.append(
                (
                    GNAME[g],
                    len(R),
                    k,
                    col("raw"),
                    col("r20"),
                    col("long"),
                    col("grape"),
                    col("o5"),
                    col("o20"),
                    col("ogrape"),
                    fmt(max(gap), 5),
                )
            )
    LINES.append("Entries: worst / median open F (trace F of the channel on qubit x {n < K}).\n")
    md(*rows)
    fig, axs = plt.subplots(1, 4, figsize=(11, 3))
    for ax, g in zip(axs, GATES, strict=True):
        R = [r for r in recs if r["gate"] == g]
        names = [
            ("raw", "net raw"),
            ("r20", "+ 20 closed"),
            ("grape", "GRAPE closed"),
            ("o5", "+ 5 open"),
            ("o20", "+ 20 open"),
            ("ogrape", "open GRAPE"),
        ]
        for j, (nm, _lab) in enumerate(names):
            v = [r["F"][nm]["1.0"] for r in R if nm in r["F"]]
            ax.scatter(np.full(len(v), j), v, s=12)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n[1] for n in names], rotation=60, fontsize=6.5)
        ax.set_title(f"{GNAME[g]} (ETH noise)", fontsize=9)
        if g == "CD":
            ax.set_ylabel("open F (eff model)")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"Ffinal_open.{e}", dpi=200)
    plt.close(fig)


def fin_rob():
    recs = [jl(f) for f in sorted((DATA / "fin/rob").glob("*.json"))]
    if not recs:
        return
    LINES.append("## Robustness to hidden errors (full model), uni_v5 (fin.py)\n")
    LINES.append(
        "Error (%) at which F falls below 0.99 (median over points; '>' = never inside the grid), per method.\n"
    )
    rows = [("gate", "error", "raw", "+ 20", "net + refine cap", "random-start GRAPE")]
    fig, axs = plt.subplots(3, 4, figsize=(11, 7), sharex="row")
    for c_, g in enumerate(GATES):
        for r_, kind in enumerate(("omega", "eta", "delta")):
            R = [r for r in recs if r["gate"] == g and r["kind"] == kind]
            if not R:
                continue
            ax = axs[r_, c_]
            cells = []
            for m, col in (
                ("raw", "#1f77b4"),
                ("r20", "#17becf"),
                ("long", "#2ca02c"),
                ("grape", "#d62728"),
            ):
                tol = []
                for r in R:
                    if m not in r["methods"]:
                        continue
                    e = np.array(r["grid_pct"])
                    F = np.array(r["F_true_frame"][m])
                    o = np.argsort(e)
                    ax.plot(e[o], 1 - F[o], color=col, lw=0.7, alpha=0.6)
                    bad = np.abs(e[F < 0.99])
                    tol.append(bad.min() if len(bad) else np.inf)
                cells.append(
                    ("> grid" if np.isinf(np.median(tol)) else f"{np.median(tol):g}")
                    if tol
                    else "-"
                )
            rows.append((GNAME[g], kind, *cells))
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 1)
            ax.set_title(f"{GNAME[g]}, hidden {kind}", fontsize=8)
            if r_ == 2:
                ax.set_xlabel("error (%)")
    md(*rows)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"Ffinal_robust.{e}", dpi=200)
    plt.close(fig)


def fig_closed(data):
    fig, axs = plt.subplots(1, 4, figsize=(11, 3))
    names = ("raw", "+ 5", "+ 20", "net + refine (cap)", "random-start GRAPE")
    for ax, g in zip(axs, GATES, strict=True):
        for j, n in enumerate(names):
            v = np.array(data.get((g, n), []))
            if len(v):
                ax.scatter(
                    j + np.random.default_rng(1).uniform(-0.1, 0.1, len(v)),
                    np.clip(1 - v, 1e-6, 1),
                    s=10,
                )
        ax.set_yscale("log")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["raw", "+5", "+20", "net+ref\n(cap)", "GRAPE\n(random)"], fontsize=6.5)
        ax.set_title(GNAME[g], fontsize=9)
        if g == "CD":
            ax.set_ylabel("1 - F (full multi-ion model)")
    fig.suptitle("Closed, told η, Ω, δ, 12 fresh points per gate (new traps)", fontsize=9)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"Ffinal_closed.{e}", dpi=200)
    plt.close(fig)


def main():
    LINES.append(
        "# Final speed study + final figures (uni_v5); generated by analysis/speed_final/make_final.py\n"
    )
    comp = scen1()
    data = closed_table()
    raw_ckpts()
    out2 = scen2()
    scen3()
    fin_open()
    fin_rob()
    fig_anytime()
    fig_ttt(comp)
    fig_recal(out2)
    fig_closed(data)
    (OUT / "numbers_speed.md").write_text("\n".join(LINES) + "\n")
    print("\n".join(LINES))


if __name__ == "__main__":
    main()
