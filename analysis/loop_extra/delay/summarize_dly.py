# ruff: noqa: E501
"""Tables -> tables.md, summary.json. Every cell of the design is printed.
python summarize_dly.py --root data/loop_extra/delay --x-root data/loop_extra/gkp --ft-root data/gkp_full_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gkp"))
import summarize_extra as SX  # noqa: E402  (err_series, run_mean, first_below)

sys.path.insert(0, str(HERE.parents[2] / "src"))
from qctrl.gkp.full_test import drift_ft  # noqa: E402

ROWS = {"k1": "k1_m2_e0.03_eth20", "k0.3": "k0.3_m1.5_e0.03_eth20"}
DRIFTS = {"pub": 0.3, "j50": 0.3, "w1": 1.0}
SEEDS = range(20)
OURS = "oursF_0.0003_0.3"
N_BOOT = 10000


def get(d, stem):
    out = {}
    for s in SEEDS:
        f = d / f"{stem}_{s:03d}.json"
        if f.exists():
            out[s] = json.loads(f.read_text())
    return out


def eps(r, lo=0.0, hi=600.0):
    v = [p["eps"] for p in r["probes"] if lo <= p["t"] < hi]
    return float(np.mean(v))


def boot(b, o):
    """ratio mean(b)/mean(o), 90 % bootstrap over paired seeds"""
    b, o = np.asarray(b), np.asarray(o)
    i = np.random.default_rng(0).integers(0, len(b), (N_BOOT, len(b)))
    r = b[i].mean(1) / o[i].mean(1)
    return dict(ratio=float(b.mean() / o.mean()), ci90=[float(x) for x in np.percentile(r, [5, 95])],
                n=len(b))  # fmt: skip


def true_d(seed, drift, t):
    d = drift_ft(seed, 660.0, 20.0, walk=DRIFTS[drift])
    return np.array([d(x)[1] + (50.0 if drift == "j50" and x >= 300 else 0.0) for x in t])


def derr(r, drift, kind):
    """mean |told - true| over the run (fixed: told = 0; oracle: 0)"""
    if kind == "oracle":
        return 0.0
    if kind == "fixed":
        return float(np.mean(np.abs(true_d(r["seed"], drift, np.arange(0.5, 600, 1.0)))))
    t, e = SX.err_series(r)
    if drift != "j50" and len(t):  # drift used here = drift of the run
        chk = np.asarray(r["log"]["slow"])[:, 1][:5]
        assert np.allclose(chk, true_d(r["seed"], drift, t[:5] + 2.25e-4), atol=1e-6)
    return float(np.mean(np.abs(e)))


def t_rec(r):
    t, e = SX.err_series(r)
    tm, c = SX.run_mean(t, e, 10.0)
    return float(SX.first_below(tm, c, 300.0, 15.0))


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "x-root", "ft-root"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    new, X, F = a.root / "runs", a.x_root / "runs", a.ft_root / "runs"
    res, out = {}, []
    w = out.append
    for dr in DRIFTS:
        w(f"\n## {dr}\n")
        w("| noise | arm | delay | error/cycle | ratio to no delay [90 % CI] | 0-360 s ratio | 360-600 s ratio | mean abs delta error (Hz) | seeds worse | n |"
          + (" error 300-600 s ratio | recovery median (never) |" if dr == "j50" else ""))  # fmt: skip
        w("|---" * (12 if dr == "j50" else 10) + "|")
        for k, pre in ROWS.items():
            b = f"{pre}_t600"
            if dr == "pub":
                base, fx, orc = get(F / b, OURS), get(F / f"{pre}_t3600", "fixed"), get(F / f"{pre}_t3600", "oracle")  # fmt: skip
            elif dr == "j50":
                base, fx, orc = (get(X / f"{b}_j50at300", s) for s in (OURS, "fixed", "oracle"))
            else:
                base = get(new / f"{b}_w1_block0", OURS)
                fx, orc = get(new / f"{b}_w1", "fixed"), get(new / f"{b}_w1", "oracle")
            arms = [("no delay", 0, base)]
            arms += [(m, d, get(new / f"{b}_{dr}_{m}{d}", OURS)) for m in ("block", "pipe") for d in (10, 60, 180)]  # fmt: skip
            arms += [("fixed", "-", fx), ("oracle", "-", orc)]
            for m, d, rr in arms:
                ss = sorted(set(rr) & set(base))
                if not ss:
                    w(f"| {k} | {m} | {d} | MISSING |")
                    continue
                f = {}
                for nm, lo, hi in (("all", 0, 600), ("early", 0, 360), ("late", 360, 600), ("post", 300, 600)):  # fmt: skip
                    f[nm] = boot(
                        [eps(rr[s], lo, hi) for s in ss], [eps(base[s], lo, hi) for s in ss]
                    )
                E = [eps(rr[s]) for s in ss]
                de = float(np.mean([derr(rr[s], dr, m) for s in ss]))
                worse = int(np.sum([eps(rr[s]) > eps(base[s]) for s in ss]))
                q = dict(mean=float(np.mean(E)), median=float(np.median(E)), max=float(np.max(E)), derr=de, worse=worse, ratios=f,
                         post=float(np.mean([eps(rr[s], 300, 600) for s in ss])),
                         clipped=[s for s in ss if rr[s]["n_told_clip"]])  # fmt: skip
                fm = lambda r: f"{r['ratio']:.3f} [{r['ci90'][0]:.2f}, {r['ci90'][1]:.2f}]"  # noqa: E731
                ln = f"| {k} | {m} | {d} | {q['mean']:.3e} | {fm(f['all'])} | {fm(f['early'])} | {fm(f['late'])} | {de:.1f} | {worse} | {len(ss)} |"
                if dr == "j50":
                    if m in ("fixed", "oracle"):
                        tr = "- |"
                    else:
                        T = np.array([t_rec(rr[s]) for s in ss])
                        q["t_rec"] = [x if np.isfinite(x) else None for x in T]
                        med = np.median(T)
                        tr = (
                            f"{med:.0f} s" if np.isfinite(med) else "> 290 s"
                        ) + f" ({int(np.sum(~np.isfinite(T)))}) |"
                    ln += f" {fm(f['post'])} | {tr}"
                w(ln)
                res[f"{dr}/{k}/{m}{d}"] = q
    clip = {k: v["clipped"] for k, v in res.items() if v["clipped"]}
    w(f"\nRuns where told delta hit the +-224 Hz clip: {clip or 'none'}")
    (HERE / "tables.md").write_text("\n".join(out).strip() + "\n")
    (HERE / "summary.json").write_text(json.dumps(res, indent=1))
    print("\n".join(out))


if __name__ == "__main__":
    main()
