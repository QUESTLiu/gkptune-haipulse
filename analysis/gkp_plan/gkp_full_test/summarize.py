"""Summary of the full test: per setting x calibration x metric (eps10 = first 10 min, eps60 =
whole hour), logical error per cycle for every row (recal rows charged 0.5 per QEC stop), the best
lab schedule (picked on the TUNING seeds, never on the test seeds), paired ratios baseline / ours
with 90 % bootstrap CIs over seeds, % of seeds where ours is worse, estimator RMSE.

    python summarize.py --root D [--tune-root D] [--t 600_mh0.5] > table.txt
    (writes D/summary_t<t>.json)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("eps10", "eps60")
SETTINGS = ("closed", "k1", "k0.3", "k0.1")
CALS = ("eth10", "eth20")
TUNE_SEEDS = range(100, 200)


def charged(r, metric):
    """Logical error per cycle; recal: + 0.5 per QEC stop spread over the cycles between stops."""
    e = r[metric]
    if r["ctrl"].startswith("recal"):
        e = e + 0.5 * r["t_cycle_s"] / r["period_s"]
    return e


def load(root):
    """runs[(setting, cal, tag_extra)][row][seed] = json (tag_extra = '' for the main run)."""
    out = defaultdict(lambda: defaultdict(dict))
    mt = Path(root) / "mtune.json"
    picks = {k: v["pick"] for k, v in json.loads(mt.read_text()).items()} if mt.exists() else {}
    for d in sorted((Path(root) / "runs").glob("*")):
        m = re.match(
            r"(closed|k1|k0\.3|k0\.1)_m([\d.]+)_e([-\d.e]+)_(eth10|eth20)_t(\d+)(.*)", d.name
        )
        if not m:
            continue
        setting, mm, ee, cal, t, extra = m.groups()
        pk = picks.get(setting)
        if pk and (float(mm) != pk[0] or float(ee) != pk[1]):
            extra = f"{extra}_m{mm}_e{ee}"  # side checks (e.g. --ecal-off) kept apart
        for f in d.glob("*.json"):
            r = json.loads(f.read_text())
            row = f.stem.rsplit("_", 1)[0]
            out[(setting, cal, t + extra)][row][r["seed"]] = r
    # 10-min test runs: rows that were only run for 1 h (fixed, oracle, recal: probes-only, cheap)
    # enter with their first-10-min metric; the first 10 min of a 1-h run is the same trajectory
    # and the same 48 probes as a 10-min run (same seeds, same probe rng).
    # (a tag suffix, e.g. 600_mh0.5, is matched with the same suffix on the 1-h run: 3600_mh0.5)
    for (setting, cal, t), rows in list(out.items()):
        if not t.startswith("600"):
            continue
        for row, rs in out.get((setting, cal, "3" + t), {}).items():
            for sd, r in rs.items():
                if sd not in rows[row]:
                    rows[row][sd] = dict(r, eps60=r["eps10"], from_1h_run=True)
    return out


def main_row(rows, prefix):
    """the row of this family run on the test seeds (tuning variants only have seeds >= 100)."""
    c = [
        (sum(s not in TUNE_SEEDS for s in rs), r) for r, rs in rows.items() if r.startswith(prefix)
    ]
    c = [x for x in c if x[0] > 0]
    return max(c)[1] if c else None


def boot_ratio(b, o, n=4000, seed=0):
    """ratio of means sum(b)/sum(o) and median of the paired per-seed ratios b_s/o_s, each with a
    paired bootstrap 90 % CI over seeds."""
    rng = np.random.default_rng(seed)
    b, o = np.asarray(b), np.asarray(o)
    idx = rng.integers(0, len(b), size=(n, len(b)))
    rr = b[idx].mean(1) / o[idx].mean(1)
    pr = b / o
    mm = np.median(pr[idx], axis=1)
    q = lambda x: [float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))]  # noqa: E731
    return float(b.mean() / o.mean()), q(rr), float(np.median(pr)), q(mm)


def pick_lab(rows, metric, seeds):
    """best lab schedule = lowest mean charged error on the given seeds among fixed / recal*."""
    best, bv = None, np.inf
    for row, rs in rows.items():
        if not (row == "fixed" or row.startswith("recal")):
            continue
        v = [charged(rs[s], metric) for s in seeds if s in rs]
        if len(v) < max(1, len(seeds) // 2):
            continue
        if np.mean(v) < bv:
            best, bv = row, float(np.mean(v))
    return best


def summarize(root, tune_root=None, t_key="3600", metrics=METRICS):
    runs = load(root)
    tune = load(tune_root) if tune_root else runs
    res = {}
    for setting in SETTINGS:
        for cal in CALS:
            rows = runs.get((setting, cal, t_key))
            if not rows:
                continue
            ours = main_row(rows, "oursF")
            spsa = main_row(rows, "spsa")
            src = rows[ours] if ours else rows.get("fixed", {})
            test_seeds = sorted(s for s in src if s not in TUNE_SEEDS)
            trows = tune.get((setting, cal, t_key), {})
            ent = dict(n_seeds=len(test_seeds), rows=sorted(rows), ours=ours, spsa=spsa)
            for metric in metrics:
                lab = pick_lab(trows, metric, list(TUNE_SEEDS)) if trows else None
                lab_src = "tuning seeds"
                if lab is None:
                    lab, lab_src = pick_lab(rows, metric, test_seeds), "TEST seeds (no tuning runs)"
                me = dict(best_lab=lab, best_lab_picked_on=lab_src, rows={})
                for row, rs in rows.items():
                    v = [charged(rs[s], metric) for s in test_seeds if s in rs]
                    if not v:
                        continue
                    me["rows"][row] = dict(
                        n=len(v), mean=float(np.mean(v)), median=float(np.median(v)),
                        p10=float(np.quantile(v, 0.1)), p90=float(np.quantile(v, 0.9)),
                    )  # fmt: skip
                if ours:
                    ov = {s: charged(rows[ours][s], metric) for s in test_seeds}
                    for base in ("fixed", lab, spsa, "oracle"):
                        if not base or base not in rows:
                            continue
                        ss = [s for s in test_seeds if s in rows[base]]
                        b = [charged(rows[base][s], metric) for s in ss]
                        o = [ov[s] for s in ss]
                        r, ci, rmed, cimed = boot_ratio(b, o)
                        key = "best_lab" if base == lab else base
                        key = "spsa" if base == spsa else key
                        me[f"ratio_{key}_over_ours"] = dict(
                            ratio=r, ci90=ci, median_paired=rmed, ci90_median=cimed, n=len(ss),
                            pct_seeds_ours_worse=float(100 * np.mean(np.array(o) > np.array(b))),
                        )  # fmt: skip
                    est = [rows[ours][s]["est"] for s in test_seeds if rows[ours][s].get("est")]
                    k = metric[3:]
                    ee = [x[k] for x in est if k in x]
                    if ee:
                        ee = np.asarray(ee)
                        me["ours_rmse_median"] = dict(
                            eta_omega_pct=float(100 * np.median(ee[:, 0])),
                            delta_hz=float(np.median(ee[:, 1])),
                        )
                ent[metric] = me
            if ours:
                rr = [rows[ours][s] for s in test_seeds]
                nwin = [r["n_cycles"] / 3 for r in rr]
                ent["ours_engine_s_per_window"] = float(
                    np.median([r["t_engine_s"] / n for r, n in zip(rr, nwin, strict=True)])
                )
                ent["ours_told_clipped_windows"] = int(sum(r["n_told_clip"] for r in rr))
                ent["md_max_hz"] = float(max(r["md_max"] for r in rr))
            res[f"{setting}/{cal}"] = ent
    return res


def table(res):
    lines = []
    for key, ent in res.items():
        for metric in METRICS:
            me = ent.get(metric)
            if not me:
                continue
            rw = me["rows"]
            g = lambda r, rw=rw: rw[r]["mean"] if r in rw else float("nan")  # noqa: E731
            parts = [f"{key:13s} {metric}", f"n {ent['n_seeds']}"]
            parts += [f"fixed {g('fixed'):.3e}", f"lab({me['best_lab']}) {g(me['best_lab']):.3e}"]
            parts += [f"spsa {g(ent['spsa']) if ent['spsa'] else float('nan'):.3e}"]
            parts += [f"ours {g(ent['ours']) if ent['ours'] else float('nan'):.3e}"]
            parts += [f"oracle {g('oracle'):.3e}"]
            for b in ("fixed", "best_lab", "spsa"):
                x = me.get(f"ratio_{b}_over_ours")
                if x:
                    parts.append(
                        f"{b}/ours {x['ratio']:.3f} [{x['ci90'][0]:.2f},{x['ci90'][1]:.2f}] "
                        f"med {x['median_paired']:.3f} "
                        f"worse {x['pct_seeds_ours_worse']:.0f}%"
                    )
            if "ours_rmse_median" in me:
                m = me["ours_rmse_median"]
                parts.append(f"rmse {m['eta_omega_pct']:.2f}% {m['delta_hz']:.1f}Hz")
            lines.append(" | ".join(parts))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tune-root", type=Path, default=None)
    ap.add_argument("--t", default="3600")
    a = ap.parse_args()
    metrics = ("eps10",) if a.t.startswith("600") else METRICS
    res = summarize(a.root, a.tune_root, a.t, metrics)
    (a.root / f"summary_t{a.t}.json").write_text(json.dumps(res, indent=1))
    print(table(res))


if __name__ == "__main__":
    main()
