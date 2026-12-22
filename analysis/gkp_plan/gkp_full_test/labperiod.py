"""Lab recalibration period picked on the tuning seeds 100-103 (rule fixed in advance),
then scored on the 30 test seeds.

10-min rows: eps10 of the Dec 7 probes-only runs (runs/<setting>_m.._e.._<cal>_t3600/).
1-h rows: eps60 of the 12-probes-per-minute runs; tuning seeds in <..>_t3600_lp_pm12/, test seeds
in <..>_t3600_pm12/ (existing, recal150 / ours / SPSA) or <..>_t3600_lp_pm12/ (new winner runs).
Recal rows are charged 0.5 logical failure per stop (+0.5 t_cycle / P per cycle), as
summarize.py / make_long.py.

    python labperiod.py --root data/gkp_full_test [--long-root ROOT2] > table
    (writes labperiod.json next to this file)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TUNE = (100, 101, 102, 103)
TEST = tuple(range(30))
CANDS = ("fixed", "recal60", "recal150", "recal300", "recal900", "recal1800")
ROWS10 = [(s, c) for s in ("closed", "k1", "k0.3", "k0.1") for c in ("eth10", "eth20")]
ROWS60 = (("k1", "eth20"), ("k1", "eth10"), ("k0.3", "eth20"))


def n_stops(row, t_run):
    """recalibrations inside the run (stops at P+20, 2(P+20), ... s: P s QEC + 20 s dead)."""
    if row == "fixed":
        return 0
    P = float(row[5:])
    return int(t_run // (P + 20.0))


def charged(r, metric):
    e = r[metric]
    if r["ctrl"].startswith("recal"):
        e = e + 0.5 * r["t_cycle_s"] / r["period_s"]
    return e


def load_dir(d):
    out = {}
    if d is None or not d.exists():
        return out
    for f in d.glob("*.json"):
        r = json.loads(f.read_text())
        out.setdefault(f.stem.rsplit("_", 1)[0], {})[r["seed"]] = r
    return out


def find(root, setting, cal, suffix):
    ds = sorted((root / "runs").glob(f"{setting}_m*_e*_{cal}_t3600{suffix}"))
    ds = [d for d in ds if "_e0_" not in d.name]  # --ecal-off side check
    return ds[0] if ds else None


def boot(b, o, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    b, o = np.asarray(b), np.asarray(o)
    idx = rng.integers(0, len(b), (n, len(b)))
    rr = b[idx].mean(1) / o[idx].mean(1)
    q = [float(np.quantile(rr, 0.05)), float(np.quantile(rr, 0.95))]
    return dict(ratio=float(b.mean() / o.mean()), ci90=q, median_paired=float(np.median(b / o)))


def select(rows, metric, t_run):
    tab = {}
    for c in CANDS:
        rs = rows.get(c, {})
        v = [charged(rs[s], metric) for s in TUNE if s in rs]
        if len(v) != len(TUNE):
            tab[c] = dict(n=len(v))
            continue
        tab[c] = dict(n=len(v), mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)),
                      per_seed=[float(x) for x in v], stops=n_stops(c, t_run))  # fmt: skip
    # tie rule 1: schedules with no stop inside the run = ONE candidate ("fixed" represents it)
    cand = {c: e for c, e in tab.items() if "mean" in e and (c == "fixed" or e["stops"] > 0)}
    merged = [c for c, e in tab.items() if "mean" in e and c != "fixed" and e["stops"] == 0]
    # winner = lowest mean; exact tie -> fewer stops
    win = min(cand, key=lambda c: (cand[c]["mean"], cand[c]["stops"])) if cand else None
    d60 = None
    if "mean" in tab.get("recal60", {}) and "mean" in tab.get("recal150", {}):
        d60 = [a - b for a, b in zip(tab["recal60"]["per_seed"], tab["recal150"]["per_seed"],
                                     strict=True)]  # fmt: skip
    return dict(table=tab, no_recal_merged_into_fixed=merged, winner=win, diff_60_minus_150=d60)


def score(lab_rows, ours_rows, spsa_rows, metric):
    ss = [s for s in TEST if s in lab_rows and s in ours_rows and s in spsa_rows]
    lab = [charged(lab_rows[s], metric) for s in ss]
    ours = [ours_rows[s][metric] for s in ss]
    spsa = [spsa_rows[s][metric] for s in ss]
    return dict(n=len(ss), lab_mean=float(np.mean(lab)), lab_median=float(np.median(lab)),
                ours_mean=float(np.mean(ours)), spsa_mean=float(np.mean(spsa)),
                ours_over_lab=boot(ours, lab), spsa_over_lab=boot(spsa, lab),
                lab_over_ours=boot(lab, ours),
                pct_seeds_ours_worse=float(100 * np.mean(np.greater(ours, lab))))  # fmt: skip


def fmt_sel(name, sel):
    out = [f"### {name}: winner {sel['winner']}"]
    if sel["no_recal_merged_into_fixed"]:
        out.append(f"(no recalibration in the run, merged into fixed: "
                   f"{', '.join(sel['no_recal_merged_into_fixed'])})")  # fmt: skip
    out.append("| candidate | stops | tuning mean | min | max | per seed 100-103 |")
    out.append("|---|---|---|---|---|---|")
    for c, e in sel["table"].items():
        if "mean" not in e:
            out.append(f"| {c} | - | missing (n {e['n']}) | | | |")
            continue
        ps = ", ".join(f"{x:.3e}" for x in e["per_seed"])
        out.append(f"| {c} | {e['stops']} | {e['mean']:.4e} | {e['min']:.3e} | {e['max']:.3e} "
                   f"| {ps} |")  # fmt: skip
    if sel["diff_60_minus_150"]:
        out.append("60 s - 150 s per tuning seed: "
                   + ", ".join(f"{x:+.2e}" for x in sel["diff_60_minus_150"]))  # fmt: skip
    return "\n".join(out)


def fmt_score(sc):
    if not sc:
        return "test: (winner runs missing)"
    r = lambda x: f"{x['ratio']:.3f} [{x['ci90'][0]:.2f}, {x['ci90'][1]:.2f}]"  # noqa: E731
    return (f"test (n {sc['n']}): lab {sc['lab_mean']:.4e}, ours {sc['ours_mean']:.4e}, SPSA "
            f"{sc['spsa_mean']:.4e}; ours/lab {r(sc['ours_over_lab'])}, SPSA/lab "
            f"{r(sc['spsa_over_lab'])}, lab/ours {r(sc['lab_over_ours'])}; ours worse "
            f"{sc['pct_seeds_ours_worse']:.0f} %")  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="10-min data root (runs/)")
    ap.add_argument("--long-root", type=Path, default=None, help="1-h data root (default root)")
    a = ap.parse_args()
    lr = a.long_root or a.root
    res = dict(ten_min={}, one_hour={})
    print("## 10-min rows (eps10, first 10 min)\n")
    for s, c in ROWS10:
        lab = load_dir(find(a.root, s, c, ""))
        if not lab:
            continue
        sel = select(lab, "eps10", 600.0)
        d600 = a.root / "runs"
        od = [d for d in d600.glob(f"{s}_m*_{c}_t600") if "_e0_" not in d.name]
        rows600 = load_dir(od[0]) if od else {}
        ours = rows600.get("oursF_0.0003_0.3", {})
        spsa = rows600.get("spsa_0.3_100", {})
        w = sel["winner"]
        sc = score(lab[w], ours, spsa, "eps10") if w and ours and spsa else None
        sc150 = score(lab["recal150"], ours, spsa, "eps10") if ours and spsa else None
        res["ten_min"][f"{s}/{c}"] = dict(selection=sel, test_winner=sc, test_recal150=sc150)
        print(fmt_sel(f"{s} {c} (10 min)", sel))
        print(fmt_score(sc) + "\n")
    print("## 1-h rows (eps60, 12 probes/min)\n")
    for s, c in ROWS60:
        tune = load_dir(find(lr, s, c, "_lp_pm12"))
        old = load_dir(find(lr, s, c, "_pm12"))
        sel = select(tune, "eps60", 3600.0)
        w = sel["winner"]
        sc = None
        if w and old:
            labr = old.get(w) if w in old and len(old[w]) >= 30 else tune.get(w, {})
            if sum(x in labr for x in TEST) == 30:
                sc = score(labr, old["oursF_0.0003_0.3"], old["spsa_0.3_100"], "eps60")
        res["one_hour"][f"{s}/{c}"] = dict(selection=sel, test_winner=sc)
        print(fmt_sel(f"{s} {c} (1 h)", sel))
        print(fmt_score(sc) + "\n")
    (HERE / "labperiod.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
