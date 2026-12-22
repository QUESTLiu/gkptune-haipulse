# ruff: noqa: E501
"""Short-probe lab: pick t_p on the tuning seeds 100-103 at the matched dead
fraction, then score the locked winner on the 30 test seeds vs ours and SPSA (same statistics as
labperiod.py). Also: the filter's delta tracking error, recomputed offline (deterministic).

    python sp_select.py --root data/gkp_full_test [--long-root ROOT2] > table
    (writes sp_select.json next to this file)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import labperiod as LP  # noqa: E402

TPS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
# selected 20-s lab interval per row (labperiod.json winners)
PW60 = {("k1", "eth20"): 150, ("k1", "eth10"): 150, ("k0.3", "eth20"): 300}
PW10 = {("closed", "eth10"): 60, ("closed", "eth20"): 60, ("k1", "eth10"): 150,
        ("k1", "eth20"): 150, ("k0.3", "eth10"): 150, ("k0.3", "eth20"): 60,
        ("k0.1", "eth10"): 60, ("k0.1", "eth20"): 60}  # fmt: skip


def sp_name(tp, pw, half=False):
    return f"recalsp{'h' if half else ''}{tp:g}x{tp * pw / 20.0:g}"


def select(rows, metric, pw):
    tab = {}
    for tp in TPS:
        c = sp_name(tp, pw)
        rs = rows.get(c, {})
        v = [LP.charged(rs[s], metric) for s in LP.TUNE if s in rs]
        if len(v) != len(LP.TUNE):
            tab[c] = dict(n=len(v), t_p=tp)
            continue
        tab[c] = dict(n=len(v), t_p=tp, P=tp * pw / 20.0, mean=float(np.mean(v)),
                      min=float(min(v)), max=float(max(v)), per_seed=[float(x) for x in v])  # fmt: skip
    ok = {c: e for c, e in tab.items() if "mean" in e}
    win = min(ok, key=lambda c: (ok[c]["mean"], -ok[c]["t_p"])) if len(ok) == len(TPS) else None
    return dict(table=tab, winner=win, complete=len(ok) == len(TPS))


def delta_err(name, setting_cal, seeds, t_run):
    """median / p90 |told delta - true slow delta| over up time (t >= 60 s), all seeds."""
    from run_sp import ProbeKF, parse_sp

    from qctrl.gkp.full_test import drift_ft
    from qctrl.gkp.noise_sweep_v3 import CAL, RecalV3

    c = CAL[setting_cal]
    errs = []
    for s in seeds:
        d = drift_ft(s, t_run + 60.0, c.sd_hz)
        if name.startswith("recalsp"):
            tp, p, fac = parse_sp(name)
            ctl = ProbeKF(tp, p, d, c, seed=s, fac=fac)
        else:
            ctl = RecalV3(float(name[5:]), 20.0, d, c, seed=s)
        for t in np.arange(60.0, t_run, 2.0):
            if ctl.up(t):
                errs.append(abs(ctl.told_offset(0, t, None)[0][1] - d(t)[1]))
    return dict(median=float(np.median(errs)), p90=float(np.quantile(errs, 0.9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="10-min data root (runs/)")
    ap.add_argument("--long-root", type=Path, default=None)
    a = ap.parse_args()
    lr = a.long_root or a.root
    res = dict(one_hour={}, ten_min={})
    lab = json.loads((HERE / "labperiod.json").read_text())
    print("## 1-h rows (eps60, 12 probes/min)\n")
    for (s, c), pw in PW60.items():
        rows = LP.load_dir(LP.find(lr, s, c, "_sp_pm12"))
        old = LP.load_dir(LP.find(lr, s, c, "_pm12"))
        sel = select(rows, "eps60", pw)
        w = sel["winner"]
        sc = sch = None
        if w and sum(x in rows.get(w, {}) for x in LP.TEST) == 30:
            sc = LP.score(rows[w], old["oursF_0.0003_0.3"], old["spsa_0.3_100"], "eps60")
            sc["delta_err"] = delta_err(w, c, LP.TEST, 3600.0)
            sc["delta_err_old_lab"] = delta_err(f"recal{pw}", c, LP.TEST, 3600.0)
            wh = "recalsph" + w[len("recalsp") :]
            if sum(x in rows.get(wh, {}) for x in LP.TEST) == 30:
                sch = LP.score(rows[wh], old["oursF_0.0003_0.3"], old["spsa_0.3_100"], "eps60")
        old_lab = lab["one_hour"][f"{s}/{c}"]["test_winner"]
        res["one_hour"][f"{s}/{c}"] = dict(P_w=pw, selection=sel, test_winner=sc,
                                           test_half_sigma=sch, old_lab=old_lab)  # fmt: skip
        print(f"### {s} {c} (1 h), P_w {pw}: winner {w}")
        for nm, e in sel["table"].items():
            m = f"{e['mean']:.4e} [{e['min']:.3e}-{e['max']:.3e}]" if "mean" in e else "missing"
            print(f"  {nm}: {m}")
        print("  " + LP.fmt_score(sc))
        if sch:
            print("  half sigma: " + LP.fmt_score(sch))
        print()
    print("## 10-min rows (eps10)\n")
    for (s, c), pw in PW10.items():
        ds = sorted((a.root / "runs").glob(f"{s}_m*_{c}_t600_sp"))
        rows = LP.load_dir(ds[0]) if ds else {}
        od = [d for d in (a.root / "runs").glob(f"{s}_m*_{c}_t600") if "_e0_" not in d.name]
        r600 = LP.load_dir(od[0]) if od else {}
        sel = select(rows, "eps10", pw)
        w = sel["winner"]
        sc = None
        if w and sum(x in rows.get(w, {}) for x in LP.TEST) == 30 and r600:
            sc = LP.score(rows[w], r600["oursF_0.0003_0.3"], r600["spsa_0.3_100"], "eps10")
        res["ten_min"][f"{s}/{c}"] = dict(P_w=pw, selection=sel, test_winner=sc,
                                          old_lab=lab["ten_min"][f"{s}/{c}"]["test_winner"])  # fmt: skip
        print(f"### {s} {c} (10 min), P_w {pw}: winner {w}")
        for nm, e in sel["table"].items():
            m = f"{e['mean']:.4e} [{e['min']:.3e}-{e['max']:.3e}]" if "mean" in e else "missing"
            print(f"  {nm}: {m}")
        print("  " + LP.fmt_score(sc) + "\n")
    (HERE / "sp_select.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
