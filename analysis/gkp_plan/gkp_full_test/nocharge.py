# ruff: noqa: E501
"""Sec. V main result without the 0.5-failure pause charge (analysis only, no new runs).

The lab baselines in main_results.json are charged 0.5 logical failures per recalibration pause
(labperiod.charged: + 0.5 t_cycle / P per cycle; the filtered lab is charged per short probe).
GKPTune has no pauses. This script recomputes the table rows

  charged     = same code path as labperiod.py / sp_select.py (reproduction check vs
                paper/figures/main_results.json),
  A_fixed_sel = no charge, every selected interval and probe length kept as in main_results.json,
  B_reselect  = no charge, selection on tuning seeds 100-103 redone (same candidates, same rules).
                The filtered-lab candidates exist only at the original periodic interval P_w, so
                B re-selects the probe length at that P_w.

Statistics as labperiod.boot (4000 paired resamples, rng seed 0, ratio of means, 90 % interval).
Writes nocharge.json next to this file and a progress file nocharge_progress.json; finished rows
are cached in nocharge_state.json and skipped on restart (delete it to recompute).

    .venv/bin/python analysis/gkp_plan/gkp_full_test/nocharge.py --root data/gkp_full_test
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
import sp_select as SP  # noqa: E402

MAIN = HERE.parents[2] / "paper" / "figures" / "main_results.json"
STATE = HERE / "nocharge_state.json"
PROG = HERE / "nocharge_progress.json"
KEYS = ("periodic", "R", "R_lo", "R_hi", "R_median_paired", "filt", "Rf", "Rf_lo", "Rf_hi",
        "Rf_median_paired")  # fmt: skip


def val(r, metric, charge):
    return LP.charged(r, metric) if charge else r[metric]


def select_periodic(rows, metric, t_run, charge):
    """labperiod.select with the charge switch (same tie rules)."""
    tab = {}
    for c in LP.CANDS:
        rs = rows.get(c, {})
        v = [val(rs[s], metric, charge) for s in LP.TUNE if s in rs]
        if len(v) == len(LP.TUNE):
            tab[c] = dict(mean=float(np.mean(v)), stops=LP.n_stops(c, t_run))
    cand = {c: e for c, e in tab.items() if c == "fixed" or e["stops"] > 0}
    win = min(cand, key=lambda c: (cand[c]["mean"], cand[c]["stops"])) if cand else None
    return win, {c: e["mean"] for c, e in tab.items()}


def select_filtered(rows, metric, pw, charge):
    """sp_select.select with the charge switch (same tie rule: lowest mean, then longer probe)."""
    tab = {}
    for tp in SP.TPS:
        c = SP.sp_name(tp, pw)
        rs = rows.get(c, {})
        v = [val(rs[s], metric, charge) for s in LP.TUNE if s in rs]
        if len(v) == len(LP.TUNE):
            tab[c] = dict(mean=float(np.mean(v)), t_p=tp)
    win = (
        min(tab, key=lambda c: (tab[c]["mean"], -tab[c]["t_p"]))
        if len(tab) == len(SP.TPS)
        else None
    )
    return win, {c: e["mean"] for c, e in tab.items()}


def score(lab_rows, ours_rows, metric, charge):
    ss = [s for s in LP.TEST if s in lab_rows and s in ours_rows]
    if len(ss) != 30:
        return None
    lab = np.array([val(lab_rows[s], metric, charge) for s in ss])
    ours = np.array([ours_rows[s][metric] for s in ss])
    b = LP.boot(lab, ours)
    return dict(lab=float(lab.mean()), ours=float(ours.mean()), R=b["ratio"], lo=b["ci90"][0],
                hi=b["ci90"][1], med=b["median_paired"],
                ours_lower=int(np.sum(ours < lab)))  # fmt: skip


def has30(rows):
    return rows is not None and sum(s in rows for s in LP.TEST) == 30


def load_row(root, lroot, r):
    """Raw run data for one main_results row: lab periodic candidates (tuning + test sources),
    filtered candidates, ours."""
    s = "closed" if r["k"] == "0" else f"k{r['k']}"
    c = f"eth{r['acc']}"
    if r["dur"] == "10 min":
        lab = LP.load_dir(LP.find(root, s, c, ""))
        od = [d for d in (root / "runs").glob(f"{s}_m*_{c}_t600") if "_e0_" not in d.name]
        ours = LP.load_dir(od[0])["oursF_0.0003_0.3"]
        ds = sorted((root / "runs").glob(f"{s}_m*_{c}_t600_sp"))
        sp = LP.load_dir(ds[0]) if ds else {}
        return dict(metric="eps10", t_run=600.0, tune=lab, test=lab, sp=sp, ours=ours)
    tune = LP.load_dir(LP.find(lroot, s, c, "_lp_pm12"))
    old = LP.load_dir(LP.find(lroot, s, c, "_pm12"))
    test = {}
    for cand in LP.CANDS:  # labperiod.py rule: old dir if it has >= 30 seeds, else the _lp dir
        test[cand] = old[cand] if cand in old and len(old[cand]) >= 30 else tune.get(cand, {})
    sp = LP.load_dir(LP.find(lroot, s, c, "_sp_pm12"))
    return dict(metric="eps60", t_run=3600.0, tune=tune, test=test, sp=sp,
                ours=old["oursF_0.0003_0.3"])  # fmt: skip


def do_row(d, r):
    m = d["metric"]
    pw = r["interval"]
    w_p_ch, tab_p_ch = select_periodic(d["tune"], m, d["t_run"], True)
    w_p_nc, tab_p_nc = select_periodic(d["tune"], m, d["t_run"], False)
    w_f_ch, tab_f_ch = select_filtered(d["sp"], m, pw, True)
    w_f_nc, tab_f_nc = select_filtered(d["sp"], m, pw, False)
    sel_p = f"recal{pw}"
    sel_f = SP.sp_name(r["filt_probe"], pw)
    out = dict(selection=dict(periodic_charged=w_p_ch, periodic_nocharge=w_p_nc,
                              filtered_charged=w_f_ch, filtered_nocharge=w_f_nc,
                              periodic_tuning_means_charged=tab_p_ch,
                              periodic_tuning_means_nocharge=tab_p_nc,
                              filtered_tuning_means_charged=tab_f_ch,
                              filtered_tuning_means_nocharge=tab_f_nc,
                              main_results_periodic=sel_p, main_results_filtered=sel_f))  # fmt: skip
    for tag, charge, wp, wf in (("charged", True, sel_p, sel_f), ("A_fixed_sel", False, sel_p, sel_f),
                                ("B_reselect", False, w_p_nc, w_f_nc)):  # fmt: skip
        rp = d["test"].get(wp) if wp else None
        rf = d["sp"].get(wf) if wf else None
        sp_ = score(rp, d["ours"], m, charge) if has30(rp) else None
        sf_ = score(rf, d["ours"], m, charge) if has30(rf) else None
        out[tag] = dict(periodic_pick=wp, filtered_pick=wf, periodic=sp_, filtered=sf_,
                        periodic_data=has30(rp), filtered_data=has30(rf))  # fmt: skip
    return out


def flat(r, res, tag):
    """main_results-style row (eps in 1e-3 per cycle)."""
    e = res[tag]
    p, f = e["periodic"], e["filtered"]
    iv = (
        int(e["periodic_pick"][5:])
        if e["periodic_pick"] and e["periodic_pick"] != "fixed"
        else e["periodic_pick"]
    )
    tp = None
    if e["filtered_pick"]:
        tp = float(e["filtered_pick"][len("recalsp") :].split("x")[0])
    row = dict(variant=tag, dur=r["dur"], k=r["k"], acc=r["acc"], interval=iv,
               ours=None if p is None else p["ours"] * 1e3, spsa=r["spsa"], fixed=r["fixed"],
               oracle=r["oracle"], filt_probe=tp, filt_every=r["filt_every"])  # fmt: skip
    for pre, s, lab in (("R", p, "periodic"), ("Rf", f, "filt")):
        if s is None:
            row.update({lab: None, pre: None, pre + "_lo": None, pre + "_hi": None,
                        pre + "_median_paired": None, pre + "_seeds_ours_lower": None})  # fmt: skip
        else:
            row.update({lab: s["lab"] * 1e3, pre: s["R"], pre + "_lo": s["lo"], pre + "_hi": s["hi"],
                        pre + "_median_paired": s["med"], pre + "_seeds_ours_lower": s["ours_lower"]})  # fmt: skip
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--long-root", type=Path, default=None, help="default ROOT/long")
    a = ap.parse_args()
    lroot = a.long_root or a.root / "long"
    rows = json.loads(MAIN.read_text())["rows"]
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for i, r in enumerate(rows):
        key = f"{r['dur']}|{r['k']}|{r['acc']}"
        if key not in state:
            state[key] = do_row(load_row(a.root, lroot, r), r)
            STATE.write_text(json.dumps(state, indent=1))
        PROG.write_text(json.dumps(dict(done=i + 1, total=len(rows), last=key)))
    # reproduction check: charged variant vs main_results.json
    maxdiff, picks_ok = 0.0, True
    for r in rows:
        res = state[f"{r['dur']}|{r['k']}|{r['acc']}"]
        ch = flat(r, res, "charged")
        for k in KEYS:
            maxdiff = max(maxdiff, abs(ch[k] - r[k]) / abs(r[k]))
        sel = res["selection"]
        picks_ok &= sel["periodic_charged"] == sel["main_results_periodic"]
        picks_ok &= sel["filtered_charged"] == sel["main_results_filtered"]
    out = dict(note="Sec. V main result without the 0.5-failure pause charge (nocharge.py). "
               "eps in 1e-3 per cycle, mean over 30 paired test seeds; R, Rf = lab / GKPTune "
               "(ratio of means), 90 % paired bootstrap (4000, seed 0). variant charged = "
               "reproduction of main_results.json; A_fixed_sel = no charge, same picks; "
               "B_reselect = no charge, picks redone on tuning seeds 100-103 (filtered lab at the "
               "original interval). spsa/fixed/oracle copied from main_results.json.",
               check=dict(max_rel_diff_vs_main_results=maxdiff, charged_picks_match=bool(picks_ok)),
               rows=[flat(r, state[f"{r['dur']}|{r['k']}|{r['acc']}"], t) for t in
                     ("A_fixed_sel", "B_reselect", "charged") for r in rows],
               selection={f"{r['dur']}|{r['k']}|{r['acc']}": state[f"{r['dur']}|{r['k']}|{r['acc']}"]["selection"]
                          for r in rows})  # fmt: skip
    (HERE / "nocharge.json").write_text(json.dumps(out, indent=1))
    print(f"check: max rel diff {maxdiff:.2e}, picks match {picks_ok}")
    for r in rows:
        res = state[f"{r['dur']}|{r['k']}|{r['acc']}"]
        a_, b_ = flat(r, res, "A_fixed_sel"), flat(r, res, "B_reselect")
        sel = res["selection"]
        print(f"{r['dur']:6s} k {r['k']:3s} {r['acc']} Hz | R {r['R']:.3f} -> {a_['R']:.3f} "
              f"[{a_['R_lo']:.3f},{a_['R_hi']:.3f}] | Rf {r['Rf']:.3f} -> {a_['Rf']:.3f} "
              f"[{a_['Rf_lo']:.3f},{a_['Rf_hi']:.3f}] | B picks {sel['periodic_nocharge']} "
              f"{sel['filtered_nocharge']} R {b_['R']} Rf {b_['Rf']}")  # fmt: skip


if __name__ == "__main__":
    main()
