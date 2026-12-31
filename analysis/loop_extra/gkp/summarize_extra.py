# ruff: noqa: E501
"""Tables for the extra loop checks. Reads the new runs (--root) and the existing test-seed
runs of gkp_full_test (--ft-root, unchanged), writes summary.json and prints markdown tables.

    python summarize_extra.py --root data/loop_extra/gkp --ft-root data/gkp_full_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FT = HERE.parents[1] / "gkp_plan/gkp_full_test"
sys.path.insert(0, str(FT))
import labperiod as LP  # noqa: E402

ROWS = {"k1": "k1_m2_e0.03_eth20", "k0.3": "k0.3_m1.5_e0.03_eth20"}
LAB20 = {"k1": "recal150", "k0.3": "recal60"}  # labperiod.json 10-min winners (tuning seeds)
LABSP = {"k1": "recalsp10x75", "k0.3": "recalsp5x15"}  # sp_select 10-min locked winners
HERALDS = (0.003, 0.005, 0.01, 0.015, 0.03, 0.05)


def load(d):
    out = {}
    if not d.exists():
        return out
    for f in d.glob("*.json"):
        r = json.loads(f.read_text())
        out.setdefault(f.stem.rsplit("_", 1)[0], {})[r["seed"]] = r
    return out


def boot(b, o):
    return LP.boot(b, o)


def ratio_row(base, ours, seeds, metric="eps10"):
    ss = [s for s in seeds if s in base and s in ours]
    b = [LP.charged(base[s], metric) if metric in base[s] else np.nan for s in ss]
    o = [ours[s][metric] for s in ss]
    r = boot(b, o)
    r.update(n=len(ss), base_mean=float(np.mean(b)), ours_mean=float(np.mean(o)),
             pct_ours_worse=float(100 * np.mean(np.greater(o, b))))  # fmt: skip
    return r


def dstat(rows, seeds):
    v = [rows[s]["est"]["10"][1] for s in seeds if s in rows and rows[s].get("est")]
    return dict(n=len(v), median=float(np.median(v)), mean=float(np.mean(v))) if v else None


def fmt_r(r):
    return f"{r['ratio']:.3f} [{r['ci90'][0]:.2f}, {r['ci90'][1]:.2f}]"


def err_series(r):
    lg = r["log"]
    t = np.asarray(lg["t"])
    e = np.asarray(lg["told"])[:, 1] - np.asarray(lg["slow"])[:, 1]
    return t, e


def run_mean(t, x, w):
    dt = np.median(np.diff(t))
    k = max(1, int(round(w / dt)))
    c = np.convolve(np.abs(x), np.ones(k) / k, mode="valid")
    return t[: len(c)], c  # FORWARD window: value at t averages |x| over [t, t + w]


def first_below(t, c, t0, thr):
    sel = np.where((t >= t0) & (c <= thr))[0]
    return float(t[sel[0]] - t0) if len(sel) else np.inf


def probe_mean(r, lo, hi):
    v = [p["eps"] for p in r["probes"] if lo <= p["t"] < hi]
    return float(np.mean(v)) if v else np.nan


def task4(root, ft, out):
    print("\n## Task 4: herald detection efficiency (10 min, eth20, 30 test seeds)\n")
    print(
        "| row | herald | ours eps/cycle | lab20/ours [90% CI] | ours worse (seeds) | short-probe lab/ours | SPSA/ours | fixed/ours | oracle/ours | delta RMSE ours median (mean) Hz |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    res = {}
    seeds = range(30)
    for row, pre in ROWS.items():
        lab = load(ft / "runs" / f"{pre}_t3600")
        sp = load(ft / "runs" / f"{pre}_t600_sp").get(LABSP[row], {})
        main = load(ft / "runs" / f"{pre}_t600")
        spsa = main["spsa_0.3_100"]
        for h in HERALDS:
            if h == 0.015:
                ours = main["oursF_0.0003_0.3"]
            else:
                ours = load(root / "runs" / f"{pre}_t600_h{h:g}").get("oursF_0.0003_0.3", {})
            if len(ours) < 5:
                continue
            r = dict(lab20=ratio_row(lab[LAB20[row]], ours, seeds),
                     labsp=ratio_row(sp, ours, seeds) if sp else None,
                     spsa=ratio_row(spsa, ours, seeds) if h == 0.015 else None, fixed=ratio_row(lab["fixed"], ours, seeds),
                     oracle=ratio_row(lab["oracle"], ours, seeds), delta=dstat(ours, seeds))  # fmt: skip
            res[f"{row}/h{h:g}"] = r
            d = r["delta"]
            print(
                f"| {row} | {100 * h:g} % | {r['lab20']['ours_mean']:.4e} (n {r['lab20']['n']}) | {fmt_r(r['lab20'])} | {r['lab20']['pct_ours_worse']:.0f} % | "
                f"{fmt_r(r['labsp']) if r['labsp'] else '-'} | {fmt_r(r['spsa']) if r['spsa'] else 'not run'} | {r['fixed']['ratio']:.3f} | {r['oracle']['ratio']:.3f} | {d['median']:.1f} ({d['mean']:.1f}) |"
            )
    # reproduction check (seed 0, 1.5 %, new runner vs the Dec 7 run)
    rep = load(root / "runs" / f"{ROWS['k1']}_t600_h0.015").get("oursF_0.0003_0.3", {})
    if 0 in rep:
        old = load(ft / "runs" / f"{ROWS['k1']}_t600")["oursF_0.0003_0.3"][0]
        res["repro_seed0_k1"] = dict(new=rep[0]["eps10"], old=old["eps10"])
        print(
            f"\nReproduction check k1 seed 0 herald 1.5 %: new {rep[0]['eps10']:.6e}, Dec 7 {old['eps10']:.6e}"
        )
    out["task4"] = res


def task5(root, ft, out):
    res = {}
    print("\n## Task 5a: tracking accuracy, existing 10-min test runs (30 seeds, herald 1.5 %)\n")
    print(
        "| row | delta RMSE ours median / mean | SPSA median / mean | ours lower (seeds) | eta*Omega RMSE ours / SPSA (median, %) |"
    )
    print("|---|---|---|---|---|")
    for row, pre in ROWS.items():
        main = load(ft / "runs" / f"{pre}_t600")
        o, s = main["oursF_0.0003_0.3"], main["spsa_0.3_100"]
        ss = [k for k in range(30) if k in o and k in s]
        do = np.array([o[k]["est"]["10"][1] for k in ss])
        dsp = np.array([s[k]["est"]["10"][1] for k in ss])
        eo = np.array([o[k]["est"]["10"][0] for k in ss])
        esp = np.array([s[k]["est"]["10"][0] for k in ss])
        res[f"acc/{row}"] = dict(ours=[float(np.median(do)), float(do.mean())], spsa=[float(np.median(dsp)), float(dsp.mean())],
                                 pct_ours_lower=float(100 * np.mean(do < dsp)), eo=float(np.median(eo)), es=float(np.median(esp)))  # fmt: skip
        print(
            f"| {row} | {np.median(do):.1f} / {do.mean():.1f} Hz | {np.median(dsp):.1f} / {dsp.mean():.1f} Hz | {100 * np.mean(do < dsp):.0f} % | {100 * np.median(eo):.2f} / {100 * np.median(esp):.2f} |"
        )

    print(
        "\n## Task 5b/c: start-up convergence and recovery after a delta jump at 300 s (20 seeds)\n"
    )
    print(
        "Median over seeds of mean |told delta - true delta| (Hz) per time bin; t_conv / t_rec = first time after start / jump from which the NEXT 10 s average is <= 10 Hz (start) or <= 15 Hz (jump) (same rule for both methods).\n"
    )
    print(
        "| row | jump | arm | 0-10 s | 10-30 s | 30-60 s | 60-300 s | t_conv median (never) | +0-5 s | +5-15 s | +15-30 s | +30-60 s | +60-300 s | t_rec median (never) | eps/cycle 300-600 s | eps 0-300 s |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    bins0 = [(0, 10), (10, 30), (30, 60), (60, 300)]
    bins1 = [(0, 5), (5, 15), (15, 30), (30, 60), (60, 300)]
    for row, pre in ROWS.items():
        for J in (20, 50):
            runs = load(root / "runs" / f"{pre}_t600_j{J}at300")
            arms = {"ours": runs.get("oursF_0.0003_0.3", {}), "SPSA": runs.get("spsa_0.3_100", {})}
            post = {}
            for nm, rr in arms.items():
                if not rr:
                    continue
                B0, B1, tc, trc, e_post, e_pre = [], [], [], [], [], []
                for _s, r in sorted(rr.items()):
                    t, e = err_series(r)
                    tm, c = run_mean(t, e, 10.0)
                    ae = np.abs(e)
                    B0.append([np.mean(ae[(t >= x) & (t < y)]) for x, y in bins0])
                    B1.append([np.mean(ae[(t >= 300 + x) & (t < 300 + y)]) for x, y in bins1])
                    tc.append(first_below(tm, c, 0.0, 10.0))
                    trc.append(first_below(tm, c, 300.0, 15.0))
                    e_post.append(probe_mean(r, 300, 600))
                    e_pre.append(probe_mean(r, 0, 300))
                post[nm] = dict(zip(sorted(rr), e_post, strict=True))
                B0, B1 = np.nanmedian(B0, 0), np.nanmedian(B1, 0)
                tc, trc = np.array(tc), np.array(trc)
                res[f"jump/{row}/J{J}/{nm}"] = dict(n=len(rr), bins0=B0.tolist(), bins1=B1.tolist(),
                    t_conv_median=float(np.median(tc)), never_conv=int(np.sum(~np.isfinite(tc))),
                    t_rec_median=float(np.median(trc)), never_rec=int(np.sum(~np.isfinite(trc))),
                    eps_post=float(np.nanmean(e_post)), eps_pre=float(np.nanmean(e_pre)))  # fmt: skip
                print(
                    f"| {row} | +{J} Hz | {nm} | "
                    + " | ".join(f"{x:.1f}" for x in B0)
                    + f" | {np.median(tc):.1f} s ({np.sum(~np.isfinite(tc))}) | "
                    + " | ".join(f"{x:.1f}" for x in B1)
                    + f" | {np.median(trc):.1f} s ({np.sum(~np.isfinite(trc))}) | {np.nanmean(e_post):.4e} | {np.nanmean(e_pre):.4e} |"
                )
            for nm in ("fixed", "oracle"):
                rr = runs.get(nm, {})
                if rr:
                    ep = {s: probe_mean(r, 300, 600) for s, r in rr.items()}
                    post[nm] = ep
                    res[f"jump/{row}/J{J}/{nm}"] = dict(
                        n=len(rr), eps_post=float(np.nanmean(list(ep.values())))
                    )
            if "ours" in post and "SPSA" in post:
                ss = sorted(set(post["ours"]) & set(post["SPSA"]))
                r = boot([post["SPSA"][s] for s in ss], [post["ours"][s] for s in ss])
                res[f"jump/{row}/J{J}/spsa_over_ours_post"] = r
                extra = ""
                for nm in ("fixed", "oracle"):
                    if nm in post:
                        s2 = [s for s in ss if s in post[nm]]
                        extra += f", {nm}/ours {np.mean([post[nm][s] for s in s2]) / np.mean([post['ours'][s] for s in s2]):.3f}"
                print(
                    f"| | | SPSA/ours eps 300-600 s: {fmt_r(r)} (n {len(ss)}){extra} | | | | | | | | | | | | | |"
                )

    print(
        "\n## Task 5d: model mismatch (ours only; SPSA is model-free, its runs are unchanged; seeds 0-19)\n"
    )
    print(
        "| row | variant | ours eps/cycle | SPSA/ours [90% CI] | lab20/ours | ours(default)/ours(variant) | delta RMSE median Hz | s_hat end median |"
    )
    print("|---|---|---|---|---|---|---|---|")
    seeds = range(20)
    for row, pre in ROWS.items():
        main = load(ft / "runs" / f"{pre}_t600")
        lab = load(ft / "runs" / f"{pre}_t3600")
        for tag, lbl in (("", "default (readout x/÷1.1, scale learned)"), ("_ro2", "readout model x/÷2"),
                         ("_s1.792", "scale fixed: model noise 2.7x true"), ("_s0.5", "scale fixed: model noise 0.75x true")):  # fmt: skip
            ours = (
                main["oursF_0.0003_0.3"]
                if not tag
                else load(root / "runs" / f"{pre}_t600{tag}").get("oursF_0.0003_0.3", {})
            )
            if len(ours) < 5:
                continue
            r_sp = ratio_row(main["spsa_0.3_100"], ours, seeds)
            r_lab = ratio_row(lab[LAB20[row]], ours, seeds)
            r_def = ratio_row(main["oursF_0.0003_0.3"], ours, seeds)
            d = dstat(ours, seeds)
            sh = np.median([ours[s].get("s_hat_end", np.nan) for s in seeds if s in ours])
            res[f"mismatch/{row}{tag or '_default'}"] = dict(
                spsa=r_sp, lab20=r_lab, default=r_def, delta=d, s_hat=float(sh)
            )
            print(
                f"| {row} | {lbl} | {r_sp['ours_mean']:.4e} (n {r_sp['n']}) | {fmt_r(r_sp)} | {fmt_r(r_lab)} | {fmt_r(r_def)} | {d['median']:.1f} | {sh:.2f} |"
            )
    print(
        "\nBy seed group (readout x2: assumed efficiency too high / too low) and runaways (told delta at the clip):\n"
    )
    for row, pre in ROWS.items():
        main = load(ft / "runs" / f"{pre}_t600")["oursF_0.0003_0.3"]
        for tag in ("_ro2", "_s1.792", "_s0.5"):
            ours = load(root / "runs" / f"{pre}_t600{tag}").get("oursF_0.0003_0.3", {})
            for lbl, up in (("high", 0), ("low", 1)) if tag == "_ro2" else (("all", None),):
                ss = [k for k in ours if up is None or (k // 2) % 2 == up]
                if not ss:
                    continue
                r = boot([ours[k]["eps10"] for k in ss], [main[k]["eps10"] for k in ss])
                nclip = sum(ours[k]["n_told_clip"] > 0 for k in ss)
                dm = float(np.median([ours[k]["est"]["10"][1] for k in ss]))
                res[f"mismatch_split/{row}{tag}/{lbl}"] = dict(
                    r, n=len(ss), runaway=nclip, delta=dm
                )
                print(
                    f"- {row}{tag} {lbl}: variant/default {fmt_r(r)}, n {len(ss)}, clipped runs {nclip}, delta RMSE median {dm:.1f} Hz"
                )
    out["task5"] = res


def task6(root, ft, out):
    res = {}
    lat = root / "latency_bench_arc.json"
    if lat.exists():
        res["bench"] = json.loads(lat.read_text())
    print("\n## Task 6: delayed feedback, published drift (10 min, eth20, seeds 0-19)\n")
    print(
        "| row | delay | eps/cycle | / no delay [90% CI] | worse than no delay (seeds) | delta error RMS median (Hz) | delta error at landing median (Hz) |"
    )
    print("|---|---|---|---|---|---|---|")
    for row in ROWS:
        runs = load(root / "runs" / f"{row}_eth20_r0_pub")
        base = runs.get("lat0_q0.0003_0.3", {})
        if not base:
            continue
        main = load(ft / "runs" / f"{ROWS[row]}_t600")["oursF_0.0003_0.3"]
        ss = sorted(set(base) & set(main))
        res[f"{row}/lat0_vs_main"] = boot(
            [base[s]["eps"] for s in ss], [main[s]["eps10"] for s in ss]
        )
        for L in ("0", "0.1125", "0.225", "0.5625"):
            rr = runs.get(f"lat{L}_q0.0003_0.3", {})
            if not rr:
                continue
            ss = sorted(set(rr) & set(base))
            r = boot([rr[s]["eps"] for s in ss], [base[s]["eps"] for s in ss])
            r.update(n=len(ss), mean=float(np.mean([rr[s]["eps"] for s in ss])),
                     pct_worse=float(100 * np.mean([rr[s]["eps"] > base[s]["eps"] for s in ss])),
                     d_rms=float(np.median([rr[s]["d_err_rms"] for s in ss])),
                     d_land=float(np.nanmedian([rr[s].get("land_d_err_med", np.nan) for s in ss])))  # fmt: skip
            res[f"{row}/lat{L}"] = r
            nb = float(L) / 0.1125
            print(
                f"| {row} | {nb:g} blocks ({1e3 * float(L):.1f} ms) | {r['mean']:.4e} (n {r['n']}) | {fmt_r(r)} | {r['pct_worse']:.0f} % | {r['d_rms']:.1f} | {r['d_land']:.1f} |"
            )
        print(
            f"| {row} | check: lat0 (run_lat) / main oursF (run_ft) | | {fmt_r(res[f'{row}/lat0_vs_main'])} | | | |"
        )
    out["task6"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ft-root", type=Path, required=True)
    a = ap.parse_args()
    out = {}
    task4(a.root, a.ft_root, out)
    task5(a.root, a.ft_root, out)
    task6(a.root, a.ft_root, out)
    (HERE / "summary.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
