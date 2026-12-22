"""Long continuous-calibration runs (1 h, 12 probes per minute): time series and figure.

(a) logical error per cycle vs time (1-min windows): fixed / ours / lab recal 150 s / SPSA /
    oracle, median and 10-90 % band over the 30 test seeds;
(b) true slow delta vs our estimate for 3 example seeds; inset: median |delta error| vs time
    over seeds for ours, fixed and the lab recal (lab: up time only);
(c) eta*Omega: true vs ours' estimate (gate calibration e_cal removed, and a per-seed offset =
    median error after 5 min removed POST HOC, using the truth). The eta*Omega drift is NOT
    tracked: even after this removal the estimate is worse than guessing "no drift".
Also: time until the fixed pulse's median error exceeds ours by 10 % / 2x, fraction of time QEC
runs, hour means with paired 90 % CIs.

    python make_long.py --root D --setting k1 --cal eth20 --out fig_long_k1_eth20.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROWS = (("fixed", "fixed (calibrated once)", "0.5"), ("recal150", "lab recal 150 s", "tab:blue"),
        ("spsa", "SPSA", "tab:orange"), ("oursF", "ours", "tab:red"),
        ("oracle", "oracle", "k"))  # fmt: skip


def load(root, setting, cal, t="3600", tag="_pm12"):
    ds = sorted((Path(root) / "runs").glob(f"{setting}_m*_{cal}_t{t}{tag}"))
    if not ds:
        raise SystemExit(f"no runs for {setting} {cal}")
    rows = {}
    for f in ds[0].glob("*.json"):
        r = json.loads(f.read_text())
        rows.setdefault(r["ctrl"], {})[r["seed"]] = r
    return ds[0].name, rows


def series(rs, charge=0.0):
    seeds = sorted(rs)
    m = np.array(
        [[np.nan if x is None else x for x in rs[s]["series_eps_per_min"]] for s in seeds], float
    )
    return seeds, m + charge


def boot(b, o, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    b, o = np.asarray(b), np.asarray(o)
    idx = rng.integers(0, len(b), (n, len(b)))
    rr = b[idx].mean(1) / o[idx].mean(1)
    return float(b.mean() / o.mean()), [float(np.quantile(rr, 0.05)), float(np.quantile(rr, 0.95))]


def first_cross(ratio, thr, k=3):
    """first minute from which the k-minute rolling median of ratio stays >= thr to the end."""
    r = np.array([np.nanmedian(ratio[max(0, i - k + 1) : i + 1]) for i in range(len(ratio))])
    ok = r >= thr
    for i in range(len(ok)):
        if ok[i:].all():
            return i + 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--setting", default="k1")
    ap.add_argument("--cal", default="eth20")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--examples", default="0,1,2")
    ap.add_argument("--t", default="3600")
    ap.add_argument("--tag", default="_pm12")
    a = ap.parse_args()
    name, rows = load(a.root, a.setting, a.cal, a.t, a.tag)
    any_r = next(iter(next(iter(rows.values())).values()))
    tc, e_cal = any_r["t_cycle_s"], any_r["e_cal"]
    out = dict(dir=name, setting=a.setting, cal=a.cal, t_cycle_s=tc, e_cal=e_cal, rows={})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    S = {}
    for key, lab, col in ROWS:
        if key not in rows:
            continue
        rs = rows[key]
        ch = 0.5 * tc / 150.0 if key == "recal150" else 0.0
        seeds, m = series(rs, ch)
        S[key] = (seeds, m)
        t = np.arange(m.shape[1]) + 0.5
        med = np.nanmedian(m, 0)
        lo, hi = np.nanquantile(m, 0.1, 0), np.nanquantile(m, 0.9, 0)
        ax[0].plot(t, med, color=col, label=f"{lab} (n {len(seeds)})")
        ax[0].fill_between(t, lo, hi, color=col, alpha=0.12, lw=0)
        e60 = [rs[s]["eps60"] + ch for s in seeds]
        wall = float(np.median([rs[s]["wall_s"] for s in seeds]) / 3600)
        ent = dict(n=len(seeds), hour_mean=float(np.mean(e60)), hour_median=float(np.median(e60)),
                   first10_mean=float(np.mean([rs[s]["eps10"] + ch for s in seeds])),
                   first10_median_per_min=float(np.nanmedian(m[:, :10])),
                   last10_median_per_min=float(np.nanmedian(m[:, -10:])),
                   wall_h_median=wall)  # fmt: skip
        if key == "recal150":
            ent["running_fraction"] = float(1 - np.mean([rs[s]["dead_frac"] for s in seeds]))
            # one period = P s of QEC + dead s of calibration; n_cal = stops in t_run
            ent["stops_per_hour"] = float(
                np.mean([rs[s]["n_cal"] * 3600.0 / rs[s]["t_run"] for s in seeds])
            )
        else:
            ent["running_fraction"] = 1.0
        out["rows"][key] = ent
    ax[0].set_yscale("log")
    ax[0].set_xlabel("time (min)")
    ax[0].set_ylabel("logical error per cycle (1-min windows)")
    ax[0].set_title(f"(a) {a.setting}, lab cal {a.cal[3:]} Hz: median, 10-90 % band")
    ax[0].legend(fontsize=7)
    # ratios and crossing times
    if "oursF" in S:
        so, mo = S["oursF"]
        for key in ("fixed", "recal150", "spsa", "oracle"):
            if key not in S:
                continue
            sb, mb = S[key]
            ss = [s for s in so if s in sb]
            b = [rows[key][s]["eps60"] for s in ss]
            o = [rows["oursF"][s]["eps60"] for s in ss]
            if key == "recal150":
                b = [x + 0.5 * tc / 150.0 for x in b]
            r, ci = boot(b, o)
            out["rows"][key]["hour_ratio_over_ours"] = dict(
                ratio=r,
                ci90=ci,
                paired_median_ratio=float(np.median(np.array(b) / np.array(o))),
                pct_seeds_ours_worse=float(100 * np.mean(np.array(o) > b)),
            )
        if "fixed" in S:
            ratio = np.nanmedian(S["fixed"][1], 0) / np.nanmedian(mo, 0)
            out["fixed_over_ours_median_by_min"] = ratio.tolist()
            out["minutes_until_fixed_exceeds_ours"] = {
                "10%": first_cross(ratio, 1.1),
                "2x": first_cross(ratio, 2.0),
            }
    # (b) delta and (c) eta*Omega tracking
    ex = [int(x) for x in a.examples.split(",")]
    cols = ("tab:red", "tab:purple", "tab:green")
    if "oursF" in rows:
        ro = rows["oursF"]
        errs_d, errs_e, errs_raw, tl, offsets = [], [], [], None, []
        for s in sorted(ro):
            lg = ro[s]["log"]
            t = np.asarray(lg["t"]) / 60
            sl, to = np.asarray(lg["slow"]), np.asarray(lg["told"])
            est_e = (1 + to[:, 0]) / (1 + e_cal) - 1
            # ours' eta*Omega estimate walks away from the truth over the hour (cause not
            # tested). For panel (c) a per-seed offset (median error after 5 min, uses the truth:
            # POST HOC) is removed; the raw error is reported too. eta*Omega is not tracked.
            late = t >= 5
            off = float(np.median(est_e[late] - sl[late, 0])) if late.any() else 0.0
            offsets.append(off)
            errs_raw.append(np.abs(est_e - sl[:, 0]))
            est_e = est_e - off
            errs_d.append(np.abs(to[:, 1] - sl[:, 1]))
            errs_e.append(np.abs(est_e - sl[:, 0]))
            tl = t if tl is None or len(t) < len(tl) else tl
            if s in ex:
                c = cols[ex.index(s)]
                ax[1].plot(t, sl[:, 1], color=c, lw=1.5, label=f"seed {s} true")
                ax[1].plot(t, to[:, 1], color=c, lw=0.8, ls="--", label=f"seed {s} ours")
                ax[2].plot(t, 100 * sl[:, 0], color=c, lw=1.5)
                ax[2].plot(t, 100 * est_e, color=c, lw=0.8, ls="--")
        n = min(len(x) for x in errs_d)
        Ed, Ee = np.array([x[:n] for x in errs_d]), np.array([x[:n] for x in errs_e])
        tl = tl[:n]
        out["ours_delta_abs_err_hz"] = dict(
            t_min=tl.tolist(),
            median=np.median(Ed, 0).tolist(),
            p90=np.quantile(Ed, 0.9, 0).tolist(),
        )
        out["ours_etaomega_abs_err_pct"] = dict(
            median=(100 * np.median(Ee, 0)).tolist(), p90=(100 * np.quantile(Ee, 0.9, 0)).tolist()
        )
        out["ours_etaomega_posthoc_offset_pct"] = dict(
            median=float(100 * np.median(offsets)), p10=float(100 * np.quantile(offsets, 0.1)),
            p90=float(100 * np.quantile(offsets, 0.9)))  # fmt: skip
        sel = tl >= 1
        out["ours_delta_err_hz_median_after_1min"] = float(np.median(Ed[:, sel]))
        out["ours_etaomega_err_pct_median_after_1min"] = float(100 * np.median(Ee[:, sel]))
        Er = np.array([x[:n] for x in errs_raw])
        out["ours_etaomega_raw_err_pct_median_after_1min"] = float(100 * np.median(Er[:, sel]))
        out["ours_etaomega_raw_err_pct_median_last10min"] = float(
            100 * np.median(Er[:, tl >= tl[-1] - 10])
        )
        # baseline: guess "no eta*Omega drift" (error = |true slow eta*Omega|)
        Et = np.array([np.abs(np.asarray(ro[s]["log"]["slow"])[:n, 0]) for s in sorted(ro)])
        out["const_etaomega_err_pct_median_after_1min"] = float(100 * np.median(Et[:, sel]))
        out["fixed_delta_err_hz_median_after_1min"] = float(
            np.median(
                np.array([np.abs(np.asarray(ro[s]["log"]["slow"])[:n, 1]) for s in sorted(ro)])[
                    :, sel
                ]
            )
        )
        axd = ax[1].inset_axes([0.58, 0.08, 0.4, 0.32])
        axd.plot(tl, np.median(Ed, 0), color="tab:red", lw=1)
        axd.fill_between(tl, 0, np.quantile(Ed, 0.9, 0), color="tab:red", alpha=0.15, lw=0)
        # fixed: told delta never changes -> error = |true slow delta|
        if "fixed" in rows:
            fe = np.array(
                [
                    np.abs(np.asarray(rows["fixed"][s]["truth_series"]["slow"])[:, 1])
                    for s in sorted(rows["fixed"])
                ]  # fmt: skip
            )
            tf = np.asarray(rows["fixed"][sorted(rows["fixed"])[0]]["truth_series"]["t"]) / 60
            axd.plot(tf, np.median(fe, 0), color="0.5", lw=1)
            out["fixed_delta_abs_err_hz_median_end"] = float(np.median(fe[:, -1]))
        # lab recal: told delta of the active calibration vs truth, up time only
        if "recal150" in rows:
            le, tt = [], None
            for s in sorted(rows["recal150"]):
                r = rows["recal150"][s]
                P, Dd = float(r["period_s"]), 20.0
                ts = np.asarray(r["truth_series"]["t"], float)
                sl = np.asarray(r["truth_series"]["slow"])[:, 1]
                cal = {int(k): v for k, v in r["recal_told"].items()}
                e = np.full(len(ts), np.nan)
                for j, tj in enumerate(ts):
                    if tj < P:
                        i = 0
                    else:
                        if ((tj - P) % (P + Dd)) < Dd:
                            continue  # dead time
                        i = 1 + int((tj - P) // (P + Dd))
                    if i in cal:
                        e[j] = abs(cal[i][1] - sl[j])
                le.append(e)
                tt = ts / 60
            Le = np.array(le)
            axd.plot(tt, np.nanmedian(Le, 0), color="tab:blue", lw=0.8)
            ok = tt >= 1
            out["lab_delta_abs_err_hz_median_after_1min"] = float(np.nanmedian(Le[:, ok]))
            out["lab_delta_abs_err_hz_p90_after_1min"] = float(np.nanquantile(Le[:, ok], 0.9))
            out["ours_delta_abs_err_hz_p90_after_1min"] = float(np.quantile(Ed[:, sel], 0.9))
        axd.set_title("|δ error| median, Hz (red ours, grey fixed, blue lab)", fontsize=6)
        axd.tick_params(labelsize=6)
        axe = ax[2].inset_axes([0.58, 0.08, 0.4, 0.32])
        axe.plot(tl, 100 * np.median(Ee, 0), color="tab:red", lw=1)
        axe.fill_between(tl, 0, 100 * np.quantile(Ee, 0.9, 0), color="tab:red", alpha=0.15, lw=0)
        axe.set_title("|η·Ω error| median, p90 (%)", fontsize=6)
        axe.tick_params(labelsize=6)
    ax[1].set_xlabel("time (min)")
    ax[1].set_ylabel("slow δ offset (Hz)")
    ax[1].set_title("(b) δ: true (solid) vs our estimate (dashed)")
    ax[1].legend(fontsize=6, loc="upper left")
    ax[2].set_xlabel("time (min)")
    ax[2].set_ylabel("η·Ω drift (%)")
    ax[2].set_title("(c) η·Ω NOT tracked: true vs ours (post-hoc offset removed)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=180)
    js = a.out.with_suffix(".json")
    js.write_text(json.dumps(out, indent=1))
    keep = {k: v for k, v in out.items() if not isinstance(v, (dict, list)) or k == "rows"}
    print(json.dumps(keep, indent=1))
    print("minutes until fixed > ours:", out.get("minutes_until_fixed_exceeds_ours"))


if __name__ == "__main__":
    main()
