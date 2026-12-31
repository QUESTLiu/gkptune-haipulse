"""Half-mains sensitivity test (paper Sec. V-D): full vs half mains, side by side.

Reads the 10-min summaries (summarize.py: summary_t600.json = full mains, summary_t600_mh0.5.json
= half) and the 1-h figure JSONs (make_long.py: fig_long_<k>_<cal>.json = full,
fig_long_<k>_<cal>_mh0.5.json = half), all in this folder, and prints markdown tables:
mean and median logical error per cycle per row, paired ratios baseline / ours with 90 % CI.
Writes compare_mains_half.json.

    python compare_mains_half.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS10 = (("k1", "eth10"), ("k1", "eth20"), ("k0.3", "eth10"), ("k0.3", "eth20"))
ROWS_R = ("recal150", "spsa", "fixed")
CELLS60 = (("k1", "eth20"), ("k1", "eth10"), ("k0.3", "eth20"))


def r3(x):
    if not x:
        return "-"
    return f"{x['ratio']:.3f} [{x['ci90'][0]:.2f}, {x['ci90'][1]:.2f}]"


def ten_min(out):
    lines = [
        "| k | lab cal | mains | fixed | best lab | SPSA | ours | oracle | lab / ours | "
        "SPSA / ours | fixed / ours | ours worse than lab | δ RMSE ours |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag, fn in (("full", "summary_t600.json"), ("half", "summary_t600_mh0.5.json")):
        p = HERE / fn
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        for k, cal in CELLS10:
            ent = s.get(f"{k}/{cal}")
            if not ent:
                continue
            me = ent["eps10"]
            rw = me["rows"]

            def g(r, rw=rw):
                return f"{rw[r]['mean']:.3e} ({rw[r]['median']:.3e})" if r in rw else "-"

            lab = me["best_lab"]
            lo, so, fo = (me.get(f"ratio_{b}_over_ours") for b in ("best_lab", "spsa", "fixed"))
            row = dict(
                k=k, cal=cal, mains=tag, best_lab=lab, n=ent["n_seeds"],
                rows={r: rw[r] for r in ("fixed", lab, ent["spsa"], ent["ours"], "oracle")
                      if r in rw},
                lab_over_ours=lo, spsa_over_ours=so, fixed_over_ours=fo,
                ours_rmse=me.get("ours_rmse_median"),
            )  # fmt: skip
            out["ten_min"].append(row)
            dh = me["ours_rmse_median"]["delta_hz"]
            lines.append(
                f"| {k} | {cal[3:]} Hz | {tag} | {g('fixed')} | {g(lab)} ({lab}) | "
                f"{g(ent['spsa'])} | {g(ent['ours'])} | {g('oracle')} | {r3(lo)} "
                f"(med {lo['median_paired']:.3f}) | {r3(so)} | {r3(fo)} | "
                f"{lo['pct_seeds_ours_worse']:.0f} % | {dh:.1f} Hz |"
            )
    return lines


def one_hour(out):
    lines = [
        "| k | lab cal | mains | fixed | lab recal 150 s | SPSA | ours | oracle | lab / ours | "
        "SPSA / ours | fixed / ours | ours worse than lab | δ err ours / lab / fixed (Hz) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, cal in CELLS60:
        for tag, sfx in (("full", ""), ("half", "_mh0.5")):
            p = HERE / f"fig_long_{k}_{cal}{sfx}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            rw = d["rows"]

            def g(r, rw=rw):
                if r not in rw:
                    return "-"
                return f"{rw[r]['hour_mean']:.3e} ({rw[r]['hour_median']:.3e}) n{rw[r]['n']}"

            hr = {r: rw.get(r, {}).get("hour_ratio_over_ours") for r in ROWS_R}
            out["one_hour"].append(
                dict(
                    k=k, cal=cal, mains=tag, rows=rw,
                    ours_delta_err_hz=d["ours_delta_err_hz_median_after_1min"],
                    lab_delta_err_hz=d["lab_delta_abs_err_hz_median_after_1min"],
                    fixed_delta_err_hz=d["fixed_delta_err_hz_median_after_1min"],
                    fixed_delta_err_end_hz=d["fixed_delta_abs_err_hz_median_end"],
                )
            )  # fmt: skip
            lines.append(
                f"| {k} | {cal[3:]} Hz | {tag} | {g('fixed')} | {g('recal150')} | {g('spsa')} | "
                f"{g('oursF')} | {g('oracle')} | {r3(hr['recal150'])} "
                f"(med {hr['recal150']['paired_median_ratio']:.3f}) | {r3(hr['spsa'])} | "
                f"{r3(hr['fixed'])} | {hr['recal150']['pct_seeds_ours_worse']:.0f} % | "
                f"{d['ours_delta_err_hz_median_after_1min']:.1f} / "
                f"{d['lab_delta_abs_err_hz_median_after_1min']:.1f} / "
                f"{d['fixed_delta_err_hz_median_after_1min']:.1f} |"
            )
    return lines


def main():
    out = dict(ten_min=[], one_hour=[])
    print("## 10 min (mean (median) logical error per cycle; ratios = mean ratio [90 % CI])\n")
    print("\n".join(ten_min(out)))
    print("\n## 1 h (hour mean (median) per cycle)\n")
    print("\n".join(one_hour(out)))
    (HERE / "compare_mains_half.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
