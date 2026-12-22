# ruff: noqa: E501
"""robust_v5 tables (rules fixed): numbers.md + data/rob5_compact.json.

python analysis/robust_v5/summarize.py      # reads $ROB5_DATA (default data/robust_v5)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("ROB5_DATA", DATA_DIR / "robust_v5"))
GATES = ("CD", "CDB", "CR", "CS")
GNAME = {"CD": "small CD", "CDB": "large CD", "CR": "CR", "CS": "CS"}
FORMS = ("raw", "r20")
FNAME = {"raw": "raw", "r20": "+ 20"}
FIX_E = {"drive": (1, 2, 5), "delta": (0.1, 0.5, 2)}
THR = 0.99


def tol(grid, F, thr=THR):
    """uni_v3 rule (open_robust/make_orb.py): smallest |e| (linear interpolation) where F < thr going
    out from e = 0, min over the two signs; 0 if F(0) < thr; None if F >= thr on the whole grid."""
    g = np.asarray(grid, float)
    F = np.asarray(F, float)
    o = np.argsort(g)
    g, F = g[o], F[o]
    i0 = int(np.where(g == 0)[0][0])
    if F[i0] < thr:
        return 0.0
    out = []
    for step in (1, -1):
        j = i0
        while 0 <= j + step < len(g) and F[j + step] >= thr:
            j += step
        if 0 <= j + step < len(g):
            a, b = F[j], F[j + step]
            out.append(abs(g[j] + (g[j + step] - g[j]) * (a - thr) / (a - b)))
    return min(out) if out else None


def collect():
    pts = json.loads((HERE / "points.json").read_text())["points"]
    out = {}
    for p in pts:
        pid = p["id"]
        nf = DATA / "nom" / f"{pid}.json"
        if not nf.exists():
            continue
        nom = json.loads(nf.read_text())
        rec = dict(id=pid, gate=p["gate"], N=p["N"], x=p["x"], T=p["T"], Tf=p["Tf"],
                   nominal={f: nom["F"][f]["F"] for f in FORMS}, scans={})  # fmt: skip
        for kind in ("drive", "delta"):
            rows = []
            for f in sorted((DATA / kind).glob(f"{pid}_*.json")):
                r = json.loads(f.read_text())
                assert r["id"] == pid and r["kind"] == kind
                assert all(
                    a == r["delta_told_nominal"] for a in r["awg_delta"]["fixed"]
                )  # case-2 tell = nominal
                assert all(
                    a == r["delta_true"] for a in r["awg_delta"]["regen"]
                )  # case-3 tell = true
                rows.append(r)
            rows.sort(key=lambda r: r["e_pct"])
            rec["scans"][kind] = dict(
                e=[r["e_pct"] for r in rows],
                in_range=[r["case3_in_range"] for r in rows],
                fixed={f: [r["fixed_true_frame"][f]["F"] for r in rows] for f in FORMS},
                fixed_told={f: [r["fixed_told_frame"][f]["F"] for r in rows] for f in FORMS},
                regen={f: [r["regen"][f]["F"] for r in rows] for f in FORMS},
                regen_gs={f: [r["regen"][f]["F_gs"] for r in rows] for f in FORMS},
                t_regen_r20=[r["info3"]["t_r20"] for r in rows],
                wall=[r.get("wall_s") for r in rows],
            )
        out[pid] = rec
    return out


def with0(e, F, F0, keep=None):
    e = list(e) + [0.0]
    F = list(F) + [F0]
    if keep is not None:
        keep = list(keep) + [True]
        e = [a for a, k in zip(e, keep, strict=True) if k]
        F = [a for a, k in zip(F, keep, strict=True) if k]
    return e, F


def fmt_tol(v, m):
    return f">{m:g}" if v is None else f"{v:.3g}"


def wm(vals, m):
    """worst (smallest) / median of tolerances (None = > m)."""
    a = np.array([np.inf if v is None else v for v in vals])
    w, md = float(np.min(a)), float(np.median(a))
    f = lambda v: f">{m:g}" if not np.isfinite(v) else f"{v:.3g}"  # noqa: E731
    return f"{f(w)} / {f(md)}"


def main():
    R = collect()
    lines = ["# robust_v5 numbers (uni_v5 last; closed; full multi-ion model; hidden error;)\n",
             f"Points with data: {len(R)} of 24. F = trace F on qubit x n < K, mean over spectator inputs. "
             "Detuning: true frame unless 'told frame'. Case 3 values outside the trained range are excluded "
             "from the case-3 numbers (listed at the end).\n"]  # fmt: skip
    lines.append("\n## Nominal F (case 1), per point\n")
    lines.append(
        "| gate | point | N | parameter | T (us) | raw | + 20 |\n|---|---|---|---|---|---|---|"
    )
    for g in GATES:
        for r in R.values():
            if r["gate"] == g:
                lines.append(f"| {GNAME[g]} | {r['id']} | {r['N']} | {r['x']:.3f} | {r['T']:.1f} | "
                             f"{r['nominal']['raw']:.5f} | {r['nominal']['r20']:.5f} |")  # fmt: skip
    comp = {}
    for kind, m in (("drive", 5), ("delta", 2)):
        lab = "drive scale" if kind == "drive" else "detuning"
        lines.append(
            f"\n## {lab}: error |e| (%) where F first drops below 0.99, worst / median over points ('>{m}' = never on the grid)\n"
        )
        lines.append("| gate | form | case 2 fixed | case 2 fixed, told frame | case 3 regenerated |\n|---|---|---|---|---|"
                     if kind == "delta" else "| gate | form | case 2 fixed | case 3 regenerated |\n|---|---|---|---|")  # fmt: skip
        for g in GATES:
            rs = [
                r
                for r in R.values()
                if r["gate"] == g and kind in r["scans"] and r["scans"][kind]["e"]
            ]
            if not rs:
                continue
            for f in FORMS:
                t2, t2o, t3 = [], [], []
                for r in rs:
                    s = r["scans"][kind]
                    t2.append(tol(*with0(s["e"], s["fixed"][f], r["nominal"][f])))
                    t2o.append(tol(*with0(s["e"], s["fixed_told"][f], r["nominal"][f])))
                    t3.append(tol(*with0(s["e"], s["regen"][f], r["nominal"][f], s["in_range"])))
                    comp.setdefault(r["id"], {}).setdefault(kind, {})[f] = dict(
                        tol_fixed=t2[-1], tol_fixed_told=t2o[-1], tol_regen=t3[-1]
                    )
                row = (
                    f"| {GNAME[g]} | {FNAME[f]} | {wm(t2, m)} | "
                    + (f"{wm(t2o, m)} | " if kind == "delta" else "")
                    + f"{wm(t3, m)} |"
                )
                lines.append(row)
        lines.append(
            f"\n### {lab}: F at fixed |e| (both signs pooled), median / worst over points x signs\n"
        )
        lines.append(
            "| gate | form | |e| % | case 1 nominal | case 2 fixed | case 3 regen | case 3 − case 2 | case 3 − case 1 |\n|---|---|---|---|---|---|---|---|"
        )
        for g in GATES:
            rs = [r for r in R.values() if r["gate"] == g and kind in r["scans"]]
            for f in FORMS:
                for ea in FIX_E[kind]:
                    c1, c2, c3, d32, d31 = [], [], [], [], []
                    for r in rs:
                        s = r["scans"][kind]
                        for i, e in enumerate(s["e"]):
                            if abs(abs(e) - ea) > 1e-9:
                                continue
                            c1.append(
                                r["nominal"][f]
                            )  # cases 1, 2: every value (all points x signs)
                            c2.append(s["fixed"][f][i])
                            if not s["in_range"][i]:  # case 3: told input outside the trained range
                                continue
                            c3.append(s["regen"][f][i])
                            d32.append(c3[-1] - c2[-1])
                            d31.append(c3[-1] - r["nominal"][f])
                    if not c2:
                        continue
                    mw = lambda a: f"{np.median(a):.5f} / {np.min(a):.5f}"  # noqa: E731
                    lines.append(f"| {GNAME[g]} | {FNAME[f]} | {ea:g} | {mw(c1)} | {mw(c2)} | {mw(c3)} | "
                                 f"{np.median(d32):+.2e} / {np.min(d32):+.2e} | {np.median(d31):+.2e} / {np.min(d31):+.2e} |")  # fmt: skip
    lines.append(
        "\n## POST HOC (not): tolerance over points whose nominal F >= 0.99 only, worst / median (n points)\n"
    )
    lines.append(
        "| error | gate | form | n | case 2 fixed | case 2 told frame | case 3 regenerated |\n|---|---|---|---|---|---|---|"
    )
    for kind, m in (("drive", 5), ("delta", 2)):
        for g in GATES:
            for f in FORMS:
                t2, t2o, t3 = [], [], []
                for r in R.values():
                    if r["gate"] != g or r["nominal"][f] < THR:
                        continue
                    s = r["scans"][kind]
                    t2.append(tol(*with0(s["e"], s["fixed"][f], r["nominal"][f])))
                    t2o.append(tol(*with0(s["e"], s["fixed_told"][f], r["nominal"][f])))
                    t3.append(tol(*with0(s["e"], s["regen"][f], r["nominal"][f], s["in_range"])))
                if t2:
                    lines.append(f"| {kind} | {GNAME[g]} | {FNAME[f]} | {len(t2)} | {wm(t2, m)} | "
                                 f"{wm(t2o, m) if kind == 'delta' else '='} | {wm(t3, m)} |")  # fmt: skip
    lines.append("\n## Case-3 values outside the trained range (scored, excluded above)\n")
    for r in R.values():
        for kind, s in r["scans"].items():
            for i, e in enumerate(s["e"]):
                if not s["in_range"][i]:
                    lines.append(f"- {r['id']} {kind} {e:+g} %: case 2 raw / + 20 {s['fixed']['raw'][i]:.5f} / "
                                 f"{s['fixed']['r20'][i]:.5f}; case 3 raw / + 20 {s['regen']['raw'][i]:.5f} / {s['regen']['r20'][i]:.5f}")  # fmt: skip
    walls = [w for r in R.values() for s in r["scans"].values() for w in s["wall"] if w]
    tr20 = [t for r in R.values() for s in r["scans"].values() for t in s["t_regen_r20"]]
    lines.append(f"\nTask wall time median {np.median(walls):.0f} s (max {np.max(walls):.0f} s); "
                 f"case-3 refine (20 steps) median {np.median(tr20):.2f} s, max {np.max(tr20):.1f} s (GPU, incl. nothing else).\n")  # fmt: skip
    (HERE / "numbers.md").write_text("\n".join(lines) + "\n")
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/rob5_compact.json").write_text(
        json.dumps(dict(points=R, tolerance=comp), indent=0)
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
