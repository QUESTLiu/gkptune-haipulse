# ruff: noqa: E501
"""Small-CD scale m AND the one-time gate calibration e_cal per setting in THIS engine (EffGrid
big CD = uni_v5 at told (e_cal, 0), true hardware nominal, no drift, static: the oracle floor),
on TUNING seeds only (100 + i), direct probes. The chosen (m, e_cal) per setting is then used by
every row, every table and every check of the full test (mtune.json "pick").

    python mtune.py --grid G.npz --settings closed,k1,k0.3,k0.1 --ms 1,1.5,2,2.5 \
        --ecals 0.02,0.03,0.04,0.05,0.06 --root D
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qctrl.gkp.full_test import EffGrid, EngineEFT  # noqa: E402
from qctrl.gkp.noise_sweep import noise_k  # noqa: E402
from qctrl.gkp.noise_sweep_v2 import herald_meas  # noqa: E402
from qctrl.gkp.probes import probe_eps  # noqa: E402
from qctrl.gkp.sbs_v2 import CLOSED_V2, Mains  # noqa: E402
from qctrl.gkp.states import gkp_state  # noqa: E402

SET = {"closed": 0.0, "k1": 1.0, "k0.3": 0.3, "k0.1": 0.1}
CHECK = (0, 1, 2, 5, 10, 20, 40)
_G: dict = {}


def eng(grid, setting, m):
    key = (setting, m)
    if key not in _G:
        k = SET[setting]
        nz = CLOSED_V2 if k == 0 else replace(noise_k(k), meas=tuple(herald_meas(0.015, 1)))
        if "grid" not in _G:
            _G["grid"] = EffGrid(grid)
        _G[key] = EngineEFT(_G["grid"], nz, m_small=m)
    return _G[key]


def probe_static(e, mains, start, told, n=40, truth_e=0.0):
    th = e.t_half_us * 1e-6
    rhos = {}
    for lab in ("0", "+"):
        v = gkp_state(lab, e.delta_gkp, e.c)
        rhos[lab] = np.outer(v, v.conj())
    P = {lab: [] for lab in rhos}

    def val(rho, lab, k):
        B = e.B["Z" if lab == "0" else "X"]
        return float((-1) ** k * np.trace(B @ rho).real / np.trace(rho).real)

    for lab in rhos:
        P[lab].append(val(rhos[lab], lab, 0))
    cache = {}
    for kc in range(n):
        for h, ax in enumerate(("q", "p")):
            t0 = (2 * (start + kc) + h) * th
            dm = mains.avg(t0, t0 + th) if mains is not None else 0.0
            key = (ax, round(dm, 9))
            Kl = cache.get(key)
            if Kl is None:
                ops = e.half_ops(told, (truth_e, dm))
                ops[f"big_{ax}"] = e.big(told, (truth_e, dm), ax)
                ops["md"] = dm - told[1]
                Kl = e.kraus_eft(ops, ax)
                if mains is None:
                    cache[key] = Kl
            for lab in rhos:
                r = e.channel(rhos[lab], Kl)
                rhos[lab] = r / np.trace(r).real
        if kc + 1 in CHECK:
            for lab in rhos:
                P[lab].append(val(rhos[lab], lab, kc + 1))
    ns = [c for c in CHECK if c <= n]
    return 0.5 * (probe_eps(ns, P["0"]) + probe_eps(ns, P["+"]))


def pick(tab, tol=0.01):
    """Fixed rule: smallest small-CD scale m whose best e_cal is within 1 % of the overall best
    (ties within the 6-seed noise go to the lower-energy, better-converged code), then the best
    e_cal for that m."""
    best = min(tab.values())
    by_m = {}
    for k, v in tab.items():
        m, ec = (float(x) for x in k.split(","))
        if v < by_m.get(m, (np.inf, None))[0]:
            by_m[m] = (v, ec)
    m = min(mm for mm, (v, _) in by_m.items() if v <= best * (1 + tol))
    return dict(pick=[m, by_m[m][1]], best_eps=by_m[m][0], overall_best_eps=best,
                rule="smallest m within 1 % of best, then best e_cal")  # fmt: skip


def task(job):
    grid, setting, m, ec, seed, n_probes, out, ms = job
    _G["mains_scale"] = ms
    if Path(out).exists():
        return out
    t0 = time.time()
    e = eng(grid, setting, m)
    k = SET[setting]
    rng = np.random.default_rng(10_000 + seed)
    mains = Mains.random(rng, scale=k * _G.get("mains_scale", 1.0)) if k > 0 else None
    starts = sorted(int(s) for s in rng.integers(0, 200_000, n_probes))
    nps = 1 if k == 0 else n_probes
    eps = [probe_static(e, mains, s, (ec, 0.0)) for s in starts[:nps]]
    rec = dict(setting=setting, m=m, e_cal=ec, seed=seed, eps=eps, eps_mean=float(np.mean(eps)),
               t_s=time.time() - t0)  # fmt: skip
    tmp = Path(out).with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--settings", default="closed,k1,k0.3,k0.1")
    ap.add_argument("--ms", default="1,1.5,2,2.5")
    ap.add_argument("--ecals", default="0.02,0.03,0.04,0.05,0.06")
    ap.add_argument("--seeds", default="100-105")
    ap.add_argument("--n-probes", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument(
        "--mains-scale",
        type=float,
        default=1.0,
        help="mains amplitude factor on top of k (output mtune_mh<f>/ and mtune_mh<f>.json)",
    )
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    sfx = f"_mh{a.mains_scale:g}" if a.mains_scale != 1.0 else ""
    od = a.root / f"mtune{sfx}"
    od.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    jobs = []
    ms = [float(x) for x in a.ms.split(",")]
    ecs = [float(x) for x in a.ecals.split(",")]
    for st in a.settings.split(","):
        for m in ms:
            for ec in ecs:
                for s in range(lo, hi + 1):
                    if SET[st] == 0 and s != lo:
                        continue
                    jobs.append((a.grid, st, m, ec, s, a.n_probes,
                                 str(od / f"{st}_m{m:g}_e{ec:g}_s{s}.json"), a.mains_scale))  # fmt: skip
    prog = a.root / "progress" / f"mtune{sfx}.txt"
    prog.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(task, jobs)):
            prog.write_text(f"{i + 1}/{len(jobs)} {Path(out).name} ({time.time() - t0:.0f}s)\n")
    prog.write_text(f"DONE {len(jobs)} in {time.time() - t0:.0f}s\n")
    path = a.root / f"mtune{sfx}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for st in a.settings.split(","):
        tab = dict(res.get(st, {}).get("eps", {}))  # merge with earlier scans
        for m in ms:
            for ec in ecs:
                v = [json.loads(Path(j[6]).read_text())["eps_mean"] for j in jobs
                     if j[1] == st and j[2] == m and j[3] == ec]  # fmt: skip
                tab[f"{m:g},{ec:g}"] = float(np.mean(v))
        res[st] = dict(eps=tab, **pick(tab))
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
