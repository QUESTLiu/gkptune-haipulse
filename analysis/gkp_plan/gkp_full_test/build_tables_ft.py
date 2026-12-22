"""Tracker (OursF) window tables for the full test: Lamb-Dicke EngineV2 model of the loop (the
tracker does NOT know the beyond-LD big CD of the truth), c100, sbs_loop_v2 grids, dither v3n,
noise family noise_k(1.5 k s) at the 8 scale nodes (closed: one table, no noise), small CDs x m,
timing half = T + 25 us. Same builder as fno_in_loop/build_tables_fil.py (path adds m).

    python build_tables_ft.py --T 50 --k 1 --m 2 --workers 16 --root D
    -> D/tables/T<T>/m<m>/k<1.5k>/s<s>.npz
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(ROOT / "src"), str(HERE.parent / "sbs_loop_v2"), str(HERE.parent / "noise_sweep")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_tables_v2 as B  # noqa: E402
from build_tables_ns import DITHERS  # noqa: E402

from qctrl.gkp.noise_sweep import est_family, scale_small  # noqa: E402
from qctrl.gkp.sbs_v2 import CLOSED_V2, EngineV2  # noqa: E402
from qctrl.gkp.sbs_v3_noise import S_NODES  # noqa: E402

T_PAD = 25.0
K_MODEL = 1.5


def path_of(root, T, m, km, s):
    return Path(root) / "tables" / f"T{T:g}" / f"m{m:g}" / f"k{km:g}" / f"s{s:g}.npz"


def noise_of(km, s):
    if km == 0:
        return replace(CLOSED_V2, meas=("ideal", 0.0))
    return est_family(km, s, 0.0)


def init(km, s, m, T):
    e = EngineV2(noise=noise_of(km, s), cutoff=B.C, dither=DITHERS["v3n"], t_big_us=T,
                 t_half_us=T + T_PAD)  # fmt: skip
    B._E["e"] = scale_small(e, m)


def build(root, T, km, s, m, workers):
    out = path_of(root, T, m, km, s)
    if out.exists():
        return out
    ge, gd = B.GE_S, B.GD_S
    t0 = time.time()
    S = np.zeros((len(ge), len(gd), len(DITHERS["v3n"]), 64))
    jobs = [(i, j, a, b, False) for i, a in enumerate(ge) for j, b in enumerate(gd)]
    prog = Path(root) / "progress" / f"tab_T{T:g}_m{m:g}_k{km:g}.txt"
    prog.parent.mkdir(parents=True, exist_ok=True)
    with Pool(workers, initializer=init, initargs=(km, s, m, T)) as pool:
        for n, (i, j, P) in enumerate(pool.imap_unordered(B.stat_point, jobs, chunksize=4)):
            S[i, j] = P
            if (n + 1) % 100 == 0:
                prog.write_text(f"s{s:g} {n + 1}/{len(jobs)} {time.time() - t0:.0f}s\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, ge_s=ge, gd_s=gd, stat=S, dither=np.asarray(DITHERS["v3n"]),
             noise=str(noise_of(km, s)), k=km, scale=s, small_scale=m, T_big_us=T,
             t_half_us=T + T_PAD, cutoff=B.C)  # fmt: skip
    os.replace(tmp, out)
    print(out, f"{time.time() - t0:.0f}s", hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, required=True)
    ap.add_argument("--k", type=float, default=None, help="TRUE noise level (0 = closed)")
    ap.add_argument("--m", type=float, default=None)
    ap.add_argument(
        "--setting", default=None, help="closed / k1 / k0.3 / k0.1: k and m from mtune.json"
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    if a.setting:
        import json

        a.k = {"closed": 0.0, "k1": 1.0, "k0.3": 0.3, "k0.1": 0.1}[a.setting]
        a.m = json.loads((a.root / "mtune.json").read_text())[a.setting]["pick"][0]
    km = round(K_MODEL * a.k, 6)
    for s in S_NODES if a.k > 0 else (1.0,):
        build(a.root, a.T, km, s, a.m, a.workers)


if __name__ == "__main__":
    main()
