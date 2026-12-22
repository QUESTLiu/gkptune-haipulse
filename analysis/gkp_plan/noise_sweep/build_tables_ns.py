"""OursV3 tables for the noise-scale sweep: stationary window tables (physics only, readout and
mains applied at load) at the tracker's nuisance nodes s in S_NODES, for the truth family
k (``noise_k``: every de Neeve channel x k, recoil kept), i.e. noise_k(k * s), flip 0.
Same builder as v3n (``../sbs_loop_v2/build_tables_v2.stat_point``, EngineV2, c100, same grids).

Small sBs CDs x m (``--m``, default 1 = Royer eps for Delta 0.30; ``noise_sweep.scale_small``).

  python build_tables_ns.py --k 0.1 --dith v3n|r [--m 2] --workers 16 [--nodes ...] [--coarse]
  -> <outroot>/<dith>[_m<m>]/k<k>/s<s>.npz
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE.parent / "sbs_loop_v2"))

import build_tables_v2 as B  # noqa: E402

from qctrl.gkp.noise_sweep import cap_engine_v2, est_family, scale_small  # noqa: E402
from qctrl.gkp.sbs_v2 import DITHER_V2, EngineV2  # noqa: E402
from qctrl.gkp.sbs_v3_noise import S_NODES  # noqa: E402

DITHERS = {"v3n": DITHER_V2, "r": ((0.005, 0.0), (-0.005, 0.0))}


def table_path(
    root: Path, dith: str, k: float, s: float, m: float = 1.0, cap: float = 0.0, ramp: float = 0.0
) -> Path:
    d = dith + (f"_m{m:g}" if m != 1.0 else "") + (f"_O{cap:g}_r{ramp:g}" if cap else "")
    return Path(root) / d / f"k{k:g}" / f"s{s:g}.npz"


def code_sha() -> str:
    p = ROOT / "CODE_SHA"
    if p.exists():
        return p.read_text().strip()
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def init(k, s, dither, c, m=1.0, cap=0.0, ramp=0.0):
    nz = est_family(k, s, 0.0)
    if cap:
        B._E["e"] = cap_engine_v2(cap, m, noise=nz, cutoff=c, dither=dither, ramp_us=ramp)
    else:
        B._E["e"] = scale_small(EngineV2(noise=nz, cutoff=c, dither=dither), m)


def build(root, dith, k, s, workers, coarse=False, m=1.0, cap=0.0, ramp=0.0):
    out = table_path(root, dith, k, s, m, cap, ramp)
    if out.exists():
        return out
    ge, gd, c = B.GE_S, B.GD_S, B.C
    if coarse:
        ge = np.round(np.arange(-0.06, 0.061, 0.03), 6)
        gd = B.sym([0, 20, 60, 120, 200])
        c = 60
    dither = DITHERS[dith]
    t0 = time.time()
    S = np.zeros((len(ge), len(gd), len(dither), 64))
    jobs = [(i, j, a, b, False) for i, a in enumerate(ge) for j, b in enumerate(gd)]
    with Pool(workers, initializer=init, initargs=(k, s, dither, c, m, cap, ramp)) as pool:
        for i, j, P in pool.imap_unordered(B.stat_point, jobs, chunksize=4):
            S[i, j] = P
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        ge_s=ge,
        gd_s=gd,
        stat=S,
        dither=np.asarray(dither),
        noise=str(est_family(k, s, 0.0)),
        k=k,
        scale=s,
        small_scale=m,
        cap_omega=cap,
        ramp_us=ramp,
        cutoff=c,
        code_sha=code_sha(),
    )
    os.replace(tmp, out)
    print(out, f"{time.time() - t0:.0f}s", hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, required=True)
    ap.add_argument("--dith", choices=list(DITHERS), default="v3n")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--nodes", default=",".join(f"{s:g}" for s in S_NODES))
    ap.add_argument("--outroot", type=Path, default=HERE / "tables")
    ap.add_argument("--m", type=float, default=1.0, help="small-CD scale")
    ap.add_argument("--cap", type=float, default=0.0, help="capped tones, |Omega| <= cap rad/us")
    ap.add_argument("--ramp", type=float, default=1.0, help="sin^2 ramp per CD (us)")
    ap.add_argument("--coarse", action="store_true", help="smoke only: tiny grid, c 60")
    a = ap.parse_args()
    for s in (float(x) for x in a.nodes.split(",")):
        build(a.outroot, a.dith, a.k, s, a.workers, a.coarse, a.m, a.cap, a.ramp)


if __name__ == "__main__":
    main()
