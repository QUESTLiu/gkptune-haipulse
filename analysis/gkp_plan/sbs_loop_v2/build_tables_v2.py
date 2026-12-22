"""Tables for the v2 loop (ETH timing, noise model v2), physics part only (no readout map, no
mains average: both are applied at load time, see ``load_estimator``).

  stat : stationary window probabilities of the TRUE outcomes vs MISMATCH (eps ratio, delta Hz)
         for the dither classes (cycling, as v1); ``--single`` = one class (no dither),
         each window stationary under itself (used only for the Fisher / dither choice)
  L    : table proxy, logical error per cycle of a 10-cycle memory at a fixed mismatch

  python build_tables_v2.py --phys eth|white|closed --scale 1.0 [--single] --workers 16
  -> tables_v2_<phys>_x<scale>[_single].npz  (git-ignored; copied to data)
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qctrl.gkp.sbs_v2 import (  # noqa: E402
    CLOSED_V2,
    DITHER_V2,
    ETH_V2,
    ETH_WHITE,
    EngineV2,
    mains_convolve,
)

PHYS = {"eth": ETH_V2, "white": ETH_WHITE, "closed": CLOSED_V2}
C = 100


def sym(v):
    v = np.asarray(v, dtype=float)
    return np.concatenate([-v[::-1][:-1], v]) if v[0] == 0 else np.concatenate([-v[::-1], v])


GE_S = np.round(np.arange(-0.06, 0.06 + 1e-9, 0.005), 6)
GD_S = sym(
    [0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 25, 30, 35, 40, 46, 52, 60, 70, 80, 90, 100]
    + [115, 130, 145, 160, 180, 200]
)
GE_L = np.round(np.arange(-0.10, 0.10 + 1e-9, 0.005), 6)
GD_OUT = sym([0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 17, 20, 25, 30, 35, 40, 45, 50])
_E = {}


def physics_noise(phys: str, scale: float):
    """Physical channels only (readout map applied later)."""
    nz = PHYS[phys].scaled(scale) if scale != 1.0 else PHYS[phys]
    return replace(nz, meas=("ideal", 0.0))


def init(phys, scale, dither):
    _E["e"] = EngineV2(noise=physics_noise(phys, scale), cutoff=C, dither=dither)


def stat_point(args):
    i, j, ge, gd, single = args
    e = _E["e"]
    if single:
        K = e.cycle_kraus((0.0, 0.0), (ge, gd))
        return i, j, e.window_probs([K])
    return i, j, e.window_probs([e.cycle_kraus(o, (ge, gd)) for o in e.dither])


def l_point(args):
    i, j, ge, gd = args
    e = _E["e"]
    return i, j, e.memory_error(e.cycle_kraus((0.0, 0.0), (ge, gd)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys", default="eth", choices=list(PHYS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-L", action="store_true")
    ap.add_argument("--coarse", action="store_true", help="smoke test only: tiny grid, c 60")
    a = ap.parse_args()
    global GE_S, GD_S, GE_L, C
    if a.coarse:
        GE_S, GE_L = (
            np.round(np.arange(-0.06, 0.061, 0.03), 6),
            np.round(np.arange(-0.1, 0.11, 0.05), 6),
        )
        GD_S, C = sym([0, 20, 60, 120, 200]), 60
    t0 = time.time()
    nc = 1 if a.single else len(DITHER_V2)
    S = np.zeros((len(GE_S), len(GD_S), nc, 64))
    L = np.zeros((len(GE_L), len(GD_S)))
    with Pool(a.workers, initializer=init, initargs=(a.phys, a.scale, DITHER_V2)) as pool:
        jobs = [(i, j, ge, gd, a.single) for i, ge in enumerate(GE_S) for j, gd in enumerate(GD_S)]
        for n, (i, j, P) in enumerate(pool.imap_unordered(stat_point, jobs, chunksize=4)):
            S[i, j] = P
            if (n + 1) % 200 == 0:
                print(f"stat {n + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        if not a.no_L:
            jobs = [(i, j, ge, gd) for i, ge in enumerate(GE_L) for j, gd in enumerate(GD_S)]
            for i, j, v in pool.imap_unordered(l_point, jobs, chunksize=8):
                L[i, j] = v
    print(f"done {time.time() - t0:.0f}s", flush=True)
    try:
        sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True)
    except Exception:
        sha = (HERE / "CODE_SHA").read_text() if (HERE / "CODE_SHA").exists() else "unknown"
    out = HERE / f"tables_v2_{a.phys}_x{a.scale:g}{'_single' if a.single else ''}.npz"
    np.savez(
        out,
        ge_s=GE_S,
        gd_s=GD_S,
        stat=S,
        ge_l=GE_L,
        L=L,
        dither=np.asarray(DITHER_V2 if not a.single else [(0.0, 0.0)]),
        noise=str(physics_noise(a.phys, a.scale)),
        code_sha=sha.strip(),
    )
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())


def load_estimator(path, rec_ab, mains_scale, gd_out=GD_OUT):
    """(ge, gd_out, P) estimator window table: readout / herald map (a, b) applied to the true
    outcome records, then averaged over the mains distribution (amplitudes x mains_scale)."""
    z = np.load(path)
    S = np.asarray(z["stat"])
    a, b = rec_ab
    if a or b:
        F = np.array([[1 - a, b], [a, 1 - b]])
        T = S.reshape(S.shape[:3] + (2,) * 6)
        for ax in range(6):
            T = np.moveaxis(np.tensordot(F, T, axes=([1], [3 + ax])), 0, 3 + ax)
        S = T.reshape(S.shape)
    Sc = mains_convolve(np.asarray(z["gd_s"]), S, gd_out, mains_scale, axis=1)
    Sc = np.clip(Sc, 1e-12, None)
    Sc /= Sc.sum(axis=-1, keepdims=True)
    return np.asarray(z["ge_s"]), gd_out, Sc


def load_L(path, mains_scale, gd_out=GD_OUT):
    z = np.load(path)
    Lc = mains_convolve(np.asarray(z["gd_s"]), np.asarray(z["L"]), gd_out, mains_scale, axis=1)
    return np.asarray(z["ge_l"]), gd_out, Lc


if __name__ == "__main__":
    main()
