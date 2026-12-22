"""Told-hardware table of the effective model for training (Phase B).

Nodes: 5 Chebyshev eta in eta0 x [0.85, 1.15] x 3 Chebyshev delta in delta0 x [0.95, 1.05]
(told Omega is compensated exactly by the amplitude, so it is not a table axis). Per node:
H2Model (S_k, G_kl), DerivTerm (D1, D2) and the all-order residual fit C (eff.ResFit, R per tone)
of eff.Sambe (CR: comp=True, the Stark-compensation frame; big CD: balanced tones). The training
simulator interpolates every array with the same Lagrange weights (hwinterp.py: error 1e-10).

    .venv/bin/python analysis/effective_model/build_table.py --gate CR --c 30
Output: $EFF_DATA/table_<gate>_c<c>.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eff  # noqa: E402
import exact  # noqa: E402
import validate as V  # noqa: E402

ETA0 = 0.05
DELTA0 = 2 * np.pi * 0.01  # rad/us (2 pi x 10 kHz)
ETA_PCT, DELTA_PCT = 15.0, 5.0


def cheb(n, lo, hi):
    x = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=["CR", "CDbig"], required=True)
    ap.add_argument("--c", type=int, required=True)
    ap.add_argument("--R", type=float, default=0.9, help="per-tone |A| fit range (rad/us)")
    ap.add_argument("--n-eta", type=int, default=5)
    ap.add_argument("--n-delta", type=int, default=3)
    ap.add_argument("--deg", type=int, default=12)
    ap.add_argument("--ngrid", type=int, default=None)
    ap.add_argument("--Mmax", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix of the output name (e.g. _R155)")
    a = ap.parse_args()
    bal = a.gate == "CDbig"
    comp = a.gate == "CR"
    ngrid = a.ngrid or (21 if bal else 17)
    etas = cheb(a.n_eta, ETA0 * (1 - ETA_PCT / 100), ETA0 * (1 + ETA_PCT / 100))
    dels = cheb(a.n_delta, DELTA0 * (1 - DELTA_PCT / 100), DELTA0 * (1 + DELTA_PCT / 100))
    out = {k: [] for k in ("S", "G", "D1", "D2", "C")}
    t0 = time.time()
    meta = None
    for e in etas:
        for dl in dels:
            sb = eff.Sambe(a.c, e, dl, ks=(1, -1), Mmax=a.Mmax, comp=comp)
            rf = eff.ResFit(sb, a.R, deg=a.deg, ngrid=ngrid, balanced=bal)
            dt = eff.DerivTerm(sb)
            out["S"].append(np.array(rf.h2m.S))
            out["G"].append(rf.h2m.G)
            out["D1"].append(dt.D1)
            out["D2"].append(dt.D2)
            out["C"].append(rf.fit.C)
            if meta is None:
                f = rf.fit
                meta = dict(U=f.U, V=f.V, allowed=f.allowed, mons=np.array(f.mons))
            print(f"eta {e / ETA0:.3f} delta {dl / DELTA0:.3f} fit_err {rf.fit_err:.1e} "
                  f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
    arr = {k: np.array(v).reshape((a.n_eta, a.n_delta) + np.shape(v[0])) for k, v in out.items()}
    info = dict(gate=a.gate, c=a.c, R=a.R, deg=a.deg, ngrid=ngrid, Mmax=a.Mmax, comp=comp,
                balanced=bal, nu=exact.NU_ETH, eta0=ETA0, delta0=DELTA0, eta_pct=ETA_PCT,
                delta_pct=DELTA_PCT, t_s=time.time() - t0)  # fmt: skip
    path = V.DATA / f"table_{a.gate}_c{a.c}{a.tag}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, etas=etas, dels=dels, info=json.dumps(info), **arr, **meta)
    print("wrote", path, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
