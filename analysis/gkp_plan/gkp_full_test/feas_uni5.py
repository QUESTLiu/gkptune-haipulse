# ruff: noqa: E501
"""Feasibility: does uni_v5 (told s_eta, s_delta, s_om as real inputs) cover the GKP big sBs CD
on one ion, one mode (eta 0.05, nu 2 pi x 1.7 MHz, x 1.2584)? Gate scores in the effective
model (c100, bigcd_real BigCDModel) and the closed logical error per sBs cycle (EngineGB), vs
the flat tone (flat0, no calibration). Also the compiler's own verified F (eff N x M, c80/K45).

    python feas_uni5.py --T 50,70,100 [--om 0.98,1,1.02]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import os

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "analysis/gkp_plan/bigcd_real"))
sys.path.insert(0, str(ROOT / "src"))
import effgate as G  # noqa: E402
import loop_run as R  # noqa: E402

from qctrl.gkp.general_big import EngineGB, NodeInterp, probe  # noqa: E402
from qctrl.gkp.sbs_v2 import CLOSED_V2  # noqa: E402

UNI5 = ROOT / "checkpoints/fno/uni_v5/last.pkl"


def compiler():
    from qctrl.compiler.api import Compiler

    return Compiler(net_gates=["CD"], cr_net="uni", checkpoints={"uni": str(UNI5)})


def trap(s_delta=1.0):
    from qctrl.compiler.trap import make_trap

    return make_trap("axial", 1, 0, 0, 2 * math.pi * 1.7, 0.05, s_delta=s_delta)


def uni_amps(comp, T, s_om_told=1.0, d_told_hz=0.0, n_slots=400, verify=False):
    res = comp.compile(trap(1 + d_told_hz / 1e4), "CD", G.X_BIG, T,
                       told_hw=dict(omega_scale=s_om_told), verify=verify, n_slots=n_slots)  # fmt: skip
    from qctrl.compiler.api import amps_np_u

    _, A, Ad = amps_np_u("CD", res.coef, T, n_slots, res.info["trap"]["delta"], 0.85)
    return res, A, Ad


def closed_eps(mk, T, A, Ad, n_cycles=100):
    e = EngineGB(None, noise=CLOSED_V2, cutoff=mk.c, t_big_us=T, t_half_us=T + R.T_PAD,
                 m_small=R.M_SMALL)  # fmt: skip
    mats = {}
    for ax in ("q", "p"):
        Aa, Ada = (A, Ad) if ax == "q" else (A * G.P_ROT, Ad * G.P_ROT)
        mats[ax] = mk.M.gate(Aa, Ada, T)[None, None]
    e.big = NodeInterp([0.0], mats)
    r = probe(e, (0.0, 0.0), (0.0, 0.0), None, 0, n_cycles,
              checkpoints=(0, 1, 2, 5, 10, 20, 40, 100), kraus_cache={})  # fmt: skip
    return r["eps"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", default="50,70,100")
    ap.add_argument("--om", default="1")
    ap.add_argument(
        "--table", default=str(DATA_DIR / "bigcd_real/table_CDbig_c100.npz")
    )
    ap.add_argument("--out", default=str(HERE / "feas_uni5.json"))
    a = ap.parse_args()
    mk = R.Maker(a.table)
    Q = G.code_basis(mk.c)
    comp = compiler()
    out = []
    for T in (float(x) for x in a.T.split(",")):
        (A0, Ad0), _ = mk.design("flat0", T, 1.0, 1.0)
        V = mk.M.gate(A0, Ad0, T)
        rec = dict(T=T, flat0=G.scores(V, G.X_BIG, Q), flat0_peak=float(2 * np.abs(A0).max()))
        t0 = time.time()
        rec["flat0"]["eps_closed"] = closed_eps(mk, T, A0, Ad0)
        for so in (float(x) for x in a.om.split(",")):
            t1 = time.time()
            res, A, Ad = uni_amps(comp, T, so, verify=True)
            tp = time.time() - t1
            # ion feels s_om_true x command; here true = told (so)
            Ap, Adp = so * A, so * Ad
            V = mk.M.gate(Ap, Adp, T)
            sc = G.scores(V, G.X_BIG, Q)
            sc["eps_closed"] = closed_eps(mk, T, Ap, Adp)
            sc.update(F_verify=res.F, warnings=res.warnings, peak=float(2 * np.abs(Ap).max()),
                      t_compile_s=tp, T_frac=res.T_frac)  # fmt: skip
            rec[f"uni5_om{so:g}"] = sc
        rec["t_s"] = time.time() - t0
        print(json.dumps(rec, indent=1, default=str), flush=True)
        out.append(rec)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
