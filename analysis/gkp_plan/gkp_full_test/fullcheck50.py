# ruff: noqa: E501
"""Effective model vs full single-ion model on the EXACT big-CD waveform of the GKP full test.

Waveform: uni_v5 (checkpoints/fno/uni_v5/last.pkl) raw, x 1.2584, T 50 us, eta 0.05,
nu 2 pi x 1.7 MHz, built exactly as ``build_grid.Builder.command`` at the told value of the
closed row: told eta*Omega = e_cal (one-time gate calibration, mtune.json), told delta 0, true
hardware nominal (limit_np with a = 1). No refine, no reoptimisation.

Propagated in
  * eff:  bigcd_real ``BigCDModel`` (table c100 as the loop grid; slots 400 = loop), same call as
          ``build_grid.Builder.gate``;
  * full: ``analysis/effective_model/fullsim.SmoothSim`` (exact exp(i eta (a + a^dag)), carrier,
          continuous envelope = the same spline evaluated at any t), as ``bigcd_real/fullcheck.py``.
Scores as bigcd_real (``effgate.scores``), direct agreement, GKP probe-state agreement and the
closed logical error per cycle with the loop's own engine (``EngineEFT``, m 1, mtune probe rule).
Convergence: full h -> h/2, c100 -> c120; eff slots 400 -> 800, c100 -> c120.

Resumable: every stage writes <out>/<stage>.npz|json and is skipped if present; progress file
<out>/progress.txt.

    python fullcheck50.py --out data/gkp_full_test/fullcheck50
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
for p in (str(ROOT / "analysis/gkp_plan/bigcd_real"), str(ROOT / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import effgate as G  # noqa: E402

T_US = 50.0
DATA = DATA_DIR
TAB = {
    100: DATA / "bigcd_real/table_CDbig_c100.npz",
    120: DATA / "bigcd_real/table_CDbig_c120_nom.npz",
}
GRID = DATA / "gkp_full_test/grid_T50_c100.npz"
CHECK40 = (0, 1, 2, 5, 10, 20, 40)
CHECK100 = (0, 1, 2, 5, 10, 20, 40, 100)

OUT: Path
PROG: Path


def log(msg):
    print(msg, flush=True)
    with open(PROG, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


# --------------------------------------------------------------------------- waveform
def waveform(e_cal: float):
    """uni_v5 coef at told (e_cal, 0) exactly as build_grid.Builder.command (+ limit at a = 1)."""
    f = OUT / f"wave_e{e_cal:g}.npz"
    if f.exists():
        z = np.load(f)
        return z["coef"], float(z["delta"])
    from feas_uni5 import compiler, trap

    comp = compiler()
    res = comp.compile(trap(1.0), "CD", G.X_BIG, T_US, told_hw=dict(omega_scale=1.0 + e_cal),
                       verify=False, n_slots=400)  # fmt: skip
    np.savez(f, coef=np.asarray(res.coef), delta=float(res.info["trap"]["delta"]),
             warnings=json.dumps(res.warnings, default=str),
             net_input=json.dumps(res.info.get("net_input"), default=str))  # fmt: skip
    log(f"wave e{e_cal:g}: warnings {res.warnings} net_input {res.info.get('net_input')}")
    return np.asarray(res.coef), float(res.info["trap"]["delta"])


def slots(coef, delta, n):
    from qctrl.compiler.api import amps_np_u, limit_np

    _, A, Ad = amps_np_u("CD", coef, T_US, n, delta, 0.85)
    return limit_np(A, Ad, 1.0, 0.85)  # true drive a = 1 (as build_part)


def cont(coef):
    """Continuous ion-seen tone amplitudes A(t) (n, 2): same map as amps_np_u at any t."""
    from qctrl.compiler.basis import Basis

    B = Basis(24)
    w0 = coef[:, 0] + 1j * coef[:, 1]

    def Af(t):
        t = np.atleast_1d(np.asarray(t, float))
        Bw, _ = B.mats(t / T_US)
        w = Bw @ w0
        z = 0.85 * w / np.sqrt(1.0 + np.abs(w) ** 2)
        return np.stack([z, -np.conj(z)], 1)

    return Af


# --------------------------------------------------------------------------- gates
_M = {}


def eff_gate(coef, delta, c, n, tag):
    f = OUT / f"V_{tag}.npz"
    if f.exists():
        z = np.load(f)
        return {"q": z["q"], "p": z["p"], "t_s": float(z["t_s"])}
    t0 = time.time()
    key = (c, n)
    if key not in _M:
        _M[key] = G.BigCDModel(TAB[c], N=n)
    M = _M[key]
    assert M.c == c
    A, Ad = slots(coef, delta, n)
    out = {}
    for ax in ("q", "p"):
        Aa, Ada = (A, Ad) if ax == "q" else (A * G.P_ROT, Ad * G.P_ROT)
        out[ax] = M.gate(Aa, Ada, T_US, s_eta=1.0, s_delta=G.hz2s(0.0), s_delta_told=G.hz2s(0.0))
    out["t_s"] = time.time() - t0
    np.savez(f, **out)
    log(f"eff {tag} done {out['t_s']:.0f}s")
    return out


def full_gate(coef, c, h, tag):
    f = OUT / f"V_{tag}.npz"
    if f.exists():
        z = np.load(f)
        return {"q": z["q"], "p": z["p"], "t_s": float(z["t_s"]), "h": float(z["h"])}
    import exact
    import fullsim

    t0 = time.time()
    p = dict(x=G.X_BIG, T_frac=T_US / G.T_NAT, s_eta=1.0, s_omega=1.0, s_delta=1.0)
    Gt = exact.Gate("CD", p, c, c)
    S = fullsim.SmoothSim(Gt, h=h)
    Af = cont(coef)
    out = {}
    nn = np.r_[np.arange(c), np.arange(c)].astype(float)
    fr = np.exp(1j * G.DELTA0 * T_US * nn)  # omega_L frame -> told frame (as fullcheck.py)
    for ax in ("q", "p"):
        Afa = Af if ax == "q" else (lambda t: Af(t) * G.P_ROT[None, :])
        o = np.asarray(S.outputs_fn([Afa])[0])
        out[ax] = fr[:, None] * o
    out["t_s"] = time.time() - t0
    out["h"] = float(S.h)
    np.savez(f, **out)
    log(f"full {tag} done h {S.h:.5f} {out['t_s']:.0f}s")
    return out


# --------------------------------------------------------------------------- scores
def agree(V1, V2, cols=None, Q=None):
    """1 - |Tr(P V1^dag V2 P)| / dim (P = qubit x {n < K} columns or qubit x code space)."""
    if Q is not None:
        QQ = np.kron(np.eye(2), Q)
        return float(1 - abs(np.trace(QQ.conj().T @ V1.conj().T @ V2 @ QQ)) / QQ.shape[1])
    return float(1 - abs(np.sum(V1[:, cols].conj() * V2[:, cols])) / len(cols))


def probe_states(V1, V2, c):
    from qctrl.gkp.states import gkp_state

    out = {}
    for lab in ("0", "+"):
        v = np.r_[gkp_state(lab, 0.30, c), np.zeros(c)]
        a, b = V1 @ v, V2 @ v
        out[lab] = float(1 - abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))
    return out


def gate_scores(V, x, c):
    Q = G.code_basis(c)
    s = G.scores(V, x, Q)
    return {k: float(v) for k, v in s.items()}


def unitarity(V, c, K=45):
    cols = np.r_[np.arange(K), c + np.arange(K)]
    W = V[:, cols]
    return float(np.abs(W.conj().T @ W - np.eye(2 * K)).max())


# --------------------------------------------------------------------------- logical error
_E = {}


def engine():
    if "e" not in _E:
        from qctrl.gkp.full_test import EffGrid, EngineEFT
        from qctrl.gkp.sbs_v2 import CLOSED_V2

        _E["grid"] = EffGrid(GRID)
        _E["e"] = EngineEFT(_E["grid"], CLOSED_V2, m_small=1.0)
    return _E["e"], _E["grid"]


class FixedBig:
    def __init__(self, S):
        self.S = S

    def sectors(self):
        return self.S


def to_sec(V, c):
    from qctrl.gkp.full_test import sector_index

    idx = sector_index(c)
    off = np.abs(V[np.ix_(idx[0], idx[1])]).max()
    return np.stack([V[np.ix_(i, i)] for i in idx]), float(off)


def logical(Vq, Vp, told, checks, n):
    """Closed static probe (mtune.probe_static) with the big CD replaced by (Vq, Vp)."""
    from qctrl.gkp.probes import probe_eps
    from qctrl.gkp.states import gkp_state

    e, grid = engine()
    c = e.c
    if Vq is None:
        big = {ax: e.big(told, (0.0, 0.0), ax) for ax in ("q", "p")}
        off = 0.0
    else:
        Sq, o1 = to_sec(Vq, c)
        Sp, o2 = to_sec(Vp, c)
        off = max(o1, o2)
        big = {"q": FixedBig(Sq), "p": FixedBig(Sp)}
    rhos = {}
    for lab in ("0", "+"):
        v = gkp_state(lab, e.delta_gkp, c)
        rhos[lab] = np.outer(v, v.conj())
    P = {lab: [] for lab in rhos}

    def val(rho, lab, k):
        B = e.B["Z" if lab == "0" else "X"]
        return float((-1) ** k * np.trace(B @ rho).real / np.trace(rho).real)

    for lab in rhos:
        P[lab].append(val(rhos[lab], lab, 0))
    Kl = {}
    for ax in ("q", "p"):
        ops = e.half_ops(told, (0.0, 0.0))
        ops[f"big_{ax}"] = big[ax]
        ops["md"] = -told[1]
        Kl[ax] = e.kraus_eft(ops, ax)
    for kc in range(n):
        for ax in ("q", "p"):
            for lab in rhos:
                r = e.channel(rhos[lab], Kl[ax])
                rhos[lab] = r / np.trace(r).real
        if kc + 1 in checks:
            for lab in rhos:
                P[lab].append(val(rhos[lab], lab, kc + 1))
    ns = [k for k in checks if k <= n]
    eps = 0.5 * (probe_eps(ns, P["0"]) + probe_eps(ns, P["+"]))
    return dict(eps=float(eps), P0=P["0"], Pplus=P["+"], parity_offblock=off)


# --------------------------------------------------------------------------- main
def main():
    global OUT, PROG
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "gkp_full_test/fullcheck50")
    ap.add_argument("--ecals", default="0.025,0.03")
    ap.add_argument("--h", type=float, default=0.02)
    a = ap.parse_args()
    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)
    PROG = OUT / "progress.txt"
    res_f = OUT / "results.json"
    res = json.loads(res_f.read_text()) if res_f.exists() else {}
    x = {"q": G.X_BIG, "p": 1j * G.X_BIG}
    for ec in (float(s) for s in a.ecals.split(",")):
        key = f"e{ec:g}"
        R = res.setdefault(key, {})
        coef, delta = waveform(ec)
        # waveform consistency: continuous envelope at slot midpoints == loop slots
        A400, _ = slots(coef, delta, 400)
        tm = (np.arange(400) + 0.5) * T_US / 400
        R["cont_vs_slots_maxdiff"] = float(np.abs(cont(coef)(tm) - A400).max())
        R["peak_tone"] = float(np.abs(A400).max())
        R["e_cal"], R["told"] = ec, dict(s_eta=1.0, s_delta=1.0, omega_scale=1.0 + ec)
        main_only = ec == 0.025
        V = {}
        V["eff_c100_N400"] = eff_gate(coef, delta, 100, 400, f"{key}_eff_c100_N400")
        V["full_c100_h"] = full_gate(coef, 100, a.h, f"{key}_full_c100_h{a.h:g}")
        if main_only:
            V["eff_c100_N800"] = eff_gate(coef, delta, 100, 800, f"{key}_eff_c100_N800")
            V["eff_c120_N400"] = eff_gate(coef, delta, 120, 400, f"{key}_eff_c120_N400")
            V["full_c100_h2"] = full_gate(coef, 100, a.h / 2, f"{key}_full_c100_h{a.h / 2:g}")
            V["full_c120_h"] = full_gate(coef, 120, a.h, f"{key}_full_c120_h{a.h:g}")
        # per-model scores (q and p halves)
        sc = R.setdefault("scores", {})
        for nm, VV in V.items():
            c = VV["q"].shape[0] // 2
            sc[nm] = {ax: gate_scores(VV[ax], x[ax], c) for ax in ("q", "p")}
            sc[nm]["unit_dev45"] = unitarity(VV["q"], c)
            sc[nm]["t_s"] = VV["t_s"]
            if "h" in VV:
                sc[nm]["h_us"] = VV["h"]
        # eff vs full (same c), and convergence pairs
        pairs = [("eff_c100_N400", "full_c100_h")]
        if main_only:
            pairs += [("full_c100_h", "full_c100_h2"), ("full_c100_h", "full_c120_h"),
                      ("eff_c100_N400", "eff_c100_N800"), ("eff_c100_N400", "eff_c120_N400"),
                      ("eff_c120_N400", "full_c120_h"), ("eff_c100_N800", "full_c100_h2")]  # fmt: skip
        ag = R.setdefault("agree", {})
        for n1, n2 in pairs:
            V1, V2 = V[n1], V[n2]
            c1, c2 = V1["q"].shape[0] // 2, V2["q"].shape[0] // 2
            c = min(c1, c2)
            rec = {}
            for ax in ("q", "p"):
                # compare on the common box qubit x {n < c} (each gate simulated at its own cutoff)
                i1 = np.r_[np.arange(c), c1 + np.arange(c)]
                i2 = np.r_[np.arange(c), c2 + np.arange(c)]
                A1, A2 = V1[ax][np.ix_(i1, i1)], V2[ax][np.ix_(i2, i2)]
                cols = np.r_[np.arange(45), c + np.arange(45)]
                rec[ax] = dict(one_minus_agree_45=agree(A1, A2, cols),
                               one_minus_agree_code=agree(A1, A2, Q=G.code_basis(c)),
                               probe_infid=probe_states(A1, A2, c))  # fmt: skip
            ag[f"{n1}|{n2}"] = rec
        # p half = mode rotation of q half (what the loop grid assumes)
        rot = {}
        for nm in V:
            c = V[nm]["q"].shape[0] // 2
            nn = np.r_[np.arange(c), np.arange(c)].astype(float)
            r = np.exp(0.5j * math.pi * nn)
            Vp_rot = r[:, None] * V[nm]["q"] * np.conj(r)[None, :]
            rot[nm] = float(
                np.abs(Vp_rot - V[nm]["p"])[:, np.r_[np.arange(45), c + np.arange(45)]].max()
            )
        R["p_vs_rotated_q_maxdiff45"] = rot
        res_f.write_text(json.dumps(res, indent=1))
        log(f"{key} gate-level done")
        if not main_only:
            continue
        # grid interpolation (what the loop actually applied) vs direct eff gate
        e, grid = engine()
        told = (ec, 0.0)
        Sg = np.stack([e.big(told, (0.0, 0.0), ax).sectors() for ax in ("q", "p")])
        Vg = {ax: grid.full(Sg[i]) for i, ax in enumerate(("q", "p"))}
        R["grid_vs_eff_direct"] = {ax: dict(maxdiff45=float(np.abs(Vg[ax] - V["eff_c100_N400"][ax])[:, np.r_[np.arange(45), 100 + np.arange(45)]].max()),
                                             one_minus_agree_code=agree(Vg[ax], V["eff_c100_N400"][ax], Q=G.code_basis(100)))
                                   for ax in ("q", "p")}  # fmt: skip
        sc["grid_loop"] = {ax: gate_scores(Vg[ax], x[ax], 100) for ax in ("q", "p")}
        res_f.write_text(json.dumps(res, indent=1))
        # logical error per cycle, closed (loop engine, m 1, told (e_cal, 0))
        lg = R.setdefault("logical", {})
        todo = [("grid_loop", None, None), ("eff_c100_N400", V["eff_c100_N400"]["q"], V["eff_c100_N400"]["p"]),
                ("eff_c100_N400_protq", V["eff_c100_N400"]["q"], None),
                ("full_c100_h", V["full_c100_h"]["q"], V["full_c100_h"]["p"]),
                ("full_c100_h2", V["full_c100_h2"]["q"], V["full_c100_h2"]["p"]),
                ("eff_c100_N800", V["eff_c100_N800"]["q"], V["eff_c100_N800"]["p"])]  # fmt: skip
        for nm, Vq, Vp in todo:
            if nm in lg:
                continue
            if nm.endswith("_protq"):
                nn = np.r_[np.arange(100), np.arange(100)].astype(float)
                r = np.exp(0.5j * math.pi * nn)
                Vp = r[:, None] * Vq * np.conj(r)[None, :]
            t0 = time.time()
            r40 = logical(Vq, Vp, told, CHECK40, 40)
            r100 = logical(Vq, Vp, told, CHECK100, 100)
            lg[nm] = dict(eps40=r40["eps"], eps100=r100["eps"], P0_100=r100["P0"],
                          Pplus_100=r100["Pplus"], parity_offblock=r100["parity_offblock"],
                          t_s=time.time() - t0)  # fmt: skip
            res_f.write_text(json.dumps(res, indent=1))
            log(f"logical {nm}: eps40 {r40['eps']:.4e} eps100 {r100['eps']:.4e}")
    log("DONE")


if __name__ == "__main__":
    main()
