"""Effective model vs full model, one (gate, point) per call (closed, told hw = true hw).

Gates: CR (eq2_cr_v1 mapping, new CR target) and CDbig (cd_v2 mapping, x 0.8-1.25, K 45); points =
analysis/exact_ham/points.json (T 0.7-2x, nominal and off-nominal told hw). The same tone envelope
A_k(t) goes into both models:
  full : analysis/exact_ham full model; smooth pulses as continuous envelopes (fullsim.SmoothSim),
         staircases slot-constant (exact.ExactSim), main step h (CR 0.01, CDbig 0.02 us)
  eff  : piecewise-constant H_eff on N_EFF slots (slot midpoints); staircases on their own slots
Effective models: h1 = resonant terms only (exact sideband elements, 'fast terms off');
h2 = + second order with exact denominators (eff.H2Model); fit = h2 + polynomial fit of the
all-order residual (eff.ResFit, exact Floquet); suffix d = + derivative term (eff.DerivTerm,
smooth pulses); '+kick' = first-order kicks at slot edges (staircases); h2c / fitc (CR, *_sc
pulses) = the same in the Stark-compensation frame (eff.Sambe comp=True), all orders.

Pulses (u = model controls, mapped with exact.ToneMap; continuous unless 'stair'):
  analytic      CR: ramped JC tone (fitted p of make_pulses), smooth; CDbig: flat tone with 1 us
                sin^2 edges, amplitude rescaled so the model area is unchanged
  analytic_stair  the stored 200-slot analytic pulse (CDbig: abrupt edges)
  fno_stair, fnr20_stair  stored FNO / FNO + 20 refine staircases
  fno_s, fnr20_s  the same, smoothed: cubic spline through slot midpoints x edge window (5 % sin^2)
  rand_<peak>   random smooth pulses (6 Fourier modes per control, 10 % sin^2 window), scaled to a
                peak single-tone Rabi rate Omega_k = 2 max|A_k| of 0.5, 1.5, 3 rad/us
  *_sc          CR only: lab Stark compensation (tone phase follows the 2nd-order Stark phase, final
                software Z), applied identically to both models
Scores: agree = 1 - |Tr(P V_eff^dag V_full P)| / 2K (P = qubit x {n < K}); F_eff, F_full = trace F
vs the target (model frame), K and n < 4.

    .venv/bin/python analysis/effective_model/validate.py --gate CR --pid 0
Output: $EFF_DATA/val/<gate>_<pid>.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis/exact_ham"))
import eff  # noqa: E402
import exact  # noqa: E402
import fullsim  # noqa: E402

DATA = Path(os.environ.get("EFF_DATA", DATA_DIR / "effective_model"))
SPEC = {"CR": ("CR", 30, 15, 0.01), "CDbig": ("CD", 80, 45, 0.02)}  # gate, c, K, h
N_EFF = 400
PEAKS = (0.5, 1.5, 3.0)


def window(t, T, r):
    x = np.clip(np.asarray(t, float) / T, 0, 1)
    e = np.ones_like(x)
    a = x < r
    e[a] = np.sin(0.5 * np.pi * x[a] / r) ** 2
    b = x > 1 - r
    e[b] = np.sin(0.5 * np.pi * (1 - x[b]) / r) ** 2
    return e


def u_to_A(tm, ufun):
    return lambda t: np.asarray(ufun(t), float) @ tm.Cmat


def adot(Af, T, n, eps=1e-4):
    """dA/dt at the n slot midpoints (central difference, eps in us)."""
    t = (np.arange(n) + 0.5) * T / n
    return (Af(t + eps) - Af(t - eps)) / (2 * eps)


def stark_comp(Afun, ks, om, T, n=40001):
    """A_k -> A_k e^{i Phi(t)}, Phi' = sum_k Omega_k^2 / (2 k om); returns (Afun', Phi(T))."""
    tg = np.linspace(0, T, n)
    A = Afun(tg)
    rate = np.sum((2 * np.abs(A)) ** 2 / (2 * np.asarray(ks, float)[None, :] * om), axis=1)
    Phi = np.r_[0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(tg))]
    return (lambda t: Afun(t) * np.exp(1j * np.interp(t, tg, Phi))[:, None]), float(Phi[-1])


def zfix(out, c, PhiT):
    sz = np.r_[np.ones(c), -np.ones(c)]
    return np.exp(-0.5j * PhiT * sz)[:, None] * out


def make_pulses(gate, G, tm, pid, P, rng):
    """name -> dict(kind='smooth'|'stair', A=callable or (N, nk) array)."""
    T = G.T
    out = {}
    info = json.loads(str(P["info"]))[pid]
    # analytic
    if gate == "CR":
        p = info["ramp_fit"]["p"]
        uf = lambda t: np.stack([p[0] * window(t, T, p[1])] * 2, 1)  # noqa: E731
    else:
        u0 = np.asarray(P["analytic"][pid])  # flat tone, A cos(delta t + phi), -A sin(...)
        dt = T / 200
        tm0 = (np.arange(200) + 0.5) * dt
        z = (u0[:, 0] - 1j * u0[:, 1]) * np.exp(-1j * G.delta * tm0)  # constant A e^{i phi}
        z0 = z.mean()
        tq = np.linspace(0, T, 20001)
        scale = T / np.trapezoid(window(tq, T, 1.0 / T), tq)  # 1 us sin^2 edges

        def uf(t, z0=z0, scale=scale):
            w = scale * window(t, T, 1.0 / T) * z0 * np.exp(1j * G.delta * np.asarray(t))
            return np.stack([w.real, -w.imag], 1)

    out["analytic"] = dict(kind="smooth", A=u_to_A(tm, uf))
    u_an = np.asarray(P["analytic"][pid], float)
    out["analytic_stair"] = dict(kind="stair", u=u_an, A=tm.amps(u_an))
    for m, nm in (("fno", "fno"), ("fno_r20", "fnr20")):
        u = np.asarray(P[m][pid], float)
        out[f"{nm}_stair"] = dict(kind="stair", u=u, A=tm.amps(u))
        tmid = (np.arange(200) + 0.5) * T / 200
        cs = CubicSpline(np.r_[0.0, tmid, T], np.r_[u[:1], u, u[-1:]], axis=0)
        out[f"{nm}_s"] = dict(
            kind="smooth", A=u_to_A(tm, lambda t, cs=cs: cs(t) * window(t, T, 0.05)[:, None])
        )
    for pk in PEAKS:
        a, b = rng.normal(size=(2, 6, 2)) / np.arange(1, 7)[:, None]

        def ur(t, a=a, b=b):
            x = np.asarray(t) / T
            m = np.arange(1, 7)
            ph = 2 * np.pi * np.outer(x, m)
            return (np.cos(ph) @ a + np.sin(ph) @ b) * window(t, T, 0.1)[:, None]

        tq = np.linspace(0, T, 4001)
        s = pk / (2 * np.max(np.abs(u_to_A(tm, ur)(tq))))
        out[f"rand_{pk:g}"] = dict(kind="smooth", A=u_to_A(tm, lambda t, ur=ur, s=s: s * ur(t)))
    if gate == "CR":
        for nm in ("analytic", "fno_s", "fnr20_s", "rand_1.5"):
            Af, PhiT = stark_comp(out[nm]["A"], tm.ks, exact.NU_ETH - G.delta, T)
            out[f"{nm}_sc"] = dict(kind="smooth", A=Af, PhiT=PhiT, base=out[nm]["A"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=list(SPEC), required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--Mmax", type=int, default=4)
    ap.add_argument("--deg", type=int, default=12)
    ap.add_argument("--ngrid", type=int, default=17)
    ap.add_argument("--quick", action="store_true", help="small cutoff, few pulses (smoke test)")
    a = ap.parse_args()
    gate = a.gate
    gph, c, K, h = SPEC[gate]
    if a.quick:
        c, K = (16, 8) if gate == "CR" else (40, 20)
    pts = json.loads((ROOT / "analysis/exact_ham/points.json").read_text())["points"][gate]
    p = pts[a.pid]
    P = np.load(ROOT / f"analysis/exact_ham/pulses/pulses_{gate}.npz", allow_pickle=True)
    t0 = time.time()
    G = exact.Gate(gph, p, c, K)
    tm = exact.ToneMap(G)
    rng = np.random.default_rng(20261111 + 100 * a.pid + (gate == "CR"))
    pulses = make_pulses(gate, G, tm, a.pid, P, rng)
    if a.quick:
        pulses = {
            k: v
            for k, v in pulses.items()
            if k in ("analytic", "fno_stair", "rand_1.5", "fno_s_sc")
        }
    T = G.T
    tq = np.linspace(0, T, 4001)
    peaks = {}
    for nm, d in pulses.items():
        A = d["A"](tq) if d["kind"] == "smooth" else d["A"]
        peaks[nm] = float(2 * np.max(np.abs(A)))
    R = 0.5 * max(peaks.values()) * 1.05
    sb = eff.Sambe(c, G.eta, G.delta, ks=tuple(tm.ks), Mmax=a.Mmax)
    h2m = eff.H2Model(sb)
    balanced = gate == "CDbig"
    rf = eff.ResFit(sb, R, deg=a.deg, ngrid=a.ngrid, balanced=balanced)
    # fit checks: off-grid random points vs exact; Mmax + 2 at the largest amplitude
    rng2 = np.random.default_rng(7)
    chk = []
    for _ in range(4):
        r = rng2.uniform(0, R, 2)
        if balanced:
            r[1] = r[0]
        ph = rng2.uniform(0, 2 * np.pi, 2)
        A = r * np.exp(1j * ph)
        He = sb.heff(A)
        chk.append(
            dict(r=r.tolist(), fit=float(np.abs(rf.heff(A) - He).max()),
                 h2=float(np.abs(h2m.heff(A) - He).max()),
                 h1=float(np.abs(sb.h1(A) - He).max()))
        )  # fmt: skip
    Atop = np.array([R, R if balanced else 0.0], complex)
    _, inf = sb.heff(Atop, return_info=True)
    sbM = eff.Sambe(c, G.eta, G.delta, ks=tuple(tm.ks), Mmax=a.Mmax + 2)
    dM = float(np.abs(sbM.heff(Atop) - sb.heff(Atop)).max())
    t_setup = time.time() - t0
    rec = dict(gate=gate, pid=a.pid, point=p, c=c, K=K, h=h, nu=exact.NU_ETH, Mmax=a.Mmax,
               R=R, deg=a.deg, ngrid=a.ngrid, fit_err_grid=rf.fit_err, fit_check=chk,
               sel_weight=inf, dMmax=dM, t_setup=t_setup, N_eff=N_EFF, peaks=peaks,
               tones=list(tm.ks), pulses={})  # fmt: skip
    print(gate, a.pid, f"setup {t_setup:.0f}s R {R:.2f} fit_err {rf.fit_err:.1e} dM {dM:.1e}",
          flush=True)  # fmt: skip
    S = fullsim.SmoothSim(G, h=h)
    S2 = fullsim.SmoothSim(G, h=h / 2)
    models = {"h1": sb.h1, "h2": h2m.heff, "fit": rf.heff}
    dterm = eff.DerivTerm(sb)
    if gate == "CR":  # Stark-compensation frame model (eff.Sambe comp=True)
        sbc = eff.Sambe(c, G.eta, G.delta, ks=tuple(tm.ks), Mmax=a.Mmax, comp=True)
        rfc = eff.ResFit(sbc, R, deg=a.deg, ngrid=a.ngrid)
        dtc = eff.DerivTerm(sbc)
    for nm, d in pulses.items():
        t1 = time.time()
        r = dict(kind=d["kind"], peak=peaks[nm])
        if d["kind"] == "smooth":
            full = S.outputs_fn([d["A"]])[0]
            As, dt = fullsim.slot_mid(d["A"], T, N_EFF)
            As2, dt2 = fullsim.slot_mid(d["A"], T, 2 * N_EFF)
        else:
            full = S.outputs([d["u"]])[0]
            As, dt = d["A"], T / d["A"].shape[0]
        if nm in ("analytic", "rand_1.5") and d["kind"] == "smooth":  # full-model step check
            r["full_h2_agree"] = 1 - eff.overlap_F(full, S2.outputs_fn([d["A"]])[0], K)
        PhiT = d.get("PhiT")
        fix = (lambda o, PhiT=PhiT: zfix(o, c, PhiT)) if PhiT is not None else (lambda o: o)
        fullz = fix(full)
        r["F_full"] = G.score_cols(fullz)
        for mn, fn in models.items():
            o = fix(eff.propagate(fn, As, dt, 2 * c)[:, G.cols])
            r[f"agree_{mn}"] = 1 - eff.overlap_F(o, fullz, K)
            r[f"F_{mn}"] = G.score_cols(o)
            if d["kind"] == "stair":
                ok = fix(eff.propagate_kick(sb, fn, As, dt)[:, G.cols])
                r[f"agree_{mn}+kick"] = 1 - eff.overlap_F(ok, fullz, K)
                r[f"F_{mn}+kick"] = G.score_cols(ok)
        if d["kind"] == "smooth":
            # + derivative term (tone phase / amplitude change), and slot convergence
            Ad = adot(d["A"], T, N_EFF)
            for mn, fn in (("h2", h2m.heff), ("fit", rf.heff)):
                o = fix(eff.propagate_d(fn, dterm, As, Ad, dt, 2 * c)[:, G.cols])
                r[f"agree_{mn}d"] = 1 - eff.overlap_F(o, fullz, K)
                r[f"F_{mn}d"] = G.score_cols(o)
            o2 = fix(eff.propagate_d(rf.heff, dterm, As2, adot(d["A"], T, 2 * N_EFF), dt2, 2 * c))
            r["agree_fitd_2N"] = 1 - eff.overlap_F(o2[:, G.cols], fullz, K)
        if "base" in d:  # comp-frame model on the uncompensated amplitudes (no software Z needed)
            Ab, dtb = fullsim.slot_mid(d["base"], T, N_EFF)
            Adb = adot(d["base"], T, N_EFF)
            for mn, fn in (("h2c", eff.H2Model(sbc).heff), ("fitc", rfc.heff)):
                o = eff.propagate_d(fn, dtc, Ab, Adb, dtb, 2 * c)[:, G.cols]
                r[f"agree_{mn}"] = 1 - eff.overlap_F(o, fullz, K)
                r[f"F_{mn}"] = G.score_cols(o)
        r["t_s"] = time.time() - t1
        rec["pulses"][nm] = r
        print(f"  {nm:16s} peak {peaks[nm]:5.2f} F_full {r['F_full'][0]:.6f} "
              + " ".join(f"{mn} {r[f'agree_{mn}']:.1e}" for mn in models)
              + (f" fit+kick {r['agree_fit+kick']:.1e}" if d["kind"] == "stair" else "")
              + (f" fitd {r['agree_fitd']:.1e}" if d["kind"] == "smooth" else "")
              + (f" fitc {r['agree_fitc']:.1e}" if "base" in d else "")
              + f" {r['t_s']:.0f}s", flush=True)  # fmt: skip
    rec["t_s"] = time.time() - t0
    out = DATA / "val" / f"{gate}_{a.pid}{'_quick' if a.quick else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out)
    print("wrote", out, f"{rec['t_s']:.0f}s")


if __name__ == "__main__":
    main()
