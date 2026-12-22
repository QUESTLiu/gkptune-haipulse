"""Phase B final test: every method's pulse on the fresh points, scored in the FULL ion model.

Closed, told hw = true hw, eta 0.05 x told, nu 2 pi x 1.7 MHz, CR new target (c30, K15), big CD
(c80, K45). Smooth pulses get their continuous envelope; staircases are slot-constant.
CR: lab Stark compensation (tone phase follows the 2nd-order Stark phase) + the known software Z
exp(-i Phi(T) sigma_z / 2), both from the formula: F_full has NO fitted phase. F_full_z (both gates)
= best F when a software qubit Z before and after is fitted per pulse (2 free phases, oracle
virtual-Z calibration; exact.Gate.score_cols_z). Reported side by side. Methods (if present):
  net, net_r20, grape_eff   smooth basis coefficients (eval_net.py, grape_eff.py)
  exact                     CR ramped JC tone (make_baselines.py), CD flat tone with 1 us edges
  fno, fnr20                old FNO / + 20 refine in the simple model (staircases)
Also the effective-model F of the smooth pulses (400 slots) for the eff-vs-full check.

    .venv/bin/python analysis/effective_model/score_full.py --gate CR --lo 0 --hi 4 \
        --net N.npz --grape G.npz --base-dir DIR --table T.npz
Output: $EFF_DATA/full/<gate>_<i>.json per point
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("analysis/exact_ham", "analysis/robustness_maps", "analysis/cr_analytic"):
    sys.path.insert(0, str(ROOT / p))
sys.path.insert(0, str(HERE))
import validate as V  # noqa: E402

SPEC = {"CR": ("CR", 30, 15, 0.01), "CDbig": ("CD", 80, 45, 0.02)}


def cd_flat_smooth(G, tm, x, T):
    from make_flat import flat_pulse

    u0, *_ = flat_pulse(x, T, G.delta, G.s_drive, G.eta0)
    dt = T / 200
    tm0 = (np.arange(200) + 0.5) * dt
    z0 = ((u0[:, 0] - 1j * u0[:, 1]) * np.exp(-1j * G.delta * tm0)).mean()
    tq = np.linspace(0, T, 20001)
    scale = T / np.trapezoid(V.window(tq, T, 1.0 / T), tq)

    def uf(t):
        w = scale * V.window(t, T, 1.0 / T) * z0 * np.exp(1j * G.delta * np.asarray(t))
        return np.stack([w.real, -w.imag], 1)

    return V.u_to_A(tm, uf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=list(SPEC), required=True)
    ap.add_argument("--lo", type=int, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--net", default=None)
    ap.add_argument("--grape", default=None)
    ap.add_argument("--base-dir", default=None)
    ap.add_argument("--table", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="NAME=PATH:KEY extra smooth coefficients (e.g. lookup table, multi-start grape); "
        "PATH npz with P, KEY and info.cap",
    )
    a = ap.parse_args()
    import effsim
    import exact
    import fullsim

    gph, c, K, h = SPEC[a.gate]
    smooth = {}
    P = None
    if a.net:
        z = np.load(a.net)
        P = z["P"]
        smooth["net"], smooth["net_r20"] = z["coef_net"], z["coef_r20"]
        cap = json.loads(str(z["info"]))["cfg"]["cap"]
    if a.grape:
        z = np.load(a.grape)
        P = z["P"] if P is None else P
        assert np.allclose(z["P"], P)
        smooth["grape_eff"] = z["coef"]
        cap = json.loads(str(z["info"]))["cap"]
    for e in a.extra:
        name, rest = e.split("=", 1)
        path, key = rest.rsplit(":", 1)
        z = np.load(path)
        P = z["P"] if P is None else P
        assert np.allclose(z["P"], P)
        smooth[name] = z[key]
        cap = json.loads(str(z["info"]))["cap"]
    stair, exact_p = {}, None
    if a.base_dir:
        fs = sorted(glob.glob(str(Path(a.base_dir) / f"{a.gate}_*.npz")),
                    key=lambda f: int(Path(f).stem.split("_")[-1]))  # fmt: skip
        zs = [np.load(f) for f in fs]
        Pb = np.concatenate([z["P"] for z in zs])
        P = Pb if P is None else P
        assert np.allclose(Pb, P)
        stair["fno"] = np.concatenate([z["fno"] for z in zs])
        stair["fnr20"] = np.concatenate([z["fnr20"] for z in zs])
        exact_p = np.concatenate([z["exact_p"] for z in zs])
    kb = next(iter(smooth.values())).shape[1] if smooth else 24
    sim = effsim.EffSim(a.table, K=K, N=400, kb=kb, cap=cap if smooth else 1.7)
    import jax.numpy as jnp

    def do_point(i):
        t0 = time.time()
        x, tf, se, sd = P[i]
        p = dict(x=x, T_frac=tf, s_eta=se, s_omega=1.0, s_delta=sd)
        G = exact.Gate(gph, p, c, K)
        tm = exact.ToneMap(G)
        T = G.T
        om = exact.NU_ETH - G.delta
        S = fullsim.SmoothSim(G, h=h)
        rec = dict(gate=a.gate, i=i, point=p, c=c, K=K, h=h, methods={})
        tq = np.linspace(0, T, 4001)

        def full_smooth(Af, rec_m):
            PhiT = None
            if a.gate == "CR":
                Af, PhiT = V.stark_comp(Af, tm.ks, om, T)
            o = S.outputs_fn([Af])[0]
            if PhiT is not None:
                o = V.zfix(o, c, PhiT)
            rec_m["F_full"] = G.score_cols(o)  # plain: 0 fitted phases
            rec_m["F_full_z"] = list(G.score_cols_z(o)[:2])  # 2 fitted software-Z phases
            rec_m["peak"] = float(2 * np.max(np.abs(Af(tq))))

        for m, C in smooth.items():
            r = {}
            full_smooth(sim.u_cont(C[i], T), r)
            U = sim.propagate(jnp.asarray(C[i : i + 1]), jnp.asarray([T]), jnp.asarray([se]),
                                  jnp.asarray([sd]))  # fmt: skip
            F, F4 = sim.score(U, jnp.asarray(sim.target_np(x, T, sd))[None])
            r["F_eff"] = [float(F[0]), float(F4[0])]
            rec["methods"][m] = r
        if exact_p is not None:
            r = {}
            if a.gate == "CR":
                pp = exact_p[i]

                def uf(t, pp=pp):
                    return np.stack([pp[0] * V.window(t, T, pp[1])] * 2, 1)

                full_smooth(V.u_to_A(tm, uf), r)
            else:
                full_smooth(cd_flat_smooth(G, tm, x, T), r)
            rec["methods"]["exact"] = r
            ES = exact.ExactSim(G, h=h)
            for m in ("fno", "fnr20"):
                u = np.asarray(stair[m][i], float)
                o = ES.outputs([u], stark=a.gate == "CR")[0]
                fz = list(G.score_cols_z(o)[:2])
                rec["methods"][m] = dict(F_full=G.score_cols(o), F_full_z=fz, peak=tm.peak_rabi(u))
        rec["t_s"] = time.time() - t0
        out = V.DATA / f"full{a.tag}" / f"{a.gate}_{i}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1))
        print(a.gate, i, {m: round(v["F_full"][0], 6) for m, v in rec["methods"].items()},
                  f"{rec['t_s']:.0f}s", flush=True)  # fmt: skip

    for i in range(a.lo, min(a.hi, len(P))):
        do_point(i)


if __name__ == "__main__":
    main()
