"""Big sBs CD on the real ion inside the GKP sBs loop (single ion, one mode).

Big CD = effective model of the full ion Hamiltonian (all orders in eta, carrier Stark, beyond
Lamb-Dicke; ``effgate.py``). Small sBs CDs (5 us) = exact Lamb-Dicke CDs set to the told
hardware, the SAME for every row. Loop = sbs_v2 / noise_sweep_v3 (ETH timing: half = T + 25 us,
de Neeve noise at k 1, small CDs x m_small), Delta 0.30, cutoff c (table).

Modes
  calib   : flat-pulse calibration at nominal hw (complex factor on the tone; once per T):
            "F" = max code-space trace F; "L" = min closed logical error per cycle.
  gates   : gate-level fidelities of every pulse (code space, K45, K4, GKP state).
  closed  : closed loop (no noise), logical error per cycle (deterministic, fresh |0_L>, |+_L>).
  eth     : ETH noise; paired seeds (mains phases, slow delta draw, probe starts).

Variant name: <pulse>@T<T>[:<drift>:<row>] with pulse in ideal, flat0, flatF, flatL, net, net20,
netF, netL (F / L = calibrated once, see calib); drift in om+5, om-5, eta+5, eta-5, d+20,
d-20; row in none, kept, new (flat retuned by its closed form / net recompiled for the told hw).

    python loop_run.py --mode closed --variants net@T100,flatL@T100 --table T.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effgate as G  # noqa: E402

from qctrl.gkp.general_big import (  # noqa: E402
    EngineGB,
    NodeInterp,
    cd_unitary_ld,
    cheb_nodes,
    probe,
)
from qctrl.gkp.noise_sweep import noise_k  # noqa: E402
from qctrl.gkp.sbs_v2 import CLOSED_V2, Mains  # noqa: E402

DATA = Path(os.environ.get("BCR_DATA", G.DATA))
T_PAD = 25.0
M_SMALL = 2.0
NODES_HZ = (-140.0, 140.0)
N_NODES = 7
DRIFTS = {
    "om+5": dict(so=1.05),
    "om-5": dict(so=0.95),
    "eta+5": dict(se=1.05),
    "eta-5": dict(se=0.95),
    "d+20": dict(dhz=20.0),
    "d-20": dict(dhz=-20.0),
}


def parse(name: str) -> dict:
    parts = name.split(":")
    pulse, T = parts[0].split("@T")
    v = dict(name=name, pulse=pulse, T=float(T), se=1.0, so=1.0, dhz=0.0, row="new")
    if len(parts) > 1:
        v.update(DRIFTS[parts[1]])
        v["row"] = parts[2]
    return v


def eps_of(se, so):
    return se * so - 1.0


class Maker:
    def __init__(self, table, cal_file=None):
        self.M = G.BigCDModel(table)
        self.c = self.M.c
        self._net = None
        self.cal = json.loads(Path(cal_file).read_text()) if cal_file else {}

    @property
    def net(self):
        if self._net is None:
            self._net = G.NetCompiler()
        return self._net

    def cal_of(self, pulse: str, T: float) -> tuple[str, complex]:
        """pulse name -> (base pulse, complex calibration factor). Names: flat0, flatF, flatL,
        net, net20, netF, netL, and any of them with an extra amplitude factor '*m' (scan)."""
        mult = 1.0
        if "*" in pulse:
            pulse, m = pulse.split("*")
            mult = float(m)
        base = "flat" if pulse.startswith("flat") else pulse.rstrip("FL")
        cal = 1.0 + 0j
        if pulse[-1] in "FL" and pulse != "flat0":
            c = self.cal[f"{pulse}@T{T:g}"]
            cal = complex(c[0], c[1])
        return base, cal * mult

    def design(self, pulse, T, se_told, sd_told, cal=None):
        """Ion-seen tone amplitudes (A, Ad) at the slots for the TOLD hardware (told Omega is
        compensated by the commanded amplitude, so it does not enter here). Pulses ending in F / L
        carry the complex calibration factor fitted once at nominal hw (``calib``); ``cal``
        overrides it."""
        x = G.X_BIG
        base, cal0 = self.cal_of(pulse, T)
        cal = cal0 if cal is None else complex(cal)
        if base == "flat":
            return self.M.A_fun(G.flat_fun(x, T, se_told, sd_told, cal), T), None
        if base in ("net", "net20"):
            cf = self.net.coef(x, T, se_told, sd_told)
            info = None
            if base == "net20":
                cf, hist = self.net.refine(cf, x, T, se_told, sd_told)
                info = dict(refine_hist=hist)
            A, Ad = self.M.A_net(cf, T)
            f = np.array([cal, np.conj(cal)])
            return (A * f, Ad * f), info
        raise ValueError(pulse)

    def variant(self, v: dict):
        """-> dict(told_eff, truth, big(nodes)->NodeInterp builder, design info)."""
        drift_told = v["row"] != "none"
        se_t, so_t, d_t = v["se"], v["so"], v["dhz"]
        # told hardware for the pulse design / small CDs / frame
        if drift_told and v["row"] == "new":
            se_d, so_d, d_d = se_t, so_t, d_t
        else:
            se_d, so_d, d_d = 1.0, 1.0, 0.0
        small_told = (eps_of(se_t, so_t), d_t) if drift_told else (0.0, 0.0)
        return dict(
            se_d=se_d, so_d=so_d, d_d=d_d, se_t=se_t, so_t=so_t, d_t=d_t,
            frame_hz=small_told[1], told_eff=small_told, truth=(eps_of(se_t, so_t), d_t),
        )  # fmt: skip

    def build_big(self, v: dict, nodes_hz, flips=True):
        T = v["T"]
        vv = self.variant(v)
        info = {}
        if v["pulse"] in ("ideal", "ideal8"):
            return vv, None, info
        (A, Ad), dinfo = self.design(v["pulse"], T, vv["se_d"], G.hz2s(vv["d_d"]))
        if dinfo:
            info.update(dinfo)
        r = vv["so_t"] / vv["so_d"]
        A, Ad = A * r, Ad * r
        info["peak_rabi"] = float(2 * np.max(np.abs(A)))
        mats = {}
        for ax in ("q", "p"):
            Aa, Ada = (A, Ad) if ax == "q" else (A * G.P_ROT, Ad * G.P_ROT)
            st = []
            for d in nodes_hz:
                out = self.M.gate(Aa, Ada, T, s_eta=vv["se_t"], s_delta=G.hz2s(d),
                                  s_delta_told=G.hz2s(vv["frame_hz"]), flips=flips)  # fmt: skip
                st.append(np.stack([out[0], *out[1]]) if flips else out[None])
            mats[ax] = np.stack(st)
        return vv, NodeInterp(nodes_hz, mats, T_us=T), info


def flat_fraction(T: float, n_flip: int = 8) -> np.ndarray:
    """beta(t_j) / beta(T) of the flat tone with 1 us sin^2 edges (Lamb-Dicke), at the flip
    times t_j = (j + 1/2) T / n_flip (the effective-model rows flip at the same times)."""
    import validate as V

    tq = np.linspace(0, T, 20001)
    w = V.window(tq, T, 1.0 / T)
    W = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(tq))])
    tj = (np.arange(n_flip) + 0.5) / n_flip * T
    return np.interp(tj, tq, W) / W[-1]


def ideal_big(e: EngineGB, told_eff, timed: bool = True, n_flip: int = 8):
    """Ideal Lamb-Dicke CD (the engine pulse gives beta and the residual turn): the
    noise-floor reference. timed=True ("ideal8"): one spin flip at the same n_flip times as the
    effective-model rows, with the beta(t) path of the flat tone (flip at t: displacement
    beta' = 2 beta(t) - beta(T), then Z); timed=False ("ideal"): one flip after the gate
    (EngineV2)."""
    c = e.c
    Z = np.diag(np.r_[np.ones(c), -np.ones(c)])
    fr = flat_fraction(e.T_big, n_flip)

    def big(ax, dhz):
        ops = e.half_ops(told_eff, (e._truth_eps, dhz))
        b, r, P = ops[ax][1]
        V = cd_unitary_ld(r[:, None] * e.Dm(b), r[:, None] * e.Dm(-b), P)
        if not timed:
            return V, [Z @ V]
        fl = []
        for f in fr:
            x = (2 * f - 1) * b
            fl.append(Z @ cd_unitary_ld(r[:, None] * e.Dm(x), r[:, None] * e.Dm(-x), P))
        return V, fl

    return big


def make_engine(mk: Maker, v, noise, nodes_hz, flips=True):
    T = v["T"]
    vv, interp, info = mk.build_big(v, nodes_hz, flips=flips)
    e = EngineGB(None, noise=noise, cutoff=mk.c, t_big_us=T, t_half_us=T + T_PAD, m_small=M_SMALL)
    e._truth_eps = vv["truth"][0]
    e.T_big = T
    if interp is None:
        e.big = ideal_big(e, vv["told_eff"], timed=v["pulse"] == "ideal8")
    else:
        e.big = interp
    return e, vv, info


# --------------------------------------------------------------------------- modes
def do_gates(mk: Maker, names, out):
    Q = G.code_basis(mk.c)
    for nm in names:
        v = parse(nm)
        if v["pulse"] in ("ideal", "ideal8"):
            continue
        t0 = time.time()
        vv, interp, info = mk.build_big(v, [v["dhz"]], flips=False)
        rec = dict(variant=nm, v=vv, info=info)
        for ax, x in (("q", G.X_BIG), ("p", 1j * G.X_BIG)):
            V = interp.mats[ax][0, 0]
            # score in the TRUE frame (the gate itself, not the frame bookkeeping)
            fr = np.exp(1j * G.DELTA0 * T_fix(v, vv) * mk.M.nn)
            rec[ax] = G.scores(fr[:, None] * V, x, Q)
        rec["t_s"] = time.time() - t0
        save(out / "gates" / f"{safe(nm)}.json", rec)
        print(nm, {k: round(val, 6) for k, val in rec["q"].items()}, f"{rec['t_s']:.0f}s",
              flush=True)  # fmt: skip


def T_fix(v, vv):
    """exp(+i (delta_true - delta_frame) T n): moves V from the told frame to the true frame."""
    return (vv["d_t"] - vv["frame_hz"]) / 1e4 * v["T"]


def closed_eps(mk, v, n_cycles=100, flips=False):
    e, vv, info = make_engine(mk, v, CLOSED_V2, [v["dhz"]], flips=flips)
    r = probe(e, vv["told_eff"], vv["truth"], None, 0, n_cycles,
              checkpoints=(0, 1, 2, 5, 10, 20, 40, 100), kraus_cache={})  # fmt: skip
    return r, info


def do_closed(mk: Maker, names, out):
    for nm in names:
        t0 = time.time()
        v = parse(nm)
        r, info = closed_eps(mk, v)
        rec = dict(variant=nm, closed=r, info=info, t_s=time.time() - t0)
        save(out / "closed" / f"{safe(nm)}.json", rec)
        print(nm, f"eps {r['eps']:.3e}", f"{rec['t_s']:.0f}s", flush=True)


def seed_setup(seed, n_probes, k=1.0):
    rng = np.random.default_rng(10_000 + seed)
    mains = Mains.random(rng, scale=k)
    d_slow = float(rng.normal(0.0, 6.0 * k))
    starts = sorted(int(s) for s in rng.integers(0, 200_000, n_probes))
    return mains, d_slow, starts


def do_eth(mk: Maker, names, seeds, n_probes, out, n_cycles=40):
    nodes = cheb_nodes(N_NODES, *NODES_HZ)
    nz = noise_k(1.0)
    for nm in names:
        t0 = time.time()
        v = parse(nm)
        e, vv, info = make_engine(mk, v, nz, nodes)
        tg = time.time() - t0
        for s in seeds:
            f = out / "eth_v2" / f"{safe(nm)}_s{s}.json"
            if f.exists():
                continue
            t1 = time.time()
            mains, d_slow, starts = seed_setup(s, n_probes)
            truth = (vv["truth"][0], vv["truth"][1] + d_slow)
            res = [probe(e, vv["told_eff"], truth, mains, st, n_cycles) for st in starts]
            eps = [r["eps"] for r in res]
            rec = dict(variant=nm, seed=s, d_slow=d_slow, eps=eps, eps_mean=float(np.mean(eps)),
                       P0=[r["P0"] for r in res], Pp=[r["Pp"] for r in res], n=res[0]["n"],
                       info=info, t_gates=tg, t_s=time.time() - t1)  # fmt: skip
            save(f, rec)
            print(nm, s, f"eps {np.mean(eps):.4e}", f"{time.time() - t1:.0f}s", flush=True)


def do_calib(mk: Maker, Ts, which, out, base="flat0"):
    from scipy.optimize import minimize

    Q = G.code_basis(mk.c)
    for T in Ts:
        for kind in which:
            t0 = time.time()
            v = parse(f"{base}@T{T:g}")
            hist = []

            def f(p, v=v, kind=kind, hist=hist, T=T):
                cal = (1 + p[0]) * np.exp(1j * p[1])
                (A, Ad), _ = mk.design(base, v["T"], 1.0, 1.0, cal=cal)
                if kind == "F":
                    V = mk.M.gate(A, Ad, v["T"])
                    val = 1 - G.scores(V, G.X_BIG, Q)["F_code"]
                else:
                    val = closed_eps_cal(mk, v, complex(cal), base)["eps"]
                hist.append([float(p[0]), float(p[1]), float(val)])
                print(kind, T, p, val, flush=True)
                return val

            r = minimize(f, [0.0, 0.0], method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-8, maxfev=60,
                                      initial_simplex=[[0, 0], [0.01, 0], [0, 0.01]]))  # fmt: skip
            cal = (1 + r.x[0]) * np.exp(1j * r.x[1])
            rec = dict(T=T, kind=kind, p=list(map(float, r.x)), cal=[cal.real, cal.imag],
                       best=float(r.fun), start=hist[0][2], hist=hist,
                       t_s=time.time() - t0)  # fmt: skip
            nm = "flat" if base == "flat0" else base
            save(out / "calib" / f"{nm}{kind}_T{T:g}.json", rec)


def closed_eps_cal(mk, v, cal, base="flat0"):
    """Closed logical error of pulse ``base`` with calibration factor cal (nominal hw)."""
    e = EngineGB(None, noise=CLOSED_V2, cutoff=mk.c, t_big_us=v["T"], t_half_us=v["T"] + T_PAD,
                 m_small=M_SMALL)  # fmt: skip
    (A, Ad), _ = mk.design(base, v["T"], 1.0, 1.0, cal=cal)
    mats = {}
    for ax in ("q", "p"):
        Aa, Ada = (A, Ad) if ax == "q" else (A * G.P_ROT, Ad * G.P_ROT)
        mats[ax] = mk.M.gate(Aa, Ada, v["T"])[None, None]
    e.big = NodeInterp([0.0], mats)
    return probe(e, (0.0, 0.0), (0.0, 0.0), None, 0, 100,
                 checkpoints=(0, 1, 2, 5, 10, 20, 40, 100), kraus_cache={})  # fmt: skip


# --------------------------------------------------------------------------- io
def safe(nm):
    nm = nm.replace(":", "__").replace("@", "_").replace("+", "p").replace("-", "m")
    return nm.replace("*", "x")


def save(path: Path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, default=_conv))


def _conv(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, complex):
        return [o.real, o.imag]
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["calib", "gates", "closed", "eth"], required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--variants", default="")
    ap.add_argument("--cal", default=None)
    ap.add_argument("--Ts", default="70,100")
    ap.add_argument("--which", default="F,L")
    ap.add_argument("--base", default="flat0")
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--n-probes", type=int, default=16)
    ap.add_argument("--out", default=str(DATA))
    a = ap.parse_args()
    out = Path(a.out)
    mk = Maker(a.table, a.cal)
    names = [s for s in a.variants.split(",") if s]
    if a.mode == "calib":
        do_calib(mk, [float(t) for t in a.Ts.split(",")], a.which.split(","), out, a.base)
    elif a.mode == "gates":
        do_gates(mk, names, out)
    elif a.mode == "closed":
        do_closed(mk, names, out)
    else:
        lo, hi = (int(x) for x in a.seeds.split("-"))
        do_eth(mk, names, range(lo, hi + 1), a.n_probes, out)


if __name__ == "__main__":
    main()
