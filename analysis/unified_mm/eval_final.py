"""Final test of the unified net (Task B): CR, CD (x 0.05-1.3), CS on FRESH multi-ion traps,
judged in the FULL multi-ion model. Closed, told hw (told = true), cap Omega_k <= 1.7 per tone.

Traps: the CR_mm_v1 set (analysis/certify/cr_mm_v1/points.jsonl, seed 20261501,
never used in training or selection; read only): --n points, 2/3 from the non-close sets, 1/3
'close' (a spectator 0.08-0.3 MHz from the CR/CD tones: outside the nets' training traps).
Per trap, one point per gate:
  CR  theta = the theta; T = T_best_CR(theta) x U[0.85, 1.15], T_best_CR from
      analysis/certify/effB_cr_cap17/TMIN.md (net + refine passes): 0.70x (theta <= 0.3), linear
      to 0.74x at 0.45, 1.0x at 0.5
  CD  x log-U[0.05, 1.3]; T = max(T_best x U[0.85, 1.15], 10 us) (umm.Band: linear-solve cap limit)
  CS  r U[0.01, 0.5];     T = max(T_best x U[0.85, 1.15], 10 us)
Methods (pulses on the same smooth basis and cap map as the net):
  uni_raw           unified net
  uni_r20, uni_r100 + Adam (lr 0.01, best iterate) in the effective model (compiler EffModel, near
                    spectators explicit), one 100-step run, best of the first 20 = + 20
  spec_raw          specialist: CR = CR_mm_v1 net; CD / CS = multi-mode linear solve + one amplitude
                    calibration in the eff model (the compiler A)
  grape             multi-start Adam GRAPE in the same eff model (--gsteps, lr 0.03 cosine),
                    starts = specialist pulse + 2 random smooth pulses (peak 1.0 / 1.4 rad/us);
                    best start kept; real single-pulse time = sum over starts of the time to
                    reach the start's final F within 1e-4 (and the full run time)
Cutoffs (eff and full): CR c 30 / K 15, CS c 60 / K 15, CD x <= 0.5 c 30 / K 15,
x > 0.5 c 80 / K 45.
Full model: fullmm_close (carrier, all sidebands, exact exp(i eta x), every mode; near spectators
cutoff 4, far 3; h 0.01 us); CR with lab Stark compensation + software Z (0 fitted phases);
CD / CS tones +-1 / +-2 without compensation (balanced).

    python analysis/unified_mm/eval_final.py --ckpt uni.pkl --v1 v1.pkl --n 60 --shard 0 --nshard 12
Output: $UNI_DATA/eval_final/<tag>/<id>_<gate>.json (done files skipped), progress_<key>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import umm  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("UNI_DATA", DATA_DIR / "unified_mm"))
POINTS = ROOT / "analysis/certify/cr_mm_v1/points.jsonl"
H = 0.85
NS = 200
_NETS = {}


def tbest_cr(theta):
    return float(np.interp(theta, [0.10, 0.30, 0.45, 0.50], [0.70, 0.70, 0.74, 1.00]))


def cutoff(gate, x):
    if gate == "CD" and x > 0.5:
        return 80, 45
    return {"CR": (30, 15), "CD": (30, 15), "CS": (60, 15)}[gate]


def net(ckpt):
    import jax
    import jax.numpy as jnp
    import train_eff as TE

    if ckpt not in _NETS:
        import effsim

        params, cfg = TE.load(ckpt)
        params = jax.tree_util.tree_map(jnp.asarray, params)

        class _B:
            basis = effsim.Basis(24)

        comp = TE.Compiler(cfg, _B())
        _NETS[ckpt] = (params, cfg, jax.jit(comp.coef))
    params, cfg, f = _NETS[ckpt]

    def call(P, tr, gate):
        umm.set_t_feat(cfg.get("t_feat"))
        x = jnp.asarray(umm.features(np.asarray([P]), [tr], cfg["N"], gate))
        p = umm.gate_params(params, gate)
        c = np.asarray(f(p, x))[0]
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            np.asarray(f(p, x))
            ts.append(time.perf_counter() - t0)
        return c, float(np.median(ts))

    return call


def amp_fn(gate, delta):
    """(coef (24, 2) real, Bw, dBw, T, t) -> A, Ad (n, 2): the net's cap maps."""
    import jax
    import jax.numpy as jnp

    def capz(u):
        w = u[..., 0] + 1j * u[..., 1]
        return H * w / jnp.sqrt(1.0 + jnp.real(w * jnp.conj(w)))

    def fn(coef, Bw, dBw, T, t):
        u = Bw @ coef
        ud = dBw @ coef / T
        if gate == "CR":
            A = H * u / jnp.sqrt(1.0 + u**2)
            Ad = H / (1.0 + u**2) ** 1.5 * ud
            return A + 0j, Ad + 0j
        z, dz = jax.jvp(capz, (u,), (ud,))
        if gate == "CD":
            return jnp.stack([z, -jnp.conj(z)], 1), jnp.stack([dz, -jnp.conj(dz)], 1)
        ph = jnp.exp(-2j * delta * t)
        w, dw = ph * z, ph * (dz - 2j * delta * z)
        return jnp.stack([w, jnp.conj(w)], 1), jnp.stack([dw, jnp.conj(dw)], 1)

    return fn


def afun_full(gate, coef, T, delta):
    """Continuous tone amplitudes for the full model."""
    import effsim

    uf = effsim.Basis(24).u_of_t(np.asarray(coef), T)

    def f(t):
        t = np.asarray(t, float)
        u = uf(t)
        if gate == "CR":
            return effsim.cap_map_np("CR", u, H)
        w = u[..., 0] + 1j * u[..., 1]
        z = H * w / np.sqrt(1 + np.abs(w) ** 2)
        if gate == "CD":
            return np.stack([z, -np.conj(z)], -1)
        w2 = z * np.exp(-2j * delta * t)
        return np.stack([w2, np.conj(w2)], -1)

    return f


def adam(vg, c0, steps, lr, cosine=False, snaps=(), tol=1e-4):
    import jax.numpy as jnp
    import optax

    opt = optax.adam(optax.cosine_decay_schedule(lr, steps) if cosine else lr)
    p = jnp.asarray(c0, jnp.float32)
    st = opt.init(p)
    best, bestp, hist, out = 1e9, p, [], {}
    t0 = time.perf_counter()
    for i in range(steps + 1):
        lv, g = vg(p)
        lv = float(lv)
        if lv < best:
            best, bestp = lv, p
        hist.append((i, time.perf_counter() - t0, 1 - best))
        if i in snaps:
            out[i] = (np.asarray(bestp, float), time.perf_counter() - t0)
        if i == steps:
            break
        up, st = opt.update(g, st, p)
        p = p + up
    Ff = 1 - best
    t_to = next(t for i, t, F in hist if Ff - tol <= F)
    return np.asarray(bestp, float), Ff, time.perf_counter() - t0, t_to, out


def rand_coef(rng, gate, peak, T, delta):
    """Random smooth start with tone peak 2 |A| = peak (bisection on the scale)."""
    from effsim import Basis

    u0 = rng.normal(size=(24, 2))
    t = np.linspace(0, T, 2001)
    lo, hi = 0.0, 50.0
    for _ in range(50):
        s = 0.5 * (lo + hi)
        A = afun_full(gate, s * u0, T, delta)(t)
        if 2 * np.abs(A).max() > peak:
            hi = s
        else:
            lo = s
    _ = Basis
    return lo * u0


def lin_u(gate, tr, x, T, s=1.0):
    """Linear solve (compiler) -> net coefficient space (inverse cap, LSQ on the basis)."""
    import effsim

    from qctrl.compiler.linear import solve_cd, solve_cs

    basis = effsim.Basis(24)
    c = (
        solve_cs(basis, T, tr, x)
        if gate == "CS"
        else solve_cd(basis, T, tr.eta_p, tr.delta, x, tr.det_s() if tr.spec else ())
    )
    Bw, _ = basis.mats((np.arange(NS) + 0.5) / NS)
    return np.linalg.pinv(Bw) @ umm.cd_inv_cap_np(s * (Bw @ c), H)


def full_F(gate, tr, T, x, coefs):
    import cd_lin_mm
    import fullmm_close

    c, K = cutoff(gate, x)
    cs = [(4 if abs(dd) < umm.TR.TWO_PI * 0.3 else 3) for dd in tr.det_s()]
    afs = [afun_full(gate, cf, T, tr.delta) for cf in coefs]
    if gate == "CR":
        S = fullmm_close.FullMMClose(tr, T, c_p=c, cs=cs, K=K, h=0.01)
        out, _ = S.run(afs)
        return [float(s["F"]) for s in S.scores(out, x)]
    S = cd_lin_mm.full_sim(tr, T, c, cs, K, 0.01, gate)
    out, _ = S.run(afs)
    return [float(s["F"]) for s in cd_lin_mm.score_cd(S, out, x, gate)]


def gate_point(r, gate):
    tr = umm.TR.Trap.from_dict(r["trap"])
    seed = int(r["seed"])
    if gate == "CR":
        rng = np.random.default_rng(seed + 404)
        x = float(r["P"][0])
        tb = tbest_cr(x)
        Tf = tb * float(rng.uniform(0.85, 1.15))
    else:
        rng = np.random.default_rng(seed + {"CD": 505, "CS": 606}[gate])
        x = (
            float(np.exp(rng.uniform(np.log(0.05), np.log(1.3))))
            if gate == "CD"
            else float(rng.uniform(0.01, 0.5))
        )
        band = umm.Band(0.85, 1.15, floor_us=10.0)
        tb = float(band.tbest(gate, [x], [tr])[0])
        Tf = float(band.sample(rng, gate, [x], [tr])[0])
    P = umm.P_of([x], [Tf], [tr])[0]
    return tr, x, Tf, tb, P, rng


def run_gate(r, gate, a):
    import jax

    from qctrl.compiler.effmodel import EffModel, jax_loss
    from qctrl.compiler.trap import Trap as CTrap

    tr, x, Tf, tb, P, rng = gate_point(r, gate)
    T = umm.T_NATIVE[gate] * Tf
    c, K = cutoff(gate, x)
    rec = dict(
        id=r["id"],
        set=r["set"],
        gate=gate,
        N=tr.N,
        kind=tr.kind,
        x=x,
        Tf=Tf,
        T_best=tb,
        T_rel=Tf / tb,
        T=T,
        c=c,
        K=K,
        device=str(jax.devices()[0]),
        dmin_MHz=float(np.min(np.abs(tr.det_s())) / umm.TR.TWO_PI) if tr.spec else None,
        timing={},
        res={},
    )
    coefs = {}
    coefs["uni_raw"], rec["timing"]["uni_net"] = net(a.ckpt)(P, tr, gate)
    t0 = time.perf_counter()
    if gate == "CR":
        coefs["spec_raw"], rec["timing"]["spec_net"] = net(a.v1)(P, tr, "CR")
    else:
        coefs["spec_raw"] = lin_u(gate, tr, x, T)
    rec["timing"]["spec_pulse"] = time.perf_counter() - t0
    ctr = CTrap.from_dict(r["trap"])
    t0 = time.perf_counter()
    m = EffModel(ctr, gate, c=c, K=K, R=0.9, L=2)
    rec["timing"]["model_build"] = time.perf_counter() - t0
    rec["near"] = len(m.near)
    vg, _ = jax_loss(m, T, x, amp_fn(gate, tr.delta), NS, "complex64")
    _, l128 = jax_loss(m, T, x, amp_fn(gate, tr.delta), NS, "complex128")
    jax.block_until_ready(vg(np.asarray(coefs["uni_raw"], np.float32)))
    t0 = time.perf_counter()
    for _ in range(3):
        jax.block_until_ready(vg(np.asarray(coefs["uni_raw"], np.float32)))
    rec["timing"]["step"] = (time.perf_counter() - t0) / 3
    if gate != "CR":  # specialist: one amplitude calibration (scale of z) in the eff model
        from scipy.optimize import minimize_scalar

        t0 = time.perf_counter()
        opt = minimize_scalar(
            lambda s: float(l128(lin_u(gate, tr, x, T, s))),
            bounds=(0.9, 1.1),
            method="bounded",
            options=dict(xatol=2e-4, maxiter=20),
        )
        coefs["spec_raw"] = lin_u(gate, tr, x, T, float(opt.x))
        rec["timing"]["spec_cal"] = time.perf_counter() - t0
    cb, Fb, dt, _, snaps = adam(vg, coefs["uni_raw"], 100, 0.01, snaps=(20,))
    coefs["uni_r20"], rec["timing"]["uni_r20"] = snaps[20]
    coefs["uni_r100"], rec["timing"]["uni_r100"] = cb, dt
    starts = [
        coefs["spec_raw"],
        rand_coef(rng, gate, 1.0, T, tr.delta),
        rand_coef(rng, gate, 1.4, T, tr.delta),
    ]
    gr = []
    for s, c0 in enumerate(starts):
        cg, Fg, dtg, tto, _ = adam(vg, c0, a.gsteps, 0.03, cosine=True)
        gr.append(dict(start=s, F_eff32=Fg, t_total=dtg, t_to_final=tto, coef=cg))
    kb = int(np.argmax([g["F_eff32"] for g in gr]))
    coefs["grape"] = gr[kb]["coef"]
    rec["grape"] = dict(
        best=kb,
        starts=[{k: v for k, v in g.items() if k != "coef"} for g in gr],
        t_single_pulse=float(sum(g["t_to_final"] for g in gr)),
        t_total=float(sum(g["t_total"] for g in gr)),
    )
    for k, cf in coefs.items():
        rec["res"][k] = dict(F_eff=float(1 - l128(np.asarray(cf, float))))
        A = afun_full(gate, cf, T, tr.delta)(np.linspace(0, T, 2001))
        rec["res"][k]["peak"] = float(2 * np.abs(A).max())
    t0 = time.perf_counter()
    Ff = full_F(gate, tr, T, x, list(coefs.values()))
    rec["timing"]["full"] = time.perf_counter() - t0
    for k, F in zip(coefs, Ff, strict=True):
        rec["res"][k]["F_full"] = F
    rec["coefs"] = {k: np.asarray(v).tolist() for k, v in coefs.items()}
    return rec


def select(n):
    rows = [json.loads(s) for s in POINTS.read_text().splitlines() if s.strip()]
    close = [r for r in rows if r["set"] == "close"]
    other = [r for r in rows if r["set"] != "close"]
    # spread over the sets: round robin over the non-close sets
    by = {}
    for r in other:
        by.setdefault(r["set"], []).append(r)
    pick, i = [], 0
    while len(pick) < n - n // 3 and any(by.values()):
        for k in sorted(by):
            if by[k] and len(pick) < n - n // 3:
                pick.append(by[k].pop(0))
        i += 1
    return pick + close[: n // 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--v1", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--gates", nargs="+", default=["CR", "CD", "CS"])
    ap.add_argument("--gsteps", type=int, default=1500)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--ids", nargs="*", default=None)
    a = ap.parse_args()
    import jax

    jax.config.update("jax_enable_x64", True)
    sel = select(a.n)
    if a.ids:
        sel = [r for r in sel if r["id"] in set(a.ids)]
    jobs = [(r, g) for r in sel for g in a.gates][a.shard :: a.nshard]
    out_dir = DATA / "eval_final" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("SLURM_ARRAY_TASK_ID", f"s{a.shard}")
    prog = dict(jobs=[f"{r['id']}_{g}" for r, g in jobs], done=[], worst={}, t0=time.time())
    pf = out_dir / f"progress_{key}.json"

    def wp(cur=None):
        prog.update(
            current=cur, n_done=len(prog["done"]), n_total=len(jobs), updated=time.strftime("%F %T")
        )
        tmp = pf.with_suffix(".tmp")
        tmp.write_text(json.dumps(prog, indent=1))
        tmp.replace(pf)

    for r, g in jobs:
        name = f"{r['id']}_{g}"
        path = out_dir / f"{name}.json"
        if not path.exists():
            wp(name)
            rec = run_gate(r, g, a)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            tmp.replace(path)
            for k, v in rec["res"].items():
                kk = f"{g}_{k}"
                prog["worst"][kk] = min(prog["worst"].get(kk, 1.0), v["F_full"])
            print(
                name,
                r["set"],
                f"x {rec['x']:.3f} T/Tb {rec['T_rel']:.2f} T {rec['T']:.1f}us",
                {k: round(v["F_full"], 5) for k, v in rec["res"].items()},
                f"grape t {rec['grape']['t_single_pulse']:.0f}s",
                flush=True,
            )
        prog["done"].append(name)
        wp()
    _ = math


if __name__ == "__main__":
    main()
