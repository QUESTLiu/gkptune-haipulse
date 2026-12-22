# ruff: noqa: E501
"""Meeting-12 unified figures: shared code (points, net, refine, GRAPE, full-model judge, tasks).

Model: uni_v2 (checkpoints/fno/uni_v2/best.pkl, step 4400, sha256 939bc8f1): one FNO, shared trunk +
per-gate heads, trained in the effective N x M multi-ion model. Gates CR (theta 0.1-0.5, T 0.7-2x of
300 us), small CD (x 0.05-0.5, T 0.7-2x of 100 us), CS (r 0.01-0.5, T band). No big CD (v3 training).

Fresh traps: the CR_mm_v1 set (analysis/certify/cr_mm_v1/points.jsonl, seed
20261501), axial only, not 'close'; never used in training or selection of uni_v2.
Per trap, one point per gate (gate parameter and T drawn from the trap seed):
  CR   theta = certificate theta, T = T_best_CR(theta) x U[0.85, 1.15] (as unified_mm/eval_final.py)
  CD   x log-U[0.05, 0.5], T log-U[0.7, 2] x 100 us (uni_v2's trained CD range; the CD T band
       T_best 1.5-10 us is NOT in uni_v2's training: see CDb)
  CS   r U[0.01, 0.5], T = max(T_best x U[0.85, 1.15], 10 us) (as eval_final.py)
  CDb  x log-U[0.05, 0.5], T band as CS: a small out-of-training check only
Methods: raw net; + 5 / + 20 / + 100 refine (the compiler's refine rule: Adam lr 0.01, step undone and
lr / 3 when the loss rises, best iterate; effective model, complex64); GRAPE = Adam lr 0.03 cosine,
--gsteps per start in the same effective model, 3 random smooth starts (+ one 'formula' start: CD / CS
linear solve + calibration, CR the CR_mm_v1 net, kept separately as grape_w).
Judge: the FULL multi-ion model (fullmm_close: carrier, all sidebands, exact exp(i eta x), every mode;
spectator cutoff 3 (4 if < 0.3 MHz), h 0.01 us), trace F on qubit x {n < 15}, mean over spectator
inputs (ground + one phonon in each spectator). CR with lab Stark compensation + software Z.

Task pool: every worker (GPU array task) claims tasks with an exclusive claim file, so the heavy
N 5 points spread over the workers; done = <task>.json exists. Resumable.
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UM = ROOT / "analysis/unified_mm"
for _p in (
    UM,
    ROOT / "src",
    ROOT / "analysis/multimode_fno",
    ROOT / "analysis/effective_model",
    ROOT,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import eval_final as EF  # noqa: E402
import umm  # noqa: E402

DATA = Path(os.environ.get("M12_DATA", DATA_DIR / "m12"))
CKPT = os.environ.get("M12_CKPT", str(ROOT / "checkpoints/fno/uni_v2/best.pkl"))
V1 = os.environ.get("M12_V1", str(ROOT / "checkpoints/fno/CR_mm_v1/best.pkl"))
POINTS = ROOT / "analysis/certify/cr_mm_v1/points.jsonl"
N_QUOTA = {2: 4, 3: 4, 4: 4}  # meeting 12 (scope cut 2026-11-17): 12 traps, N 2-4
N_SUB = 6  # robustness / open traps (N 2-3)
GSTEPS = int(os.environ.get("M12_GSTEPS", "1500"))
# GRAPE random smooth starts (tone peak, rad/us): 6 per gate, 3 for big CD (c 80 / K 45 cost); plus one
# warm start (CD / CDB / CS: linear solve + calibration, CR: CR_mm_v1 net)
JUDGE_ALL_STARTS = bool(os.environ.get("M12_JUDGE_ALL_STARTS"))  # full-model F of every GRAPE start
RAND_PEAKS = {g: (1.0, 1.4, 0.7, 1.2, 0.85, 1.6) for g in ("CR", "CD", "CS")} | {
    "CDB": (1.0, 1.4, 0.7)
}
H = EF.H
NS = EF.NS
GATE_OF = {"CR": "CR", "CD": "CD", "CS": "CS", "CDB": "CD"}
NAT = umm.T_NATIVE


# ----------------------------------------------------------------------------- points
def _rows():
    return [json.loads(s) for s in POINTS.read_text().splitlines() if s.strip()]


def traps():
    """Fresh axial traps (not 'close'): N quota, round robin over the certificate sets."""
    rows = [r for r in _rows() if r["set"] != "close" and r["trap"]["kind"] == "axial"]
    out = []
    for N, q in N_QUOTA.items():
        by = {}
        for r in rows:
            if r["trap"]["meta"]["N"] == N:
                by.setdefault(r["set"], []).append(r)
        pick = []
        while len(pick) < q and any(by.values()):
            for k in sorted(by):
                if by[k] and len(pick) < q:
                    pick.append(by[k].pop(0))
        out += pick
    return out


def sub_traps():
    """Robustness / open traps: the first N_SUB // 2 of N 2 and of N 3."""
    t = traps()
    return [r for r in t if r["trap"]["meta"]["N"] == 2][: N_SUB // 2] + [
        r for r in t if r["trap"]["meta"]["N"] == 3
    ][: N_SUB // 2]


def trap_row(tid):
    return next(r for r in _rows() if r["id"] == tid)


def band_tb(gate, x, tr):
    return float(umm.Band(0.85, 1.15, floor_us=10.0).tbest(GATE_OF[gate], [x], [tr])[0])


def point(r, gate, x=None, Tf=None):
    """(tr, x, Tf, T_best) for a trap row and gate; x, Tf override the random draw.
    uni_v3 test (2026-11-18): CR T_best_CR x U[0.85, 1.15]; CD (x log-U 0.05-0.5), CDB (big CD, x U 0.5-1.3)
    and CS (r U 0.01-0.5): T = max(T_best x log-U[0.85, 1.15], 10 us) (the band uni_v3 was trained on)."""
    tr = umm.TR.Trap.from_dict(r["trap"])
    seed = int(r["seed"])
    rng = np.random.default_rng(seed + {"CR": 404, "CD": 505, "CS": 606, "CDB": 707}[gate])
    if gate == "CR":
        x0 = float(r["P"][0])
        x = x0 if x is None else x
        tb = EF.tbest_cr(x)
        f = float(rng.uniform(0.85, 1.15))
    else:
        if gate == "CD":
            x0 = float(np.exp(rng.uniform(np.log(0.05), np.log(0.5))))
        elif gate == "CDB":
            x0 = float(rng.uniform(0.5, 1.3))
        else:
            x0 = float(rng.uniform(0.01, 0.5))
        x = x0 if x is None else x
        tb = band_tb(gate, x, tr)
        f = float(np.exp(rng.uniform(np.log(0.85), np.log(1.15))))
    if Tf is None:
        Tf = tb * f if gate == "CR" else max(tb * f, 10.0 / NAT[GATE_OF[gate]])
    return tr, float(x), float(Tf), float(tb)


# sweep (fig5) and examples (fig6); CD / CDB / CS gate times are x T_best (no 10 us floor in the sweep)
SWEEP = {
    "CR": (0.30, [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.00, 1.20, 1.40, 1.70, 2.00, 2.30]),
    "CD": (0.40, [0.70, 0.80, 0.85, 0.90, 1.00, 1.10, 1.15, 1.25, 1.40, 1.70, 2.00]),
    "CS": (0.25, [0.70, 0.80, 0.85, 0.90, 1.00, 1.10, 1.15, 1.25, 1.40, 1.70, 2.00]),
    "CDB": (0.90, [0.70, 0.80, 0.85, 0.90, 1.00, 1.10, 1.15, 1.25, 1.40, 1.70, 2.00]),
}
EXAMPLE = {
    "CR": (0.30, (1.00, 1.15)),
    "CD": (0.45, (0.85, 1.15)),
    "CS": (0.25, (0.85, 1.15)),
    "CDB": (1.2533, (0.85, 1.15)),
}


def sweep_trap():
    return next(r for r in traps() if r["trap"]["meta"]["N"] == 3 and r["set"] == "off")


def example_trap():
    return next(r for r in traps() if r["trap"]["meta"]["N"] == 2)


def sweep_Tf(gate, j, r):
    x, fs = SWEEP[gate]
    if gate == "CR":
        return x, fs[j]
    tr = umm.TR.Trap.from_dict(r["trap"])
    return x, fs[j] * band_tb(gate, x, tr)


def example_Tf(gate, j, r):
    x, fs = EXAMPLE[gate]
    tr = umm.TR.Trap.from_dict(r["trap"])
    if gate == "CR":
        return x, EF.tbest_cr(x) * fs[j]
    return x, max(fs[j] * band_tb(gate, x, tr), 10.0 / NAT[GATE_OF[gate]])


# ----------------------------------------------------------------------------- optimisers
def refine_rule(vg, c0, steps, snaps=()):
    """The compiler's refine (src/qctrl/compiler/api.py _refine): Adam lr 0.01, a step that raises
    the loss is undone, Adam reset, lr / 3 (min 1e-4); best iterate. Snapshots (best so far, time)."""
    import jax.numpy as jnp
    import optax

    lr = 0.01
    p = jnp.asarray(c0, jnp.float32)
    opt = optax.adam(lr)
    st = opt.init(p)
    best, bestp, bestg = np.inf, p, None
    out, hist = {}, []
    t0 = time.perf_counter()
    for i in range(steps + 1):
        lv, g = vg(p)
        lv = float(lv)
        if lv < best:
            best, bestp, bestg = lv, p, g
        elif lr > 1e-4:
            lr = max(lr / 3.0, 1e-4)
            opt = optax.adam(lr)
            st = opt.init(bestp)
            p, g = bestp, bestg
        hist.append((i, time.perf_counter() - t0, 1 - best))
        if i in snaps:
            out[i] = (np.asarray(bestp, float), time.perf_counter() - t0)
        if i == steps:
            break
        up, st = opt.update(g, st, p)
        p = p + up
    return np.asarray(bestp, float), 1 - best, out, hist


def grape_adam(vg, c0, steps, lr=0.03, stop_F=None):
    """GRAPE start: Adam lr 0.03 cosine; best iterate; time / step to F 0.999 (complex64 F)."""
    import jax.numpy as jnp
    import optax

    opt = optax.adam(optax.cosine_decay_schedule(lr, steps))
    p = jnp.asarray(c0, jnp.float32)
    st = opt.init(p)
    best, bestp = 1e9, p
    s999 = t999 = None
    t0 = time.perf_counter()
    hist = []
    for i in range(steps + 1):
        lv, g = vg(p)
        lv = float(lv)
        if lv < best:
            best, bestp = lv, p
        if s999 is None and best <= 1e-3:
            s999, t999 = i, time.perf_counter() - t0
        if i % 25 == 0 or i == steps:
            hist.append((i, time.perf_counter() - t0, 1 - best))
        if i == steps or (stop_F is not None and 1 - best >= stop_F):
            break
        up, st = opt.update(g, st, p)
        p = p + up
    Ff = 1 - best
    return dict(coef=np.asarray(bestp, float), F_eff32=Ff, t_total=time.perf_counter() - t0,
                steps=i, step_999=s999, t_999=t999, hist=hist)  # fmt: skip


# ----------------------------------------------------------------------------- full model judge
def full_out(gate, tr, T, x, coefs, n_env=None, omega_scale=None, D0sq_told=None):
    """Full multi-ion model outputs for coefficient sets (one batch). omega_scale (list, one per
    pulse): hidden drive error, the actual tones are s x the commanded ones while the CR Stark
    compensation phase is computed from the commanded tones. D0sq_told: compensation factor from the
    told trap (hidden eta)."""
    import cd_lin_mm
    import fullmm_close

    g = GATE_OF[gate]
    c, K = EF.cutoff(g, x)
    cs = [(4 if abs(dd) < umm.TR.TWO_PI * 0.3 else 3) for dd in tr.det_s()]
    if g == "CR":
        S = fullmm_close.FullMMClose(tr, T, c_p=c, cs=cs, K=K, h=0.01, n_env=n_env)
    else:
        S = cd_lin_mm.full_sim(tr, T, c, cs, K, 0.01, g)
        if n_env is not None:  # rebuild with fewer spectator inputs (same physics)
            S2 = fullmm_close.FullMMClose(tr, T, c_p=c, cs=cs, K=K, h=0.01, n_env=n_env, comp=False)
            S2.ph_k = S.ph_k
            S = S2
    if D0sq_told is not None:
        S.D0sq = float(D0sq_told)
    sc = [1.0] * len(coefs) if omega_scale is None else list(omega_scale)
    fs, PT = [], []
    for cf, s in zip(coefs, sc, strict=True):
        f, pt = S.fB(EF.afun_full(g, cf, T, tr.delta))
        fs.append(s * np.asarray(f))
        PT.append(pt)
    import jax.numpy as jnp

    out = np.array(S._prop(jnp.asarray(np.stack(fs))))
    sz = np.array([1.0, -1.0])
    for i, pt in enumerate(PT):
        out[i] *= np.exp(-0.5j * pt * sz)[:, None, None, None]
    return S, out


def full_scores(S, out, gate, x, delta_frame=None):
    """F (mean over spectator inputs) and F_gs per pulse; target frame exp(-i delta_frame T n)."""
    import cd_lin_mm
    import fullmm

    g = GATE_OF[gate]
    dl = S.tr.delta if delta_frame is None else float(delta_frame)
    c, K = S.c_p, S.K
    cols = np.r_[np.arange(K), c + np.arange(K)]
    if g == "CR":
        tgt = fullmm.cr_target_cols(x, dl, S.T, c, K)
    else:
        Ut = cd_lin_mm.cd_target(x, dl, S.T, c, g)[:, cols]
    res = []
    for o in out:
        Fe = []
        for e, d in enumerate(S.env_d):
            blk = o[:, :, d, e * 2 * K : (e + 1) * 2 * K]
            if g == "CR":
                b4 = blk.reshape(2, c, 2, K)
                ov = sum(np.einsum("nk,nk->", tgt[r].conj(), b4[r, :, r, :]) for r in (0, 1))
                Fe.append(float(abs(ov) / (2 * K)))
            else:
                Fe.append(float(abs(np.sum(Ut.conj() * blk.reshape(2 * c, 2 * K))) / (2 * K)))
        res.append(dict(F=float(np.mean(Fe)), F_gs=Fe[0]))
    return res


# ----------------------------------------------------------------------------- main record
def eff_model(tr_dict, gate, x):
    from qctrl.compiler.effmodel import EffModel
    from qctrl.compiler.trap import Trap as CTrap

    c, K = EF.cutoff(GATE_OF[gate], x)
    return EffModel(CTrap.from_dict(tr_dict), GATE_OF[gate], c=c, K=K, R=0.9, L=2)


def compute_point(r, gate, x=None, Tf=None, refine_max=100, full_r100=None, tag="", grape=True):
    """One gate point: net raw, refine snapshots, multi-start eff GRAPE, eff + full-model F."""
    import jax

    from qctrl.compiler.effmodel import jax_loss

    g = GATE_OF[gate]
    tr, x, Tf, tb = point(r, gate, x, Tf)
    T = NAT[g] * Tf
    P = umm.P_of([x], [Tf], [tr])[0]
    rng = np.random.default_rng(int(r["seed"]) + 9000 + int(1000 * Tf))
    c, K = EF.cutoff(g, x)
    rec = dict(id=r["id"], set=r["set"], gate=gate, g=g, N=tr.N, kind=tr.kind, x=x, Tf=Tf, T_best=tb,
               T_rel=Tf / tb, T=T, c=c, K=K, tag=tag, device=str(jax.devices()[0]), host=socket.gethostname(),
               dmin_MHz=float(np.min(np.abs(tr.det_s())) / umm.TR.TWO_PI) if tr.spec else None,
               timing={}, res={}, grape={})  # fmt: skip
    coefs = {}
    coefs["raw"], rec["timing"]["net"] = EF.net(CKPT)(P, tr, g)
    if g == "CR":
        coefs["spec"], _ = EF.net(V1)(P, tr, "CR")
    else:
        coefs["spec"] = EF.lin_u(g, tr, x, T)
    t0 = time.perf_counter()
    m = eff_model(r["trap"], gate, x)
    rec["timing"]["model_build"] = time.perf_counter() - t0
    rec["near"] = len(m.near)
    vg, _ = jax_loss(m, T, x, EF.amp_fn(g, tr.delta), NS, "complex64")
    _, l128 = jax_loss(m, T, x, EF.amp_fn(g, tr.delta), NS, "complex128")
    jax.block_until_ready(vg(np.asarray(coefs["raw"], np.float32)))
    t0 = time.perf_counter()
    for _ in range(3):
        jax.block_until_ready(vg(np.asarray(coefs["raw"], np.float32)))
    rec["timing"]["step"] = (time.perf_counter() - t0) / 3
    if g != "CR":  # formula: linear solve + one amplitude calibration in the eff model
        from scipy.optimize import minimize_scalar

        opt = minimize_scalar(lambda s: float(l128(EF.lin_u(g, tr, x, T, s))), bounds=(0.9, 1.1),
                              method="bounded", options=dict(xatol=2e-4, maxiter=20))  # fmt: skip
        coefs["spec"] = EF.lin_u(g, tr, x, T, float(opt.x))
    snaps = tuple(s for s in (5, 20, 100) if s <= refine_max)
    _, _, sn, hist = refine_rule(vg, coefs["raw"], refine_max, snaps=snaps)
    for s in snaps:
        coefs[f"r{s}"], rec["timing"][f"r{s}"] = sn[s]
    rec["refine_hist"] = hist[:: max(1, len(hist) // 50)]
    if grape:
        starts = [("formula" if g != "CR" else "CR_mm_v1", coefs["spec"])] + [
            (f"random{pk}", EF.rand_coef(rng, g, pk, T, tr.delta)) for pk in RAND_PEAKS[gate]
        ]
        gr = []
        for name, c0 in starts:
            o = grape_adam(vg, c0, GSTEPS)
            o["start"] = name
            gr.append(o)
        # pick the best start by the float64 effective-model F (complex64 F has ~1e-4 noise, which
        # decided ties at F ~ 1 in the first uni_v3 run)
        for o in gr:
            o["F_eff64"] = float(1 - l128(np.asarray(o["coef"], float)))
        kr = 1 + int(np.argmax([o["F_eff64"] for o in gr[1:]]))
        kw = int(np.argmax([o["F_eff64"] for o in gr]))
        if JUDGE_ALL_STARTS:
            for i_, o in enumerate(gr):
                coefs[f"gstart{i_}"] = o["coef"]
        coefs["grape"] = gr[kr]["coef"]
        coefs["grape_w"] = gr[kw]["coef"]
        rec["grape"] = dict(best_random=kr, best_all=kw, gsteps=GSTEPS,
                            starts=[{k: v for k, v in o.items() if k != "coef"} for o in gr],
                            t_single_pulse_random=float(sum(o["t_total"] for o in gr[1:])))  # fmt: skip

    for k, cf in coefs.items():
        rec["res"][k] = dict(F_eff=float(1 - l128(np.asarray(cf, float))))
        A = EF.afun_full(g, cf, T, tr.delta)(np.linspace(0, T, 2001))
        rec["res"][k]["peak"] = float(2 * np.abs(A).max())
    if full_r100 is None:
        full_r100 = tr.N <= 3
    if not grape:
        kr = kw = 0
    judge = ["raw", "r5", "r20"] + (["grape"] + (["grape_w"] if kw != kr else []) if grape else [])
    judge += [k for k in coefs if k.startswith("gstart")]
    judge += ["r100"] if (full_r100 and "r100" in coefs) else []
    judge = [k for k in judge if k in coefs]
    t0 = time.perf_counter()
    S, out = full_out(gate, tr, T, x, [coefs[k] for k in judge])
    for k, s in zip(judge, full_scores(S, out, gate, x), strict=True):
        rec["res"][k].update(F_full=s["F"], F_full_gs=s["F_gs"])
    if grape and kw == kr:
        rec["res"]["grape_w"].update({q: rec["res"]["grape"][q] for q in ("F_full", "F_full_gs")})
    rec["timing"]["full"] = time.perf_counter() - t0
    rec["coefs"] = {k: np.asarray(v).tolist() for k, v in coefs.items()}
    return rec


# ----------------------------------------------------------------------------- task pool
N_CDB = {2: 2, 3: 2, 4: 2}  # big CD: 6 of the 12 traps


def cdb_traps():
    t = traps()
    return [r for N, q in N_CDB.items() for r in [r for r in t if r["trap"]["meta"]["N"] == N][:q]]


def task_list():
    """uni_v3 plan: (name, kind, args, deps). fig 6 examples, fig 1 points (12 traps x CR, CD, CS +
    6 traps x CDB, with GRAPE; large N first), fig 5 sweep (no GRAPE)."""
    out = []
    er = example_trap()
    for g in ("CR", "CD", "CS", "CDB"):
        for j in range(2):
            out.append((f"ex/{g}_{j}", "ex", dict(id=er["id"], gate=g, j=j), []))
    cdb = {r["id"] for r in cdb_traps()}
    allt = sorted([r["id"] for r in traps()], key=lambda t: -trap_row(t)["trap"]["meta"]["N"])
    for tid in allt:
        for g in ("CDB", "CS", "CR", "CD"):
            if g == "CDB" and tid not in cdb:
                continue
            out.append((f"main/{tid}_{g}", "main", dict(id=tid, gate=g), []))
    sr = sweep_trap()
    for g in ("CR", "CD", "CS", "CDB"):
        for j in range(len(SWEEP[g][1])):
            out.append((f"sweep/{g}_{j:02d}", "sweep", dict(id=sr["id"], gate=g, j=j), []))
    return out


def done(name):
    return (DATA / f"{name}.json").exists()


def write_json(name, rec):
    p = DATA / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(p)


def claim(name, me):
    """Exclusive claim file; a worker re-takes its own claims (resubmitted after a time limit)."""
    p = DATA / "claims" / (name.replace("/", "__") + ".claim")
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, me.encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            owner = p.read_text().strip()
        except OSError:
            return False
        if owner == me:
            return True
        if time.time() - p.stat().st_mtime > float(os.environ.get("M12_STALE_H", "30")) * 3600:
            p.write_text(me)  # stale (owner gone for > 30 h)
            return True
        return False


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


_ = math
