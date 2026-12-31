# ruff: noqa: E501
"""Plain piecewise-constant GRAPE for the 4 example requests of the paper pulse figure (FIGURE ONLY;
the paper's benchmark numbers stay with smooth-basis GRAPE).

Requests: s00_CD, s00_CDB, s00_CR, s00_CS of analysis/speed_final/points.json (same trap, gate, x, T,
told s_om, delta as the speed study). Closed, told hw.

Controls: NS = 200 equal slots, one constant complex value per slot per tone (CR: two real tone
amplitudes; CD / large CD: A_{+1} = z, A_{-1} = -z*; CS: A_{+1} = z e^{-2i delta t}, A_{-1} = its
conjugate, z constant per slot in the frame of the tone, the tone phase runs continuously). No basis, no
smoothing penalty, no filter, no zero-end constraint. Amplitude map = the same as the smooth runs:
command A = H w / sqrt(1 + |w|^2) (soft tanh-like cap, H = 0.85 = 1.7 rad/us as 2|A|), physical drive =
s_om x command, then the hard per-tone limit |A_k| <= H (so the reachable peak is 1.7 min(1, s_om)).

Optimiser: Adam (lr 0.03, cosine over GSTEPS steps per start) in the compiler's effective N x M model
(qctrl.compiler.effmodel, complex64; one slot = one midpoint evaluation, A' = 0 inside a slot except the
CS tone phase). Random starts: iid uniform per slot (each real component U[-1, 1], scaled so that the
largest tone peak is one of RAND_PEAKS), one start after the other, keep the best eff F. Stop when the
best eff F reaches the target (0.999, large CD 0.99) or after BUDGET s wall time (build included).

Judge: the FULL multi-ion model (spd.full_build / m12lib.full_scores, the speed-study judge), staircase
taken literally (step function sampled on the judge's 0.01 us integrator grid; CR lab Stark compensation
from the actual tones). Also F_eff in complex128.

Resumable: state file per point (saved every 60 s), done = <pid>.json; progress in progress.txt.

    python analysis/speed_final/pwc_grape/pwc.py --run [--ids s00_CD,...] [--budget 1200]
    python analysis/speed_final/pwc_grape/pwc.py --check-judge s00_CD   # judge pipeline vs stored smooth GRAPE
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import spd  # noqa: E402

L, TR, GOF, H = spd.L, spd.TR, spd.GOF, spd.H
NS = 200
GSTEPS = int(os.environ.get("PWC_GSTEPS", 1500))
RAND_PEAKS = (1.0, 1.4, 0.7, 1.2, 0.85, 1.6)
TARGET = {"CD": 0.999, "CR": 0.999, "CS": 0.999, "CDB": 0.99}
IDS = ("s00_CD", "s00_CR", "s00_CS", "s00_CDB")
OUT = Path(os.environ.get("PWC_OUT", HERE / "out"))
SAVE_S = 60.0


# ----------------------------------------------------------------------------- pulse maps
def cmd_np(gate, W, t, T, delta):
    """W (NS, 2) real -> command tone amplitudes A (len(t), 2) complex, step function in t."""
    W = np.asarray(W, float)
    idx = np.clip(np.floor(np.asarray(t, float) / T * NS).astype(int), 0, NS - 1)
    u = W[idx]
    if GOF[gate] == "CR":
        return (H * u / np.sqrt(1 + u**2)).astype(complex)
    w = u[:, 0] + 1j * u[:, 1]
    z = H * w / np.sqrt(1 + np.abs(w) ** 2)
    if gate in ("CD", "CDB"):
        return np.stack([z, -np.conj(z)], -1)
    w2 = z * np.exp(-2j * delta * np.asarray(t, float))
    return np.stack([w2, np.conj(w2)], -1)


def afun_pwc(gate, W, T, delta, s):
    def g(t):
        A = s * cmd_np(gate, W, np.atleast_1d(t), T, delta)
        r = np.abs(A)
        return np.where(r > H, A * H / np.maximum(r, 1e-300), A)

    return g


def envelope(gate, W, T, delta, s):
    """Physical Omega_k = 2 A_k per slot (rad/us), (NS, 2) complex; CS in the frame of each tone
    (constant per slot)."""
    t = (np.arange(NS) + 0.5) / NS * T
    A = afun_pwc(gate, W, T, delta, s)(t)
    if GOF[gate] == "CS":
        A = A * np.exp(2j * delta * t)[:, None] ** np.array([1, -1])[None, :]
    return 2 * A


def amp_pwc(gate, delta, s):
    """jax_loss amp_fn: coef = W (NS, 2) real per slot; Bw / dBw ignored (no basis)."""
    import jax
    import jax.numpy as jnp

    def capz(u):
        w = u[..., 0] + 1j * u[..., 1]
        return H * w / jnp.sqrt(1.0 + jnp.real(w * jnp.conj(w)))

    def base(W, t):
        if GOF[gate] == "CR":
            A = H * W / jnp.sqrt(1.0 + W**2)
            return A + 0j, jnp.zeros_like(A) + 0j
        z = capz(W)
        if gate in ("CD", "CDB"):
            return jnp.stack([z, -jnp.conj(z)], 1), jnp.zeros((W.shape[0], 2), z.dtype)
        ph = jnp.exp(-2j * delta * t)
        w, dw = ph * z, ph * (-2j * delta * z)  # tone phase runs continuously inside a slot
        return jnp.stack([w, jnp.conj(w)], 1), jnp.stack([dw, jnp.conj(dw)], 1)

    def fn(W, Bw, dBw, T, t):
        A, Ad = base(W, t)
        return jax.jvp(lambda q: spd.umm._limit(s * q, H), (A,), (Ad,))

    return fn


def rand_W(rng, gate, peak):
    """iid uniform per slot, scaled so the largest command tone peak 2|A| = peak (s not applied)."""
    a = min(peak / 2 / H, 0.999)
    wmax = a / np.sqrt(1 - a * a)  # |w| giving |A| = peak / 2
    U = rng.uniform(-1, 1, size=(NS, 2))
    m = np.abs(U).max(1) if GOF[gate] == "CR" else np.hypot(U[:, 0], U[:, 1])
    return U * wmax / m.max()


# ----------------------------------------------------------------------------- judge
def full_build_h(gate, tr, T, x, h):
    """spd.full_build with the integrator step h as an argument (spd uses h = 0.01 us)."""
    import cd_lin_mm
    import fullmm_close

    g = GOF[gate]
    c, K = spd.EF.cutoff(g, x)
    cs = [(4 if abs(dd) < TR.TWO_PI * 0.3 else 3) for dd in tr.det_s()]
    if g == "CR":
        return fullmm_close.FullMMClose(tr, T, c_p=c, cs=cs, K=K, h=h)
    return cd_lin_mm.full_sim(tr, T, c, cs, K, h, g)


def full_judge(gate, tr, T, x, s, Ws, afun=None, h=0.01):
    import jax.numpy as jnp

    S = full_build_h(gate, tr, T, x, h)
    fs, PT = [], []
    for W in Ws:
        f, pt = S.fB(afun(W) if afun else afun_pwc(gate, W, T, tr.delta, s))
        fs.append(np.asarray(f))
        PT.append(pt)
    o = np.array(S._prop(jnp.asarray(np.stack(fs))))
    sz = np.array([1.0, -1.0])
    for i, pt in enumerate(PT):
        o[i] *= np.exp(-0.5j * pt * sz)[:, None, None, None]
    return L.full_scores(S, o, gate, x)


def check_judge(pid):
    """Pipeline check: the stored smooth GRAPE pulse judged here vs the speed-study judge."""
    p = spd.point(pid)
    gate, tr = p["gate"], TR.Trap.from_dict(p["trap"])
    r = json.loads((spd.DATA / "run_gpu/grape" / f"{pid}.json").read_text())
    J = json.loads((spd.DATA / "judge" / f"{pid}.json").read_text())
    cf = np.asarray(r["best_coef"], float)
    sc = full_judge(gate, tr, p["T"], p["x"], p["s_om"], [cf],
                    afun=lambda c: spd.afun_s(gate, c, p["T"], tr.delta, p["s_om"]))  # fmt: skip
    print(pid, "here", sc[0]["F"], "judge", J["res"][spd.ckey(cf)]["F_full"])


# ----------------------------------------------------------------------------- one point
def run_point(pid, budget):
    import jax.numpy as jnp
    import optax

    from qctrl.compiler.effmodel import _RF_CACHE, jax_loss

    out = OUT / f"{pid}.json"
    if out.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    stp = OUT / f"{pid}.state.pkl"
    prog = OUT / "progress.txt"
    St = pickle.loads(stp.read_bytes()) if stp.exists() else {}
    resumed = bool(St)
    p = spd.point(pid)
    gate, tr = p["gate"], TR.Trap.from_dict(p["trap"])
    x, T, s = p["x"], p["T"], p["s_om"]
    tgt = TARGET[gate]
    el0 = St.get("el", 0.0)
    t0 = time.perf_counter()

    def now():
        return el0 + time.perf_counter() - t0

    _RF_CACHE.clear()
    m = L.eff_model(p["trap"], gate, x)
    afn = amp_pwc(gate, tr.delta, s)
    vg, _ = jax_loss(m, T, x, afn, NS, "complex64")
    vg(jnp.zeros((NS, 2), jnp.float32))  # jit (charged to the clock)
    if not resumed:
        St.update(build_s=now(), k=0, cur=None, starts=[], best=-np.inf, bestW=None, n_resume=0)
    else:
        St["n_resume"] += 1
    last = [time.perf_counter()]

    def save(force=False):
        if not force and time.perf_counter() - last[0] < SAVE_S:
            return
        last[0] = time.perf_counter()
        St["el"] = now()
        tmp = stp.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(St))
        tmp.replace(stp)
        with prog.open("a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {pid} t {now():.0f}/{budget:.0f}s start {St['k']} "
                     f"best F_eff32 {St['best']:.6f} target {tgt}\n")  # fmt: skip

    def stop():
        return St["best"] >= tgt or now() >= budget

    base_seed = int(p["seed"]) + 77777
    while not stop():
        k = St["k"]
        if St["cur"] is None:
            peak = RAND_PEAKS[k % len(RAND_PEAKS)]
            W0 = rand_W(np.random.default_rng(base_seed + 1000 * k), gate, peak)
            opt = optax.adam(optax.cosine_decay_schedule(0.03, GSTEPS))
            pp = jnp.asarray(W0, jnp.float32)
            St["cur"] = dict(peak=peak, i=0, p=np.asarray(pp), ost=spd.tree_np(opt.init(pp)), best=-np.inf,
                             t_start=now(), log=[])  # fmt: skip
        C = St["cur"]
        opt = optax.adam(optax.cosine_decay_schedule(0.03, GSTEPS))
        pp, ost, i = jnp.asarray(C["p"]), spd.tree_j(C["ost"]), C["i"]
        while True:
            lv, gr = vg(pp)
            F = 1 - float(lv)
            if C["best"] < F:
                C["best"] = F
            if St["best"] < F:
                St.update(
                    best=F, bestW=np.asarray(pp, float), best_t=now(), best_start=k, best_step=i
                )
            if i % 50 == 0 or i == GSTEPS:
                C["log"].append((round(now(), 2), i, round(C["best"], 7)))
            if i == GSTEPS or stop():
                break
            up, ost = opt.update(gr, ost, pp)
            pp = pp + up
            i += 1
            C.update(i=i, p=np.asarray(pp), ost=spd.tree_np(ost))
            save()
        St["starts"].append(dict(k=k, peak=C["peak"], t_start=C["t_start"], t_end=now(), steps=i,
                                 complete=i == GSTEPS, F_best=C["best"], log=C["log"]))  # fmt: skip
        St["cur"] = None
        St["k"] += 1
        save(force=True)
    t_opt = now()
    save(force=True)

    # --- score the best pulse: eff complex128 + full multi-ion model
    W = St["bestW"]
    _RF_CACHE.clear()
    m = L.eff_model(p["trap"], gate, x)
    _, l128 = jax_loss(m, T, x, afn, NS, "complex128")
    F128 = float(1 - l128(jnp.asarray(W)))
    tj = time.perf_counter()
    sc = full_judge(gate, tr, T, x, s, [W])[0]
    t_judge = time.perf_counter() - tj
    sc_h2 = full_judge(gate, tr, T, x, s, [W], h=0.005)[0]  # integrator-step check (jumps)
    Om = envelope(gate, W, T, tr.delta, s)
    pk = np.abs(Om).max(0)
    lim = 2 * H * min(1.0, s)
    at = float(np.mean(np.any(np.abs(Om) >= 0.999 * lim, axis=1)))
    jump = float(np.mean(np.abs(np.diff(Om, axis=0)).max(1)) / max(pk.max(), 1e-12))
    import jax

    rec = dict(
        id=pid, gate=gate, N=p["N"], x=x, Tf=p["Tf"], T_us=T, s_om=s, delta=tr.delta, n_slots=NS,
        slot_us=T / NS, method="plain piecewise-constant GRAPE (Adam lr 0.03 cosine, random iid starts) in the eff model",
        amp_map="command A = H w / sqrt(1 + |w|^2) (H = 0.85), physical = s_om x command, hard per-tone limit |A| <= H",
        tones="CR: Omega[:,0] = blue (+1), Omega[:,1] = red (-1), real; CD/CDB: Omega_{-1} = -Omega_{+1}*; "
              "CS: envelope in the frame of each tone (lab tone = env x e^{-+2i delta t}), Omega_{-1} = Omega_{+1}*",
        Omega_re=np.round(Om.real, 8).tolist(), Omega_im=np.round(Om.imag, 8).tolist(),
        W=np.round(W, 8).tolist(), target=tgt, gsteps=GSTEPS, rand_peaks=list(RAND_PEAKS),
        starts=St["starts"], n_starts=len(St["starts"]), best_start=St.get("best_start"), best_step=St.get("best_step"),
        F_eff32=St["best"], F_eff64=F128, F_full=sc["F"], F_full_gs=sc["F_gs"], F_full_h0005=sc_h2["F"],
        peak_per_tone=pk.tolist(), limit=lim, at_cap_frac=at, mean_jump_rel=jump,
        wall_opt_s=t_opt, build_s=St["build_s"], t_best_s=St.get("best_t"), t_judge_s=t_judge,
        n_resume=St["n_resume"], host=os.uname().nodename, device=str(jax.devices()[0]),
        judge="full multi-ion model (spd.full_build + m12lib.full_scores), staircase sampled on the 0.01 us grid",
    )  # fmt: skip
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(out)
    stp.unlink(missing_ok=True)
    with prog.open("a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {pid} DONE F_eff64 {F128:.6f} F_full {sc['F']:.6f} "
                 f"starts {len(St['starts'])} t {t_opt:.0f}s\n")  # fmt: skip
    print(
        pid, "F_eff64", F128, "F_full", sc["F"], "peak", pk, "starts", len(St["starts"]), flush=True
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--ids", default=",".join(IDS))
    ap.add_argument("--budget", type=float, default=1200.0)
    ap.add_argument("--check-judge")
    a = ap.parse_args()
    import jax

    jax.config.update("jax_enable_x64", True)
    if a.check_judge:
        check_judge(a.check_judge)
    if a.run:
        for pid in a.ids.split(","):
            run_point(pid, a.budget)
