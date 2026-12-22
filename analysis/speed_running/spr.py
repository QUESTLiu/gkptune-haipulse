# ruff: noqa: E501
"""Running-experiment GPU latency benchmark (rules fixed in advance).

Once a trap is set up (eff model built, loss and net jitted: NOT timed), how long does each method take
to deliver the NEXT pulse after a calibration change (Omega, eta, delta, T)?

Streams = the 48 speed_final base points; each has 6 cumulative requests (requests.json). Methods:
  net    uni_v5 forward at the new told calibration -> refine rule until the eff check passes
         (method (a) "net raw" = this run at step 0)
  warm   refine-rule optimiser from the method's own previous delivered pulse
  rand   random smooth starts, Adam 0.03 cosine, 1500 steps per start (speed_final GRAPE)
Charged per request: eff-model rebuild when eta / delta change, target, scalars, copies, any new jit.
The loss takes every calibration number as a traced argument (ploss), so Omega / T changes need no
rebuild and no new jit; each (stream, method) task makes its own jitted functions.

    python analysis/speed_running/spr.py --make          # requests.json + starts.json (before any run)
    python analysis/speed_running/spr.py --check-ploss    # ploss == effmodel.jax_loss
    python analysis/speed_running/spr.py --run --methods net,warm --tag g0
    python analysis/speed_running/spr.py --judge --tag j0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/speed_final"))
os.environ.setdefault("SPD_CKPT", str(ROOT / "checkpoints/fno/uni_v5/last.pkl"))
import spd  # noqa: E402

EF, umm, TR, L = spd.EF, spd.umm, spd.TR, spd.L
GOF, NAT, H = spd.GOF, spd.NAT, spd.H
DATA = Path(os.environ.get("SPR_DATA", DATA_DIR / "speed_running"))
REQS = HERE / "requests.json"
STARTS = HERE / "starts.json"
CAP = float(os.environ.get("SPR_CAP", "600"))  # s per request, all methods
TGT = {"CR": 0.999, "CD": 0.999, "CS": 0.999, "CDB": 0.99}
GSTEPS = int(os.environ.get("SPR_GSTEPS", "1500"))
RAND_PEAKS = spd.RAND_PEAKS
METHODS = ("net", "warm", "rand")
SEQ = (
    ("om", dict(om=1.05)),
    ("eta", dict(eta=1.03)),
    ("del", dict(dl=1.01)),
    ("small", dict(om=1.01, eta=1.005, dl=1.002)),
    ("T+", dict(Tr=1.25)),
    ("T-", dict(Tr=0.75)),
)


# ----------------------------------------------------------------------------- requests
def make():
    d = json.loads(spd.POINTS.read_text())
    streams = []
    for b in d["points"]:
        cur = json.loads(json.dumps(b))
        reqs = []
        for k, dd in SEQ:
            q = json.loads(json.dumps(cur))
            tr = q["trap"]
            if "om" in dd:
                f = dd["om"] if q["s_om"] * dd["om"] <= spd.OM_RANGE[1] else 2 - dd["om"]
                q["s_om"] *= f
            if "eta" in dd:
                e0 = TR.Trap.from_dict(tr).eta_p / TR.ETA0
                f = dd["eta"] if e0 * dd["eta"] <= spd.ETA_RANGE[1] else 2 - dd["eta"]
                tr["eta"] = (np.asarray(tr["eta"]) * f).tolist()
            if "dl" in dd:
                d0 = tr["delta"] / TR.DELTA0
                f = dd["dl"] if d0 * dd["dl"] <= spd.DEL_RANGE[1] else 2 - dd["dl"]
                tr["nus"] = list(tr["nus"])
                tr["nus"][tr["p"]] += (f - 1) * tr["delta"]
                tr["delta"] *= f
            lo = spd.t_lo(b["gate"], b["x"], TR.Trap.from_dict(tr), q["s_om"])
            Tf = b["Tf"] * dd["Tr"] if "Tr" in dd else q["Tf"]
            Tf = float(min(max(Tf, lo), 2.0))
            q.update(Tf=Tf, T=NAT[GOF[b["gate"]]] * Tf, Tf_lo=lo)
            reqs.append(dict(k=k, s_om=q["s_om"], trap=q["trap"], Tf=Tf, T=q["T"], Tf_lo=lo,
                             T_ratio=Tf / b["Tf"]))  # fmt: skip
            if "Tr" not in dd:
                cur = q
        streams.append(dict(id=b["id"], gate=b["gate"], N=b["N"], x=b["x"], base=dict(trap=b["trap"], s_om=b["s_om"], Tf=b["Tf"], T=b["T"]), reqs=reqs))  # fmt: skip
    REQS.write_text(json.dumps(dict(note="speed_running request streams, cumulative", streams=streams), indent=0))  # fmt: skip
    # start pulses: best eff32 pulse at the base calibration from the cold-start GPU runs
    st = {}
    src = Path(os.environ.get("SPD_DATA_LOCAL", DATA_DIR / "speed_final"))
    for b in d["points"]:
        best = (-np.inf, None, None)
        for arm in ("net", "grape"):
            r = json.loads((src / "run_gpu" / arm / f"{b['id']}.json").read_text())
            if r["F_eff32_best"] > best[0]:
                best = (r["F_eff32_best"], r["best_coef"], arm)
        st[b["id"]] = dict(F_eff32=best[0], src=best[2], coef=best[1])
    STARTS.write_text(json.dumps(st))
    for s in streams:
        print(s["id"], " ".join(f"{r['k']}:{r['T_ratio']:.2f}/{r['s_om']:.3f}" for r in s["reqs"]))


def streams():
    return {s["id"]: s for s in json.loads(REQS.read_text())["streams"]}


# ----------------------------------------------------------------------------- traced loss
def model_arrays(model):
    """Calibration-dependent numpy arrays of an EffModel + static signature."""
    ar = model.arrays()
    fit = model.rf.fit
    U_, V_, al = ar["U"], ar["V"], ar["allowed"]
    nmax = int(max(np.abs(U_).max(), np.abs(V_).max()))
    mons = ar["mons"]
    A = dict(H0=ar["H0"], Sop=ar["Slin"], Gop=ar["G"], C=ar["C"], D1=ar["D1"], D2=ar["D2"],
             mi=np.asarray(mons[:, 0]), mj=np.asarray(mons[:, 1]),
             Ui=np.where(al, U_, 0) + nmax, Vi=np.where(al, V_, 0) + nmax, al=np.asarray(al),
             Enear=ar["Enear"], Xn=ar["Xnear"], Gq=ar["Gq"], Dfar=ar["Dfar"], scale=ar["scale"],
             npd=model.np_d)  # fmt: skip
    envs = tuple(model.env_list())
    sig = (model.gate, ar["c"], ar["S"], ar["d"], model.K, envs, nmax, bool(fit.balanced),
           tuple((k, np.shape(v)) for k, v in sorted(A.items())))  # fmt: skip
    return A, sig


def make_ploss(sig, gate, n_slots=200, dtype="complex64", chunk=25):
    """Fresh jitted (value_and_grad, loss) of coef and a dict P of traced calibration arrays."""
    import jax
    import jax.numpy as jnp

    from qctrl.compiler.basis import Basis
    from qctrl.compiler.jaxutil import expm_taylor, prod_tree

    g = GOF[gate]
    _, c, S, d, K, envs, nmax, balanced, _ = sig
    cdt = jnp.complex128 if dtype == "complex128" else jnp.complex64
    fes = sorted({fe for fe, _ in envs})
    npow = jnp.arange(-nmax, nmax + 1)
    eyeS = jnp.eye(S, dtype=cdt)
    xs = (np.arange(n_slots) + 0.5) / n_slots
    Bw, dBw = (jnp.asarray(m) for m in Basis(24).mats(xs))
    xs = jnp.asarray(xs)
    if n_slots % chunk:
        chunk = n_slots
    nb = n_slots // chunk
    is_cs = g == "CS"

    def loss(coef, P):
        T, delta, s = P["T"], P["delta"], P["s"]
        H0, Sop, Gop, C = (P[k].astype(cdt) for k in ("H0", "Sop", "Gop", "C"))
        D1, D2 = P["D1"].astype(cdt), P["D2"].astype(cdt)
        mi, mj, Ui, Vi, alj = P["mi"], P["mj"], P["Ui"], P["Vi"], P["al"]
        Enear, Xn, Gq = P["Enear"].astype(cdt), P["Xn"].astype(cdt), P["Gq"].astype(cdt)
        Dfar, scale, npd = P["Dfar"], P["scale"], P["npd"]

        def pw(z):
            return jnp.where(npow >= 0, z ** jnp.abs(npow), jnp.conj(z) ** jnp.abs(npow))

        def h2c(A, Ad):
            Hm = H0 + jnp.einsum("k,kij->ij", A, Sop)
            Hm = Hm + jnp.conj(jnp.einsum("k,kij->ij", A, Sop)).T
            Hm = Hm + jnp.einsum("k,l,klij->ij", jnp.conj(A), A, Gop)
            p = jnp.real(A[0] * jnp.conj(A[0]))
            q = jnp.real(A[1] * jnp.conj(A[1]))
            if balanced:
                p = q = 0.5 * (p + q)
                w = (p**mi).astype(cdt)
            else:
                w = (p**mi * q**mj).astype(cdt)
            Lm = jnp.where(alj, pw(A[0])[Ui] * pw(A[1])[Vi], 0.0)
            Hm = Hm + Lm * jnp.einsum("n,nij->ij", w, C)
            Hm = Hm + jnp.einsum("k,m,kmij->ij", Ad, jnp.conj(A), D1)
            Hm = Hm + jnp.einsum("k,m,kmij->ij", jnp.conj(Ad), A, D2)
            return Hm

        def heff(A, Ad, e):
            sc = scale[e].astype(cdt)
            blocks = jax.vmap(h2c)(sc[:, None] * A[None], sc[:, None] * Ad[None])
            b = blocks.reshape(S, 2, c, 2, c)
            Hm = jnp.einsum("vabxy,vw->abvxyw", b, eyeS).reshape(d, d)
            Hm = Hm + jnp.diag(Enear)
            lin = Dfar[e].astype(cdt) * jnp.einsum("j,jab->ab", A, Xn)
            Hm = Hm + lin + jnp.conj(lin).T
            Hm = Hm + jnp.einsum("k,l,klij->ij", jnp.conj(A), A, Gq[e])
            return 0.5 * (Hm + jnp.conj(Hm).T)

        tmid = xs * T
        dt = (T / n_slots).astype(
            jnp.float32
        )  # as a weak Python float in jax_loss: keeps complex64
        tb = tmid.reshape(nb, chunk)

        def heff_rot(u, v, t, e):
            Hm = heff(u, v, e)
            if is_cs:
                ph = jnp.exp(1j * delta * npd * t).astype(cdt)
                Hm = (
                    ph[:, None]
                    * (Hm - delta.astype(jnp.float32) * jnp.diag(npd).astype(cdt))
                    * jnp.conj(ph)[None, :]
                )
            return Hm

        def U_of(A, Ad, e):
            Ab, Adb = A.reshape(nb, chunk, 2), Ad.reshape(nb, chunk, 2)

            @jax.checkpoint
            def blk(xx):
                a, ad, tt = xx
                Hs = jax.vmap(lambda u, v, t: heff_rot(u, v, t, e))(a, ad, tt)
                E = expm_taylor((-1j * dt / 2.0**6) * Hs, 6, 12)
                return prod_tree(E[None])[0]

            Ub = jax.lax.map(blk, (Ab, Adb, tb))
            U = prod_tree(Ub[None])[0]
            if is_cs:
                U = jnp.exp(-1j * delta * npd * T).astype(cdt)[:, None] * U
            return U

        base = EF.amp_fn(g, delta)
        A, Ad = base(coef, Bw, dBw, T, tmid)
        A, Ad = jax.jvp(lambda q: umm._limit(s * q, H), (A,), (Ad,))
        A, Ad = A.astype(cdt), Ad.astype(cdt)
        tgt = P["tgt"].astype(cdt)
        Us = {fe: U_of(A, Ad, fe).reshape(2, c, S, 2, c, S) for fe in fes}
        Fs = []
        for fe, v in envs:
            blk_ = Us[fe][:, :, v, :, :K, v].reshape(2 * c, 2 * K)
            Fs.append(jnp.abs(jnp.sum(jnp.conj(tgt) * blk_)) / (2 * K))
        return 1.0 - jnp.mean(jnp.stack(Fs))

    return jax.jit(jax.value_and_grad(loss)), jax.jit(loss)


def calP(Anp, model, x, T, s, dev_arrays=None):
    """Device dict P for one calibration. dev_arrays: reuse model arrays already on the device."""
    import jax
    import jax.numpy as jnp

    if dev_arrays is None:
        dev_arrays = {k: jnp.asarray(v) for k, v in Anp.items()}
    P = dict(dev_arrays)
    P["tgt"] = jnp.asarray(model.target_cols(x, T))
    P["T"] = jnp.asarray(float(T), jnp.float64)
    P["delta"] = jnp.asarray(float(model.tr.delta), jnp.float64)
    P["s"] = jnp.asarray(float(s), jnp.float64)
    jax.block_until_ready(P)
    return P, dev_arrays


# ----------------------------------------------------------------------------- task
class Cal:
    """The method's current model state (one per (stream, method) task)."""

    def __init__(self, gate, x):
        self.gate, self.x = gate, x
        self.trap_key = None
        self.model = self.A = self.sig = self.dev = None
        self.fns = {}

    def ensure(self, trap, T, s):
        """Bring model + P to the calibration (trap, T, s). Returns (P, info)."""
        from qctrl.compiler.effmodel import _RF_CACHE

        info = dict(rebuild=False, rejit=False)
        key = json.dumps(trap, sort_keys=True)
        if key != self.trap_key:
            _RF_CACHE.clear()
            self.model = L.eff_model(trap, self.gate, self.x)
            self.A, sig = model_arrays(self.model)
            self.dev = None
            self.trap_key = key
            info["rebuild"] = True
            if sig != self.sig:
                if self.sig is not None:
                    info["rejit"] = True
                self.sig = sig
                if sig not in self.fns:
                    self.fns[sig] = make_ploss(sig, self.gate)
        P, self.dev = calP(self.A, self.model, self.x, T, s, self.dev)
        return P, info

    @property
    def vg(self):
        return self.fns[self.sig][0]


def rec_path(sid, method, k):
    return DATA / "run" / method / f"{sid}@{k}.json"


def run_task(sid, method, tag):
    import jax
    import jax.numpy as jnp
    import optax

    st = streams()[sid]
    gate, x = st["gate"], st["x"]
    g = GOF[gate]
    tgt = TGT[gate]
    reqs = st["reqs"]
    todo = [i for i, r in enumerate(reqs) if not rec_path(sid, method, r["k"]).exists()]
    if not todo:
        return
    prog = DATA / "progress" / f"{tag}.txt"
    prog.parent.mkdir(parents=True, exist_ok=True)
    rec_path(sid, method, "x").parent.mkdir(parents=True, exist_ok=True)
    hw = spd.hw_name("gpu" if jax.devices()[0].platform == "gpu" else "cpu")

    # ---- one-time setup (NOT timed): model at the calibration before the first request to do,
    #      jit of value_and_grad for that shape, net load + forward jit
    i0 = todo[0]
    prev_cal = st["base"] if i0 == 0 else reqs[i0 - 1]
    cal = Cal(gate, x)
    ts0 = time.perf_counter()
    P, _ = cal.ensure(prev_cal["trap"], prev_cal["T"], prev_cal["s_om"])
    c_start = json.loads(STARTS.read_text())[sid]["coef"]
    lv, gr = cal.vg(jnp.asarray(c_start, jnp.float32), P)
    float(lv)
    if method == "net":
        call = spd.net_fn()
        tr0 = TR.Trap.from_dict(prev_cal["trap"])
        call(dict(x=x, Tf=prev_cal["Tf"], s_om=prev_cal["s_om"]), tr0, g)
    setup_s = time.perf_counter() - ts0
    # previous pulse of this method
    if i0 == 0:
        prev = np.asarray(c_start, float)
    else:
        prev = np.asarray(
            json.loads(rec_path(sid, method, reqs[i0 - 1]["k"]).read_text())["coef"], float
        )

    for i in todo:
        r = reqs[i]
        T, s = r["T"], r["s_om"]
        tr = TR.Trap.from_dict(r["trap"])
        out = rec_path(sid, method, r["k"])
        log = []
        res = dict(sid=sid, gate=gate, N=st["N"], x=x, method=method, k=r["k"], i=i, T=T, Tf=r["Tf"],
                   T_ratio=r["T_ratio"], s_om=s, target=tgt, cap=CAP, hw=hw, host=os.uname().nodename,
                   tag=tag, setup_s=setup_s, ckpt=spd.CKPT if method == "net" else None)  # fmt: skip
        state = dict(best=np.inf, bestc=None, passed=False, steps=0)

        def offer(cf, lval, t_gen, t_ver, step, state=state, log=log, res=res):
            state["steps"] = step
            if lval < state["best"]:
                state["best"], state["bestc"] = lval, np.asarray(cf, float)
            if not log or t_ver >= log[-1][0] * 1.05:
                log.append((round(t_ver, 4), round(1 - state["best"], 7)))
            if 1 - lval >= tgt:
                state["passed"] = True
                res.update(t_gen=t_gen, t_ver=t_ver, step=step, F_eff32=1 - lval, coef=np.round(np.asarray(cf, float), 7).tolist())  # fmt: skip
                return True
            return False

        t0 = time.perf_counter()

        def now(t0=t0):
            return time.perf_counter() - t0

        if method == "net":
            c_raw, tp, tf = call(dict(x=x, Tf=r["Tf"], s_om=s), tr, g)
            t_gen0 = now()
            res.update(
                net_prep=tp,
                net_fwd=tf,
                t_raw=t_gen0,
                coef_raw=np.round(np.asarray(c_raw, float), 7).tolist(),
            )
            start = c_raw
        P, info = cal.ensure(r["trap"], T, s)
        res.update(t_model=now() - (t_gen0 if method == "net" else 0.0), **info)
        if method == "warm":
            start, t_gen0 = prev, 0.0

        if method in ("net", "warm"):
            lr = 0.01
            opt = optax.adam(lr)
            pp = jnp.asarray(start, jnp.float32)
            ost = opt.init(pp)
            best, bestp, bestg = np.inf, pp, None
            t_gen, step = t_gen0, 0
            while True:
                lv, gr = cal.vg(pp, P)
                lv = float(lv)
                if offer(pp, lv, t_gen, now(), step):
                    break
                if step == 0:
                    res["F_eff32_step0"] = 1 - lv
                if now() >= CAP:
                    break
                if lv < best:
                    best, bestp, bestg = lv, pp, gr
                elif lr > 1e-4:
                    lr = max(lr / 3.0, 1e-4)
                    opt = optax.adam(lr)
                    ost = opt.init(bestp)
                    pp, gr = bestp, bestg
                up, ost = opt.update(gr, ost, pp)
                pp = (pp + up).block_until_ready()
                t_gen = now()
                step += 1
        else:  # rand
            base_seed = int(spd.point(sid)["seed"]) + 31337 + 100000 * (i + 1)
            k, n = 0, 0
            stop = False
            starts = []
            while not stop:
                peak = RAND_PEAKS[k % len(RAND_PEAKS)]
                c0 = EF.rand_coef(np.random.default_rng(base_seed + 1000 * k), g, peak, T, tr.delta)
                opt = optax.adam(optax.cosine_decay_schedule(0.03, GSTEPS))
                pp = jax.device_put(jnp.asarray(c0, jnp.float32)).block_until_ready()
                t_gen = now()
                ost = opt.init(pp)
                for j in range(GSTEPS + 1):
                    lv, gr = cal.vg(pp, P)
                    lv = float(lv)
                    if offer(pp, lv, t_gen, now(), n) or now() >= CAP:
                        stop = True
                        break
                    if j == GSTEPS:
                        break
                    up, ost = opt.update(gr, ost, pp)
                    pp = (pp + up).block_until_ready()
                    t_gen = now()
                    n += 1
                starts.append(dict(k=k, peak=peak, steps=j))
                k += 1
            res["starts"] = starts
        res.update(passed=state["passed"], t_end=now(), F_eff32_best=1 - state["best"], log=log,
                   n_steps=state["steps"])  # fmt: skip
        if not state["passed"]:
            res.update(coef=np.round(state["bestc"], 7).tolist(), t_gen=None, t_ver=None)
        prev = np.asarray(res["coef"], float)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(out)
        prog.write_text(f"{sid} {method} {r['k']} passed {res['passed']} t_ver {res['t_ver']} F {res['F_eff32_best']:.6f} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")  # fmt: skip


COST = {"CR": 1.0, "CD": 0.6, "CS": 2.0, "CDB": 4.0}


def worker(methods, tag, gates):
    S = streams()
    tasks = [(sid, m) for sid in sorted(S, key=lambda q: (-COST[S[q]["gate"]] * S[q]["N"], q))
             for m in methods if S[sid]["gate"] in gates]  # fmt: skip
    for sid, m in tasks:
        if all(rec_path(sid, m, r["k"]).exists() for r in S[sid]["reqs"]):
            continue
        if not spd.claim("spr", f"{m}/{sid}", tag):
            continue
        print(time.strftime("%H:%M:%S"), tag, m, sid, flush=True)
        try:
            run_task(sid, m, tag)
        except Exception:
            traceback.print_exc()


# ----------------------------------------------------------------------------- judge
def judge_req(sid, k, tag):
    import jax  # noqa: F401

    out = DATA / "judge" / f"{sid}@{k}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    st = streams()[sid]
    r = next(q for q in st["reqs"] if q["k"] == k)
    gate, x, T, s = st["gate"], st["x"], r["T"], r["s_om"]
    tr = TR.Trap.from_dict(r["trap"])
    pulses, labels = {}, {}
    for m in METHODS:
        f = rec_path(sid, m, k)
        if not f.exists():
            return
        q = json.loads(f.read_text())
        cands = [(f"{m}/final", q["coef"])] + ([("net/raw", q["coef_raw"])] if m == "net" else [])
        for lab, cf in cands:
            ck = spd.ckey(cf)
            pulses.setdefault(ck, np.asarray(cf, float))
            labels.setdefault(ck, []).append(lab)
    t0 = time.perf_counter()
    S = spd.full_build(gate, tr, T, x)
    ks = list(pulses)
    o = spd.full_prop(S, gate, [pulses[q] for q in ks], T, tr, s)
    res = {}
    for q, sc in zip(ks, L.full_scores(S, o, gate, x), strict=True):
        res[q] = dict(
            F_full=sc["F"], F_full_gs=sc["F_gs"], peak=spd.peak_of(gate, pulses[q], T, tr, s)
        )
    out.write_text(
        json.dumps(dict(sid=sid, k=k, res=res, labels=labels, t_judge=time.perf_counter() - t0))
    )
    (DATA / "progress" / f"judge_{tag}.txt").write_text(
        f"{sid}@{k} {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    )


def worker_judge(tag, gates):
    S = streams()
    while True:
        left = 0
        for sid in sorted(S, key=lambda q: (-COST[S[q]["gate"]] * S[q]["N"], q)):
            if S[sid]["gate"] not in gates:
                continue
            for r in S[sid]["reqs"]:
                if (DATA / "judge" / f"{sid}@{r['k']}.json").exists():
                    continue
                left += 1
                if not all(rec_path(sid, m, r["k"]).exists() for m in METHODS):
                    continue
                if not spd.claim("sprj", f"{sid}@{r['k']}", tag):
                    continue
                try:
                    judge_req(sid, r["k"], tag)
                except Exception:
                    traceback.print_exc()
        if left == 0 or os.environ.get("SPR_JUDGE_ONCE"):
            return
        time.sleep(300)


# ----------------------------------------------------------------------------- check
def check_ploss(sid="s04_CD"):
    import jax.numpy as jnp

    from qctrl.compiler.effmodel import _RF_CACHE, jax_loss

    st = streams()[sid]
    c0 = jnp.asarray(json.loads(STARTS.read_text())[sid]["coef"], jnp.float32)
    for cal_ in [st["base"]] + st["reqs"]:
        _RF_CACHE.clear()
        m = L.eff_model(cal_["trap"], st["gate"], st["x"])
        tr = TR.Trap.from_dict(cal_["trap"])
        vg0, _ = jax_loss(
            m, cal_["T"], st["x"], spd.amp_s(st["gate"], tr.delta, cal_["s_om"]), L.NS, "complex64"
        )
        A, sig = model_arrays(m)
        vg1, _ = make_ploss(sig, st["gate"])
        P, _ = calP(A, m, st["x"], cal_["T"], cal_["s_om"])
        a, ga = vg0(c0)
        b, gb = vg1(c0, P)
        print(
            sid,
            cal_.get("k", "base"),
            float(a),
            float(b),
            float(jnp.abs(ga - gb).max()),
            hash(sig),
            b.dtype,
            flush=True,
        )
        if os.environ.get("SPR_CHECK_FIRST"):
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--check-ploss", nargs="?", const="s04_CD")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--methods", default="net,warm,rand")
    ap.add_argument("--gates", default="CR,CD,CS,CDB")
    ap.add_argument("--tag", default="x")
    ap.add_argument("--one", nargs=2, metavar=("SID", "METHOD"))
    a = ap.parse_args()
    import jax

    jax.config.update("jax_enable_x64", True)
    spd.DATA = DATA  # claim files live under SPR_DATA
    if a.make:
        make()
    elif a.check_ploss:
        check_ploss(a.check_ploss)
    elif a.one:
        run_task(a.one[0], a.one[1], a.tag)
    elif a.run:
        worker(a.methods.split(","), a.tag, a.gates.split(","))
    elif a.judge:
        worker_judge(a.tag, a.gates.split(","))
