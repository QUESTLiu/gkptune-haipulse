# ruff: noqa: E501
"""Final speed study: unified net (+ refine) vs GRAPE, all four gates, F vs wall time.

Closed, told hw (told = true: eta, delta in the trap, Omega as s_om = Omega / Omega_0, a REAL net input,
never used to divide the pulse). Every optimisation runs in the compiler's effective N x M model
(qctrl.compiler.effmodel, complex64), same 24-B-spline basis and per-tone cap for every method. The
physical drive is s_om x command, then the per-tone limit |A_k| <= 0.85 (= 1.7 rad/us), for every
method (net, refine, GRAPE) and in the judge. Judge: the FULL multi-ion model (m12lib: carrier, all
sidebands, exact exp(i eta x), every mode; CR lab Stark compensation from the actual tones + software Z).

Points (points.json, seed SEED, NEW traps never used anywhere): 12 axial traps N 2/3/4 (4 each), one
point per gate per trap, inside the uni_v5 trained box:
  CR  theta U[0.1, 0.5], T log-U[0.7, 2] x 300 us
  CD  x log-U[0.05, 0.5]; CDB (big CD) x U[0.5, 1.3]; CS r U[0.01, 0.5]:
      T log-U[max(0.85 T_best(x, s_om), 10 us), 2 x native]  (CD 100 us, CS 1300 us native)
  s_om U[0.85, 1.15] for every point.
Scenario (i) 'first pulse on a new trap' (arms per point and device):
  net    uni net forward (jit compile excluded: once per process) -> raw pulse; eff build -> the
         compiler refine rule (Adam lr 0.01, a rising step undone + lr / 3 down to 1e-4, best iterate)
  grape  eff build -> random smooth starts (tone peaks 1.0, 1.4, 0.7, 1.2, 0.85, 1.6 cycled), Adam
         lr 0.03 cosine, 1500 steps per start, one start after the other (= meeting-12 / cr_anytime GRAPE)
Scenario (ii) 'recalibration after drift' (rc points: 3 traps (N 2, 3, 4) x 4 gates x 5 drifts):
  drifts  om (Omega x 1.05), eta (all eta x 1.03), del (delta x 1.01 by a target-mode drift, laser
          fixed), T (T x 1.25), small (Omega x
          1.01, eta x 1.005, delta x 1.002); direction flipped if it would leave the trained box
  rc_net  as 'net' at the new calibration
  rc_warm GRAPE warm-started from the OLD pulse (best pulse found at the old calibration in scenario
          (i), GPU, any arm), same optimiser as the refine rule (only the start differs)
  'do nothing' = the old pulse at the new calibration (judge only)
Every time includes the eff-model build and the loss jit (first evaluation). Time to a target = first
time the method's own complex64 eff F reaches it (the method knows it then); the crossing pulse is
judged in the full model.

Resumable: per-run state file (saved every SAVE_S s; clock paused during the rebuild after a restart),
done = json exists; progress files in $SPD_DATA/progress/.

    python analysis/speed_final/spd.py --make-points
    python analysis/speed_final/spd.py --run --device gpu --arms grape --tag g0
    python analysis/speed_final/spd.py --judge --tag j0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault("M12_CKPT", str(ROOT / "checkpoints/fno/uni_v5/best.pkl"))
for _p in (ROOT / "analysis/figures_meeting12/unified", ROOT / "analysis/certify/cr_mm_v1"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import m12lib as L  # noqa: E402

EF, umm, TR = L.EF, L.umm, L.umm.TR
CKPT = os.environ.get("SPD_CKPT", os.environ["M12_CKPT"])
DATA = Path(os.environ.get("SPD_DATA", DATA_DIR / "speed_final"))
POINTS = HERE / "points.json"
SEED = 20261204
H = EF.H  # 0.85 per tone = 1.7 rad/us
GATES = ("CR", "CD", "CS", "CDB")
GOF = L.GATE_OF
NAT = umm.T_NATIVE
TARGETS = (0.99, 0.995, 0.999, 0.9995)
STOP_F = 0.9998  # early stop (eff complex64; ~1e-4 noise): nothing more to learn about the targets
SAVE_S = 60.0
GSTEPS = 1500
RAND_PEAKS = (1.0, 1.4, 0.7, 1.2, 0.85, 1.6)
CAPS = {
    ("gpu", "net"): 600.0,
    ("gpu", "grape"): 1200.0,
    ("cpu", "net"): 1800.0,
    ("cpu", "grape"): 7200.0,
    ("gpu", "rc_net"): 300.0,
    ("gpu", "rc_warm"): 300.0,
    ("cpu", "rc_net"): 1800.0,
    ("cpu", "rc_warm"): 1800.0,
}
CPS = {
    "gpu": (1, 3, 10, 30, 60, 180, 300, 600, 1200),
    "cpu": (1, 3, 10, 30, 60, 180, 600, 1800, 3600, 7200),
}
SNAP_STEPS = (0, 5, 20, 100)
if os.environ.get("SPD_CAP"):  # smoke tests only
    _c = float(os.environ["SPD_CAP"])
    CAPS = {k: min(v, _c) for k, v in CAPS.items()}
    CPS = {k: tuple(t for t in v if t < _c) + (_c,) for k, v in CPS.items()}
    GSTEPS = int(os.environ.get("SPD_GSTEPS", GSTEPS))
DRIFTS = {
    "om": dict(om=1.05),
    "eta": dict(eta=1.03),
    "del": dict(dl=1.01),
    "T": dict(T=1.25),
    "small": dict(om=1.01, eta=1.005, dl=1.002),
}
OM_RANGE, ETA_RANGE, DEL_RANGE = (0.85, 1.15), (0.85, 1.15), (0.95, 1.05)


# ----------------------------------------------------------------------------- points
def _tb(gate, x, tr, s_om):
    """T_best / native (band gates): shortest T at which the multi-mode linear-solve pulse fits under
    the cap (umm.Band, as in training), divided by min(1, s_om)."""
    return float(umm.Band(0.85, 1.15, floor_us=10.0).tbest(GOF[gate], [x], [tr], [s_om])[0])


def t_lo(gate, x, tr, s_om):
    if gate == "CR":
        return 0.70
    return max(0.85 * _tb(gate, x, tr, s_om), 10.0 / NAT[GOF[gate]])


def make_points():
    import gen_points as GP

    rng = np.random.default_rng(SEED)
    pts, rc = [], []
    k = 0
    for N in (2, 3, 4):
        for j in range(4):
            tr = GP.draw_trap(
                rng,
                N,
                float(rng.uniform(0.85, 1.15)),
                float(rng.uniform(0.95, 1.05)),
                kinds=("axial",),
            )
            tid = f"s{k:02d}"
            k += 1
            for g in GATES:
                if g == "CR":
                    x = float(rng.uniform(0.1, 0.5))
                elif g == "CD":
                    x = float(np.exp(rng.uniform(np.log(0.05), np.log(0.5))))
                elif g == "CDB":
                    x = float(rng.uniform(0.5, 1.3))
                else:
                    x = float(rng.uniform(0.01, 0.5))
                s_om = float(rng.uniform(*OM_RANGE))
                lo = t_lo(g, x, tr, s_om)
                Tf = float(np.exp(rng.uniform(np.log(lo), np.log(2.0))))
                pts.append(dict(id=f"{tid}_{g}", tid=tid, gate=g, N=N, trap=tr.to_dict(), x=x, Tf=Tf,
                                T=NAT[GOF[g]] * Tf, s_om=s_om, Tf_lo=lo, seed=SEED + 100 * k + GATES.index(g)))  # fmt: skip
            if j == 0:  # rc base traps: the first of each N
                for g in GATES:
                    b = pts[-4 + GATES.index(g)]
                    for dk, dd in DRIFTS.items():
                        rc.append(_drift(b, dk, dd))
    POINTS.write_text(json.dumps(dict(note=f"speed_final points, seed {SEED}, closed, told hw (s_om told)",
                                      points=pts, rc=rc), indent=0))  # fmt: skip
    return pts, rc


def _drift(b, dk, dd):
    q = json.loads(json.dumps(b))
    q.update(id=f"{b['id']}@{dk}", base=b["id"], drift=dk)
    tr = q["trap"]
    if "om" in dd:
        f = dd["om"] if b["s_om"] * dd["om"] <= OM_RANGE[1] else 2 - dd["om"]
        q["s_om"] = b["s_om"] * f
    if "eta" in dd:
        e0 = TR.Trap.from_dict(tr).eta_p / TR.ETA0
        f = dd["eta"] if e0 * dd["eta"] <= ETA_RANGE[1] else 2 - dd["eta"]
        tr["eta"] = (np.asarray(tr["eta"]) * f).tolist()
    if "dl" in dd:  # the target mode drifts (laser fixed): nu_p and delta move by the same amount
        d0 = tr["delta"] / TR.DELTA0
        f = dd["dl"] if d0 * dd["dl"] <= DEL_RANGE[1] else 2 - dd["dl"]
        tr["nus"] = list(tr["nus"])
        tr["nus"][tr["p"]] = tr["nus"][tr["p"]] + (f - 1) * tr["delta"]
        tr["delta"] = tr["delta"] * f
    q["Tf_lo"] = t_lo(b["gate"], b["x"], TR.Trap.from_dict(tr), q["s_om"])
    if "T" in dd:
        f = dd["T"] if b["Tf"] * dd["T"] <= 2.0 else 1 / dd["T"]
        q["Tf"] = b["Tf"] * f
    if (
        q["Tf"] < q["Tf_lo"]
    ):  # the drift made the old T unreachable under the cap: keep T at the edge
        q["Tf"] = q["Tf_lo"]
    q["T"] = NAT[GOF[b["gate"]]] * q["Tf"]
    return q


_PTS = None


def all_points():
    global _PTS
    if _PTS is None:
        d = json.loads(POINTS.read_text())
        _PTS = {p["id"]: p for p in d["points"] + d["rc"]}
    return _PTS


def point(pid):
    return all_points()[pid]


# ----------------------------------------------------------------------------- physics helpers
def amp_s(gate, delta, s):
    """The net's cap map (EF.amp_fn) followed by the physical drive s x command and the per-tone limit."""
    import jax

    base = EF.amp_fn(GOF[gate], delta)
    if s == 1.0:
        return base

    def fn(coef, Bw, dBw, T, t):
        A, Ad = base(coef, Bw, dBw, T, t)
        return jax.jvp(lambda q: umm._limit(s * q, H), (A,), (Ad,))

    return fn


def afun_s(gate, coef, T, delta, s):
    f = EF.afun_full(GOF[gate], coef, T, delta)

    def g(t):
        A = s * np.asarray(f(t))
        r = np.abs(A)
        return np.where(r > H, A * H / np.maximum(r, 1e-300), A)

    return g


def full_build(gate, tr, T, x):
    import cd_lin_mm
    import fullmm_close

    g = GOF[gate]
    c, K = EF.cutoff(g, x)
    cs = [(4 if abs(dd) < TR.TWO_PI * 0.3 else 3) for dd in tr.det_s()]
    if g == "CR":
        return fullmm_close.FullMMClose(tr, T, c_p=c, cs=cs, K=K, h=0.01)
    return cd_lin_mm.full_sim(tr, T, c, cs, K, 0.01, g)


def full_prop(S, gate, coefs, T, tr, s):
    import jax.numpy as jnp

    fs, PT = [], []
    for cf in coefs:
        f, pt = S.fB(afun_s(gate, cf, T, tr.delta, s))
        fs.append(np.asarray(f))
        PT.append(pt)
    out = np.array(S._prop(jnp.asarray(np.stack(fs))))
    sz = np.array([1.0, -1.0])
    for i, pt in enumerate(PT):
        out[i] *= np.exp(-0.5j * pt * sz)[:, None, None, None]
    return out


def peak_of(gate, cf, T, tr, s):
    A = afun_s(gate, cf, T, tr.delta, s)(np.linspace(0, T, 2001))
    return float(2 * np.abs(A).max())


def smooth_of(gate, cf, T, tr, s, n=200):
    """Physical drive on n slot midpoints: fraction of slots with a tone at the limit (clipped),
    mean slot-to-slot jump / peak (CS: in the frame rotating with the tone phase e^{-2i delta t})."""
    t = (np.arange(n) + 0.5) / n * T
    A = afun_s(gate, cf, T, tr.delta, s)(t)
    if GOF[gate] == "CS":
        A = A * np.exp(2j * tr.delta * t)[:, None] ** np.array([1, -1])[None, :]
    pk = np.abs(A).max()
    at = float(np.mean(np.any(np.abs(A) >= 0.999 * H, axis=1)))
    jump = float(np.mean(np.abs(np.diff(A, axis=0)).max(axis=1)) / max(pk, 1e-12))
    return at, jump


# ----------------------------------------------------------------------------- clock + tracker
class Clock:
    def __init__(self, el0=0.0):
        self.el0, self.t0 = el0, time.perf_counter()

    def now(self):
        return self.el0 + time.perf_counter() - self.t0


class Tracker:
    """Best-so-far pulse, checkpoint pulses, target crossings, log-spaced (t, F) log."""

    def __init__(self, cps, cap, st=None):
        self.cps, self.cap = list(cps), cap
        st = st or {}
        self.bestF = st.get("bestF", -np.inf)
        self.best = st.get("best")
        self.best_t = st.get("best_t")
        self.cpr = st.get("cpr", {})
        self.cross_ = st.get("cross", {})
        self.log = st.get("log", [])
        self.next_log = st.get("next_log", 0.0)
        self.n_eval = st.get("n_eval", 0)

    def state(self):
        return dict(bestF=self.bestF, best=self.best, best_t=self.best_t, cpr=self.cpr, cross=self.cross_,
                    log=self.log, next_log=self.next_log, n_eval=self.n_eval)  # fmt: skip

    def cross(self, t):
        for cp in self.cps:
            if cp not in self.cpr and cp <= t:
                self.cpr[cp] = dict(coef=None if self.best is None else self.best.copy(),
                                    F_eff32=None if not np.isfinite(self.bestF) else float(self.bestF),
                                    t_found=self.best_t)  # fmt: skip

    def set_pulse(self, coef, t):
        self.cross(t)
        self.best, self.best_t = np.asarray(coef, float).copy(), t

    def offer(self, coef, F, t, step=None):
        self.cross(t)
        self.n_eval += 1
        if self.bestF < F:
            self.bestF, self.best, self.best_t = float(F), np.asarray(coef, float).copy(), t
            for tg in TARGETS:
                if self.bestF >= tg and str(tg) not in self.cross_:
                    self.cross_[str(tg)] = dict(t=t, n_eval=self.n_eval, step=step, F_eff32=self.bestF,
                                                coef=self.best.copy())  # fmt: skip
        if t >= self.next_log:
            self.log.append((round(t, 4), round(self.bestF, 7)))
            self.next_log = max(t * 1.03, t + 1e-3)

    def finish(self, t):
        self.cross(max(t, self.cap))
        self.log.append((round(t, 4), round(self.bestF, 7)))


def tree_np(x):
    import jax

    return jax.tree_util.tree_map(np.asarray, x)


def tree_j(x):
    import jax
    import jax.numpy as jnp

    return jax.tree_util.tree_map(jnp.asarray, x)


def hw_name(device):
    if device == "cpu":
        return (
            Path("/proc/cpuinfo")
            .read_text()
            .split("model name")[1]
            .split("\n")[0]
            .split(":", 1)[1]
            .strip()
        )
    import jax

    return str(jax.devices()[0].device_kind)


def old_pulse(base_id):
    """Best eff32 pulse at the old calibration from the scenario-(i) GPU runs (any arm)."""
    best = (-np.inf, None, None)
    for arm in ("net", "grape"):
        f = DATA / "run_gpu" / f"{arm}/{base_id}.json"
        r = json.loads(f.read_text())
        if r["F_eff32_best"] > best[0]:
            best = (r["F_eff32_best"], np.asarray(r["best_coef"], float), arm)
    return best


def net_fn():
    """Load + jit the net once per process (excluded from the clock, like loading the model)."""
    import jax.numpy as jnp

    if CKPT not in EF._NETS:
        p0 = all_points()[next(iter(all_points()))]
        tr = TR.Trap.from_dict(p0["trap"])
        P = umm.P_of([p0["x"]], [p0["Tf"]], [tr], [p0["s_om"]])[0]
        t0 = time.perf_counter()
        EF.net(CKPT)(P, tr, GOF[p0["gate"]])
        net_fn.load_s = time.perf_counter() - t0
    params, cfg, fnet = EF._NETS[CKPT]

    def call(p_, tr, g):
        umm.set_t_feat(cfg.get("t_feat"))
        pg = umm.gate_params(params, g)
        P = umm.P_of([p_["x"]], [p_["Tf"]], [tr], [p_["s_om"]])
        t0 = time.perf_counter()
        xin = jnp.asarray(umm.features(P, [tr], cfg["N"], g))
        t1 = time.perf_counter()
        c = np.asarray(fnet(pg, xin))[0]
        t2 = time.perf_counter()
        return c, t1 - t0, t2 - t1

    return call


# ----------------------------------------------------------------------------- one run
def run_one(arm, pid, device, tag):
    import jax.numpy as jnp
    import optax

    from qctrl.compiler.effmodel import _RF_CACHE, jax_loss

    cap, cps = CAPS[(device, arm)], CPS[device]
    out = DATA / f"run_{device}" / f"{arm}/{pid}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    stp = out.with_suffix(".state.pkl")
    prog = DATA / "progress" / f"{device}_{tag}.txt"
    prog.parent.mkdir(parents=True, exist_ok=True)
    S = pickle.loads(stp.read_bytes()) if stp.exists() else {}
    p_ = point(pid)
    gate, g = p_["gate"], GOF[p_["gate"]]
    tr = TR.Trap.from_dict(p_["trap"])
    x, T, s = p_["x"], p_["T"], p_["s_om"]
    rec = dict(arm=arm, id=pid, gate=gate, N=p_["N"], x=x, Tf=p_["Tf"], T=T, s_om=s, device=device,
               hw=hw_name(device), host=os.uname().nodename, tag=tag, cap=cap, cps=list(cps), gsteps=GSTEPS,
               rand_peaks=list(RAND_PEAKS), ckpt=CKPT if arm in ("net", "rc_net") else None)  # fmt: skip
    if arm in ("net", "rc_net"):
        call = net_fn()
        rec["net_load_jit_s"] = getattr(net_fn, "load_s", None)
    resumed = bool(S)
    S.setdefault("n_resume", 0)
    if resumed:
        S["n_resume"] += 1
    clk = Clock(S.get("el", 0.0))
    trk = Tracker(cps, cap, S.get("trk"))
    rec_t = S.setdefault("t", {})
    snaps = S.setdefault("snaps", {})

    def save(force=False):
        if not force and time.perf_counter() - S.get("_last_save", 0) < SAVE_S:
            return
        S["el"] = clk.now()
        S["trk"] = trk.state()
        S["_last_save"] = time.perf_counter()
        tmp = stp.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(S))
        tmp.replace(stp)
        prog.write_text(f"{arm}/{pid} {device} t {clk.now():.0f}/{cap:.0f}s F_eff32 {trk.bestF:.6f} evals {trk.n_eval} "
                        f"phase {S.get('phase')} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")  # fmt: skip

    # --- start pulse (inside the clock)
    if arm in ("net", "rc_net") and "start" not in S:
        coef, tp, tf = call(p_, tr, g)
        S["start"] = coef
        rec_t.update(net_prep=tp, net_fwd=tf)
        trk.set_pulse(coef, clk.now())
        rec_t["raw_ready"] = clk.now()
    if arm == "rc_warm" and "start" not in S:
        Fold, cf, src = old_pulse(p_["base"])
        S["start"] = cf
        rec.update(old_F_eff32=Fold, old_src=src)
        trk.set_pulse(cf, clk.now())

    # --- eff model build + loss (charged the first time; paused after a restart)
    tb0 = time.perf_counter()
    _RF_CACHE.clear()
    m = L.eff_model(p_["trap"], gate, x)
    vg, _ = jax_loss(m, T, x, amp_s(gate, tr.delta, s), L.NS, "complex64")
    if resumed:
        clk = Clock(S["el"])
    else:
        rec_t["build"] = time.perf_counter() - tb0
    S.setdefault("phase", "start")

    def stop():
        return clk.now() >= cap or trk.bestF >= STOP_F

    def refine_loop(c0):
        R = S.get("ref") or dict(lr=0.01, p=np.asarray(c0, np.float32), ost=None, best=np.inf,
                                 bestp=np.asarray(c0, np.float32), bestg=None, i=0)  # fmt: skip
        lr = R["lr"]
        opt = optax.adam(lr)
        pp = jnp.asarray(R["p"])
        ost = opt.init(pp) if R["ost"] is None else tree_j(R["ost"])
        best, bestp = R["best"], jnp.asarray(R["bestp"])
        bestg = None if R["bestg"] is None else jnp.asarray(R["bestg"])
        i = R["i"]
        first = True
        while True:
            if not first and stop():
                break
            first = False
            lv, gr = vg(pp)
            lv = float(lv)
            t = clk.now()
            if i == 0 and "first_eval" not in rec_t:
                rec_t["first_eval"] = t
                rec["F_eff32_start"] = 1 - lv
            trk.offer(pp, 1 - lv, t, step=i)
            if lv < best:
                best, bestp, bestg = lv, pp, gr
            elif lr > 1e-4:
                lr = max(lr / 3.0, 1e-4)
                opt = optax.adam(lr)
                ost = opt.init(bestp)
                pp, gr = bestp, bestg
            if i in SNAP_STEPS and str(i) not in snaps:
                snaps[str(i)] = dict(coef=np.asarray(bestp, float), t=t, F_eff32=1 - best)
            up, ost = opt.update(gr, ost, pp)
            pp = pp + up
            i += 1
            S["ref"] = dict(lr=lr, p=np.asarray(pp), ost=tree_np(ost), best=best, bestp=np.asarray(bestp),
                            bestg=None if bestg is None else np.asarray(bestg), i=i)  # fmt: skip
            save()
        S["ref"]["done_steps"] = i

    def grape_loop():
        G = S.setdefault("grape", dict(k=0, cur=None, starts=[]))
        base_seed = int(p_["seed"]) + 31337
        while not stop():
            k = G["k"]
            if G["cur"] is None:
                ts = clk.now()
                peak = RAND_PEAKS[k % len(RAND_PEAKS)]
                c0 = EF.rand_coef(np.random.default_rng(base_seed + 1000 * k), g, peak, T, tr.delta)
                opt = optax.adam(optax.cosine_decay_schedule(0.03, GSTEPS))
                pp = jnp.asarray(c0, jnp.float32)
                G["cur"] = dict(kind=f"random{k}", peak=peak, i=0, p=np.asarray(pp), ost=tree_np(opt.init(pp)),
                                best=-np.inf, t_start=ts, log=[])  # fmt: skip
            C = G["cur"]
            opt = optax.adam(optax.cosine_decay_schedule(0.03, GSTEPS))
            pp, ost, i = jnp.asarray(C["p"]), tree_j(C["ost"]), C["i"]
            while True:
                lv, gr = vg(pp)
                lv = float(lv)
                t = clk.now()
                if "first_eval" not in rec_t:
                    rec_t["first_eval"] = t
                trk.offer(pp, 1 - lv, t, step=(k, i))
                C["best"] = max(C["best"], 1 - lv)
                if i % 50 == 0 or i == GSTEPS:
                    C["log"].append((round(t, 3), i, round(C["best"], 7)))
                if i == GSTEPS or stop():
                    break
                up, ost = opt.update(gr, ost, pp)
                pp = pp + up
                i += 1
                C.update(i=i, p=np.asarray(pp), ost=tree_np(ost))
                save()
            G["starts"].append(dict(kind=C["kind"], peak=C["peak"], t_start=C["t_start"], t_end=clk.now(), steps=i,
                                    complete=i == GSTEPS, F_best=C["best"], log=C["log"]))  # fmt: skip
            G["cur"] = None
            G["k"] += 1
            save(force=True)

    try:
        if arm == "grape":
            S["phase"] = "grape"
            grape_loop()
        else:
            S["phase"] = "refine"
            refine_loop(S["start"])
    finally:
        save(force=True)
    trk.finish(clk.now())
    rec.update(t=rec_t, n_resume=S["n_resume"], t_end=clk.now(), n_eval=trk.n_eval, F_eff32_best=trk.bestF,
               best_coef=np.round(trk.best, 7).tolist(), log=trk.log)  # fmt: skip
    rec["cp"] = {f"{k:g}": dict(coef=None if v["coef"] is None else np.round(v["coef"], 7).tolist(),
                              F_eff32=v["F_eff32"], t_found=v["t_found"]) for k, v in sorted(trk.cpr.items())}  # fmt: skip
    rec["cross"] = {k: dict(v, coef=np.round(v["coef"], 7).tolist()) for k, v in trk.cross_.items()}
    rec["snaps"] = {k: dict(v, coef=np.round(v["coef"], 7).tolist()) for k, v in snaps.items()}
    if "start" in S and arm != "grape":
        rec["start_coef"] = np.round(np.asarray(S["start"], float), 7).tolist()
    if "grape" in S:
        rec["starts"] = S["grape"]["starts"]
    if "ref" in S:
        rec["refine_steps"] = S["ref"]["i"]
        rec["refine_lr_end"] = S["ref"]["lr"]
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(out)
    stp.unlink(missing_ok=True)
    prog.write_text(
        f"{arm}/{pid} {device} DONE F_eff32 {trk.bestF:.6f} {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    )


# ----------------------------------------------------------------------------- pool
def claim(kind, name, me):
    p = DATA / f"claims_{kind}" / (name.replace("/", "__") + ".claim")
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, me.encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            return p.read_text().strip() == me
        except OSError:
            return False


COST = {"CR": 1.0, "CD": 0.6, "CS": 2.0, "CDB": 4.0}


def run_tasks(arms):
    d = json.loads(POINTS.read_text())
    out = []
    if any(a in ("net", "grape") for a in arms):
        ps = sorted(d["points"], key=lambda p: (-COST[p["gate"]] * p["N"], p["id"]))
        out += [(a, p["id"]) for p in ps for a in arms if a in ("net", "grape")]
    if any(a.startswith("rc_") for a in arms):
        ps = sorted(d["rc"], key=lambda p: (-COST[p["gate"]] * p["N"], p["id"]))
        out += [(a, p["id"]) for p in ps for a in arms if a.startswith("rc_")]
    return out


def ready(arm, pid):
    if arm != "rc_warm":
        return True
    b = point(pid)["base"]
    return all((DATA / "run_gpu" / f"{a}/{b}.json").exists() for a in ("net", "grape"))


def worker_run(device, arms, tag, slot):
    me = f"{tag}_{slot}"
    while True:
        waiting = 0
        for arm, pid in run_tasks(arms):
            if (DATA / f"run_{device}" / f"{arm}/{pid}.json").exists():
                continue
            if not ready(arm, pid):
                waiting += 1
                continue
            if not claim(f"run_{device}", f"{arm}/{pid}", me):
                continue
            print(time.strftime("%H:%M:%S"), me, "run", arm, pid, flush=True)
            try:
                run_one(arm, pid, device, me)
            except Exception:
                traceback.print_exc()
        if not waiting:
            return
        time.sleep(120)


# ----------------------------------------------------------------------------- judge
def ckey(c):
    return hashlib.sha1(np.round(np.asarray(c, float), 7).tobytes()).hexdigest()[:16]


JUDGE_CPS = {"gpu": ("1", "10", "60", "300", "1200"), "cpu": ("10", "60", "600", "7200")}


def judge_pulses(pid):
    """Pulses to judge for one point: every snapshot, crossing, final best, selected checkpoints;
    rc: + the old pulse (do nothing). Returns {key: coef}, {key: [labels]}."""
    p_ = point(pid)
    rc = "base" in p_
    arms = ("rc_net", "rc_warm") if rc else ("net", "grape")
    pulses, labels = {}, {}

    def add(c, lab):
        if c is None:
            return
        k = ckey(c)
        pulses.setdefault(k, np.asarray(c, float))
        labels.setdefault(k, []).append(lab)

    for dev in ("gpu", "cpu"):
        for arm in arms:
            f = DATA / f"run_{dev}" / f"{arm}/{pid}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            add(r["best_coef"], f"{dev}/{arm}/final")
            for k, v in r.get("cross", {}).items():
                add(v["coef"], f"{dev}/{arm}/cross{k}")
            if dev == "gpu":
                for k, v in r.get("snaps", {}).items():
                    add(v["coef"], f"{dev}/{arm}/step{k}")
                for k in JUDGE_CPS[dev]:
                    if k in r["cp"]:
                        add(r["cp"][k]["coef"], f"{dev}/{arm}/cp{k}")
            if arm == "rc_warm" and dev == "gpu":
                add(r.get("start_coef"), "old")
    if not rc:  # raw pulses of other checkpoints (uni_v5 best vs last)
        for f in sorted((DATA / "run_raw").glob(f"*/{pid}.json")):
            add(json.loads(f.read_text())["coef"], f"raw_{f.parent.name}")
    return pulses, labels


def raw_eval(tag, ckpt):
    """Raw net pulses of checkpoint ckpt for every main point (no refine); judged with the rest."""
    import jax.numpy as jnp
    import train_eff as TE

    params, cfg = TE.load(ckpt)
    import jax

    params = jax.tree_util.tree_map(jnp.asarray, params)
    import effsim

    class _B:
        basis = effsim.Basis(24)

    f = jax.jit(TE.Compiler(cfg, _B()).coef)
    umm.set_t_feat(cfg.get("t_feat"))
    od = DATA / "run_raw" / tag
    od.mkdir(parents=True, exist_ok=True)
    for p_ in json.loads(POINTS.read_text())["points"]:
        tr = TR.Trap.from_dict(p_["trap"])
        g = GOF[p_["gate"]]
        P = umm.P_of([p_["x"]], [p_["Tf"]], [tr], [p_["s_om"]])
        c = np.asarray(
            f(umm.gate_params(params, g), jnp.asarray(umm.features(P, [tr], cfg["N"], g)))
        )[0]
        (od / f"{p_['id']}.json").write_text(json.dumps(dict(id=p_["id"], ckpt=str(ckpt), step=cfg.get("step"),
                                                               coef=np.round(c, 7).tolist())))  # fmt: skip
    print("raw", tag, cfg.get("step"), cfg.get("select"))


PRE = bool(
    os.environ.get("SPD_JUDGE_PRE")
)  # pre-judge: score the pulses that exist, keep only the part file


def judge_ready(pid):
    p_ = point(pid)
    arms = ("rc_net", "rc_warm") if "base" in p_ else ("net", "grape")
    if PRE:
        arms = tuple(a for a in arms if a != "net")
    devs = [d for d in ("gpu", "cpu") if os.environ.get("SPD_JUDGE_DEVS", "gpu,cpu").count(d)]
    return all((DATA / f"run_{d}" / f"{a}/{pid}.json").exists() for d in devs for a in arms)


def judge(pid, tag):
    import jax

    from qctrl.compiler.effmodel import _RF_CACHE, jax_loss

    out = DATA / "judge" / f"{pid}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    (DATA / "progress").mkdir(parents=True, exist_ok=True)
    p_ = point(pid)
    gate = p_["gate"]
    tr = TR.Trap.from_dict(p_["trap"])
    x, T, s = p_["x"], p_["T"], p_["s_om"]
    pulses, labels = judge_pulses(pid)
    part = out.with_suffix(".part.json")
    res = json.loads(part.read_text()) if part.exists() else {}
    _RF_CACHE.clear()
    m = L.eff_model(p_["trap"], gate, x)
    _, l128 = jax_loss(m, T, x, amp_s(gate, tr.delta, s), L.NS, "complex128")
    todo = [k for k in pulses if k not in res]
    t0 = time.perf_counter()
    S = None
    nb = 4 if gate in ("CS", "CDB") else 6
    for i in range(0, len(todo), nb):
        ks = todo[i : i + nb]
        if S is None:
            S = full_build(gate, tr, T, x)
        o = full_prop(S, gate, [pulses[k] for k in ks], T, tr, s)
        for k, sc in zip(ks, L.full_scores(S, o, gate, x), strict=True):
            at, jump = smooth_of(gate, pulses[k], T, tr, s)
            res[k] = dict(F_eff64=float(1 - l128(pulses[k])), F_full=sc["F"], F_full_gs=sc["F_gs"],
                          peak=peak_of(gate, pulses[k], T, tr, s), at_cap=at, jump=jump)  # fmt: skip
        part.write_text(json.dumps(res))
        (DATA / "progress" / f"judge_{tag}.txt").write_text(
            f"{pid} {len(res)}/{len(pulses)} {time.perf_counter() - t0:.0f}s {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
    if PRE:
        return
    reach = None
    if gate != "CR":  # reach filter only (not a baseline): linear-solve pulse + one eff calibration
        from scipy.optimize import minimize_scalar

        g = GOF[gate]
        lin = lambda sc: EF.lin_u(g, tr, x, T, sc / s)  # noqa: E731
        o = minimize_scalar(lambda sc: float(l128(lin(sc))), bounds=(0.9, 1.1), method="bounded",
                            options=dict(xatol=2e-4, maxiter=20))  # fmt: skip
        cf = lin(float(o.x))
        reach = dict(F_eff64=float(1 - l128(cf)), peak=peak_of(gate, cf, T, tr, s),
                     peak_cmd=peak_of(gate, cf, T, tr, 1.0) * s)  # fmt: skip
    rec = dict(id=pid, gate=gate, N=p_["N"], res=res, labels=labels, reach=reach, t_judge=time.perf_counter() - t0,
               host=os.uname().nodename, jdevice=str(jax.devices()[0]),
               note="full multi-ion model (m12lib full sim + told s_om drive and per-tone limit); spectators ground + one phonon")  # fmt: skip
    out.write_text(json.dumps(rec))
    part.unlink(missing_ok=True)


def worker_judge(tag, which):
    while True:
        left = 0
        d = json.loads(POINTS.read_text())
        ids = [p["id"] for p in (d["points"] if which in ("main", "all") else [])] + [
            p["id"] for p in (d["rc"] if which in ("rc", "all") else [])
        ]
        ids.sort(
            key=lambda q: (
                -COST[point(q)["gate"]] * point(q)["N"] * point(q)["T"] / NAT[GOF[point(q)["gate"]]]
            )
        )
        for pid in ids:
            if (DATA / "judge" / f"{pid}.json").exists():
                continue
            left += 1
            if not judge_ready(pid) or not claim("judgepre" if PRE else "judge", pid, tag):
                continue
            print(time.strftime("%H:%M:%S"), tag, "judge", pid, flush=True)
            try:
                judge(pid, tag)
            except Exception:
                traceback.print_exc()
        if left == 0 or PRE or os.environ.get("SPD_JUDGE_ONCE"):
            return
        time.sleep(300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-points", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--which", default="all", choices=("main", "rc", "all"))
    ap.add_argument("--device", choices=("cpu", "gpu"))
    ap.add_argument("--arms", default="net,grape")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--tag", default="x")
    ap.add_argument("--one", nargs=2, metavar=("ARM", "PID"))
    ap.add_argument("--raw-eval", nargs=2, metavar=("TAG", "CKPT"))
    a = ap.parse_args()
    import jax

    jax.config.update("jax_enable_x64", True)
    if a.raw_eval:
        raw_eval(*a.raw_eval)
    elif a.make_points:
        pts, rc = make_points()
        for p in pts:
            print(
                p["id"],
                p["N"],
                f"x {p['x']:.3f} Tf {p['Tf']:.3f} (lo {p['Tf_lo']:.3f}) T {p['T']:.1f} s_om {p['s_om']:.3f}",
            )
        print(len(pts), "points,", len(rc), "rc points")
    elif a.one and not a.judge:
        run_one(a.one[0], a.one[1], a.device, a.tag)
    elif a.run:
        worker_run(a.device, a.arms.split(","), a.tag, a.slot)
    elif a.judge:
        if a.one:
            judge(a.one[1], a.tag)
        else:
            worker_judge(a.tag, a.which)
