# ruff: noqa: E501
"""Latency test: under FAST linear delta drift, does a faster pulse update give
lower logical error? Same loop as ``run_ft.py`` (beyond-LD eff ion model, uni_v5 big CD grid,
150 us sBs cycle, herald 1.5 %, OursF syndrome tracker, one-time gate calibration e_cal), plus a
LATENCY L on every pulse update.

Arms (``--ctrls``):
  lat<L>   OursF estimate taken at request time; QEC keeps the OLD pulse (shape AND frame, as one
           compiled pulse set incl. its dither pair) until the new one is ready L seconds later;
           the next request is made only when the previous pulse has landed (no overlap).
           raw = lat0.013 (uni_v5 raw), fnr = lat5, warm = lat10, cold = lat180.
  frame    L = 0; the told delta only moves the tone / software frame, the big-CD SHAPE stays
           the uni_v5 pulse at told delta 0 (internal check: does the shape matter?).
  fixed, oracle (true slow drift, L = 0, raw shape), recal150 (150 s QEC + 20 s dead, eth20).

The tracker's block likelihood always uses the told value that was really applied (a block is
split into segments when a pulse lands mid-block).

Drift: run_ft's drift_ft (first calibration error N(0, 20 Hz), walk 0.3 Hz/sqrt s, eta*Omega
Oxford wobble) with the linear delta ramp replaced by +-R Hz/s (sign from the same seeded draw).
Run length t_run = min(600, T_CAP_HZ / R) so delta stays inside the grid / told range (+-230 Hz).

    python run_lat.py --setting k1 --rate 10 --ctrls lat0.013,lat5,fixed --q 3e-4,10 --seed-list 100-103 --grid G --root D
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ft as R  # noqa: E402  (sets sys.path for src/ and the helper dirs)

import qctrl.gkp.sbs_v2 as S  # noqa: E402
from qctrl.gkp.full_test import OursF, drift_ft  # noqa: E402
from qctrl.gkp.noise_sweep_v3 import CAL, RecalV3  # noqa: E402
from qctrl.gkp.probes import ProbeSet, probe_eps  # noqa: E402
from qctrl.gkp.sbs_loop import record_index  # noqa: E402
from qctrl.gkp.sbs_v2 import Mains, compose2  # noqa: E402

T_CAP_HZ = float(
    os.environ.get("LAT_TCAP", 190.0)
)  # run length = T_CAP_HZ / rate (delta ramp stays inside +-230 Hz)
MD_EDGE = 395.0  # true - told delta grid edge (Hz)
FAIL_EPS = 0.1  # "failed" = first probe with logical error per cycle above this
LOG_DT = 0.5  # s between log entries


def t_run_of(rate):
    return float(min(600.0, T_CAP_HZ / rate))


def _told_stack_fast(self, e_t: float, d_t: float) -> np.ndarray:
    """Same result as ``EffGrid.told_stack`` (separable Lagrange weights), contracted in two
    steps with the told-eta*Omega partial sum cached (the told delta moves every block under a
    fast ramp, told eta*Omega rarely): ~7x less memory traffic per new told value."""
    key = (round(e_t, 9), round(d_t, 6))
    st = self._told.get(key)
    if st is None:
        if not hasattr(self, "_ve"):
            self._ve = {}
        ek = round(e_t, 9)
        Ve = self._ve.get(ek)
        if Ve is None:
            Ve = np.tensordot(self._w("et", e_t).astype(self.V.dtype), self.V, axes=(0, 0))
            if len(self._ve) >= 8:
                self._ve.pop(next(iter(self._ve)))
            self._ve[ek] = Ve
        st = np.tensordot(self._w("dt", d_t).astype(self.V.dtype), Ve, axes=(0, 0))
        if len(self._told) >= self.lru:
            self._told.pop(next(iter(self._told)))
            self._a.pop(next(iter(self._a)), None)
        self._told[key] = st
    return st


if os.environ.get("LAT_FAST_STACK", "1") == "1":
    from qctrl.gkp.full_test import EffGrid

    EffGrid.told_stack = _told_stack_fast


class LatF(OursF):
    """OursF + pulse-update latency (see module doc)."""

    def setup(self, L, applied0, frame=False):
        self.lat = float(L)
        self.applied = tuple(applied0)
        self.pending = None  # (told, t_land, t_req)
        self.pending_req = 0.0
        self.frame = bool(frame)
        self.segs = []  # finished segments of the current block: (told, counts)
        self.seg_told = self.applied
        self.lands = []  # (t_req, t_land, applied_d, true slow d at landing, est_d at landing)
        self.n_req = 0

    def told_offset(self, k, t, slow):
        if self.pending is not None and t >= self.pending[1]:
            new = self.pending[0]
            self.pending = None
            if new != self.applied:
                self.lands.append(
                    (
                        self.pending_req,
                        t,
                        new[1],
                        float(slow[1]),
                        self.told[1],
                        new[0],
                        float(slow[0]),
                    )
                )
                if self.counts.sum() > 0:
                    self.segs.append((self.seg_told, self.counts.copy()))
                    self.counts[:] = 0
                self.applied = new
                self.seg_told = new
        if self.pending is None and self.n_blocks > 0:
            self.pending = (tuple(self.told), t + self.lat, t)
            self.pending_req = t
            self.n_req += 1
        return self.applied, self.dither[k % len(self.dither)]

    def _mapped_for(self, told):
        r = (1.0 + self.E) / (1.0 + told[0]) - 1.0
        ie = np.clip(np.rint((r - self.fe[0]) / (self.fe[1] - self.fe[0])), 0, len(self.fe) - 1)
        dd = self.Dg - told[1]
        idd = np.clip(np.rint((dd - self.fd[0]) / (self.fd[1] - self.fd[0])), 0, len(self.fd) - 1)
        return ie.astype(int), idd.astype(int)

    def update(self, k, rec):
        self.counts[k % len(self.dither), record_index(rec)] += 1
        self.n += 1
        if self.n < self.block:
            return
        for told, cnt in self.segs + [(self.seg_told, self.counts)]:
            if cnt.sum() == 0:
                continue
            ie, idd = self._mapped_for(told)
            c32 = cnt.astype(np.float32)
            for i, lp in enumerate(self.logPs):
                ll = np.einsum("ijkq,kq->ij", lp, c32)
                self.L[i] += ll[ie[:, None], idd[None, :]]
        self.segs = []
        self.n_blocks += 1
        if self.n_blocks % self.predict_every == 0:
            self._predict(self.predict_every * self.t_block)
        tot = np.tensordot(self.W, self.L, axes=(1, 0))
        tot += self.logprior_s[:, None, None]
        a, i, j = np.unravel_index(np.argmax(tot), tot.shape)
        self.told = (float(self.E[i]), float(self.Dg[j]))
        self.s_hat = float(self.s_fine[a])
        self.counts[:] = 0
        self.n = 0
        self.L -= float(self.L.max())


def make_drift(seed, t_run, rate):
    d = drift_ft(seed, t_run + 60.0, CAL[R._V["cal"]].sd_hz)
    d.rate_d = math.copysign(rate, d.rate_d if d.rate_d != 0 else 1.0)
    return d


class OracleLat:
    """Oracle estimate with latency: request n at time n L reads the TRUE slow drift, the pulse
    lands at (n + 1) L and the next request is made then (no overlap). Before the first landing
    the pulse is the fixed one. Stateless in t (windows without probes are skipped)."""

    name, needs_records = "olat", False

    def __init__(self, drift, L):
        self.drift, self.lat = drift, float(L)

    def told_offset(self, k, t, slow):
        if self.lat <= 0:
            return tuple(self.drift(t)), (0.0, 0.0)
        n = math.floor(t / self.lat) - 1
        if n < 0:
            return (0.0, 0.0), (0.0, 0.0)
        return tuple(self.drift(n * self.lat)), (0.0, 0.0)


def is_plain(name):
    return name in ("fixed", "oracle") or name.startswith(("recal", "olat"))


def make_arm(name, seed, drift, e, meas, q):
    if name.startswith("olat"):
        return OracleLat(drift, float(name[4:]))
    if name in ("fixed", "oracle") or name.startswith("recal"):
        return R.make_ctrl(name, seed, drift, e, meas, None)
    tr = R.make_ctrl("oursF", seed, drift, e, meas, q)
    tr.__class__ = LatF
    tr.predict_every = int(R._V.get("predict_every", 10))
    if name == "frame":
        tr.setup(0.0, tr.told, frame=True)
    elif name.startswith("lat"):
        tr.setup(float(name[3:]), tr.told)
    else:
        raise ValueError(name)
    return tr


def told_abs(name, told):
    if is_plain(name):
        return compose2(told, (R._V["ecal"], 0.0))
    return tuple(told)


def run_one(job):
    name, seed, out, t_run, q, rate = job
    out = Path(out)
    if out.exists():
        return str(out), 0.0
    ck = out.with_suffix(".ckpt.pkl")
    if R._V.get("ckpt_dir"):  # node-local checkpoints (home quota): resume only on the same node
        ck = Path(R._V["ckpt_dir"]) / (out.parent.name + "__" + out.stem + ".ckpt.pkl")
        ck.parent.mkdir(parents=True, exist_ok=True)
    t_wall = time.time()
    e = R.engine()
    nz, meas = R.setting_noise(R._V["setting"])
    grid = e.grid
    th = e.t_half_us * 1e-6
    tc = 2 * th
    n_cyc = int(round(t_run / tc)) // S.M_WIN * S.M_WIN
    n_win = n_cyc // S.M_WIN
    drift = make_drift(seed, t_run, rate)
    k = R.SETTINGS[R._V["setting"]]
    log_every = max(1, int(round(LOG_DT / (S.M_WIN * tc))))
    if ck.exists():
        import pickle

        st = pickle.loads(ck.read_bytes())
        ctrl = st.ctrl
        if isinstance(ctrl, OursF):
            _, (_, _, logPs, _, _) = R.tables(meas, seed)
            ctrl.logPs = list(logPs)
    else:
        st = R._State()
        ctrl = make_arm(name, seed, drift, e, meas, q)
        st.k0 = 0
        st.rng = np.random.default_rng(seed)
        st.psi = None
        st.probes = ProbeSet(R.probe_starts(ctrl, n_cyc, tc, np.random.default_rng(9000 + seed)),
                             R.N_PROBE, e.delta_gkp, e.c, e.B, R.CHECK)  # fmt: skip
        st.log = dict(t=[], slow=[], told=[], est=[])
        st.n_clip = 0
        st.n_md_clip = 0
        st.md_max = 0.0
        st.t_compute = 0.0
        st.ctrl = ctrl
    mains = Mains.random(np.random.default_rng(7000 + seed), nz.mains_scale) if k > 0 else None
    need = getattr(ctrl, "needs_records", False)
    if need and st.psi is None:
        from qctrl.gkp.states import gkp_state

        st.psi = gkp_state("0", e.delta_gkp, e.c)
    frame = isinstance(ctrl, LatF) and ctrl.frame
    probes = st.probes
    starts = probes.starts
    t_last_ck = time.time()
    for kw in range(st.k0, n_win):
        cyc0 = kw * S.M_WIN
        t = cyc0 * tc
        if not need and not probes.busy:
            nxt = probes._next
            if nxt >= len(starts) or starts[nxt] >= cyc0 + S.M_WIN:
                continue
        if isinstance(ctrl, RecalV3) and not ctrl.up(t):
            continue
        sl = drift(t + 0.5 * S.M_WIN * tc)
        told, off = ctrl.told_offset(kw, t, sl)
        told = told_abs(name, told)
        if frame:  # frame: tone / frame not clipped (grid only limits the shape and true - told)
            te = compose2(told, off)
            ce = min(max(te[0], R.TOLD_E[0]), R.TOLD_E[1])
            st.n_clip += int(ce != te[0])
            te = (ce, te[1])
        else:
            te, clipped = R.clip_told(compose2(told, off))
            st.n_clip += int(clipped)
        rec = np.empty(2 * S.M_WIN, dtype=np.int64)
        j = 0
        for r in range(S.M_WIN):
            cyc = cyc0 + r
            on = probes.begin_cycle(cyc)
            for h, ax in enumerate(("q", "p")):
                t0 = (2 * cyc + h) * th
                tr = drift(t0 + 0.5 * th)
                dm = mains.avg(t0, t0 + th) if mains is not None else 0.0
                truth = (tr[0], tr[1] + dm)
                ops = e.half_ops(te, truth)
                md = truth[1] - te[1]
                st.md_max = max(st.md_max, abs(md))
                if abs(md) > MD_EDGE:
                    st.n_md_clip += 1
                    md = math.copysign(MD_EDGE, md)
                d_shape = 0.0 if frame else te[1]
                stck = grid.a_stack(te[0], d_shape, 1.0 + truth[0])
                ops[f"big_{ax}"] = grid.big(stck, md, ax)
                ops["md"] = md
                if on:
                    Kl = e.kraus_eft(ops, ax)
                    probes.apply(lambda rho, Kl=Kl: e.channel(rho, Kl))
                if need:
                    st.psi, m = e.step_pure_eft(st.psi, ops, ax, st.rng)
                    rec[j] = e.record(m, st.rng)
                    j += 1
            if on:
                probes.end_cycle(cyc)
        if need:
            ctrl.update(kw, rec)
        if kw % log_every == 0:
            st.log["t"].append(round(t, 4))
            st.log["slow"].append([float(x) for x in sl])
            st.log["told"].append([float(x) for x in told])
            st.log["est"].append([float(x) for x in getattr(ctrl, "told", (np.nan, np.nan))])
        if time.time() - t_last_ck > 60 * R._V["ckpt_min"]:
            st.k0 = kw + 1
            st.t_compute += time.time() - t_wall
            t_wall = time.time()
            R._save_ckpt(ck, st, ctrl)
            t_last_ck = time.time()
    st.t_compute += time.time() - t_wall
    if not need:  # plain arms skip windows: rebuild the told log on a time grid
        st.log = dict(t=[], slow=[], told=[], est=[])
        for tl in np.arange(0.0, t_run, LOG_DT):
            sl = drift(tl)
            told, _ = ctrl.told_offset(int(tl / (S.M_WIN * tc)), tl, sl)
            told = told_abs(name, told)
            st.log["t"].append(round(float(tl), 4))
            st.log["slow"].append([float(x) for x in sl])
            st.log["told"].append([float(x) for x in told])
            st.log["est"].append([float("nan")] * 2)
    recs = probes.records()
    for r in recs:
        r["eps"] = probe_eps(r["n"], r["P"])
        r["t"] = r["start"] * tc
    ep = np.array([r["eps"] for r in recs])
    tp = np.array([r["t"] for r in recs])
    bad = tp[ep > FAIL_EPS]
    lg = st.log
    tt = np.asarray(lg["t"])
    derr = np.asarray(lg["told"])[:, 1] - np.asarray(lg["slow"])[:, 1] if len(tt) else np.zeros(0)
    res = dict(
        step="gkp_latency",
        setting=R._V["setting"],
        k=k,
        rate_hz_s=rate,
        ramp_sign=math.copysign(1.0, drift.rate_d),
        small_scale=R.m_of(R._V["setting"]),
        T_big_us=grid.T,
        cutoff=e.c,
        grid=R._V["grid_sha"],
        t_cycle_s=tc,
        meas=list(meas),
        cal=R._V["cal"],
        ctrl=name,
        q=list(q) if q else None,
        predict_every=getattr(ctrl, "predict_every", None),
        seed=seed,
        t_run=t_run,
        n_cycles=n_cyc,
        slow0=list(drift(0.0)),
        slow_end=list(drift(t_run)),
        probes=[{kk: r[kk] for kk in ("start", "eps", "t", "label")} for r in recs],
        eps=float(np.mean(ep)),
        eps_thirds=[
            float(np.mean(ep[(tp >= t_run * i / 3) & (tp < t_run * (i + 1) / 3)]))
            if np.any((tp >= t_run * i / 3) & (tp < t_run * (i + 1) / 3))
            else None
            for i in range(3)
        ],  # fmt: skip
        t_fail=float(bad.min()) if len(bad) else None,
        d_err_rms=float(np.sqrt(np.mean(derr[tt >= 2.0] ** 2))) if np.any(tt >= 2.0) else None,
        d_err_med=float(np.median(np.abs(derr[tt >= 2.0]))) if np.any(tt >= 2.0) else None,
        n_told_clip=st.n_clip,
        n_md_clip=st.n_md_clip,
        md_max=st.md_max,
        e_cal=R._V["ecal"],
        code=R._V["code"],
        wall_s=st.t_compute,
        log=lg,
    )
    if isinstance(ctrl, LatF):
        res.update(latency_s=ctrl.lat, frame=ctrl.frame, n_req=ctrl.n_req,
                   lands=[list(map(float, x)) for x in ctrl.lands[:2000]], n_lands=len(ctrl.lands),
                   s_hat_end=ctrl.s_hat)  # fmt: skip
        la = np.asarray(ctrl.lands)
        if len(la):
            err = la[:, 2] - la[:, 3]
            res["land_d_err_med"] = float(np.median(np.abs(err)))
            res["land_d_err_rms"] = float(np.sqrt(np.mean(err**2)))
    if isinstance(ctrl, RecalV3):
        res.update(dead_frac=ctrl.dead_fraction(t_run), n_cal=len(ctrl._cal) - 1)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    if ck.exists():
        ck.unlink()
    return str(out), res["wall_s"]


def _init(v, t10):
    R._V.update(v)
    R.T10 = t10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=tuple(R.SETTINGS), required=True)
    ap.add_argument("--cal", default="eth20")
    ap.add_argument("--rates", default="10", help="comma list of ramp rates (Hz/s)")
    ap.add_argument("--ctrls", default="lat0.013,fixed")
    ap.add_argument("--q", default="3e-4,0.3", help="';' list of OursF (q_e, q_d) pairs")
    ap.add_argument("--q-by-rate", default="", help="e.g. '1=3e-4,30/3=3e-4,100' (overrides --q)")
    ap.add_argument("--seed-list", default="0-29")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--n-parts", type=int, default=1)
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--tables", type=Path, default=None)
    ap.add_argument("--ckpt-min", type=float, default=10.0)
    ap.add_argument("--n-probes", type=int, default=48)
    ap.add_argument("--reverse", action="store_true", help="process the job list from the end")
    ap.add_argument("--ckpt-dir", default="", help="checkpoint dir (e.g. node-local /tmp)")
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--predict-every", type=int, default=1, help="OursF blocks between random-walk predicts"
    )
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    R.N_PROBES_10 = a.n_probes
    R.N_PROBES_REST = 0
    tune = json.loads((a.root / "mtune.json").read_text())
    z = json.loads(Path(str(a.grid).replace(".npz", ".json")).read_text())
    R._V.update(setting=a.setting, cal=a.cal, grid=str(a.grid), grid_sha=z["sha256"][:16],
                tables=str(a.tables or a.root / "tables"),
                m={kk: float(v["pick"][0]) for kk, v in tune.items()},
                ecal=float(tune[a.setting]["pick"][1]), code=R.code_sha(), ckpt_min=a.ckpt_min,
                T=float(np.load(a.grid)["T"]), no_drift=False, omega="", cal_r=0.0, predict_every=a.predict_every, ckpt_dir=a.ckpt_dir)  # fmt: skip
    seeds = []
    for r in a.seed_list.split(","):
        lo, _, hi = r.partition("-")
        seeds += list(range(int(lo), int(hi or lo) + 1))
    qmap = dict(kv.split("=") for kv in a.q_by_rate.split("/")) if a.q_by_rate else {}
    jobs = []
    for rate in (float(x) for x in a.rates.split(",")):
        t_run = t_run_of(rate)
        od = a.root / "runs" / f"{a.setting}_{a.cal}_r{rate:g}{a.tag}"
        od.mkdir(parents=True, exist_ok=True)
        for c in a.ctrls.split(","):
            qs = [None]
            if c.startswith("lat") or c == "frame":
                src = qmap.get(f"{rate:g}", a.q)
                qs = [tuple(float(x) for x in p.split(",")) for p in src.split(";")]
            for q in qs:
                nm = c if q is None else f"{c}_q{q[0]:g}_{q[1]:g}"
                for s in seeds:
                    jobs.append((c, s, str(od / f"{nm}_{s:03d}.json"), t_run, q, rate))
    # long (slow-rate) runs and record arms first
    jobs.sort(key=lambda j: (-j[3], 0 if (j[0].startswith("lat") or j[0] == "frame") else 1))
    jobs = jobs[a.part :: a.n_parts]
    todo = [j for j in jobs if not Path(j[2]).exists()]
    if a.reverse:  # helper job: same list from the end (finished runs are skipped)
        todo = todo[::-1]
    prog = a.root / "progress" / f"lat_{a.setting}_{a.tag}_p{a.part}_{os.getpid()}.txt"
    prog.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"{len(jobs)} jobs ({len(todo)} to do) code {R._V['code']}", flush=True)
    prog.write_text(f"0/{len(todo)} started\n")
    # every job has its own t_run; probe_starts reads R.T10 -> set per job inside run_one
    with Pool(
        min(a.workers, max(len(todo), 1)), initializer=_init, initargs=(dict(R._V), 600.0)
    ) as pool:
        for i, (out, dt) in enumerate(pool.imap_unordered(_run_job, todo)):
            msg = f"{i + 1}/{len(todo)} {Path(out).parent.name}/{Path(out).name} {dt:.0f}s ({time.time() - t0:.0f}s)"
            print(msg, flush=True)
            prog.write_text(msg + "\n")
    prog.write_text(f"DONE {len(todo)} in {time.time() - t0:.0f}s\n")


def _run_job(job):
    R.T10 = job[3]
    return run_one(job)


if __name__ == "__main__":
    main()
