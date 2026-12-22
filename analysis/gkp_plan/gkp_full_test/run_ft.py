# ruff: noqa: E501
"""GKP full test: in-situ recalibration of the running sBs loop, real-ion big CD (effective
model, uni_v5 recompile at every told value), closed and open, 1-h runs (the first 10 min of
each 1-h run IS the 10-min run: same trajectory, its own 48 probes).

Settings (``--setting``): closed (no noise, ideal readout, no mains), k1 / k0.3 / k0.1 (de Neeve
noise x k incl. 50 Hz mains; herald readout 1.5 %, tracker readout model x/÷ 1.1).
Calibration (``--cal``): eth10 / eth20 = fresh Gaussian delta error per lab calibration.
Rows (``--ctrls``): fixed, oracle, recal<P> (P s, 20 s dead, loss 0.5 per stop charged in the
summary), spsa (``--spsa a,n``), oursF (``--q qe,qd``).

Gate calibration: uni_v5's big CD is ~4 % too strong for GKP (closed logical error 1.1e-3 vs
1.3e-4 at told s_om 1.04). Every row therefore gets the same ONE-TIME lab gate calibration
e_cal(setting) (told eta*Omega offset that minimises the static logical error, picked on tuning
seeds, ``mtune.py``): fixed / oracle / recal / SPSA give the compiler compose(told, e_cal);
oursF estimates the effective told value itself, starting at e_cal (prior centred there).
``--ecal-off`` runs the raw case (e_cal = 0 for every row) as a side check.

Paired seeds: drift 5000/5500 + s, first calibration 13000 + s, recal draws 31000 + s, mains
7000 + s, probes 9000 + s, trajectory s. One JSON per run (atomic); checkpoint pickle every
``--ckpt-min`` minutes (resume after any stop); progress file per worker.

    python run_ft.py --setting k1 --cal eth20 --ctrls oursF --q 2e-4,0.3 --seeds 30 --root D
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(ROOT / "src"), str(HERE.parent / "sbs_loop_v2"), str(HERE.parent / "noise_sweep"),
          str(HERE.parent / "fno_in_loop"), str(HERE)):  # fmt: skip
    if p not in sys.path:
        sys.path.insert(0, p)

import qctrl.gkp.sbs_v2 as S  # noqa: E402
from qctrl.gkp.full_test import EffGrid, EngineEFT, OursF, drift_ft, drift_omega  # noqa: E402
from qctrl.gkp.noise_sweep import FixedCal, noise_k  # noqa: E402
from qctrl.gkp.noise_sweep_v2 import assumed_meas, herald_meas  # noqa: E402
from qctrl.gkp.noise_sweep_v3 import CAL, RecalV3, SPSAWide  # noqa: E402
from qctrl.gkp.probes import ProbeSet, probe_eps  # noqa: E402
from qctrl.gkp.sbs_v2 import CLOSED_V2, Mains, compose2  # noqa: E402

SETTINGS = {"closed": 0.0, "k1": 1.0, "k0.3": 0.3, "k0.1": 0.1}
K_MODEL = 1.5  # tracker tables at 1.5 x the true k (as v3 / qec_under_noise)
RO_ERR = (1.1, 1.1)
HERALD = 0.015
N_PROBE = 40
N_PROBES_10, N_PROBES_REST = 48, 48
CHECK = (0, 1, 2, 5, 10, 20, 40)
BLOCK = 250
LOG_EVERY = 2000
PER_MIN = 0  # probes per minute (long runs); 0 = the 48 + 48 schedule
T10 = 600.0
TOLD_E = (-0.005, 0.095)  # every told value given to the compiler is clipped here (EffGrid)
TOLD_D = 230.0
_V: dict = {}


class FixedFT(FixedCal):
    name = "fixed"


class OracleFT(S.FixedV2):
    """told = true slow drift (incl. the first-calibration error), refreshed every block."""

    name = "oracle"

    def __init__(self, drift, block, t_win):
        self.drift, self.block, self.t_win = drift, block, t_win

    def told_offset(self, k, t, slow):
        kb = (k // self.block) * self.block
        return tuple(self.drift((kb + 0.5 * self.block) * self.t_win)), (0.0, 0.0)


class SPSAFT(SPSAWide):
    LIM = (0.05, TOLD_D)


def mains_factor():
    """``--mains-scale``: extra factor on the 50 Hz mains amplitudes, on top of k, in the truth
    AND in the tracker's tables (default 1 = the de Neeve amplitudes as in every earlier run)."""
    return float(_V.get("mains_scale", 1.0))


def setting_noise(name):
    k = SETTINGS[name]
    if k == 0:
        return CLOSED_V2, ("ideal", 0.0)
    meas = herald_meas(HERALD, 1)
    nz = noise_k(k)
    nz = replace(nz, meas=tuple(meas), mains_scale=nz.mains_scale * mains_factor())
    return nz, tuple(meas)


def m_of(setting):
    return float(_V["m"][setting])


def engine():
    if "e" not in _V:
        nz, _ = setting_noise(_V["setting"])
        _V["e"] = EngineEFT(EffGrid(_V["grid"]), nz, m_small=m_of(_V["setting"]))
    return _V["e"]


def tables(meas_true, seed):
    """Tracker tables (Lamb-Dicke EngineV2 model, mains-averaged) at k_model = 1.5 k, 8 scale
    nodes; closed: one node at k 0. The readout model is off by x/÷ 1.1 (seeded)."""
    from build_tables_v2 import load_estimator

    from qctrl.gkp.sbs_loop import fine_logP
    from qctrl.gkp.sbs_v3_noise import S_NODES

    k = SETTINGS[_V["setting"]]
    meas = assumed_meas(meas_true, seed, *RO_ERR) if meas_true[0] != "ideal" else meas_true
    key = ("tab", tuple(meas))
    if key not in _V:
        nodes = S_NODES if k > 0 else (1.0,)
        km = round(K_MODEL * k, 6)
        logPs, sha = [], {}
        fe = fd = None
        for s in nodes:
            p = (
                Path(_V["tables"])
                / f"T{_V['T']:g}"
                / f"m{m_of(_V['setting']):g}"
                / f"k{km:g}"
                / f"s{s:g}.npz"
            )
            nz = (
                replace(noise_k(km * s), meas=tuple(meas))
                if k > 0
                else replace(CLOSED_V2, meas=tuple(meas))
            )
            ge, gd, P = load_estimator(p, nz.rec_ab, nz.mains_scale * mains_factor())
            fe, fd, lp = _fine(ge, gd, P, fine_logP)
            logPs.append(lp)
            sha[f"s{s:g}"] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        _V[key] = (fe, fd, logPs, nodes, sha)
    return meas, _V[key]


def _fine(ge, gd, P, fine_logP):
    return fine_logP(ge, gd, P)


def cal_model():
    """Lab calibration model; ``--omega`` runs add a lab eta*Omega error s.d. ``--cal-r``."""
    return replace(CAL[_V["cal"]], sd_r=_V.get("cal_r", 0.0))


def make_drift(seed, t_run):
    if _V.get("no_drift"):
        return _ZeroDrift()
    sd = CAL[_V["cal"]].sd_hz
    if _V.get("omega"):
        return drift_omega(seed, t_run, sd, _V["omega"], _V.get("cal_r", 0.0))
    return drift_ft(seed, t_run, sd)


def make_ctrl(name, seed, drift, e, meas, extra):
    tw = S.M_WIN * 2 * e.t_half_us * 1e-6
    if name == "fixed":
        return FixedFT()
    if name == "oracle":
        return OracleFT(drift, BLOCK, tw)
    if name.startswith("recal"):
        cal = cal_model()
        return RecalV3(float(name[5:]), cal.dead_s, drift, cal, seed=seed)
    if name == "spsa":
        a, n_eval = extra
        return SPSAFT(a=a, n_eval=int(n_eval), seed=20000 + seed)
    if name == "oursF":
        _, (fe, fd, logPs, nodes, _) = tables(meas, seed)
        k = SETTINGS[_V["setting"]]
        s0 = (1.3 if seed % 2 == 0 else 0.7) if k > 0 else 1.0
        from build_tables_ns import DITHERS

        ec = _V["ecal"]
        tr = OursF(fe, fd, logPs, nodes, DITHERS["v3n"], s0=s0, block=BLOCK, t_block_s=BLOCK * tw,
                   q=extra, prior=(0.01, CAL[_V["cal"]].sd_hz),
                   ge_abs=np.arange(-0.03, 0.03 + 1e-9, 5e-4))  # fmt: skip
        # absolute grid centred on the gate calibration (prior centre = e_cal, as every row)
        tr.E = np.round(ec + tr.E, 6)
        tr.told = (ec, 0.0)
        return tr
    raise ValueError(name)


def probe_starts(ctrl, n_cyc, tc, rng):
    """48 probes in the first 10 min, 48 in the rest (default), or ``PER_MIN`` probes in every
    minute (long runs, time series); for recal only inside one up interval."""
    n10 = int(T10 / tc)
    out = []
    if PER_MIN:
        nm = int(round(60.0 / tc))
        segs = [(i * nm, min((i + 1) * nm, n_cyc - N_PROBE - 3), PER_MIN)
                for i in range(int(np.ceil(n_cyc / nm)))]  # fmt: skip
    else:
        segs = [(0, n10 - N_PROBE - 3, N_PROBES_10), (n10, n_cyc - N_PROBE - 3, N_PROBES_REST)]
    for lo, hi, n in segs:
        if hi <= lo:
            continue
        got = 0
        for _ in range(200_000):
            if got >= n:
                break
            s = int(rng.integers(lo, hi))
            if isinstance(ctrl, RecalV3):
                t0, t1 = s * tc, (s + N_PROBE + 3) * tc
                if not (ctrl.up(t0) and ctrl.up(t1) and ctrl.interval(t0) == ctrl.interval(t1)):
                    continue
            out.append(s)
            got += 1
    return sorted(out)


def clip_told(te):
    e, d = te
    ce = min(max(e, TOLD_E[0]), TOLD_E[1])
    cd = min(max(d, -TOLD_D), TOLD_D)
    return (ce, cd), (ce != e or cd != d)


def told_abs(name, told):
    """Told value given to the compiler (before dither): oursF absolute, the others composed
    with the one-time gate calibration e_cal."""
    if name == "oursF":
        return tuple(told)
    return compose2(told, (_V["ecal"], 0.0))


class _State:
    pass


class _ZeroDrift:
    """sanity check: no drift and no first-calibration error at all."""

    def __call__(self, t):
        return (0.0, 0.0)


def run_one(job):
    name, seed, out, t_run, extra = job
    out = Path(out)
    if out.exists():
        return str(out), 0.0
    ck = out.with_suffix(".ckpt.pkl")
    t_wall = time.time()
    e = engine()
    nz, meas = setting_noise(_V["setting"])
    grid = e.grid
    th = e.t_half_us * 1e-6
    tc = 2 * th
    n_cyc = int(round(t_run / tc)) // S.M_WIN * S.M_WIN
    n_win = n_cyc // S.M_WIN
    drift = make_drift(seed, t_run + 60.0)
    k = SETTINGS[_V["setting"]]
    if ck.exists():
        st = pickle.loads(ck.read_bytes())
        ctrl = st.ctrl
        if name == "oursF":
            _, (_, _, logPs, _, _) = tables(meas, seed)
            ctrl.logPs = list(logPs)
    else:
        st = _State()
        ctrl = make_ctrl(name, seed, drift, e, meas, extra)
        st.k0 = 0
        st.rng = np.random.default_rng(seed)
        st.psi = None
        st.probes = ProbeSet(probe_starts(ctrl, n_cyc, tc, np.random.default_rng(9000 + seed)),
                             N_PROBE, e.delta_gkp, e.c, e.B, CHECK)  # fmt: skip
        st.log = dict(t=[], slow=[], told=[], s_hat=[])
        st.n_clip = 0
        st.md_max = 0.0
        st.t_compute = 0.0
        st.ctrl = ctrl
    mains = Mains.random(np.random.default_rng(7000 + seed), nz.mains_scale) if k > 0 else None
    need = getattr(ctrl, "needs_records", False)
    if need and st.psi is None:
        from qctrl.gkp.states import gkp_state

        st.psi = gkp_state("0", e.delta_gkp, e.c)
    probes = st.probes
    starts = probes.starts
    t_last_ck = time.time()
    t_cmp = 0.0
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
        te, clipped = clip_told(compose2(told, off))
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
                tc0 = time.time()
                ops = e.half_ops(te, truth)
                md = truth[1] - te[1]
                st.md_max = max(st.md_max, abs(md))
                ops[f"big_{ax}"] = e.big(te, truth, ax)
                ops["md"] = md
                t_cmp += time.time() - tc0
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
        if (kw + 1) % LOG_EVERY == 0 or kw == 0:
            st.log["t"].append(t)
            st.log["slow"].append([float(x) for x in sl])
            st.log["told"].append([float(x) for x in told])
            st.log["s_hat"].append(float(getattr(ctrl, "s_hat", float("nan"))))
        if time.time() - t_last_ck > 60 * _V["ckpt_min"]:
            st.k0 = kw + 1
            st.t_compute += time.time() - t_wall
            t_wall = time.time()
            _save_ckpt(ck, st, ctrl)
            t_last_ck = time.time()
    st.t_compute += time.time() - t_wall
    recs = probes.records()
    for r in recs:
        r["eps"] = probe_eps(r["n"], r["P"])
        r["t"] = r["start"] * tc
    ep = np.array([r["eps"] for r in recs])
    tp = np.array([r["t"] for r in recs])
    e10 = float(np.mean(ep[tp < T10])) if np.any(tp < T10) else float("nan")
    eR = float(np.mean(ep[tp >= T10])) if np.any(tp >= T10) else float("nan")
    w10 = min(T10 / t_run, 1.0)
    res = dict(
        step="gkp_full_test",
        setting=_V["setting"],
        k=k,
        small_scale=m_of(_V["setting"]),
        T_big_us=grid.T,
        cutoff=e.c,
        grid=_V["grid_sha"],
        t_half_us=e.t_half_us,
        t_cycle_s=tc,
        meas=list(meas),
        cal=_V["cal"],
        mains_factor=mains_factor(),
        mains_scale_truth=nz.mains_scale,
        omega=_V.get("omega", ""),
        cal_r=_V.get("cal_r", 0.0),
        ctrl=name,
        extra=list(extra) if extra else None,
        seed=seed,
        t_run=t_run,
        n_cycles=n_cyc,
        truth_noise=str(nz),
        slow0=list(drift(0.0)),
        slow_end=list(drift(t_run)),
        mains_phases=None if mains is None else mains.phases.tolist(),
        probes=[{kk: r[kk] for kk in ("start", "eps", "t", "label")} for r in recs],
        eps10=e10,
        eps60=w10 * e10 + (1 - w10) * eR if np.isfinite(eR) else e10,
        n_told_clip=st.n_clip,
        md_max=st.md_max,
        est=est_err(st.log, _V["ecal"]),
        e_cal=_V["ecal"],
        code=_V["code"],
        wall_s=st.t_compute,
        t_engine_s=t_cmp,
    )
    if name.startswith("recal"):
        res.update(dead_frac=ctrl.dead_fraction(t_run), n_cal=len(ctrl._cal) - 1, period_s=ctrl.P,
                   dead_frac10=ctrl.dead_fraction(min(T10, t_run)))  # fmt: skip
    if name == "oursF":
        res["s_hat_end"] = ctrl.s_hat
        res["est_meas"] = list(tables(meas, seed)[0])
    res["log"] = st.log
    if PER_MIN:
        tt = np.arange(0.0, t_run + 1e-9, 10.0)
        res["truth_series"] = dict(t=tt.tolist(), slow=[list(map(float, drift(x))) for x in tt])
        if name.startswith("recal"):
            res["recal_told"] = {str(k): list(map(float, v)) for k, v in ctrl._cal.items()}
        mins = int(np.ceil(t_run / 60.0))
        res["series_eps_per_min"] = [
            float(np.mean(ep[(tp >= 60 * i) & (tp < 60 * (i + 1))]))
            if np.any((tp >= 60 * i) & (tp < 60 * (i + 1)))
            else None
            for i in range(mins)
        ]
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    if ck.exists():
        ck.unlink()
    return str(out), res["wall_s"]


def _save_ckpt(ck, st, ctrl):
    lp = getattr(ctrl, "logPs", None)
    if lp is not None:
        ctrl.logPs = None
    tmp = ck.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(st))
    os.replace(tmp, ck)
    if lp is not None:
        ctrl.logPs = lp


def est_err(log, ecal=0.0):
    """RMS tracking error of the told value (given to the compiler) vs the true slow drift
    composed with the gate calibration e_cal (t >= 60 s; 10-min and 1-h)."""
    t = np.asarray(log["t"])
    if len(t) < 2:
        return None
    tr, to = np.asarray(log["slow"]), np.asarray(log["told"])
    er = np.column_stack([(1 + to[:, 0]) / ((1 + tr[:, 0]) * (1 + ecal)) - 1, to[:, 1] - tr[:, 1]])
    out = {}
    for lbl, sel in (("10", (t >= 60) & (t < T10)), ("60", t >= 60)):
        if sel.any():
            out[lbl] = [
                float(np.sqrt(np.mean(er[sel, 0] ** 2))),
                float(np.sqrt(np.mean(er[sel, 1] ** 2))),
            ]
    return out


def code_sha():
    p = ROOT / "CODE_SHA"
    if p.exists():
        return p.read_text().strip()
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=tuple(SETTINGS), required=True)
    ap.add_argument("--cal", default="eth20")
    ap.add_argument("--ctrls", default="fixed,oracle")
    ap.add_argument(
        "--q", default="2e-4,0.3", help="oursF process noise (eps per sqrt s, Hz per sqrt s)"
    )
    ap.add_argument("--spsa", default=None, help="a,n_eval")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--seed-list", default=None, help="e.g. '0-29,100-105' (overrides --seeds)")
    ap.add_argument("--t-run", type=float, default=3600.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--n-parts", type=int, default=1)
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--tables", type=Path, default=None)
    ap.add_argument("--m", default=None, help="small-CD scale per setting (default: mtune.json)")
    ap.add_argument(
        "--ecal", default=None, help="gate calibration per setting (default: mtune.json)"
    )
    ap.add_argument("--ecal-off", action="store_true", help="raw: e_cal = 0 for every row")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-drift", action="store_true", help="sanity: zero drift (tag _nodrift)")
    ap.add_argument(
        "--omega", default="", help="eta*Omega drift scenario a / b / c"
    )
    ap.add_argument("--cal-r", type=float, default=0.0, help="lab eta*Omega calibration error s.d.")
    ap.add_argument(
        "--mains-scale",
        type=float,
        default=1.0,
        help="mains amplitude factor on top of k, truth and tracker (tag _mh<f>)",
    )
    ap.add_argument("--ckpt-min", type=float, default=30.0)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--n-probes", default=None, help="smoke: 'n10,nrest'")
    ap.add_argument("--probes-per-min", type=int, default=0, help="long runs: probes per minute")
    ap.add_argument("--log-every", type=int, default=2000, help="windows between log entries")
    a = ap.parse_args()
    global N_PROBES_10, N_PROBES_REST, PER_MIN, LOG_EVERY
    PER_MIN, LOG_EVERY = a.probes_per_min, a.log_every
    if a.n_probes:
        N_PROBES_10, N_PROBES_REST = (int(x) for x in a.n_probes.split(","))
    tune = (
        json.loads((a.root / "mtune.json").read_text()) if (a.m is None or a.ecal is None) else {}
    )
    mm = (
        dict(kv.split("=") for kv in a.m.split(","))
        if a.m
        else {k: v["pick"][0] for k, v in tune.items()}
    )
    ec = (
        dict(kv.split("=") for kv in a.ecal.split(","))
        if a.ecal
        else {k: v["pick"][1] for k, v in tune.items()}
    )
    z = json.loads(Path(str(a.grid).replace(".npz", ".json")).read_text())
    _V.update(setting=a.setting, cal=a.cal, grid=str(a.grid), grid_sha=z["sha256"][:16],
              tables=str(a.tables or a.root / "tables"), m={k: float(v) for k, v in mm.items()},
              ecal=0.0 if a.ecal_off else float(ec[a.setting]), code=code_sha(),
              ckpt_min=a.ckpt_min)  # fmt: skip
    _V["T"] = float(np.load(a.grid)["T"])
    _V["no_drift"] = a.no_drift
    _V["mains_scale"] = a.mains_scale
    if a.mains_scale != 1.0 and f"_mh{a.mains_scale:g}" not in a.tag:
        a.tag += f"_mh{a.mains_scale:g}"
    _V["omega"], _V["cal_r"] = a.omega, a.cal_r
    if a.omega and f"_om{a.omega}" not in a.tag:
        a.tag += f"_om{a.omega}_r{a.cal_r:g}"
    if a.no_drift and "nodrift" not in a.tag:
        a.tag += "_nodrift"
    if PER_MIN and f"_pm{PER_MIN}" not in a.tag:
        a.tag += f"_pm{PER_MIN}"
    tag = f"{a.setting}_m{m_of(a.setting):g}_e{_V['ecal']:g}_{a.cal}_t{a.t_run:g}{a.tag}"
    od = a.root / "runs" / tag
    od.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    if a.seed_list:
        seeds = []
        for r in a.seed_list.split(","):
            lo, _, hi = r.partition("-")
            seeds += list(range(int(lo), int(hi or lo) + 1))
    jobs = []
    for c in a.ctrls.split(","):
        variants = [(None, c)]
        if c in ("spsa", "oursF"):  # ';'-separated list of parameter pairs (tuning grids)
            src = a.spsa if c == "spsa" else a.q
            variants = []
            for pair in src.split(";"):
                extra = tuple(float(x) for x in pair.split(","))
                variants.append((extra, f"{c}_{extra[0]:g}_{extra[1]:g}"))
        for extra, nm in variants:
            for s in seeds:
                jobs.append((c, s, str(od / f"{nm}_{s:03d}.json"), a.t_run, extra))
    jobs.sort(key=lambda j: 0 if j[0] in ("oursF", "spsa") else 1)
    jobs = jobs[a.part :: a.n_parts]
    todo = [j for j in jobs if not Path(j[2]).exists()]
    prog = (
        a.root
        / "progress"
        / f"{tag}_{a.ctrls.replace(',', '-')}_s{a.seed0}_p{a.part}_{os.getpid()}.txt"
    )
    prog.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"{len(jobs)} jobs ({len(todo)} to do) {tag} code {_V['code']}", flush=True)
    prog.write_text(f"0/{len(todo)} started\n")
    with Pool(min(a.workers, max(len(todo), 1))) as pool:
        for i, (out, dt) in enumerate(pool.imap_unordered(run_one, todo)):
            msg = f"{i + 1}/{len(todo)} {Path(out).name} {dt:.0f}s ({time.time() - t0:.0f}s)"
            print(msg, flush=True)
            prog.write_text(msg + "\n")
    prog.write_text(f"DONE {len(todo)} in {time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
