"""Multi-mode CD (small and big, GKP x up to 1.3): does the linear solve fail? (closed, told hw).

Pulse layout (Phase B CDbig): balanced tones A_+1 = z(t), A_-1 = -conj(z(t)), z smooth (24 cubic
B-splines x 5 % sin^2 window, complex coefficients). Lamb-Dicke first order (simple model):
the target mode gets the displacement eta_p int z e^{i delta t} dt, spectator k gets
eta_k int z e^{i Delta_k t} dt, Delta_k = nu_k - omega_L (tone frame); target CD(x) =
exp(sigma_x x (a^dag - a)) in the frame e^{-i delta T n} (as Phase B).

Pulses per point:
  flat1   single-mode least-norm solve (target row only; ignores the spectators)
  lin     multi-mode least-norm solve (target row = x / eta_p, spectator rows = 0)
  +cal    one amplitude calibration: z -> s z, s on a grid, best full F (what a lab does)
Judge = full multi-mode model (fullmm_close; carrier, all sidebands, exact exp(i eta x), every
mode): small CD c_p 30 / K 15, big CD c_p 80 / K 45; near spectators (< 0.3 MHz) cutoff 4,
far 3. Also the same pulse on the single-mode trap (spectators removed) = beyond-LD floor of
that pulse, so spectator cost = F_single - F_multi.

Points: the fresh eval traps (points_eval_mm.jsonl), x small = theta-like U[0.1, 0.5] scaled to
CD range (x = 0.1-0.5), big x = 1.2584 (sBs) for every third point; T = T_frac x 100 us.

    python analysis/multimode_fno/cd_lin_mm.py --i 0 1 2 --tag v1
Output: $MMF_DATA/cd_lin/<tag>/<id>_<kind>.json, progress file progress_<job>.json there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis/effective_model"))
DATA = Path(os.environ.get("MMF_DATA", DATA_DIR / "multimode_fno"))
POINTS = HERE / "points_eval_mm.jsonl"
X_BIG = 1.2584
CAP = 1.7


def basis_ints(basis, T, omegas, n=4001):
    """M[r, j] = int phi_j(t) e^{i w_r t} dt (trapezoid on n points)."""
    t = np.linspace(0, T, n)
    Bw, _ = basis.mats(t / T)
    E = np.exp(1j * np.outer(omegas, t))
    return np.trapezoid(E[:, :, None] * Bw[None], t, axis=1)


def solve(basis, T, eta_p, delta, x, det_spec=()):
    """Least-norm complex coefficients c (24,) with z = Bw c."""
    om = np.r_[delta, np.asarray(det_spec, float)]
    M = basis_ints(basis, T, om)
    y = np.zeros(len(om), complex)
    y[0] = x / eta_p
    return M.conj().T @ np.linalg.solve(M @ M.conj().T, y)


def solve_cs(basis, T, tr, r, spectators=True):
    """CS (tones +-2, A_+2 = w, A_-2 = conj(w)): int w e^{2 i delta t} = i r / eta_p^2 (Lamb-Dicke
    2nd order), and = 0 at every pair frequency Delta_k + Delta_l except (p, p) (spectator and
    target-spectator two-mode squeezing), Delta_p = delta."""
    import itertools

    om = [2 * tr.delta]
    if spectators and tr.spec:
        dets = {tr.p: tr.delta}
        for k, dk in zip(tr.spec, tr.det_s(), strict=True):
            dets[k] = dk
        for k, j in itertools.combinations_with_replacement(sorted(dets), 2):
            if k == tr.p and j == tr.p:
                continue
            om.append(dets[k] + dets[j])
    # tones on the two-phonon resonance: w(t) = e^{-2 i delta t} u(t), u smooth (a 24-spline
    # envelope cannot follow e^{-2 i delta t} itself over T ~ 1-2.6 ms)
    M = basis_ints(basis, T, np.array(om) - 2 * tr.delta)
    y = np.zeros(len(om), complex)
    y[0] = 1j * r / tr.eta_p**2
    return M.conj().T @ np.linalg.solve(M @ M.conj().T, y)


def cd_target(x, delta, T, c, gate="CD"):
    from scipy.linalg import expm

    a = np.diag(np.sqrt(np.arange(1, c)), 1)
    D = expm(0.5 * x * (a @ a - a.T @ a.T)) if gate == "CS" else expm(x * (a.T - a))
    Dh = D.conj().T
    Ut = 0.5 * np.block([[D + Dh, D - Dh], [D - Dh, D + Dh]])
    nn = np.r_[np.arange(c), np.arange(c)]
    return np.exp(-1j * delta * T * nn)[:, None] * Ut


def score_cd(S, out, x, gate="CD"):
    """out (P, 2, c_p, D, C) -> list of F (mean over spectator inputs), F_gs."""
    c, K = S.c_p, S.K
    Ut = cd_target(x, S.tr.delta, S.T, c, gate)
    res = []
    for o in out:
        Fe = []
        for e, d in enumerate(S.env_d):
            blk = o[:, :, d, e * 2 * K : (e + 1) * 2 * K]  # (2, c, 2K) columns (q, n)
            got = blk.reshape(2 * c, 2 * K)
            cols = np.r_[np.arange(K), c + np.arange(K)]
            tgt = Ut[:, cols]
            Fe.append(float(abs(np.sum(tgt.conj() * got)) / (2 * K)))
        res.append(dict(F=float(np.mean(Fe)), F_gs=Fe[0], F_e=Fe))
    return res


def afun(basis, c, T, s=1.0, gate="CD", delta=0.0):
    def f(t):
        t = np.asarray(t, float)
        Bw, _ = basis.mats(t / T)
        z = s * (Bw @ c)
        if gate == "CS":
            z = z * np.exp(-2j * delta * t)
            return np.stack([z, np.conj(z)], 1)
        return np.stack([z, -np.conj(z)], 1)

    return f


def full_sim(tr, T, cp, cs, K, h, gate):
    import fullmm_close

    S = fullmm_close.FullMMClose(tr, T, c_p=cp, cs=cs, K=K, h=h, comp=False)
    if gate == "CS":  # tones at the second sidebands +-2 omega_L
        S.ph_k = np.exp(-1j * np.outer(S.tb, (2.0, -2.0)) * S.omega_L)
    return S


def run_point(task, kind, a):
    import effsim
    import jax
    import trap as TR

    tr = TR.Trap.from_dict(task["trap"])
    P = np.asarray(task["P"], float)
    rng = np.random.default_rng(task["seed"] + {"big": 7, "small": 3, "cs": 11}[kind])
    x = X_BIG if kind == "big" else float(rng.uniform(0.1, 0.5))
    gate = "CS" if kind == "cs" else "CD"
    T = (1300.0 if gate == "CS" else 100.0) * float(P[1])
    cp, K = {"big": (80, 45), "small": (30, 15), "cs": (60, 15)}[kind]
    h = a.h_cs if gate == "CS" else a.h
    basis = effsim.Basis(24)
    if gate == "CS":
        c_flat = solve_cs(basis, T, tr, x, spectators=False)
        c_lin = solve_cs(basis, T, tr, x)
    else:
        c_flat = solve(basis, T, tr.eta_p, tr.delta, x)
        c_lin = solve(basis, T, tr.eta_p, tr.delta, x, tr.det_s() if tr.spec else ())
    tg = np.linspace(0, T, 4001)
    peaks = {k: float(2 * np.abs(basis.mats(tg / T)[0] @ c).max())
             for k, c in (("flat1", c_flat), ("lin", c_lin))}  # fmt: skip
    rec = dict(task=task, kind=kind, x=x, T=T, cp=cp, K=K, peaks=peaks,
               device=str(jax.devices()[0]), res={})  # fmt: skip
    scal = np.array(a.cal_grid)
    cs = [4 if abs(dd) < TR.TWO_PI * 0.3 else 3 for dd in tr.det_s()]
    t0 = time.time()
    S = full_sim(tr, T, cp, cs, K, h, gate)
    pulses = [afun(basis, c, T, s, gate, tr.delta) for c in (c_flat, c_lin) for s in scal]
    out, _ = S.run(pulses)
    sc = score_cd(S, out, x, gate)
    rec["t_full"] = time.time() - t0
    n = len(scal)
    for j, nm in enumerate(("flat1", "lin")):
        Fs = [sc[j * n + i]["F"] for i in range(n)]
        i1 = int(np.argmin(np.abs(scal - 1.0)))
        ib = int(np.argmax(Fs))
        rec["res"][nm] = dict(F=Fs[i1], F_cal=Fs[ib], s_cal=float(scal[ib]), F_grid=Fs,
                              F_e=sc[j * n + i1]["F_e"])  # fmt: skip
    # same pulses on the single-mode trap (spectators removed): beyond-LD floor of the pulse
    single = TR.Trap([tr.nu_p], [[tr.eta_p]], 0, 0, tr.delta, "single")
    S1 = full_sim(single, T, cp, [], K, h, gate)
    out1, _ = S1.run(pulses)
    sc1 = score_cd(S1, out1, x, gate)
    for j, nm in enumerate(("flat1", "lin")):
        Fs = [sc1[j * n + i]["F"] for i in range(n)]
        rec["res"][nm]["F_single"] = Fs[int(np.argmin(np.abs(scal - 1.0)))]
        rec["res"][nm]["F_single_cal"] = max(Fs)
    print(task["id"], kind, f"x {x:.3f} N {tr.N} full {rec['t_full']:.0f}s",
          {k: (round(v["F"], 6), round(v["F_cal"], 6), round(v["F_single_cal"], 6))
           for k, v in rec["res"].items()}, flush=True)  # fmt: skip
    return rec


def summarize(tag):
    d = DATA / "cd_lin" / tag
    recs = [json.loads(f.read_text()) for f in sorted(d.glob("e*.json"))]
    import trap as TR

    rows = []
    for r in recs:
        tr = TR.Trap.from_dict(r["task"]["trap"])
        dm = float(np.min(np.abs(tr.det_s())) / TR.TWO_PI) if tr.spec else None
        for nm, v in r["res"].items():
            rows.append(dict(id=r["task"]["id"], kind=r["kind"], close=tr.kind == "radial_close",
                             N=tr.N, dmin=dm, pulse=nm, F=v["F"], F_cal=v["F_cal"],
                             F_single_cal=v["F_single_cal"],
                             spec_cost=v["F_single_cal"] - v["F_cal"],
                             peak=r["peaks"][nm]))  # fmt: skip
    table = {}
    for kind in ("small", "big", "cs"):
        for grp, sel in (("sampler", lambda x: not x["close"]), ("close", lambda x: x["close"])):
            for nm in ("flat1", "lin"):
                v = [x for x in rows if x["kind"] == kind and sel(x) and x["pulse"] == nm]
                if not v:
                    continue
                Fc = np.array([x["F_cal"] for x in v])
                sc = np.array([x["spec_cost"] for x in v])
                table[f"{kind} | {grp} | {nm}"] = dict(
                    n=len(v), F_cal_min=float(Fc.min()), F_cal_median=float(np.median(Fc)),
                    spec_cost_max=float(sc.max()), spec_cost_median=float(np.median(sc)),
                    floor_min=float(min(x["F_single_cal"] for x in v)))  # fmt: skip
    (d / "summary.json").write_text(json.dumps(dict(table=table, rows=rows), indent=1))
    for k, v in table.items():
        print(k, json.dumps(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i", type=int, nargs="*", default=[])
    ap.add_argument("--kinds", nargs="+", default=["small", "big"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--h", type=float, default=0.01)
    ap.add_argument("--h-cs", type=float, default=0.02)
    ap.add_argument("--cal-grid", type=float, nargs="+",
                    default=[0.97, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.03])  # fmt: skip
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--big-all", action="store_true", help="big CD on every point (default 1/3)")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.tag)
        return
    lines = [json.loads(s) for s in POINTS.read_text().splitlines() if s.strip()]
    out_dir = DATA / "cd_lin" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", str(os.getpid())))
    key = f"{key}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
    jobs = [(i, "small") for i in a.i if "small" in a.kinds]
    jobs += [(i, "big") for i in a.i if "big" in a.kinds and (a.big_all or i % 3 == 0)]
    jobs += [(i, "cs") for i in a.i if "cs" in a.kinds]
    prog = dict(tasks=[f"{lines[i]['id']}_{k}" for i, k in jobs], done=[], worst={}, t0=time.time())

    def write_progress(cur=None):
        prog.update(n_done=len(prog["done"]), n_total=len(jobs), current=cur,
                    elapsed_s=round(time.time() - prog["t0"]),
                    updated=time.strftime("%F %T"))  # fmt: skip
        tmp = out_dir / f"progress_{key}.json.tmp"
        tmp.write_text(json.dumps(prog, indent=1))
        tmp.replace(out_dir / f"progress_{key}.json")

    for i, kind in jobs:
        name = f"{lines[i]['id']}_{kind}"
        path = out_dir / f"{name}.json"
        if path.exists():
            prog["done"].append(name)
            write_progress()
            continue
        write_progress(name)
        rec = run_point(lines[i], kind, a)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(path)
        prog["done"].append(name)
        for nm, v in rec["res"].items():
            k = f"{kind}_{nm}_F_cal"
            prog["worst"][k] = min(prog["worst"].get(k, 1.0), v["F_cal"])
        write_progress()


if __name__ == "__main__":
    main()
