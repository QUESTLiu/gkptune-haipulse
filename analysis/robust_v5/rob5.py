# ruff: noqa: E501
"""uni_v5 robustness test for the paper (robustness figure).

Protocol = uni_v3 test 2a: hidden error, CLOSED, full
multi-ion model, 6 points per gate (small CD, large CD 'CDB', CR, CS). Two error kinds:
  drive: the ion sees (1 + e) x the drive the lab intends (= eta . Omega error)
  delta: the target mode frequency moves by e x delta, laser / AWG fixed (= detuning error)
Three cases per point and error value:
  case 1 'nom'   nominal pulse on nominal hardware (one value per point; = e 0)
  case 2 'fixed' the nominal pulse (same command) on the perturbed hardware
  case 3 'regen' uni_v5 told the perturbed parameter EXACTLY (told = true) makes a new pulse
Forms: raw net and + 20 refine steps (compiler refine rule, eff N x M model of the TOLD hardware,
physical drive), the same for every case.

Command vs physics (the CS bug of the uni_v3 run cannot recur here):
  A pulse is a Command (coef, T, gate, told delta 'awg_delta', told s_om). Its tone function is
  built ONLY from the Command (ucert.afun_phys(gate, coef, T, awg_delta, s_om_told)), never from
  the simulated trap. The simulator gets the TRUE trap and, for the drive error, a hidden scale.
  Case-2 Commands are read from the nominal record; each task asserts that they carry the nominal
  told delta and s_om and that their tone samples hash to the nominal hash.

Drive error: actual tones = (1 + e) x limit(s_om_told x command), the CR lab Stark compensation and
  the software Z are computed from the INTENDED tones (the lab does not know e). Nothing divides a
  pulse by Omega: told Omega enters the net as the input s_om = Omega / Omega_0 (5th column of P).
  Case 3: s_om_told = s_om_true = (1 + e) x s_om_nominal; physical = limit(s_om_true x new command).
Detuning error: true trap = nus[p] + e delta, delta (1 + e) (omega_L = nu_p - delta unchanged);
  scored in the TRUE frame exp(-i delta_true T n) (primary: software tracks the true mode turn)
  and in the TOLD frame exp(-i delta_told T n) (case 2 only; case 3 told = true).

Score: trace F on qubit x {n < K}, mean over spectator inputs (ground + one phonon in each
spectator), as the uni_v5 certificate (ucert.full_scores); F_gs (spectators in the ground) stored.

    python analysis/robust_v5/rob5.py --make-points       # writes points.json (no scoring)
    python analysis/robust_v5/rob5.py --worker g0          # task pool worker (resumable)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/certify/uni_v4"))
import ucert as U  # noqa: E402  (sets the other analysis paths)

CKPT = os.environ.get("ROB5_CKPT", str(ROOT / "checkpoints/fno/uni_v5/last.pkl"))
CKPT_SHA = "39f93ab899d85bbe5b15605ddca356422ca1c15ba330184b8b03b30256236d60"
DATA = Path(os.environ.get("ROB5_DATA", DATA_DIR / "robust_v5"))
POINTS = HERE / "points.json"
SMOKE = bool(os.environ.get("ROB5_SMOKE"))

GATES = ("CD", "CDB", "CR", "CS")
DRIVE_GRID = [-5, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 5]  # % (uni_v3 OMEGA_GRID without 0)
DELTA_GRID = [-2, -1, -0.5, -0.25, -0.1, -0.05, -0.025, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2]  # %
if SMOKE:
    DRIVE_GRID, DELTA_GRID = [-2, 2], [-0.5, 0.5]
REFINE = 20
SD_TRAIN = (0.95, 1.05)  # uni_v5 trained delta / delta_0
OM_TRAIN = (0.85, 1.15)  # uni_v5 trained Omega / Omega_0
SD_OK = (SD_TRAIN[0] / 0.98, SD_TRAIN[1] / 1.02)  # every case-3 told delta inside the trained range
CR_TMIN = 0.70  # uni_v5 trained CR T range 0.70-2 x 300 us
F_BAR = 0.99


def delta0():
    import umm

    return umm.TR.DELTA0


# ----------------------------------------------------------------------------- points
def make_points():
    """uni_v3 test-2 points (m12lib.sub_traps / cdb_traps, m12lib.point draw) where the trap's
    delta / delta_0 lies in SD_OK; a failing trap is replaced by the first unused trap of the same N
    (axial, not 'close') with delta / delta_0 in SD_OK, candidates = the remaining meeting-12 traps
    (m12lib.traps order), then the certificate pool in file order. Gate parameter and T: m12lib.point
    (uni_v3 rule, trap seed); CR T raised to CR_TMIN x native if below. s_om = 1."""
    import m12lib as L

    if POINTS.exists():
        raise SystemExit(f"{POINTS} exists: points are pre-registered, not regenerated")
    pool = [r for r in L._rows() if r["set"] != "close" and r["trap"]["kind"] == "axial"]
    m12 = L.traps()
    cand = m12 + [r for r in pool if r["id"] not in {q["id"] for q in m12}]

    def ok(r):
        return SD_OK[0] <= r["trap"]["delta"] / delta0() <= SD_OK[1]

    out = []
    for g in GATES:
        base = L.cdb_traps() if g == "CDB" else L.sub_traps()
        used = {r["id"] for r in base if ok(r)}
        for r0 in base:
            r, repl = r0, None
            if not ok(r0):
                N = r0["trap"]["meta"]["N"]
                r = next(
                    c for c in cand if c["trap"]["meta"]["N"] == N and ok(c) and c["id"] not in used
                )
                used.add(r["id"])
                repl = r0["id"]
            tr, x, tf, tb = L.point(r, g)
            tf_drawn = tf
            if g == "CR":
                tf = max(tf, CR_TMIN)
            out.append(dict(id=f"{r['id']}_{g}", tid=r["id"], gate=g, N=tr.N, x=x, Tf=tf, Tf_drawn=tf_drawn,
                            T=U.NAT[g] * tf, T_best_m12=tb, s_om=1.0, s_delta=tr.delta / delta0(),
                            replaces=repl, uni_v3_point=repl is None and abs(tf - tf_drawn) < 1e-12,
                            trap=r["trap"]))  # fmt: skip
    POINTS.write_text(json.dumps(dict(rule=make_points.__doc__, sd_ok=SD_OK, points=out), indent=1))
    return out


def pts():
    return json.loads(POINTS.read_text())["points"]


def prow(pid):
    return next(p for p in pts() if p["id"] == pid)


# ----------------------------------------------------------------------------- hardware / commands
def perturb(tr, s_om, kind, e):
    """True hardware (trap, s_om, hidden drive scale) for error e (fraction)."""
    if kind == "drive":
        return tr, s_om * (1.0 + e), 1.0 + e  # true Omega; case-2 hidden scale = true / told
    d = tr.to_dict()
    nus = np.asarray(d["nus"], float)
    nus[tr.p] += e * tr.delta  # mode moves, laser fixed: omega_L = nu_p - delta unchanged
    d["nus"], d["delta"] = nus.tolist(), tr.delta * (1 + e)
    t2 = U.trap_of(dict(trap=d))
    assert abs(t2.omega_L - tr.omega_L) < 1e-12
    return t2, s_om, 1.0


def in_range(g, x, Tf, tr, s_om):
    """Is (x, T, told hw) inside uni_v5's trained input range?"""
    sd = tr.delta / delta0()
    lo, hi = U.XR[g]
    ok = (
        SD_TRAIN[0] - 1e-9 <= sd <= SD_TRAIN[1] + 1e-9
        and OM_TRAIN[0] - 1e-9 <= s_om <= OM_TRAIN[1] + 1e-9
    )
    ok = ok and lo - 1e-9 <= x <= hi + 1e-9
    if g == "CR":
        return bool(ok and CR_TMIN - 1e-9 <= Tf <= 2.0 + 1e-9), None
    tb = U.tbest(g, x, tr, s_om)
    tlo = max(0.85 * tb, U.FLOOR_US / U.NAT[g])
    return bool(ok and tlo - 1e-9 <= Tf <= 2.0 + 1e-9), float(tb)


def command(g, coef, T, awg_delta, s_om_told):
    return dict(
        gate=g,
        coef=np.asarray(coef, float),
        T=float(T),
        awg_delta=float(awg_delta),
        s_om=float(s_om_told),
    )


def afun_cmd(cmd):
    """INTENDED physical tones of a Command (built only from the Command)."""
    return U.afun_phys(cmd["gate"], cmd["coef"], cmd["T"], cmd["awg_delta"], cmd["s_om"])


def cmd_hash(cmd, n=257):
    t = np.linspace(0.0, cmd["T"], n)
    a = np.round(np.asarray(afun_cmd(cmd)(t)), 12)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


_SIM = {}


def simulator(g, tr_true, T):
    """Full multi-ion model for the TRUE trap (as ucert.full_run); cached per (gate, trap, T)."""
    import fullmm_close

    key = (g, json.dumps(tr_true.to_dict(), sort_keys=True), round(T, 9))
    if key not in _SIM:
        _SIM.clear()
        c, K = U.cutoff(g)
        cs = U.cs_of(tr_true)
        if g == "CR":
            S = fullmm_close.FullMMClose(tr_true, T, c_p=c, cs=cs, K=K, h=0.01)
        else:
            S = fullmm_close.FullMMClose(tr_true, T, c_p=c, cs=cs, K=K, h=0.01, comp=False)
            if g == "CS":
                S.ph_k = np.exp(-1j * np.outer(S.tb, (2.0, -2.0)) * S.omega_L)
        _SIM[key] = (S, cs)
    return _SIM[key]


def simulate(g, tr_true, T, cmds, hidden_scale):
    """Outputs (P, 2, c, D, C): actual tones = hidden_scale x intended tones; compensation phase and
    software Z from the intended tones."""
    import jax.numpy as jnp

    S, cs = simulator(g, tr_true, T)
    fs, PT = [], []
    for cmd in cmds:
        assert cmd["gate"] == g and abs(cmd["T"] - T) < 1e-9
        f, pt = S.fB(afun_cmd(cmd))
        fs.append(hidden_scale * np.asarray(f))
        PT.append(pt)
    out = np.array(S._prop(jnp.asarray(np.stack(fs))))
    sz = np.array([1.0, -1.0])
    for i, pt in enumerate(PT):
        out[i] *= np.exp(-0.5j * pt * sz)[:, None, None, None]
    return S, out, cs


def scores(S, out, g, x, delta_frame):
    """ucert.full_scores with an explicit frame delta (target exp(-i delta_frame T n) U)."""
    c, K = S.c_p, S.K
    Ut = U.target_full(g, x, float(delta_frame), S.T, c)
    tg = Ut[:, np.r_[np.arange(K), c + np.arange(K)]]
    s4 = np.r_[0:4, K : K + 4]
    res = []
    for o in out:
        Fe, F4e = [], []
        for e, d in enumerate(S.env_d):
            blk = o[:, :, d, e * 2 * K : (e + 1) * 2 * K].reshape(2 * c, 2 * K)
            ov = np.sum(tg.conj() * blk, axis=0)
            Fe.append(float(abs(ov.sum()) / (2 * K)))
            F4e.append(float(abs(ov[s4].sum()) / 8))
        res.append(dict(F=float(np.mean(Fe)), F_gs=Fe[0], F4=float(np.mean(F4e))))
    return res


# ----------------------------------------------------------------------------- synthesizer
def synth(g, x, Tf, tr_told, s_om_told):
    """uni_v5 raw + 20 refine for the TOLD hardware. Returns coefs, eff F (complex64 loss), times."""
    import jax
    import m12lib as M
    import umm

    from qctrl.compiler.effmodel import jax_loss

    T = U.NAT[g] * Tf
    P = umm.P_of([x], [Tf], [tr_told], [s_om_told])[0]
    c0, t_net = U.net_coef(CKPT, P, tr_told, g)
    t0 = time.perf_counter()
    m = U.eff_model(dict(gate=g, trap=tr_told.to_dict()))
    vg, _ = jax_loss(m, T, x, U.amp_fn_om(g, tr_told.delta, s_om_told), U.NS, "complex64")
    jax.block_until_ready(vg(np.asarray(c0, np.float32)))
    t_build = time.perf_counter() - t0
    _, _, sn, hist = M.refine_rule(vg, c0, REFINE, snaps=(0, REFINE))
    return dict(raw=np.asarray(c0, float), r20=sn[REFINE][0]), dict(
        F_eff_raw=hist[0][2],
        F_eff_r20=hist[-1][2],
        t_net=t_net,
        t_build=t_build,
        t_r20=sn[REFINE][1],
    )


# ----------------------------------------------------------------------------- tasks
def name_nom(pid):
    return f"nom/{pid}"


def name_scan(pid, kind, e_pct):
    return f"{kind}/{pid}_{e_pct:+g}"


def done(name):
    return (DATA / f"{name}.json").exists()


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def write_json(name, rec):
    p = DATA / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(p)


def claim(name, me):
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
        if time.time() - p.stat().st_mtime > 30 * 3600:
            p.write_text(me)
            return True
        return False


def task_nom(pid):
    p = prow(pid)
    g, x, Tf, T = p["gate"], p["x"], p["Tf"], p["T"]
    tr = U.trap_of(p)
    rng_ok, tb = in_range(g, x, Tf, tr, p["s_om"])
    coefs, info = synth(g, x, Tf, tr, p["s_om"])
    cmds = {k: command(g, v, T, tr.delta, p["s_om"]) for k, v in coefs.items()}
    t0 = time.perf_counter()
    S, out, cs = simulate(g, tr, T, list(cmds.values()), 1.0)
    sc = scores(S, out, g, x, tr.delta)
    return dict(id=pid, gate=g, N=p["N"], x=x, Tf=Tf, T=T, T_best=tb, in_range=rng_ok, s_om=p["s_om"],
                delta_told=tr.delta, cs=cs, info=info, t_judge=time.perf_counter() - t0,
                F={k: s for k, s in zip(cmds, sc, strict=True)},
                cmd_hash={k: cmd_hash(c) for k, c in cmds.items()},
                coefs={k: v.tolist() for k, v in coefs.items()}, ckpt_sha=CKPT_SHA,
                device=_dev(), host=socket.gethostname())  # fmt: skip


def task_scan(pid, kind, e_pct):
    p = prow(pid)
    nom = load(name_nom(pid))
    g, x, Tf, T = p["gate"], p["x"], p["Tf"], p["T"]
    tr = U.trap_of(p)
    e = e_pct / 100.0
    tr_true, s_om_true, hidden = perturb(tr, p["s_om"], kind, e)
    if kind == "drive":
        assert (
            abs(s_om_true - p["s_om"] * (1 + e)) < 1e-12
            and abs(hidden * p["s_om"] - s_om_true) < 1e-12
        )
    else:
        assert (
            hidden == 1.0
            and s_om_true == p["s_om"]
            and abs(tr_true.delta - tr.delta * (1 + e)) < 1e-15
        )
    # case 2: the NOMINAL commands (told hw = nominal), read from the nominal record
    fixed = {
        k: command(g, nom["coefs"][k], T, nom["delta_told"], nom["s_om"]) for k in ("raw", "r20")
    }
    for k, c in fixed.items():
        assert c["awg_delta"] == tr.delta and c["s_om"] == p["s_om"], (
            "case-2 command must carry the nominal tell"
        )
        assert cmd_hash(c) == nom["cmd_hash"][k], "case-2 command differs from the nominal pulse"
    # case 3: told = true
    rng_ok, tb = in_range(g, x, Tf, tr_true, s_om_true)
    coefs, info = synth(g, x, Tf, tr_true, s_om_true)
    regen = {k: command(g, v, T, tr_true.delta, s_om_true) for k, v in coefs.items()}
    t0 = time.perf_counter()
    S2, out2, cs = simulate(g, tr_true, T, list(fixed.values()), hidden)  # hidden error
    S3, out3, _ = simulate(g, tr_true, T, list(regen.values()), 1.0)  # told = true: no hidden part
    t_judge = time.perf_counter() - t0
    f2 = scores(S2, out2, g, x, tr_true.delta)
    f2o = scores(S2, out2, g, x, tr.delta)
    f3 = scores(S3, out3, g, x, tr_true.delta)
    return dict(id=pid, gate=g, N=p["N"], kind=kind, e_pct=e_pct, x=x, Tf=Tf, T=T,
                delta_told_nominal=tr.delta, delta_true=tr_true.delta, s_om_nominal=p["s_om"], s_om_true=s_om_true,
                hidden_drive_scale=hidden, case3_in_range=rng_ok, case3_T_best=tb, info3=info, t_judge=t_judge,
                fixed_true_frame={k: s for k, s in zip(fixed, f2, strict=True)},
                fixed_told_frame={k: s for k, s in zip(fixed, f2o, strict=True)},
                regen={k: s for k, s in zip(regen, f3, strict=True)},
                awg_delta=dict(fixed=[c["awg_delta"] for c in fixed.values()], regen=[c["awg_delta"] for c in regen.values()]),
                coefs_regen={k: v.tolist() for k, v in coefs.items()}, ckpt_sha=CKPT_SHA,
                device=_dev(), host=socket.gethostname())  # fmt: skip


def _dev():
    import jax

    return str(jax.devices()[0])


def cost(p):
    base = {"CR": 1.0, "CD": 0.05, "CDB": 4.0, "CS": 0.6}[p["gate"]]
    return base * p["T"] / U.NAT[p["gate"]] * p["N"] ** 2


def task_list():
    out = []
    P = sorted(pts(), key=lambda p: -cost(p))
    for p in P:
        out.append((name_nom(p["id"]), ("nom", p["id"]), [], p["gate"]))
    for p in P:
        for kind, grid in (("drive", DRIVE_GRID), ("delta", DELTA_GRID)):
            for e in grid:
                out.append(
                    (
                        name_scan(p["id"], kind, e),
                        ("scan", p["id"], kind, e),
                        [name_nom(p["id"])],
                        p["gate"],
                    )
                )
    return out


def run(spec):
    return task_nom(spec[1]) if spec[0] == "nom" else task_scan(*spec[1:])


def worker(me, only=None, max_tasks=10**9):
    import jax

    jax.config.update("jax_enable_x64", True)
    from hashlib import sha256

    assert sha256(Path(CKPT).read_bytes()).hexdigest() == CKPT_SHA, "checkpoint sha256 mismatch"
    tasks = [t for t in task_list() if only is None or t[3] in only]
    pf = DATA / f"progress_{me}.json"
    prog = dict(worker=me, n_total=len(tasks), done_here=[], failed=[], t0=time.time())

    def wp(cur=None):
        prog.update(
            current=cur, n_done_pool=sum(done(t[0]) for t in tasks), updated=time.strftime("%F %T")
        )
        pf.parent.mkdir(parents=True, exist_ok=True)
        tmp = pf.with_suffix(".tmp")
        tmp.write_text(json.dumps(prog, indent=1))
        tmp.replace(pf)

    n_run, fails = 0, {}
    while n_run < max_tasks:
        todo = [t for t in tasks if not done(t[0])]
        if not todo:
            break
        picked = None
        for t in todo:
            if fails.get(t[0], 0) >= 2:
                continue
            if all(done(d) for d in t[2]) and claim(t[0], me):
                picked = t
                break
        if picked is None:
            if all(fails.get(t[0], 0) >= 2 for t in todo):
                break
            wp("waiting")
            time.sleep(60)
            continue
        name = picked[0]
        wp(name)
        t0 = time.time()
        try:
            rec = run(picked[1])
        except Exception:  # noqa: BLE001
            fails[name] = fails.get(name, 0) + 1
            prog["failed"].append(dict(name=name, err=traceback.format_exc()[-1500:]))
            print("FAILED", name, traceback.format_exc(), flush=True)
            continue
        rec["wall_s"] = time.time() - t0
        write_json(name, rec)
        n_run += 1
        prog["done_here"].append(dict(name=name, wall_s=round(rec["wall_s"])))
        print(name, f"{rec['wall_s']:.0f}s", _brief(rec), flush=True)
        wp()
    wp("finished")


def _brief(rec):
    if "fixed_true_frame" in rec:
        return dict(
            fixed=round(rec["fixed_true_frame"]["r20"]["F"], 5),
            regen=round(rec["regen"]["r20"]["F"], 5),
        )
    return {k: round(v["F"], 5) for k, v in rec["F"].items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-points", action="store_true")
    ap.add_argument("--worker")
    ap.add_argument("--gates", nargs="*", default=None)
    ap.add_argument("--max-tasks", type=int, default=10**9)
    a = ap.parse_args()
    if a.make_points:
        for q in make_points():
            print(q["id"], f"N {q['N']} x {q['x']:.4f} Tf {q['Tf']:.4f} T {q['T']:.2f} sd {q['s_delta']:.4f}",
                  "replaces", q["replaces"], "uni_v3", q["uni_v3_point"])  # fmt: skip
    elif a.worker:
        worker(a.worker, a.gates, a.max_tasks)
