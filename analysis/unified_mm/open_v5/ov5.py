# ruff: noqa: E501
"""Open (ETH noise) test of the unified net for ALL gates: CD, big CD (CDB), CR, CS.

Model: the unified multi-ion net (uni_v5; smoke test on uni_v4), trained CLOSED. Told hw (told = true):
eta, delta in the trap, Omega as s_om = Omega / Omega_0, a REAL net input (never used to divide the
pulse). Physical drive = s_om x command, then the per-tone limit |A_k| <= 0.85 (1.7 rad/us), for every
method (spd.amp_s), so the cap is 1.7 min(1, s_om) in physical units.

Points (points.json, SEED, NEW traps never used anywhere): NTRAP axial traps N 2-4, one point per gate
per trap (gate parameter and T drawn as analysis/speed_final/spd.py: CR theta U[0.1, 0.5], T log-U[0.7,
2] x 300 us; CD x log-U[0.05, 0.5]; CDB x U[0.5, 1.3]; CS r U[0.01, 0.5]; CD / CDB / CS T log-U[lo, 2] x
native with lo = max(0.85 T_best(x, s_om = 0.9), 10 us) so all three s_om share one T), each at told
s_om in S_OMS = (0.9, 1.0, 1.1).

Noise: effective N x M model (compiler EffModel) + ETH noise x k on the target mode and the spin
(analysis/figures_meeting12/unified/effopen.py: motional dephasing 9.7 Hz, heating 10 / s, spin T2
1.7 ms; spectators in the ground state, no noise on them). Scored at k = 0 (closed eff, F_gs), 0.3, 1.
Trace F of the channel on qubit x {n < K}: CR, CD c 30 / K 15, CS c 60 / K 15, CDB c 80 / K 45.

Methods (per point, per k in KOPT = (1, 0.3)):
  raw        net pulse of each checkpoint (CKPTS, e.g. best and last)
  o5, o50    + 5 / + 50 open refine = L-BFGS on the open loss at that k, started from the raw net pulse
  og_<ck>    the same L-BFGS run continued to IT_NET[gate] iterations = open GRAPE warm from the net
  og_rnd     open GRAPE from a random smooth start (tone peak 1.0), IT_RND[gate] iterations (not for
             big CD: random starts do not converge there, smoke test F 0.07)
  ogrape     best of all open GRAPE runs at that k (picked by the scored open F at that k)
Big CD (c 80 / K 45): the open L-BFGS loss is a proxy, c 50 / K 12 (memory: a c 80 / K 15 gradient
already needs > 16 GB); every big-CD pulse is then SCORED at c 80 / K 45 (complex64). Other gates
optimise and score in the same model (score in complex128).

Resumable: one task = one json (done = file exists; claims per worker); a long L-BFGS run saves its
state (best pulse, iteration, elapsed) every SAVE_S s and restarts from the best pulse after an
interruption (L-BFGS memory lost; counted in n_resume). Progress: $OV5_DATA/progress_<worker>.json.

    python analysis/unified_mm/open_v5/ov5.py --make-points
    python analysis/unified_mm/open_v5/ov5.py --worker g0
    python analysis/unified_mm/open_v5/ov5.py --summary
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT / "analysis/speed_final", ROOT / "analysis/figures_meeting12/unified"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import spd  # noqa: E402

L, EF, umm, TR = spd.L, spd.EF, spd.umm, spd.TR
GOF, NAT = spd.GOF, spd.NAT
DATA = Path(os.environ.get("OV5_DATA", Path(os.environ.get("DATA_DIR", "data")) / "open_v5"))
POINTS = Path(os.environ.get("OV5_POINTS", HERE / "points.json"))
OUTD = Path(os.environ.get("OV5_OUT", HERE))
SEED = 20261206
NTRAP = int(os.environ.get("OV5_NTRAP", "6"))
GATES = ("CR", "CD", "CS", "CDB")
S_OMS = (0.9, 1.0, 1.1)
KS = (0.0, 0.3, 1.0)
KOPT = tuple(float(k) for k in os.environ.get("OV5_KOPT", "1,0.3").split(","))
SNAPS = (5, 50)
IT_NET = {"CR": 100, "CD": 100, "CS": 100, "CDB": 100}
IT_RND = {
    "CR": 150,
    "CD": 150,
    "CS": 100,
    "CDB": 0,
}  # big CD: random starts do not converge (smoke: F 0.07)
for _kv in os.environ.get("OV5_IT", "").split():  # e.g. "CR=3 CD=3" (smoke)
    _g, _v = _kv.split("=")
    IT_NET[_g] = IT_RND[_g] = int(_v)
SNAPS_EFF = {g: tuple(s for s in SNAPS if s <= IT_NET[g]) for g in GATES}
C_OPT_CDB, K_OPT_CDB = 50, 12  # big-CD open L-BFGS proxy (16 GB GPUs); scored at c 80 / K 45
SAVE_S = 120.0


def ckpts():
    """{tag: path}; the first is the main one. OV5_CKPTS='best=/p/best.pkl,last=/p/last.pkl'."""
    s = os.environ.get("OV5_CKPTS", f"best={ROOT / 'checkpoints/fno/uni_v5/best.pkl'}")
    return dict(
        kv.split("=", 1) for kv in s.replace("+", ",").split(",")
    )  # "+" also separates


# ----------------------------------------------------------------------------- points
def make_points():
    import gen_points as GP

    rng = np.random.default_rng(SEED)
    pts = []
    Ns = (2, 2, 3, 3, 4, 4, 2, 3, 4)[:NTRAP]
    for k, N in enumerate(Ns):
        while True:
            tr = GP.draw_trap(
                rng,
                N,
                float(rng.uniform(0.85, 1.15)),
                float(rng.uniform(0.95, 1.05)),
                kinds=("axial",),
            )
            if all(
                L.eff_model(tr.to_dict(), g, 0.3 if g != "CDB" else 1.0).S == 1
                for g in ("CR", "CS")
            ):
                break
        tid = f"o{k:02d}"
        for g in GATES:
            if g == "CR":
                x = float(rng.uniform(0.1, 0.5))
            elif g == "CD":
                x = float(np.exp(rng.uniform(np.log(0.05), np.log(0.5))))
            elif g == "CDB":
                x = float(rng.uniform(0.5, 1.3))
            else:
                x = float(rng.uniform(0.01, 0.5))
            lo = spd.t_lo(g, x, tr, min(S_OMS))
            Tf = float(np.exp(rng.uniform(np.log(lo), np.log(2.0))))
            pts.append(dict(id=f"{tid}_{g}", tid=tid, gate=g, N=N, trap=tr.to_dict(), x=x, Tf=Tf, T=NAT[GOF[g]] * Tf,
                            Tf_lo=lo, seed=SEED + 100 * k + GATES.index(g)))  # fmt: skip
    POINTS.write_text(
        json.dumps(
            dict(note=f"open_v5 points, seed {SEED}, axial, each at s_om {S_OMS}", points=pts),
            indent=0,
        )
    )
    return pts


_PTS = None


def point(pid):
    global _PTS
    if _PTS is None:
        _PTS = {p["id"]: p for p in json.loads(POINTS.read_text())["points"]}
    return _PTS[pid]


# ----------------------------------------------------------------------------- physics
_CACHE = {}


def setup(p_, s):
    """Open loss for optimising (complex64; CDB with K_OPT_CDB) and a scorer at every k."""
    import effopen as EO
    import jax
    import jax.numpy as jnp

    from qctrl.compiler.effmodel import EffModel
    from qctrl.compiler.trap import Trap as CTrap

    key = (p_["id"], s)
    if key in _CACHE:
        return _CACHE[key]
    _CACHE.clear()
    gate = p_["gate"]
    tr = TR.Trap.from_dict(p_["trap"])
    x, T = p_["x"], p_["T"]
    amp = spd.amp_s(gate, tr.delta, s)
    t0 = time.perf_counter()
    m = L.eff_model(p_["trap"], gate, x)
    if gate == "CDB":
        mo = EffModel(CTrap.from_dict(p_["trap"]), "CD", c=C_OPT_CDB, K=K_OPT_CDB, R=0.9, L=2)
    else:
        mo = m
    t_build = time.perf_counter() - t0
    big = dict(chunk=10, remat_step=True) if gate in ("CDB", "CS") else {}  # memory (16 GB GPUs)
    loss = jax.jit(EO.open_loss(mo, T, x, amp, L.NS, "complex64", **big))
    sdt = "complex64" if gate == "CDB" else "complex128"
    ls = jax.jit(EO.open_loss(m, T, x, amp, L.NS, sdt))
    fdt = jnp.float32 if sdt == "complex64" else jnp.float64
    nzs = {k: jnp.asarray(EO.noise_vec(k), fdt) for k in KS}

    def score(cf):
        return {str(k): float(1 - ls(jnp.asarray(cf, fdt), nzs[k])) for k in KS}

    def loss_k(k):
        nz = jnp.asarray(EO.noise_vec(k), jnp.float32)
        return lambda cf: loss(cf, nz)

    _CACHE[key] = (score, loss_k, t_build, sdt)
    return _CACHE[key]


def net_raw(ck, p_, s):
    tr = TR.Trap.from_dict(p_["trap"])
    P = umm.P_of([p_["x"]], [p_["Tf"]], [tr], [s])[0]
    c, t_net = EF.net(ck)(P, tr, GOF[p_["gate"]])
    return np.asarray(c, float), t_net


def lbfgs_resumable(loss1, c0, iters, snaps, stp, save_every=SAVE_S):
    """optax L-BFGS (zoom line search), best iterate; snapshots {i: (coef, t, F)}; state file stp
    (restart from the best pulse after an interruption)."""
    import jax
    import jax.numpy as jnp
    import optax

    S = pickle.loads(stp.read_bytes()) if stp.exists() else None
    opt = optax.lbfgs()
    vag = optax.value_and_grad_from_state(loss1)

    @jax.jit
    def step(p, st):
        v, g = vag(p, state=st)
        up, st = opt.update(g, st, p, value=v, grad=g, value_fn=loss1)
        return optax.apply_updates(p, up), st, v

    if S is None:
        S = dict(
            i=0,
            el=0.0,
            best=np.inf,
            bestp=np.asarray(c0, np.float32),
            snaps={},
            hist=[],
            n_resume=0,
            t_compile=None,
        )
    else:
        S["n_resume"] += 1
    p = jnp.asarray(S["bestp"], jnp.float32)
    st = opt.init(p)
    tc = time.perf_counter()
    jax.block_until_ready(step(p, st))
    if S["t_compile"] is None:
        S["t_compile"] = time.perf_counter() - tc
    t0, el0, last = time.perf_counter(), S["el"], time.perf_counter()
    i = S["i"]
    while True:
        if i == iters:
            v = float(jax.jit(loss1)(p))
        else:
            pn, st, v = step(p, st)
            v = float(v)
        el = el0 + time.perf_counter() - t0
        if np.isfinite(v) and v < S["best"]:
            S["best"], S["bestp"] = v, np.asarray(p)
        S["hist"].append((i, round(el, 3), 1 - S["best"]))
        if i in snaps:
            S["snaps"][i] = (np.asarray(S["bestp"], float), el, 1 - S["best"])
        if i == iters:
            break
        p = pn
        i += 1
        S["i"], S["el"] = i, el
        if time.perf_counter() - last > save_every:
            tmp = stp.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(S))
            tmp.replace(stp)
            last = time.perf_counter()
    return S


# ----------------------------------------------------------------------------- tasks
def task_name(kind, pid, s, start=None, k=None):
    b = f"{kind}/{pid}@{s:g}"
    return b if start is None else f"{b}/{start}_k{k:g}"


def tasks():
    out = []
    cks = list(ckpts())
    ps = json.loads(POINTS.read_text())["points"]
    cost = {"CDB": 0, "CS": 1, "CR": 2, "CD": 3}
    ps = sorted(ps, key=lambda q: (cost[q["gate"]], -q["N"], q["id"]))
    for q in ps:
        for s in S_OMS:
            out.append((task_name("raw", q["id"], s), "raw", (q["id"], s), []))
    for q in ps:
        for s in S_OMS:
            for k in KOPT:
                for st in cks + (["rnd"] if IT_RND[q["gate"]] else []):
                    out.append(
                        (
                            task_name("opt", q["id"], s, st, k),
                            "opt",
                            (q["id"], s, st, k),
                            [task_name("raw", q["id"], s)],
                        )
                    )
    return out


def run_raw(args):
    import jax

    pid, s = args
    p_ = point(pid)
    score, _, t_build, sdt = setup(p_, s)
    rec = dict(id=pid, gate=p_["gate"], N=p_["N"], x=p_["x"], T=p_["T"], Tf=p_["Tf"], s_om=s, score_dtype=sdt,
               device=str(jax.devices()[0].device_kind), t_build=t_build, raw={})  # fmt: skip
    for tag, ck in ckpts().items():
        c, t_net = net_raw(ck, p_, s)
        tr = TR.Trap.from_dict(p_["trap"])
        at, jump = spd.smooth_of(p_["gate"], c, p_["T"], tr, s)
        rec["raw"][tag] = dict(ckpt=ck, F=score(c), t_net=t_net, peak=spd.peak_of(p_["gate"], c, p_["T"], tr, s),
                               at_cap=at, jump=jump, coef=np.round(c, 7).tolist())  # fmt: skip
    return rec


def run_opt(args, stp):
    import jax

    pid, s, start, k = args
    p_ = point(pid)
    gate = p_["gate"]
    score, loss_k, t_build, sdt = setup(p_, s)
    tr = TR.Trap.from_dict(p_["trap"])
    if start == "rnd":
        c0 = EF.rand_coef(
            np.random.default_rng(int(p_["seed"]) + 77 + int(100 * s)),
            GOF[gate],
            1.0,
            p_["T"],
            tr.delta,
        )
        iters, snaps = IT_RND[gate], ()
    else:
        r = L.load(task_name("raw", pid, s))
        c0 = np.asarray(r["raw"][start]["coef"])
        iters, snaps = IT_NET[gate], SNAPS_EFF[gate]
    S = lbfgs_resumable(loss_k(k), c0, iters, set(snaps), stp)
    res = {}
    for i, (cf, el, Fo) in sorted(S["snaps"].items()):
        res[f"o{i}"] = dict(F=score(cf), t=el, F_opt=Fo, coef=np.round(cf, 7).tolist())
    cf = np.asarray(S["bestp"], float)
    res["final"] = dict(
        F=score(cf), t=S["el"], F_opt=1 - S["best"], iters=S["i"], coef=np.round(cf, 7).tolist()
    )
    hist = S["hist"]
    return dict(id=pid, gate=gate, N=p_["N"], x=p_["x"], T=p_["T"], s_om=s, start=start, k_opt=k, score_dtype=sdt,
                k_opt_model=[C_OPT_CDB, K_OPT_CDB] if gate == "CDB" else None, device=str(jax.devices()[0].device_kind),
                host=os.uname().nodename, t_build=t_build, t_compile=S["t_compile"], n_resume=S["n_resume"],
                res=res, hist=hist[:: max(1, len(hist) // 80)])  # fmt: skip


def done(name):
    return (DATA / f"{name}.json").exists()


def worker(me, only_gates=None, max_tasks=10**9):
    import jax

    jax.config.update("jax_enable_x64", True)
    L.DATA = DATA
    ts = [t for t in tasks() if only_gates is None or point(t[2][0])["gate"] in only_gates]
    pf = DATA / f"progress_{me}.json"
    prog = dict(worker=me, n_total=len(ts), done_here=[], failed=[], t0=time.time())

    def wp(cur=None):
        prog.update(
            current=cur, n_done_pool=sum(done(t[0]) for t in ts), updated=time.strftime("%F %T")
        )
        pf.parent.mkdir(parents=True, exist_ok=True)
        tmp = pf.with_suffix(".tmp")
        tmp.write_text(json.dumps(prog, indent=1))
        tmp.replace(pf)

    n_run, fails = 0, {}
    while n_run < max_tasks:
        todo = [t for t in ts if not done(t[0])]
        if not todo:
            break
        picked = None
        for t in todo:
            if fails.get(t[0], 0) >= 2:
                continue
            if all(done(d) for d in t[3]) and L.claim(t[0], me):
                picked = t
                break
        if picked is None:
            if all(fails.get(t[0], 0) >= 2 for t in todo):
                break
            wp("waiting")
            time.sleep(60)
            continue
        name, kind, args, _ = picked
        wp(name)
        t0 = time.time()
        stp = DATA / f"{name}.state.pkl"
        stp.parent.mkdir(parents=True, exist_ok=True)
        try:
            rec = run_raw(args) if kind == "raw" else run_opt(args, stp)
        except Exception:  # noqa: BLE001
            fails[name] = fails.get(name, 0) + 1
            prog["failed"].append(dict(name=name, err=traceback.format_exc()[-1500:]))
            print("FAILED", name, traceback.format_exc(), flush=True)
            continue
        rec["wall_s"] = time.time() - t0
        out = DATA / f"{name}.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(out)
        stp.unlink(missing_ok=True)
        n_run += 1
        prog["done_here"].append(dict(name=name, wall_s=round(rec["wall_s"])))
        print(time.strftime("%H:%M:%S"), name, f"{rec['wall_s']:.0f}s", flush=True)
        wp()
    wp("finished")


# ----------------------------------------------------------------------------- summary
def summary():
    """numbers.md + summary.json in HERE: per gate, per optimisation k, worst / median over points
    (all s_om, and per s_om); times on the device of the runs."""
    ps = json.loads(POINTS.read_text())["points"]
    cks = list(ckpts())
    rows, times = {}, {}

    def add(gate, k, s, meth, F):
        rows.setdefault((gate, k), {}).setdefault(meth, {}).setdefault(s, []).append(F)

    devs = set()
    n_missing = 0
    for q in ps:
        for s in S_OMS:
            fr = DATA / f"{task_name('raw', q['id'], s)}.json"
            if not fr.exists():
                n_missing += 1
                continue
            r = json.loads(fr.read_text())
            for k in KOPT:
                kk = str(float(k))
                for t in cks:
                    add(q["gate"], k, s, f"raw {t}", r["raw"][t]["F"][kk])
                    add(q["gate"], k, s, f"raw {t} (closed eff, k 0)", r["raw"][t]["F"]["0.0"])
                og = []
                for st in cks + ["rnd"]:
                    fo = DATA / f"{task_name('opt', q['id'], s, st, k)}.json"
                    if not fo.exists():
                        n_missing += 1
                        continue
                    o = json.loads(fo.read_text())
                    devs.add(o["device"])
                    res = o["res"]
                    for sn in ("o5", "o50"):
                        if sn in res:
                            add(q["gate"], k, s, f"+ {sn[1:]} open refine ({st})", res[sn]["F"][kk])
                            times.setdefault((q["gate"], f"+ {sn[1:]} open ({st})"), []).append(
                                res[sn]["t"]
                            )
                    add(q["gate"], k, s, f"open GRAPE from {'net ' + st if st != 'rnd' else 'random start'} ({res['final']['iters']} it.)",
                        res["final"]["F"][kk])  # fmt: skip
                    times.setdefault((q["gate"], f"open GRAPE ({st})"), []).append(
                        res["final"]["t"]
                    )
                    times.setdefault((q["gate"], "L-BFGS jit compile"), []).append(o["t_compile"])
                    og.append((res["final"]["F_opt"], res["final"]["F"]))
                if og:
                    add(
                        q["gate"],
                        k,
                        s,
                        "open GRAPE best of starts",
                        max(og, key=lambda z: z[1][kk])[1][kk],
                    )
                    add(
                        q["gate"],
                        k,
                        s,
                        "open GRAPE best of starts (closed eff, k 0)",
                        max(og, key=lambda z: z[1][kk])[1]["0.0"],
                    )
    out = dict(
        points=len(ps),
        s_om=S_OMS,
        ckpts=ckpts(),
        devices=sorted(devs),
        n_missing=n_missing,
        tables={},
    )
    lines = ["# open_v5 numbers (ETH noise x k, eff model)\n",
             f"Checkpoints: {ckpts()}. Points: {len(ps)} (one per gate per trap) x s_om {S_OMS}. "
             f"Missing task files: {n_missing}. Device: {', '.join(sorted(devs))}.\n",
             "F = trace F of the channel on qubit x {n < K} (CR, CD, CS K 15; big CD K 45). "
             "Each optimisation runs at the k of its table and is scored at that k. worst / median.\n"]  # fmt: skip
    for (gate, k), meths in sorted(rows.items(), key=lambda z: (GATES.index(z[0][0]), -z[0][1])):
        lines.append(f"\n### {gate}, k {k:g} ({'ETH' if k == 1 else f'{k:g} x ETH'})\n")
        lines.append("| method | all s_om | " + " | ".join(f"s_om {s:g}" for s in S_OMS) + " |")
        lines.append("|---|---|" + "---|" * len(S_OMS))
        tab = {}
        for meth, bys in meths.items():
            allF = np.array([f for v in bys.values() for f in v])
            cells = [f"{allF.min():.5f} / {np.median(allF):.5f} (n {len(allF)})"]
            for s in S_OMS:
                v = np.array(bys.get(s, []))
                cells.append(f"{v.min():.5f} / {np.median(v):.5f}" if len(v) else "-")
            lines.append(f"| {meth} | " + " | ".join(cells) + " |")
            tab[meth] = dict(min=float(allF.min()), median=float(np.median(allF)), n=int(len(allF)),
                             by_s={f"{s:g}": [float(np.min(v)), float(np.median(v))] for s, v in bys.items() if len(v)})  # fmt: skip
        out["tables"][f"{gate}@k{k:g}"] = tab
    lines.append("\n### Times per pulse on the GPU (s; L-BFGS wall time after jit, median / max)\n")
    lines.append("| gate | item | median | max |")
    lines.append("|---|---|---|---|")
    for (gate, item), v in sorted(times.items()):
        lines.append(f"| {gate} | {item} | {np.median(v):.3g} | {np.max(v):.3g} |")
        out.setdefault("times", {})[f"{gate} {item}"] = [float(np.median(v)), float(np.max(v))]
    (OUTD / "numbers.md").write_text("\n".join(lines) + "\n")
    (OUTD / "summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-points", action="store_true")
    ap.add_argument("--worker")
    ap.add_argument("--gates", nargs="*", default=None)
    ap.add_argument("--max-tasks", type=int, default=10**9)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.make_points:
        for p_ in make_points():
            print(p_["id"], p_["N"], round(p_["x"], 4), round(p_["Tf"], 3), round(p_["Tf_lo"], 3))
    if a.worker:
        worker(a.worker, a.gates, a.max_tasks)
    if a.summary:
        summary()


if __name__ == "__main__":
    main()
