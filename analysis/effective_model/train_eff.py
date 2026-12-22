"""Phase B trainer: smooth-output FNO on the effective model (CR, big CD; closed, told hw).

Net: models/fno_jax (as the main trainer) on a 200-point time grid. Inputs per grid point:
t/T, sin/cos(pi k t/T) k = 1..4, and the scaled scalars x, log T_frac, told eta, told delta (told
Omega is compensated exactly, so it is not an input). Output (200, 2) is projected on the smooth
basis of effsim (kb cubic B-splines per control, 5 % edge window, zero at both ends) and mapped
through the peak cap (Omega_k < cap). Physics: effsim.EffSim (all-order effective model,
told-hw Chebyshev table, CR in the Stark-compensation frame).

Phases: (1) BC to the effective-model GRAPE teachers (grid points, coefficient space, relative
error); (2) physics: loss (1 - F_K) + w4 (1 - F_4) on random points (corner share), plus a
decaying BC pull. Selection every --val-every steps: worst F over the teacher grid AND over the
between-cell set (lesson of v41); best = max of min(grid worst, between worst). Keeps _last too.

    python analysis/effective_model/train_eff.py --gate CR --table T.npz --teachers G.npz \
        --between B.npz --out-dir DIR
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

X_RANGE = {"CR": (0.10, 0.50), "CDbig": (0.30, 1.30)}
T_RANGE = (0.70, 2.00)
ETA_PCT, DEL_PCT = 0.15, 0.05


def features(P, N, gate):
    """P (B, 4) [x, T_frac, s_eta, s_delta] -> (B, N, 13)."""
    P = np.asarray(P, float)
    t = (np.arange(N) + 0.5) / N
    k = np.arange(1, 5)
    tf = np.concatenate(
        [t[:, None], np.sin(np.pi * np.outer(t, k)), np.cos(np.pi * np.outer(t, k))], 1
    )
    lo, hi = X_RANGE[gate]
    sc = np.stack(
        [
            2 * (P[:, 0] - lo) / (hi - lo) - 1,
            2 * (np.log(P[:, 1]) - np.log(T_RANGE[0])) / np.log(T_RANGE[1] / T_RANGE[0]) - 1,
            (P[:, 2] - 1) / ETA_PCT,
            (P[:, 3] - 1) / DEL_PCT,
        ],
        1,
    )
    B = len(P)
    return np.concatenate(
        [np.broadcast_to(tf, (B, N, tf.shape[1])), np.broadcast_to(sc[:, None, :], (B, N, 4))], -1
    ).astype(np.float64)


def sample_points(rng, n, gate, corner_share=0.15):
    x = rng.uniform(*X_RANGE[gate], n)
    t = np.exp(rng.uniform(np.log(T_RANGE[0]), np.log(T_RANGE[1]), n))
    e = rng.uniform(1 - ETA_PCT, 1 + ETA_PCT, n)
    d = rng.uniform(1 - DEL_PCT, 1 + DEL_PCT, n)
    P = np.stack([x, t, e, d], 1)
    m = rng.random(n) < corner_share
    if m.any():
        lo = np.array([X_RANGE[gate][0], T_RANGE[0], 1 - ETA_PCT, 1 - DEL_PCT])
        hi = np.array([X_RANGE[gate][1], T_RANGE[1], 1 + ETA_PCT, 1 + DEL_PCT])
        pick = rng.integers(0, 2, (m.sum(), 4)).astype(bool)
        P[m] = np.where(pick, hi, lo)
    return P


def save(path, params, cfg):
    import jax

    leaves, tree = jax.tree_util.tree_flatten(params)
    with open(path, "wb") as f:
        pickle.dump(dict(leaves=[np.asarray(x) for x in leaves], tree=tree, cfg=cfg), f)


def load(path):
    import jax

    with open(path, "rb") as f:
        d = pickle.load(f)
    return jax.tree_util.tree_unflatten(d["tree"], d["leaves"]), d["cfg"]


class Compiler:
    """Net + basis projection: points -> smooth-basis coefficients (B, kb, 2)."""

    def __init__(self, cfg, sim):
        import jax.numpy as jnp

        self.cfg, self.sim = cfg, sim
        x = (np.arange(cfg["N"]) + 0.5) / cfg["N"]
        B = sim.basis._design(x)
        self.Pj = jnp.asarray(np.linalg.pinv(B))  # (kb, N)

    def coef(self, params, feats):
        import jax.numpy as jnp

        from models import fno_jax

        y = fno_jax.forward(params, feats, self.cfg["modes"])  # (B, N, 2)
        return jnp.einsum("jn,bnc->bjc", self.Pj, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=["CR", "CDbig"], required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--teachers", required=True)
    ap.add_argument("--between", required=True, help="selection set (npz with P)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--cap", type=float, default=1.7)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--modes", type=int, default=24)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--bc-steps", type=int, default=3000)
    ap.add_argument("--bc-batch", type=int, default=64)
    ap.add_argument("--bc-lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w4", type=float, default=0.3)
    ap.add_argument("--bc-pull", type=float, default=0.1, help="BC weight at physics start")
    ap.add_argument("--bc-pull-end", type=float, default=0.01)
    ap.add_argument("--corner-share", type=float, default=0.15)
    ap.add_argument("--val-every", type=int, default=400)
    ap.add_argument("--val-chunk", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="warm start (params pickle); skips BC")
    ap.add_argument(
        "--bc-min-F",
        type=float,
        default=0.0,
        help="BC (and BC pull) only on teachers with F >= this",
    )
    ap.add_argument(
        "--reach-F",
        type=float,
        default=0.0,
        help="selection: worst F only over points whose GRAPE F >= this (needs F in "
        "the teacher and between files); 0 = all points",
    )
    a = ap.parse_args()
    import jax

    # EFF_X32=1: complex64 on the GPU (consumer cards have slow float64; F error ~2e-5)
    jax.config.update("jax_enable_x64", os.environ.get("EFF_X32") != "1")
    import effsim
    import jax.numpy as jnp
    import optax

    from models import fno_jax

    K = a.K or (15 if a.gate == "CR" else 45)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tz = np.load(a.teachers)
    Pt, Ct = tz["P"], tz["coef"]
    kb = Ct.shape[1]
    sim = effsim.EffSim(a.table, K=K, N=a.N, kb=kb, cap=a.cap)
    zb = np.load(a.between)
    Pb = zb["P"]
    Fb_ref = zb["F"] if "F" in zb.files else None
    if a.reach_F > 0:
        assert Fb_ref is not None, "--reach-F needs GRAPE F in the between file"
        reach_t, reach_b = tz["F"] >= a.reach_F, Fb_ref >= a.reach_F
    else:
        reach_t, reach_b = np.ones(len(Pt), bool), np.ones(len(Pb), bool)
    ibc = np.where(tz["F"] >= a.bc_min_F)[0]
    cfg = dict(
        gate=a.gate,
        K=K,
        N=a.N,
        cap=a.cap,
        kb=kb,
        c=sim.c,
        width=a.width,
        modes=a.modes,
        layers=a.layers,
        table=Path(a.table).name,
        x_range=X_RANGE[a.gate],
        T_range=T_RANGE,
        eta_pct=ETA_PCT,
        delta_pct=DEL_PCT,
        c_in=13,
    )
    rng = np.random.default_rng(a.seed)
    if a.init:
        params, _ = load(a.init)
        params = jax.tree_util.tree_map(jnp.asarray, params)
    else:
        params, _ = fno_jax.init_params(
            jax.random.PRNGKey(a.seed), 13, 2, a.width, a.modes, a.layers
        )
    comp = Compiler(cfg, sim)
    log = dict(
        cfg=cfg,
        args=vars(a),
        bc=[],
        phys=[],
        val=[],
        teacher_F=dict(min=float(tz["F"].min()), median=float(np.median(tz["F"]))),
        n_bc=int(len(ibc)),
        n_reach=[int(reach_t.sum()), int(reach_b.sum())],
    )
    logf = out / "log.json"
    print(
        f"{a.gate} c{sim.c} K{K} kb{kb} cap {a.cap}; teachers {len(Pt)} (F min "
        f"{tz['F'].min():.5f}, {len(ibc)} used for BC); between {len(Pb)}; reach set "
        f"{reach_t.sum()} + {reach_b.sum()}; devices {jax.devices()}",
        flush=True,
    )

    def targets(P):
        T = effsim.T_of(a.gate, P[:, 1])
        return jnp.asarray(
            np.stack([sim.target_np(p[0], t, p[3]) for p, t in zip(P, T, strict=True)])
        )

    tgt_t = None  # teacher-grid targets (cached for validation)

    def fid(params, feats, T, se, sd, tgt):
        cf = comp.coef(params, feats)
        U = sim.propagate_fast(cf, T, se, sd)
        F, F4 = sim.score(U, tgt)
        return F, F4, cf

    @jax.jit
    def evalF(params, feats, T, se, sd, tgt):
        F, F4, _ = fid(params, feats, T, se, sd, tgt)
        return F, F4

    def validate(params, P, tgt):
        Fs, F4s = [], []
        for i in range(0, len(P), a.val_chunk):
            sl = slice(i, i + a.val_chunk)
            p = P[sl]
            n = len(p)
            pad = a.val_chunk - n
            pp = np.concatenate([p, np.repeat(p[-1:], pad, 0)]) if pad else p
            tg = tgt[sl]
            if pad:
                tg = jnp.concatenate([tg, jnp.repeat(tg[-1:], pad, 0)])
            F, F4 = evalF(
                params,
                jnp.asarray(features(pp, a.N, a.gate)),
                jnp.asarray(effsim.T_of(a.gate, pp[:, 1])),
                jnp.asarray(pp[:, 2]),
                jnp.asarray(pp[:, 3]),
                tg,
            )
            Fs.append(np.asarray(F)[:n])
            F4s.append(np.asarray(F4)[:n])
        return np.concatenate(Fs), np.concatenate(F4s)

    # ------------------------------------------------------------------ BC
    if not a.init and a.bc_steps > 0:
        opt = optax.adam(optax.cosine_decay_schedule(a.bc_lr, a.bc_steps, alpha=0.05))
        st = opt.init(params)

        @jax.jit
        def bc_step(params, st, feats, ct):
            def lf(p):
                cf = comp.coef(p, feats)
                num = jnp.sum((cf - ct) ** 2, axis=(1, 2))
                den = jnp.sum(ct**2, axis=(1, 2)) + 0.1
                return jnp.mean(num / den)

            lv, g = jax.value_and_grad(lf)(params)
            up, st = opt.update(g, st, params)
            return optax.apply_updates(params, up), st, lv

        t0 = time.time()
        for k in range(a.bc_steps):
            idx = ibc[rng.integers(0, len(ibc), a.bc_batch)]
            params, st, lv = bc_step(
                params, st, jnp.asarray(features(Pt[idx], a.N, a.gate)), jnp.asarray(Ct[idx])
            )
            if k % 200 == 0 or k == a.bc_steps - 1:
                log["bc"].append(dict(step=k, loss=float(lv), t=time.time() - t0))
                print(f"BC {k}: rel err {float(lv):.4e} ({time.time() - t0:.0f}s)", flush=True)
    # ------------------------------------------------------------------ physics
    tgt_t = targets(Pt)
    tgt_b = targets(Pb)
    sched = optax.warmup_cosine_decay_schedule(
        0.0, a.lr, min(500, a.steps // 10), a.steps, end_value=a.lr * 0.03
    )
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    st = opt.init(params)

    @jax.jit
    def ph_step(params, st, feats, T, se, sd, tgt, ft, ct, wbc):
        def lf(p):
            F, F4, _ = fid(p, feats, T, se, sd, tgt)
            lphys = jnp.mean((1 - F) + a.w4 * (1 - F4))
            cf = comp.coef(p, ft)
            lbc = jnp.mean(
                jnp.sum((cf - ct) ** 2, axis=(1, 2)) / (jnp.sum(ct**2, axis=(1, 2)) + 0.1)
            )
            return lphys + wbc * lbc, (F, lbc)

        (lv, (F, lbc)), g = jax.value_and_grad(lf, has_aux=True)(params)
        up, st = opt.update(g, st, params)
        return optax.apply_updates(params, up), st, lv, F, lbc

    def do_val(step, params, t_phys):
        Fg, F4g = validate(params, Pt, tgt_t)
        Fb, F4b = validate(params, Pb, tgt_b)
        sel = float(min(Fg[reach_t].min(), Fb[reach_b].min()))
        rec = dict(
            step=step,
            grid_min=float(Fg.min()),
            grid_mean=float(Fg.mean()),
            grid_p5=float(np.percentile(Fg, 5)),
            between_min=float(Fb.min()),
            between_mean=float(Fb.mean()),
            between_p5=float(np.percentile(Fb, 5)),
            F4_min=float(min(F4g.min(), F4b.min())),
            reach_grid_min=float(Fg[reach_t].min()),
            reach_between_min=float(Fb[reach_b].min()),
            between_gap_max=float(np.max(Fb_ref - Fb)) if Fb_ref is not None else None,
            select=sel,
            t=t_phys,
        )
        log["val"].append(rec)
        print(
            f"VAL {step}: grid min {rec['grid_min']:.5f} mean {rec['grid_mean']:.5f} | between "
            f"min {rec['between_min']:.5f} mean {rec['between_mean']:.5f} | reach min "
            f"{rec['reach_grid_min']:.5f} / {rec['reach_between_min']:.5f} | select {sel:.5f}",
            flush=True,
        )
        return sel

    best = -1.0
    t0 = time.time()
    for k in range(a.steps + 1):
        if k % a.val_every == 0 or k == a.steps:
            sel = do_val(k, params, time.time() - t0)
            if sel > best:
                best = sel
                save(out / "best.pkl", params, dict(cfg, step=k, select=sel))
            save(out / "last.pkl", params, dict(cfg, step=k, select=sel))
            log["best_select"] = best
            logf.write_text(json.dumps(log, indent=1))
        if k == a.steps:
            break
        P = sample_points(rng, a.batch, a.gate, a.corner_share)
        idx = ibc[rng.integers(0, len(ibc), a.batch)]
        frac = k / max(1, a.steps)
        wbc = a.bc_pull * (a.bc_pull_end / a.bc_pull) ** frac if a.bc_pull > 0 else 0.0
        params, st, lv, F, lbc = ph_step(
            params,
            st,
            jnp.asarray(features(P, a.N, a.gate)),
            jnp.asarray(effsim.T_of(a.gate, P[:, 1])),
            jnp.asarray(P[:, 2]),
            jnp.asarray(P[:, 3]),
            targets(P),
            jnp.asarray(features(Pt[idx], a.N, a.gate)),
            jnp.asarray(Ct[idx]),
            wbc,
        )
        if k % 50 == 0:
            F = np.asarray(F)
            log["phys"].append(
                dict(
                    step=k,
                    loss=float(lv),
                    F_mean=float(F.mean()),
                    F_min=float(F.min()),
                    bc=float(lbc),
                    t=time.time() - t0,
                )
            )
            if k % 200 == 0:
                print(
                    f"PHYS {k}: loss {float(lv):.4e} batch F mean {F.mean():.5f} min "
                    f"{F.min():.5f} bc {float(lbc):.3e} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
    logf.write_text(json.dumps(log, indent=1))
    print("done; best select", best)


if __name__ == "__main__":
    main()
