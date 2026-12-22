"""Unified multi-mode net (Task B): one FNO for CR and CD (CS later) on multi-ion traps.

Closed, told hw, multi-mode effective model (effmm_jax.MMSim, table_CR_mm_c30, c 30 / K 15).
Warm start = CR_mm_v1 best (same 62 inputs: the gate one-hot CR / CD / CS is already an input).
Net = shared trunk (lift + first FNO blocks) + one head per gate (last --head-blocks FNO blocks +
projection), every head a copy of CR_mm_v1's, so step 0 = CR_mm_v1 for CR (checked: CR val).
Why heads: pilot 341181 (one shared net, BC lr 1e-4, CR anchored) broke CR (val mean 0.19);
local probes (bc_probe.py): CD output scale is ~100x below CR's, a shared net cannot fit both by
BC without wrecking CR even at lr 1e-5; a per-gate last block + projection learns CD by BC with
CR untouched (CD F 0.98-0.99 after 2000 BC steps on 8 between points).

Phases
  1. BC (--bc-steps): only the NEW gate heads (CD) train, to the multi-mode linear-solve teachers
     (cd_teach.py, eff-calibrated); trunk + CR head frozen (CR exactly CR_mm_v1).
     CR GRAPE teachers are not used for BC: CR_mm_v1's BC to them took its selection score from
     0.971 to 0.10 at step 0 (multi-start GRAPE pulses are several pulse families).
  2. Physics: loss sum_g w_g mean[(1 - F) + w4 (1 - F4)] over random traps (trap.sample_trap, a
     fresh trap per sample) for every gate each step, + a decaying pull (CD teachers, CR anchor =
     CR_mm_v1's own outputs on the CR teacher points). New heads at --lr-head, trunk + old heads
     at --lr (small). No hidden errors in the loss.
Selection every --val-every steps: per gate min(worst over teacher-set points, worst over the
between set) using only points whose reference (CR: GRAPE, CD: linear solve + cal) reaches
--reach-F; select = min over gates. Per-gate numbers are logged every validation.

uni_v4 (--omega-input, NEVER rescale): told Omega / Omega_0 = s_om is a real net
input (last channel, zero-initialised lift column, so step 0 = the init at every s_om). The
simulator drives the ion with s_om x the net's pulse and limits the physical Rabi frequency per
tone to the cap (umm.drive_view); the loss adds --w-excess x mean(relu(s_om |A| / h - 1)^2).
s_om is sampled U(--om-range) per sample (--om-corner-share at the ends). Validation adds the
between set at s_om 0.85 / 1.15 / random and a fresh set (new traps, random s_om, report only).
Reference reach at s_om: the teacher reaches --reach-F AND its peak fits under h min(1, s_om).

Resumable: state.pkl (params, optimiser state, rng, phase, step, best, log) written at every
validation; restart with the same command continues. progress.json = small mid-run status.

    python analysis/unified_mm/train_uni.py --table table_CR_mm_c30.npz --init CR_mm_v1/best.pkl \
        --cr-teach grape1_teach_*.npz --cr-between grape1_between_0.npz \
        --cd-teach cd_teach.npz --cd-between cd_between.npz --out-dir train/uni_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import umm  # noqa: E402

TR = umm.TR


def load_set(paths, om=False):
    Ps, trs, cs, Fs = [], [], [], []
    for p in paths:
        z = np.load(p, allow_pickle=True)
        P = np.asarray(z["P"], float)[:, :4]
        Ps.append(np.c_[P, np.ones(len(P))] if om else P)
        trs += [TR.Trap.from_dict(d) for d in json.loads(str(z["traps"]))]
        cs.append(z["coef"])
        Fs.append(z["F"])
    return dict(P=np.concatenate(Ps), traps=trs, coef=np.concatenate(cs), F=np.concatenate(Fs))


def sample(rng, n, gate, xr, corner_share=0.15, band=None, om=None, wide=None):
    """om = (lo, hi, corner_share) -> 5-column P with s_om (told Omega / Omega_0)."""
    traps = [TR.sample_trap(rng) for _ in range(n)]
    s_om = None
    if om is not None:
        s_om = rng.uniform(om[0], om[1], n)
        mo = rng.random(n) < om[2]
        s_om[mo] = np.where(rng.random(mo.sum()) < 0.5, om[0], om[1])
    x = rng.uniform(*xr, n)
    tf = np.exp(rng.uniform(np.log(umm.T_RANGE[0]), np.log(umm.T_RANGE[1]), n))
    m = rng.random(n) < corner_share
    x[m] = np.where(rng.random(m.sum()) < 0.5, xr[0], xr[1])
    tf[m] = np.where(rng.random(m.sum()) < 0.5, umm.T_RANGE[0], umm.T_RANGE[1])
    if band is not None:  # T in the band around T_best(x) (corners: band ends)
        if wide is not None:  # uni_v5: [lo_f T_best, hi x native], log-uniform (+ band share)
            tf = band.sample_wide(rng, gate, x, traps, corner=m, s_om=s_om, **wide)
        else:
            tf = band.sample(rng, gate, x, traps, corner=m, s_om=s_om)
    return umm.P_of(x, tf, traps, s_om), traps


def sha8(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def atomic_write(path, data: bytes):
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--cr-teach", nargs="+", required=True)
    ap.add_argument("--cr-between", nargs="+", required=True)
    ap.add_argument("--cd-teach", nargs="+", required=True)
    ap.add_argument("--cd-between", nargs="+", required=True)
    ap.add_argument("--cs-teach", nargs="+", default=None)
    ap.add_argument("--cs-between", nargs="+", default=None)
    ap.add_argument("--cs-table", default=None)
    ap.add_argument("--cs-x", type=float, nargs=2, default=[0.05, 0.50])
    ap.add_argument("--cdb-teach", nargs="+", default=None)
    ap.add_argument("--cdb-between", nargs="+", default=None)
    ap.add_argument("--cdb-table", default=None, help="c 80 CD table (big CD)")
    ap.add_argument("--cdb-K", type=int, default=45)
    ap.add_argument("--cdb-x", type=float, nargs=2, default=[0.5, 1.3])
    ap.add_argument("--band-gates", nargs="*", default=[])
    ap.add_argument("--band-floor-us", type=float, default=10.0)
    ap.add_argument("--t-feat", nargs="*", default=[], help="GATE=lo,hi T input range override")
    ap.add_argument("--band-lo", type=float, default=0.8)
    ap.add_argument("--band-hi", type=float, default=1.2)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gates", nargs="+", default=["CR", "CD"])
    ap.add_argument("--cd-x", type=float, nargs=2, default=[0.05, 0.50])
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--bc-steps", type=int, default=400)
    ap.add_argument("--bc-lr", type=float, default=1e-4)
    ap.add_argument("--bc-batch", type=int, default=32)
    ap.add_argument("--bc-gates", nargs="*", default=None, help="BC data gates (default: new)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=24, help="per gate")
    ap.add_argument("--batch-gate", nargs="*", default=[], help="per-gate override, e.g. CS=16")
    ap.add_argument("--lr", type=float, default=1e-5, help="trunk + old heads (physics)")
    ap.add_argument("--lr-head", type=float, default=1e-4, help="new gate heads (physics)")
    ap.add_argument("--head-blocks", type=int, default=1)
    ap.add_argument(
        "--fast-gates",
        nargs="*",
        default=[],
        help="gates whose heads train at --lr-head although they exist in the init",
    )
    ap.add_argument("--w4", type=float, default=0.3)
    ap.add_argument("--w-gate", type=float, nargs="+", default=None)
    ap.add_argument("--pull", type=float, default=0.05)
    ap.add_argument("--pull-end", type=float, default=0.005)
    ap.add_argument("--reach-F", type=float, default=0.99)
    ap.add_argument("--reach-F-gate", nargs="*", default=[], help="per-gate, e.g. CDB=0.98")
    ap.add_argument("--val-every", type=int, default=400)
    ap.add_argument("--val-chunk", type=int, default=32)
    ap.add_argument("--val-chunk-gate", nargs="*", default=[], help="per gate, e.g. CDB=4")
    ap.add_argument("--val-max", type=int, default=None, help="smoke: cap points per val set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nan-max", type=int, default=3, help="stop after this many NaN events")
    ap.add_argument("--omega-input", action="store_true", help="uni_v4: told Omega as net input")
    ap.add_argument("--om-range", type=float, nargs=2, default=[0.85, 1.15])
    ap.add_argument("--om-corner-share", type=float, default=0.15)
    ap.add_argument("--w-excess", type=float, default=1.0, help="physical-cap excess penalty")
    ap.add_argument("--lr-om", type=float, default=1e-4, help="lr of the new Omega lift column")
    ap.add_argument("--val-om", type=float, nargs="*", default=[0.85, 1.15])
    ap.add_argument("--val-fresh", type=int, default=64, help="fresh points per gate (report)")
    ap.add_argument("--fresh-seed", type=int, default=20261201)
    ap.add_argument("--val-seed", type=int, default=20261202, help="random s_om of the between set")
    ap.add_argument("--wide-gates", nargs="*", default=[], help="uni_v5: wide T sampling gates")
    ap.add_argument("--wide-lo", type=float, default=0.85, help="x T_best")
    ap.add_argument("--wide-hi", type=float, default=2.0, help="x native T")
    ap.add_argument("--band-share", type=float, default=0.3, help="share in [wide-lo, 1.2] T_best")
    ap.add_argument(
        "--native-val",
        nargs="*",
        default=[],
        help="GATE=ref.npz (references at native T) or GATE=between (between set at T_frac 1, "
        "every point counted); evaluated at s_om 1 and random s_om, used for selection",
    )
    a = ap.parse_args()
    OM = a.omega_input  # noqa: N806
    om_samp = (a.om_range[0], a.om_range[1], a.om_corner_share) if OM else None
    import jax

    jax.config.update("jax_enable_x64", os.environ.get("EFF_X32") != "1")
    import effmm_jax as EJ
    import jax.numpy as jnp
    import optax
    import train_eff as TE

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gates = list(a.gates)
    wg = dict(zip(gates, a.w_gate or [1.0] * len(gates), strict=True))
    bsz = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.batch_gate}
    vchunk = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.val_chunk_gate}
    xr = {"CR": umm.X_RANGE["CR"], "CD": tuple(a.cd_x), "CS": tuple(a.cs_x), "CDB": tuple(a.cdb_x)}
    # CDB = big CD (x > 0.5) on its own c 80 / K 45 simulator, SAME head and inputs as CD
    HEAD = {"CDB": "CD"}  # noqa: N806

    def hg(g):
        return HEAD.get(g, g)

    band = umm.Band(a.band_lo, a.band_hi, floor_us=a.band_floor_us) if a.band_gates else None

    def wide_of(g):
        if g not in a.wide_gates:
            return None
        return dict(lo_f=a.wide_lo, hi=a.wide_hi, band_share=a.band_share)

    base = EJ.MMSim(a.table, K=15, N=a.N, kb=24)
    sims = {}
    for g in gates:
        if g == "CS":
            import cssim

            sims[g] = cssim.CSSim(a.cs_table, K=15, N=a.N, kb=24)
        elif g == "CDB":
            sims[g] = umm.gate_view(EJ.MMSim(a.cdb_table, K=a.cdb_K, N=a.N, kb=24), "CD")
        else:
            sims[g] = umm.gate_view(base, g)
    tpaths = {"CR": a.cr_teach, "CD": a.cd_teach, "CS": a.cs_teach, "CDB": a.cdb_teach}
    bpaths = {"CR": a.cr_between, "CD": a.cd_between, "CS": a.cs_between, "CDB": a.cdb_between}
    teach = {g: load_set(tpaths[g], OM) for g in gates}
    betw = {g: load_set(bpaths[g], OM) for g in gates}
    if a.val_max:
        for d in (teach, betw):
            for g in d:
                d[g] = {
                    k: (v[: a.val_max] if k != "traps" else v[: a.val_max]) for k, v in d[g].items()
                }
    params0, cfg0 = TE.load(a.init)
    params0 = jax.tree_util.tree_map(jnp.asarray, params0)
    c_in0 = 13 + umm.C_TRAP
    if OM and cfg0["c_in"] == c_in0:  # new told-Omega channel: zero lift column
        params0 = umm.widen_lift(params0, 1)
        cfg0 = dict(cfg0, c_in=c_in0 + 1)
    assert cfg0["c_in"] == c_in0 + (1 if OM else 0), cfg0["c_in"]
    umm.set_t_feat(cfg0.get("t_feat"))  # keep the init's T scaling, then the overrides
    umm.set_t_feat({kv.split("=")[0]: kv.split("=")[1].split(",") for kv in a.t_feat})
    pinit = params0  # plain CR net (for the CR anchor)
    old_gates = list(params0["heads"]) if "heads" in params0 else ["CR"]
    if "heads" not in params0:
        params0 = umm.split_heads(params0, ("CR",), a.head_blocks)
    src_head = "CD" if "CD" in params0["heads"] else "CR"  # complex tone layout if available
    heads = sorted({hg(g) for g in gates})
    for g in heads:  # new gates: copy of an existing head
        if g not in params0["heads"]:
            params0["heads"][g] = jax.tree_util.tree_map(lambda x: x, params0["heads"][src_head])
    new_gates = [g for g in heads if g not in old_gates]
    fast = set(new_gates) | set(a.fast_gates)
    bc_gates = a.bc_gates if a.bc_gates else new_gates
    labels = {k: jax.tree_util.tree_map(lambda _: "old", v) for k, v in params0.items()}
    labels["heads"] = {
        g: jax.tree_util.tree_map(lambda _, g=g: "new" if g in fast else "old", v)
        for g, v in params0["heads"].items()
    }
    if OM:  # lift w: own optimiser; the new Omega column at --lr-om, the old columns at --lr
        labels["lift"] = dict(labels["lift"], w="lift")
        n_in = params0["lift"]["w"].shape[1]
        lift_mask = jnp.asarray(np.r_[np.full(n_in - 1, a.lr / a.lr_om), 1.0])[None, :]
    cfg = dict(
        cfg0,
        unified=True,
        gates=gates,
        x_range_gate={g: list(xr[g]) for g in gates},
        x_scale=dict(umm.X_RANGE),
        t_feat={g: list(v) for g, v in umm.T_FEAT.items()},
        init=str(a.init),
        init_sha8=sha8(a.init),
        head_blocks=a.head_blocks,
        old_gates=old_gates,
        new_gates=new_gates,
        omega_input=bool(OM),
        om_range=list(a.om_range) if OM else None,
        om_pct=umm.OM_PCT,
        cap_rule=(
            "command per tone <= 1.7 (output map unchanged); physical s_om x command limited "
            "to 1.7 per tone (limiter in the sim + excess penalty)"
        )
        if OM
        else None,
    )
    comp = TE.Compiler(cfg, sims[gates[0]])
    T_nat = dict(umm.T_NATIVE, CDB=umm.T_NATIVE["CD"])

    def feats(P, traps, g):
        return jnp.asarray(umm.features(P, traps, a.N, hg(g)))

    def targets(g, P, traps):
        return jnp.asarray(
            sims[g].target(P[:, 0], T_nat[g] * P[:, 1], np.array([t.delta for t in traps]))
        )

    def coefg(params, ft, g):
        return comp.coef(umm.gate_params(params, hg(g)), ft)

    def tarr(traps, P):
        d = EJ.trap_arrays(traps)
        if OM:
            d["s_om"] = jnp.asarray(np.asarray(P, float)[:, 4])
        return d

    def fid_full(params, g, ft, T, ta, tgt):
        """F, F4, excess penalty (B,), physical peak / h (B,) (before the limiter)."""
        cf = coefg(params, ft, g)
        sim = sims[g]
        if OM:
            Ac = umm.cmd_amps(sim, cf, T, ta)
            r = ta["s_om"][:, None, None] * jnp.abs(Ac) / sim.h
            exc = jnp.mean(jnp.maximum(r - 1.0, 0.0) ** 2, axis=(1, 2))
            pk = jnp.max(r, axis=(1, 2))
            sim = umm.drive_view(sim, ta["s_om"])
        else:
            exc = pk = jnp.zeros(T.shape)
        U, valid = sim.propagate(cf, T, ta)
        F, _, F4 = sim.score(U, valid, tgt)
        return F, F4, exc, pk

    def fid(params, g, ft, T, ta, tgt):
        F, F4, _, _ = fid_full(params, g, ft, T, ta, tgt)
        return F, F4

    evalF = {
        g: jax.jit(lambda p, ft, T, ta, tgt, g=g: fid_full(p, g, ft, T, ta, tgt)) for g in gates
    }
    fwd = jax.jit(lambda p, ft: comp.coef(umm.gate_params(p, "CR"), ft))

    def batched(fn, S, idx_all, chunk):
        outs = []
        for i in range(0, len(idx_all), chunk):
            idx = idx_all[i : i + chunk]
            n = len(idx)
            idx = np.r_[idx, np.repeat(idx[-1:], chunk - n)]
            outs.append([np.asarray(o)[:n] for o in fn(idx)])
        return [np.concatenate([o[k] for o in outs]) for k in range(len(outs[0]))]

    tgts = {}
    for g in gates:
        tgts[g] = (
            targets(g, teach[g]["P"], teach[g]["traps"]),
            targets(g, betw[g]["P"], betw[g]["traps"]),
        )

    def val_set(params, g, S, tgt, with_pk=False):
        def fn(idx):
            tr = [S["traps"][j] for j in idx]
            return evalF[g](
                params,
                feats(S["P"][idx], tr, g),
                jnp.asarray(T_nat[g] * S["P"][idx, 1]),
                tarr(tr, S["P"][idx]),
                tgt[idx],
            )

        F, F4, exc, pk = batched(fn, S, np.arange(len(S["P"])), vchunk.get(g, a.val_chunk))
        return (F, pk) if with_pk else F

    # CR anchor = warm-start net outputs on the CR teacher points
    anchor = {}
    for g in gates:
        S = teach[g]
        if g == "CR":
            (c0,) = batched(
                lambda idx, S=S: [
                    fwd(pinit, feats(S["P"][idx], [S["traps"][j] for j in idx], "CR"))
                ],
                S,
                np.arange(len(S["P"])),
                a.val_chunk,
            )
            anchor[g] = c0
        else:
            anchor[g] = S["coef"]
    rF = {g: a.reach_F for g in gates}
    rF.update({kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.reach_F_gate})
    reach = {g: (teach[g]["F"] >= rF[g], betw[g]["F"] >= rF[g]) for g in gates}
    for g in gates:  # a set with no reachable point: use all its points
        reach[g] = tuple(m if m.any() else np.ones_like(m) for m in reach[g])

    # told-Omega validation sets: the between set at fixed s_om values and at random s_om, and a
    # fresh set (new traps, random s_om; no reference, report only, not used for selection)
    omsets = {g: [] for g in gates}
    fresh = {}
    if OM:
        vrng = np.random.default_rng(a.val_seed)
        frng = np.random.default_rng(a.fresh_seed)
        for g in gates:
            S = betw[g]
            refpk = np.concatenate(
                [
                    np.asarray(
                        jnp.max(
                            jnp.abs(
                                umm.cmd_amps(
                                    sims[g],
                                    jnp.asarray(S["coef"][i : i + 32]),
                                    jnp.asarray(T_nat[g] * S["P"][i : i + 32, 1]),
                                    EJ.trap_arrays(S["traps"][i : i + 32]),
                                )
                            ),
                            axis=(1, 2),
                        )
                    )
                    / sims[g].h
                    for i in range(0, len(S["P"]), 32)
                ]
            )
            svals = [(f"om{v:g}", np.full(len(S["P"]), v)) for v in a.val_om]
            svals.append(("omrand", vrng.uniform(a.om_range[0], a.om_range[1], len(S["P"]))))
            for name, sv in svals:
                S2 = dict(S, P=np.c_[S["P"][:, :4], sv])
                rm = reach[g][1] & (refpk <= np.minimum(1.0, sv) * (1 + 1e-9))
                omsets[g].append((name, S2, rm if rm.any() else np.ones_like(rm)))
            for nv in a.native_val:
                gg, src = nv.split("=", 1)
                if gg != g:
                    continue
                if src == "between":  # re-timed between set, no reference: every point counts
                    SN = dict(S, P=np.c_[S["P"][:, 0], np.ones(len(S["P"])), S["P"][:, 2:4]])
                    rn = np.ones(len(SN["P"]), bool)
                    pkn = np.zeros(len(SN["P"]))
                else:
                    SN = load_set([src], False)
                    rn = SN["F"] >= rF[g]
                    pkn = np.concatenate(
                        [
                            np.asarray(
                                jnp.max(
                                    jnp.abs(
                                        umm.cmd_amps(
                                            sims[g],
                                            jnp.asarray(SN["coef"][i : i + 8]),
                                            jnp.asarray(T_nat[g] * SN["P"][i : i + 8, 1]),
                                            EJ.trap_arrays(SN["traps"][i : i + 8]),
                                        )
                                    ),
                                    axis=(1, 2),
                                )
                            )
                            / sims[g].h
                            for i in range(0, len(SN["P"]), 8)
                        ]
                    )
                tn = targets(g, SN["P"], SN["traps"])
                for name, sv in (
                    ("native", np.ones(len(SN["P"]))),
                    ("native_omrand", vrng.uniform(a.om_range[0], a.om_range[1], len(SN["P"]))),
                ):
                    S3 = dict(SN, P=np.c_[SN["P"][:, :4], sv], tgt=tn)
                    rm = rn & (pkn <= np.minimum(1.0, sv) * (1 + 1e-9))
                    omsets[g].append((name, S3, rm if rm.any() else np.ones_like(rm)))
            if a.val_fresh > 0:
                P, trs = sample(
                    frng,
                    a.val_fresh,
                    hg(g),
                    xr[g],
                    band=band if g in a.band_gates else None,
                    om=(a.om_range[0], a.om_range[1], 0.0),
                    wide=wide_of(g),
                )
                fresh[g] = dict(P=P, traps=trs, tgt=targets(g, P, trs))

    statef = out / "state.pkl"
    logf = out / "log.json"
    progf = out / "progress.json"

    def bc_loss(p, fts, cts, gl):
        tot = 0.0
        for ft, ct, g in zip(fts, cts, gl, strict=True):
            cf = coefg(p, ft, g)
            rel = jnp.sum((cf - ct) ** 2, axis=(1, 2)) / (jnp.sum(ct**2, axis=(1, 2)) + 0.1)
            tot = tot + jnp.mean(rel) / len(gl)
        return tot

    opt_bc = optax.multi_transform(
        {
            "new": optax.adam(optax.cosine_decay_schedule(a.bc_lr, max(1, a.bc_steps), alpha=0.05)),
            "old": optax.set_to_zero(),
            "lift": optax.set_to_zero(),
        },
        labels,
    )

    def sch(lr):
        return optax.warmup_cosine_decay_schedule(
            0.0, lr, min(300, max(1, a.steps // 10)), max(1, a.steps), end_value=lr * 0.03
        )

    groups = {"new": optax.adam(sch(a.lr_head)), "old": optax.adam(sch(a.lr))}
    if OM:

        def _col_scale():
            def upd(u, s, p=None):
                return jax.tree_util.tree_map(lambda x: x * lift_mask.astype(x.dtype), u), s

            return optax.GradientTransformation(lambda p: optax.EmptyState(), upd)

        groups["lift"] = optax.chain(optax.adam(sch(a.lr_om)), _col_scale())
    opt_ph = optax.chain(optax.clip_by_global_norm(1.0), optax.multi_transform(groups, labels))

    if statef.exists():
        with open(statef, "rb") as f:
            S0 = pickle.load(f)
        params = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(params0), [jnp.asarray(x) for x in S0["params"]]
        )
        phase, step, best, log = S0["phase"], S0["step"], S0["best"], S0["log"]
        opt = opt_bc if phase == "bc" else opt_ph
        st_tmpl = opt.init(params)
        st = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(st_tmpl), [jnp.asarray(x) for x in S0["opt"]]
        )
        rng = np.random.default_rng()
        rng.bit_generator.state = S0["rng"]
        log["resumes"] = log.get("resumes", 0) + 1
        print(f"RESUME phase {phase} step {step} best {best:.5f}", flush=True)
    else:
        params = params0
        phase, step, best = ("bc" if a.bc_steps > 0 else "phys"), 0, -1.0
        st = (opt_bc if phase == "bc" else opt_ph).init(params)
        rng = np.random.default_rng(a.seed)
        log = dict(
            cfg=cfg,
            args=vars(a),
            bc=[],
            phys=[],
            val=[],
            n_reach={g: [int(r[0].sum()), int(r[1].sum())] for g, r in reach.items()},
            ref={
                g: dict(teach_min=float(teach[g]["F"].min()), between_min=float(betw[g]["F"].min()))
                for g in gates
            },
        )
    t_start = time.time()

    def save_state():
        d = dict(
            params=[np.asarray(x) for x in jax.tree_util.tree_leaves(params)],
            opt=[np.asarray(x) for x in jax.tree_util.tree_leaves(st)],
            rng=rng.bit_generator.state,
            phase=phase,
            step=step,
            best=best,
            log=log,
        )
        atomic_write(statef, pickle.dumps(d))
        atomic_write(logf, json.dumps(log, indent=1).encode())

    def progress(msg):
        atomic_write(
            progf,
            json.dumps(
                dict(
                    phase=phase,
                    step=step,
                    best=best,
                    msg=msg,
                    last_val=log["val"][-1] if log["val"] else None,
                    updated=time.strftime("%F %T"),
                    host=os.uname().nodename,
                ),
                indent=1,
            ).encode(),
        )

    def do_val(tag):
        t0 = time.time()
        rec = dict(phase=phase, step=step, tag=tag)
        sels = []
        for g in gates:
            Ft = val_set(params, g, teach[g], tgts[g][0])
            Fb = val_set(params, g, betw[g], tgts[g][1])
            rt, rb = reach[g]
            sg = float(min(Ft[rt].min(), Fb[rb].min()))
            omrec = {}
            for name, S2, rm in omsets[g]:
                Fo, pk = val_set(params, g, S2, S2.get("tgt", tgts[g][1]), with_pk=True)
                sg = min(sg, float(Fo[rm].min()))
                omrec[name] = dict(
                    min=float(Fo.min()),
                    mean=float(Fo.mean()),
                    reach_min=float(Fo[rm].min()),
                    n_reach=int(rm.sum()),
                    ge_099=float(np.mean(Fo >= 0.99)),
                    pk_max=float(pk.max()),
                    clip_frac=float(np.mean(pk > 1)),
                )
            if g in fresh:
                Fr, pk = val_set(params, g, fresh[g], fresh[g]["tgt"], with_pk=True)
                s_f = fresh[g]["P"][:, 4]
                omrec["fresh"] = dict(
                    min=float(Fr.min()),
                    mean=float(Fr.mean()),
                    ge_099=float(np.mean(Fr >= 0.99)),
                    p5=float(np.percentile(Fr, 5)),
                    min_lo=float(Fr[s_f < 0.95].min()) if (s_f < 0.95).any() else None,
                    min_hi=float(Fr[s_f > 1.05].min()) if (s_f > 1.05).any() else None,
                    pk_max=float(pk.max()),
                    clip_frac=float(np.mean(pk > 1)),
                )
            sels.append(sg)
            rec[g] = dict(
                om=omrec,
                teach_min=float(Ft.min()),
                teach_mean=float(Ft.mean()),
                between_min=float(Fb.min()),
                between_mean=float(Fb.mean()),
                reach_teach_min=float(Ft[rt].min()),
                reach_between_min=float(Fb[rb].min()),
                between_ge_0999=float(np.mean(Fb >= 0.999)),
                between_gap_max=float(np.max(betw[g]["F"] - Fb)),
                select=sg,
            )
        rec["select"] = float(min(sels))
        rec["t_val"] = time.time() - t0
        log["val"].append(rec)
        print(
            f"VAL {phase} {step}: "
            + " | ".join(
                f"{g} teach {rec[g]['reach_teach_min']:.5f} betw {rec[g]['reach_between_min']:.5f} "
                f"mean {rec[g]['between_mean']:.5f}"
                + "".join(
                    f" {k} {v.get('reach_min', v['min']):.5f}" for k, v in rec[g]["om"].items()
                )
                + f" sel {rec[g]['select']:.5f}"
                for g in gates
            )
            + f" | select {rec['select']:.5f} "
            f"({rec['t_val']:.0f}s)",
            flush=True,
        )
        return rec["select"]

    def ckpt(sel):
        nonlocal best
        meta = dict(cfg, phase=phase, step=step, select=sel)
        if phase == "phys" and sel > best:
            best = sel
            TE.save(out / "best.pkl", params, meta)
        TE.save(out / "last.pkl", params, meta)
        log["best_select"] = best
        save_state()
        progress("checkpoint")

    if not log["val"]:
        do_val("init")  # step 0 = the warm start (CR must equal CR_mm_v1)
        save_state()

    def bc_batch(gl, n):
        fts, cts = [], []
        for g in gl:
            S = teach[g]
            ok = np.where(S["F"] >= 0.98)[0] if g != "CR" else np.arange(len(S["P"]))
            if len(ok) == 0:  # no teacher at 0.98: the better half
                ok = np.argsort(-S["F"])[: max(1, len(S["F"]) // 2)]
            idx = ok[rng.integers(0, len(ok), n)]
            fts.append(
                jnp.asarray(umm.features(S["P"][idx], [S["traps"][j] for j in idx], a.N, hg(g)))
            )  # (teacher points: s_om = 1 when --omega-input)
            cts.append(jnp.asarray(anchor[g][idx]))
        return fts, cts

    if phase == "bc":

        @jax.jit
        def bc_step(params, st, ft, ct):
            lv, gr = jax.value_and_grad(bc_loss)(params, ft, ct, bc_gates)
            up, st = opt_bc.update(gr, st, params)
            return optax.apply_updates(params, up), st, lv

        while step < a.bc_steps:
            ft, ct = bc_batch(bc_gates, a.bc_batch)
            params, st, lv = bc_step(params, st, ft, ct)
            if step % 100 == 0:
                log["bc"].append(dict(step=step, loss=float(lv), t=time.time() - t_start))
                print(
                    f"BC {step}: rel err {float(lv):.4e} ({time.time() - t_start:.0f}s)", flush=True
                )
            step += 1
            if step % a.val_every == 0 or step == a.bc_steps:
                do_val("bc")
                ckpt(log["val"][-1]["select"])
        phase, step = "phys", 0
        st = opt_ph.init(params)
        save_state()

    def lf(p, fts, Ts, tas, tgs, wbc, ftb, ctb):
        loss, Fs = 0.0, []
        for i, g in enumerate(gates):
            F, F4, exc, _ = fid_full(p, g, fts[i], Ts[i], tas[i], tgs[i])
            loss = loss + wg[g] * jnp.mean((1 - F) + a.w4 * (1 - F4) + a.w_excess * exc)
            Fs.append(F)
        return loss + wbc * bc_loss(p, ftb, ctb, gates), Fs

    @jax.jit
    def ph_step(params, st, fts, Ts, tas, tgs, wbc, ftb, ctb, scale):
        (lv, Fs), gr = jax.value_and_grad(lf, has_aux=True)(
            params, fts, Ts, tas, tgs, wbc, ftb, ctb
        )
        gn = optax.global_norm(gr)
        up, st = opt_ph.update(gr, st, params)
        up = jax.tree_util.tree_map(lambda u: u * scale, up)
        return optax.apply_updates(params, up), st, lv, Fs, gn

    # NaN guard: a non-finite loss / gradient (or validation) -> skip the update, go back to the
    # last good state, halve the step size (lr_scale); stop the run after --nan-max such events.
    log.setdefault("nan_events", [])
    log.setdefault("lr_scale", 1.0)

    def nan_event(kind):
        nonlocal params, st, step
        log["nan_events"].append(dict(kind=kind, step=step, t=time.strftime("%F %T")))
        log["lr_scale"] *= 0.5
        print(
            f"NAN GUARD ({kind}) at step {step}: event {len(log['nan_events'])}, lr_scale "
            f"{log['lr_scale']:g}",
            flush=True,
        )
        if len(log["nan_events"]) >= a.nan_max:
            atomic_write(out / "NANSTOP", f"stopped at step {step}\n".encode())
            atomic_write(out / "DONE", b"nan stop\n")
            atomic_write(logf, json.dumps(log, indent=1).encode())
            progress("nan stop")
            print("NAN STOP", flush=True)
            sys.exit(0)

    while step <= a.steps:
        if (step % a.val_every == 0 or step == a.steps) and not (
            log["val"] and log["val"][-1]["phase"] == "phys" and log["val"][-1]["step"] == step
        ):
            sel = do_val("phys")
            if not np.isfinite(sel):  # reload the last saved good state
                with open(statef, "rb") as f:
                    S1 = pickle.load(f)
                params = jax.tree_util.tree_unflatten(
                    jax.tree_util.tree_structure(params), [jnp.asarray(x) for x in S1["params"]]
                )
                st = jax.tree_util.tree_unflatten(
                    jax.tree_util.tree_structure(st), [jnp.asarray(x) for x in S1["opt"]]
                )
                log["val"].pop()
                nan_event("val")
                step = S1["step"] if S1["phase"] == "phys" else 0
                continue
            ckpt(sel)
        if step == a.steps:
            break
        fts, Ts, tas, tgs = [], [], [], []
        for g in gates:
            P, traps = sample(
                rng,
                bsz.get(g, a.batch),
                hg(g),
                xr[g],
                band=band if g in a.band_gates else None,
                om=om_samp,
                wide=wide_of(g),
            )
            fts.append(feats(P, traps, g))
            Ts.append(jnp.asarray(T_nat[g] * P[:, 1]))
            tas.append(tarr(traps, P))
            tgs.append(targets(g, P, traps))
        ftb, ctb = bc_batch(gates, max(2, a.bc_batch // len(gates)))
        frac = step / max(1, a.steps)
        wbc = a.pull * (a.pull_end / a.pull) ** frac if a.pull > 0 else 0.0
        good = (params, st)
        params, st, lv, Fs, gn = ph_step(
            params, st, fts, Ts, tas, tgs, wbc, ftb, ctb, log["lr_scale"]
        )
        if os.environ.get("UNI_TEST_NAN_STEPS") and str(step) in os.environ[
            "UNI_TEST_NAN_STEPS"
        ].split(","):  # test hook: pretend this step went NaN
            lv = float("nan")
        if not (np.isfinite(float(lv)) and np.isfinite(float(gn))):
            params, st = good
            nan_event("step")
            step += 1
            continue
        if step % 50 == 0:
            rec = dict(step=step, loss=float(lv), t=time.time() - t_start)
            for g, F in zip(gates, Fs, strict=True):
                F = np.asarray(F)
                rec[g] = [float(F.mean()), float(F.min())]
            log["phys"].append(rec)
            if step % 100 == 0:
                print(
                    f"PHYS {step}: loss {float(lv):.4e} "
                    + " ".join(f"{g} {rec[g][0]:.5f}/{rec[g][1]:.5f}" for g in gates)
                    + f" ({time.time() - t_start:.0f}s)",
                    flush=True,
                )
                progress("training")
        step += 1
    log["done"] = True
    save_state()
    atomic_write(out / "DONE", b"done\n")
    progress("done")
    print("done; best select", best, flush=True)


if __name__ == "__main__":
    main()
