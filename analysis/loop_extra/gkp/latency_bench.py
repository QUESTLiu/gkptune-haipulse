# ruff: noqa: E402, E501
"""End-to-end controller latency on ONE CPU core, per tracker block
(250 windows = 750 sBs cycles = 112.5 ms):
  (a) OursF Bayes update of one block (likelihood of the block's records on the (eta*Omega,
      delta) grid x 8 noise-scale nodes, + random-walk predict every 10th block) and the argmax
      estimate; the 249 per-window count increments are timed separately;
  (b) uni_v5 raw recompile of the big CD (x 1.2584, T 50 us, 400 slots) at the new told value;
  (c) verify: one forward simulation of the new big CD in the beyond-LD effective ion model
      (BigCDModel, c100), as an optional check before the pulse is used.
Needs the code dir with uni_v5 (env FT_CODE, e.g. ~/qctrl_ft) and the big-CD table (--table).

    OMP_NUM_THREADS=1 FT_CODE=~/qctrl_ft python latency_bench.py --root D --table P --out J
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FT_CODE = Path(os.environ.get("FT_CODE", str(HERE.parents[2]))).expanduser()
FT = FT_CODE / "analysis/gkp_plan/gkp_full_test"
for p in (str(FT), str(FT_CODE / "analysis/gkp_plan/bigcd_real")):
    sys.path.insert(0, p)
import run_ft as R


def stats(ts):
    ts = np.asarray(ts) * 1e3
    return dict(n=len(ts), median_ms=float(np.median(ts)), p90_ms=float(np.quantile(ts, 0.9)),
                max_ms=float(ts.max()), mean_ms=float(ts.mean()))  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="gkp_full_test data dir")
    ap.add_argument("--table", required=True)
    ap.add_argument("--setting", default="k1")
    ap.add_argument("--blocks", type=int, default=200)
    ap.add_argument("--n-compile", type=int, default=100)
    ap.add_argument("--n-verify", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from time_uni5 import cpu_name

    import qctrl.gkp.sbs_v2 as S

    # ---- (a) tracker
    R._V.update(setting=a.setting, cal="eth20", tables=str(a.root / "tables"),
                m={"k1": 2.0, "k0.3": 1.5, "k0.1": 1.5, "closed": 1.0}, ecal=0.03, T=50.0)  # fmt: skip
    nz, meas = R.setting_noise(a.setting)

    class _E:  # make_ctrl only needs t_half_us
        t_half_us = 75.0

    tr = R.make_ctrl("oursF", 0, None, _E(), meas, (3e-4, 0.3))
    rng = np.random.default_rng(0)
    t_inc, t_blk, t_pred = [], [], []
    for b in range(a.blocks):
        recs = rng.choice([-1, 1], size=(R.BLOCK, 2 * S.M_WIN))
        t0 = time.perf_counter()
        for k in range(R.BLOCK - 1):
            tr.update(b * R.BLOCK + k, recs[k])
        t1 = time.perf_counter()
        tr.update(b * R.BLOCK + R.BLOCK - 1, recs[-1])
        t2 = time.perf_counter()
        t_inc.append(t1 - t0)
        (t_pred if tr.n_blocks % tr.predict_every == 0 else t_blk).append(t2 - t1)
    res = dict(device=cpu_name(), threads=os.environ.get("OMP_NUM_THREADS", "default"),
               setting=a.setting, block_windows=R.BLOCK, block_s=R.BLOCK * S.M_WIN * 150e-6,
               grid=[len(tr.E), len(tr.Dg), len(tr.s_nodes)],
               tracker_counts_249=stats(t_inc), tracker_block_update=stats(t_blk),
               tracker_block_update_with_predict=stats(t_pred))  # fmt: skip
    print(json.dumps(res, indent=1), flush=True)

    # ---- (b) uni_v5 recompile, (c) verify
    import effgate as G
    from feas_uni5 import compiler, trap

    from qctrl.compiler.api import amps_np_u

    t0 = time.time()
    comp = compiler()
    res["uni5_load_s"] = time.time() - t0

    def compile_one(e_t, d_t):
        r = comp.compile(trap(1 + d_t / 1e4), "CD", G.X_BIG, 50.0,
                         told_hw=dict(omega_scale=1.0 + e_t), verify=False, n_slots=400)  # fmt: skip
        _, A, Ad = amps_np_u("CD", r.coef, 50.0, 400, r.info["trap"]["delta"], 0.85)
        return A, Ad

    t0 = time.time()
    compile_one(0.03, 0.0)
    res["uni5_first_call_s"] = time.time() - t0
    tc, pulses = [], []
    for _ in range(a.n_compile):
        e_t, d_t = rng.uniform(-0.005, 0.095), rng.uniform(-230, 230)
        t0 = time.perf_counter()
        A, Ad = compile_one(e_t, d_t)
        tc.append(time.perf_counter() - t0)
        pulses.append((A, Ad, d_t))
    res["uni5_recompile"] = stats(tc)
    print(json.dumps(res["uni5_recompile"]), flush=True)
    t0 = time.time()
    M = G.BigCDModel(a.table, N=400)
    res["verify_model_load_s"] = time.time() - t0
    M.gate(pulses[0][0], pulses[0][1], 50.0, s_eta=1.0, s_delta=G.hz2s(pulses[0][2]),
           s_delta_told=G.hz2s(pulses[0][2]))  # warm-up  # fmt: skip
    tv = []
    for A, Ad, d_t in pulses[: a.n_verify]:
        t0 = time.perf_counter()
        M.gate(A, Ad, 50.0, s_eta=1.0, s_delta=G.hz2s(d_t), s_delta_told=G.hz2s(d_t))
        tv.append(time.perf_counter() - t0)
    res["verify_c100"] = stats(tv)
    blk = res["tracker_block_update"]["median_ms"]
    res["end_to_end_median_ms"] = dict(
        no_verify=blk + res["uni5_recompile"]["median_ms"],
        with_verify=blk + res["uni5_recompile"]["median_ms"] + res["verify_c100"]["median_ms"],
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
