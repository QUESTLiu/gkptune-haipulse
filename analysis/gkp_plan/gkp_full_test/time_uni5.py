"""Wall time of one uni_v5 raw recompile of the big sBs CD (x 1.2584, T 50 us, 1 ion), as used in
the full test (told s_om, s_delta change every recompile). Process start / net load / first jit
are reported separately; then N recompiles at random told values (verify off, as in the loop).

    python time_uni5.py --n 50 --out D/time_uni5.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(ROOT / "analysis/gkp_plan/bigcd_real"), str(ROOT / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.startswith("model name"):
                    return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=None, help="unused (batch wrapper)")
    a = ap.parse_args()
    t0 = time.time()
    import effgate as G
    from feas_uni5 import compiler, trap

    from qctrl.compiler.api import amps_np_u

    comp = compiler()
    t_load = time.time() - t0

    def one(e_t, d_t):
        tr = trap(1 + d_t / 1e4)
        hw = dict(omega_scale=1.0 + e_t)
        res = comp.compile(tr, "CD", G.X_BIG, 50.0, told_hw=hw, verify=False, n_slots=400)
        amps_np_u("CD", res.coef, 50.0, 400, res.info["trap"]["delta"], 0.85)

    t1 = time.time()
    one(0.03, 0.0)
    t_first = time.time() - t1
    rng = np.random.default_rng(0)
    ts = []
    for _ in range(a.n):
        e_t, d_t = rng.uniform(-0.005, 0.095), rng.uniform(-230, 230)
        t1 = time.time()
        one(e_t, d_t)
        ts.append(time.time() - t1)
    res = dict(device=cpu_name(), threads=os.environ.get("OMP_NUM_THREADS", "default"),
               jax_platform=os.environ.get("JAX_PLATFORMS", ""), t_load_s=t_load,
               t_first_call_s=t_first, n=a.n, median_s=float(np.median(ts)),
               p90_s=float(np.quantile(ts, 0.9)), max_s=float(np.max(ts)))  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
