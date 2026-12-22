# ruff: noqa: E501
"""Time to target with the one-time setup of each trap excluded (GPU, fresh-trap benchmark).

Clock: t(first full-model-checked crossing) - t(first effective-model evaluation), so building and compiling
the effective model is left out for both methods. Same data and success rule as fig_synth_ttt.py.

    .venv/bin/python paper_v2/figures/setup_excluded.py
"""

import numpy as np
import synth_common as S

SF = S.speed_final()
N = S.Numbers(
    "setup_excluded", "Setup-excluded time to target, GPU, closed, 12 fresh traps per gate."
)
for g in S.GATES:
    ids = sorted(i for i, p in SF.MAIN.items() if p["gate"] == g)
    for arm in ("net", "grape"):
        t, first, fwd = [], [], []
        for pid in ids:
            r = SF.run("gpu", arm, pid)
            tc = SF.t_cross(r, S.TARGET[g], SF.judge(pid), "gpu", arm)
            first.append(r["t"]["first_eval"])
            t.append(tc - r["t"]["first_eval"])
            if arm == "net":
                fwd.append(r["t"]["net_fwd"])
        t = np.array(t)
        med = np.median(t)
        s = f"{np.isfinite(t).sum()}/12, median {med:.3g} s (inf = not reached), setup median {np.median(first):.3g} s"
        if fwd:
            s += f", forward median {1e3 * np.median(fwd):.3g} ms"
        N.add(f"{S.GNAME[g]} {arm}", s, "run_gpu + judge, make_final.t_cross")
        print(g, arm, s)
N.write()
