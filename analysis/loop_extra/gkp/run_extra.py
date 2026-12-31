# ruff: noqa: E402
"""Extra loop checks: run_ft.py of gkp_full_test UNCHANGED, with small patches
applied from outside before its main() runs (nothing in gkp_full_test is edited).

Patches (each adds a tag to the run directory name):
  --herald H     herald detection efficiency (default run_ft 0.015)           tag _hH
  --ro-err F     tracker readout model off by x/÷ F (default run_ft 1.1)        tag _roF
  --s-fixed S    tracker noise scale NOT learned: only the table node closest
                 to S (model noise = 1.5 k x S)                                 tag _sS
  --jump J       abrupt delta step of +J Hz at --t-jump s (default 300)         tag _jJ
All other arguments go to run_ft.main() as they are. Code dir with run_ft.py: env FT_CODE
(default: this repo). Resumable exactly as run_ft (one JSON per run, checkpoint pickles).

    FT_CODE=~/qctrl_ftsp python run_extra.py --herald 0.005 --setting k1 --cal eth20 \
        --ctrls oursF --q 3e-4,0.3 --seed-list 0 --t-run 600 --workers 1 --grid G --tables T \
        --m k1=2,k0.3=1.5 --ecal k1=0.03,k0.3=0.03 --root D
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FT_CODE = Path(os.environ.get("FT_CODE", str(HERE.parents[2]))).expanduser()
sys.path.insert(0, str(FT_CODE / "analysis/gkp_plan/gkp_full_test"))
import run_ft as R


class JumpDrift:
    """drift_ft path + a step of +J Hz in delta at t >= t_jump (eta*Omega unchanged)."""

    def __init__(self, base, J, t_jump):
        self.base, self.J, self.t_jump = base, float(J), float(t_jump)

    def __call__(self, t):
        e, d = self.base(t)
        return (e, d + (self.J if t >= self.t_jump else 0.0))


_orig_tables = R.tables
_orig_drift = R.make_drift
_P: dict = {}


def tables_fixed(meas_true, seed):
    meas, (fe, fd, logPs, nodes, sha) = _orig_tables(meas_true, seed)
    i = min(range(len(nodes)), key=lambda j: abs(nodes[j] - _P["s_fixed"]))
    return meas, (fe, fd, [logPs[i]], (nodes[i],), sha)


def drift_jump(seed, t_run):
    return JumpDrift(_orig_drift(seed, t_run), _P["jump"], _P["t_jump"])


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--herald", type=float, default=None)
    ap.add_argument("--ro-err", type=float, default=None)
    ap.add_argument("--s-fixed", type=float, default=None)
    ap.add_argument("--jump", type=float, default=None)
    ap.add_argument("--t-jump", type=float, default=300.0)
    a, rest = ap.parse_known_args()
    tag = ""
    if a.herald is not None:
        R.HERALD = a.herald
        tag += f"_h{a.herald:g}"
    if a.ro_err is not None:
        R.RO_ERR = (a.ro_err, a.ro_err)
        tag += f"_ro{a.ro_err:g}"
    if a.s_fixed is not None:
        _P["s_fixed"] = a.s_fixed
        R.tables = tables_fixed
        tag += f"_s{a.s_fixed:g}"
    if a.jump is not None:
        _P["jump"], _P["t_jump"] = a.jump, a.t_jump
        R.make_drift = drift_jump
        tag += f"_j{a.jump:g}at{a.t_jump:g}"
    if "--tag" in rest:
        i = rest.index("--tag")
        rest[i + 1] = rest[i + 1] + tag
    else:
        rest += ["--tag", tag]
    sys.argv = [sys.argv[0]] + rest
    R.main()


if __name__ == "__main__":
    main()
