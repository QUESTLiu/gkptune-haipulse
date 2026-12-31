# ruff: noqa: E402
"""Update-delay test (paper Sec. V-E). run_ft.py of gkp_full_test UNCHANGED; patches from outside:

  --mode pipe|block --delay D   the correction computed from data up to time t is applied at t + D
      pipe   every 112.5 ms block gives a new correction; each one lands D later (D = latency only)
      block  a new pulse is requested only when the last one has landed, from the newest estimate
             at that moment (D = latency AND update period: the slow-optimizer case)
      D = 0: both are the tuned OursF of the main test (estimate applied in the next block).
  --walk W                      delta random walk W Hz/sqrt(s) instead of 0.3 (same normal draws)
  --jump J --t-jump T           delta step (run_extra.JumpDrift)
While waiting, the OLD pulse (shape + frame + dither pair) keeps running. The likelihood always uses
the correction that was really applied (a block is split when a pulse lands inside it). Told delta
is clipped at +-224 Hz (inside the gate grid), as gkp/run_clip.py. Resumable as run_ft.

    FT_CODE=~/qctrl_ftsp python run_dly.py --mode block --delay 10 --setting k1 --cal eth20 \
        --ctrls oursF --q 3e-4,0.3 --seed-list 0 ... --root D
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["LAT_FAST_STACK"] = "0"  # run_lat's faster contraction off: bitwise = run_ft
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gkp"))
import run_extra as X  # (puts run_ft on sys.path)
import run_lat as L

from qctrl.gkp.full_test import OursF, drift_ft
from qctrl.gkp.noise_sweep_v3 import CAL

R = X.R
R.TOLD_D = 224.0
_P: dict = {}
_orig_ctrl = R.make_ctrl


class DlyF(L.LatF):
    """OursF + delay (LatF's segment-aware likelihood; told_offset replaced)."""

    def setup_dly(self, mode, delay):
        self.setup(delay, self.told)
        self.mode = mode
        self.queue = []  # [(told, t_land)], in landing order
        self.seen = 0  # last block whose estimate was looked at

    def told_offset(self, k, t, slow):
        new = None
        while self.queue and t >= self.queue[0][1] - 1e-9:
            new = self.queue.pop(0)[0]
        fresh = self.n_blocks > self.seen
        if fresh and (self.mode == "pipe" or not self.queue):
            self.seen = self.n_blocks
            if self.lat <= 0:
                new = tuple(self.told)
            else:
                self.queue.append((tuple(self.told), t + self.lat))
            self.n_req += 1
        if new is not None and new != self.applied:
            if self.counts.sum() > 0:
                self.segs.append((self.seg_told, self.counts.copy()))
                self.counts[:] = 0
            self.applied = self.seg_told = new
        return self.applied, self.dither[k % len(self.dither)]


def make_ctrl(name, seed, drift, e, meas, extra):
    tr = _orig_ctrl(name, seed, drift, e, meas, extra)
    if isinstance(tr, OursF):
        tr.__class__ = DlyF
        tr.setup_dly(_P["mode"], _P["delay"])
    return tr


def make_drift(seed, t_run):
    d = drift_ft(seed, t_run, CAL[R._V["cal"]].sd_hz, walk=_P["walk"])
    return X.JumpDrift(d, _P["jump"], _P["t_jump"]) if _P["jump"] else d


def main():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--mode", choices=("pipe", "block"), default="block")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--walk", type=float, default=0.3)
    ap.add_argument("--jump", type=float, default=0.0)
    ap.add_argument("--t-jump", type=float, default=300.0)
    a, rest = ap.parse_known_args()
    _P.update(vars(a))
    R.make_ctrl, R.make_drift = make_ctrl, make_drift
    tag = "_" + (f"w{a.walk:g}" if a.walk != 0.3 else f"j{a.jump:g}" if a.jump else "pub")
    if "oursF" in rest[rest.index("--ctrls") + 1]:
        tag += f"_{a.mode}{a.delay:g}"
    sys.argv = [sys.argv[0]] + rest + ["--tag", tag]
    R.main()


if __name__ == "__main__":
    main()
