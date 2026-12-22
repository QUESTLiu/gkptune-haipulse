# ruff: noqa: E501, SIM300
"""Certificate points for CR_mm_v1 (multi-ion multi-mode CR net). NEW seed 20261501.

Closed, told hw (told = true), CR new target, cap Omega_k < 1.7, theta 0.10-0.50, T 0.70-2.00x,
told eta_p 0.85-1.15 (x 0.05), told delta 0.95-1.05 (x 2 pi 10 kHz). Traps: N 2-5 ions, axial or
one radial direction, sampled like analysis/multimode_fno/trap.sample_trap (target mode 1.2-3.0
MHz, |b_{i0 p}| >= 0.3, |eta_{i0 k}| <= 0.12, every spectator >= 0.3 MHz from the tones = the
net's training domain), but N fixed per point (weights N 2/3/4/5 = 0.30/0.30/0.25/0.15, chosen for
the full-model cost) and eta_p, delta, nu_p set by the point. Close traps: trap_close.sample_trap_close
with the nearest spectator 0.08-0.30 MHz (OUTSIDE the net's training domain), N 2-4, <= 2 near modes.

Rows P = [theta, T_frac, s_eta, s_delta]. Sets (fixed here, before any result):
  off      64  uniform random in the box (interior)
  tedge    16  T 0.70-0.78
  thi      10  T 1.90-2.00
  xlo       8  theta = 0.10
  xhi      10  theta = 0.50
  corner   16  all 16 corners of (theta, T, eta, delta), random trap
  hard     20  theta 0.45-0.50, T 0.70-0.75 (the hard corner of the effB certificate)
  nuedge   10  target mode at 1.2 or 3.0 MHz (trap-range edge), rest random
  close    40  close radial traps, nearest spectator 0.08-0.30 MHz, rest random  (reported apart)
GRAPE subset gref (fixed here): all corner, all hard, first 8 tedge, first 16 off, first 4 xhi,
first 12 close = 76 points. Radial traps with every
spectator >= 0.3 MHz from the tones are rare in the sampler (radial modes sit within ~nu_p / (2 r^2)
of each other); radial physics is tested mainly by the close set. Convergence subset conv: first 6 off with N <= 4, first 4 corner with
N <= 4, first 4 hard with N <= 4, first 6 close with N <= 3 = 20 points.

    .venv/bin/python analysis/certify/cr_mm_v1/gen_points.py
Output: points.jsonl (one JSON per line: id, set, P, trap, gref, conv, seed)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "analysis/multimode_fno"))
import trap as TR  # noqa: E402
import trap_close as TC  # noqa: E402

SEED = 20261501
LO = np.array([0.10, 0.70, 0.85, 0.95])
HI = np.array([0.50, 2.00, 1.15, 1.05])
NW = {2: 0.30, 3: 0.30, 4: 0.25, 5: 0.15}


def draw_trap(rng, N, s_eta, s_delta, nu_mhz=None, kinds=("axial", "radial"), max_tries=2000):
    for _ in range(max_tries):
        kind = kinds[rng.integers(len(kinds))]
        ratio = float(rng.uniform(2.5, 6.0))
        w, b = TR.axial_w(N) if kind == "axial" else TR.radial_w(N, ratio)
        p = int(rng.integers(N))
        ok = np.where(np.abs(b[:, p]) >= 0.3)[0]
        if len(ok) == 0:
            continue
        i0 = int(rng.choice(ok))
        nu = nu_mhz if nu_mhz is not None else float(rng.uniform(TR.NU_LO, TR.NU_HI))
        tr = TR.make_trap(kind, N, i0, p, TR.TWO_PI * nu, TR.ETA0 * s_eta, s_delta, ratio)
        if np.any(np.abs(tr.eta[i0]) > TR.ETA_MAX):
            continue
        if len(tr.spec) and np.min(np.abs(tr.det_s())) < TR.DMIN:
            continue
        return tr
    raise RuntimeError("no trap")


def build():
    rng = np.random.default_rng(SEED)
    Ns = np.array(list(NW))
    pw = np.array(list(NW.values()))

    def rN():
        return int(rng.choice(Ns, p=pw))

    def rnd():
        return LO + (HI - LO) * rng.random(4)

    rows = []

    def add(st, P, tr):
        P = np.asarray(P, float).copy()
        P[2], P[3] = tr.eta_p / TR.ETA0, tr.delta / TR.DELTA0
        rows.append(dict(set=st, P=P.tolist(), trap=tr.to_dict(), seed=int(rng.integers(1 << 30))))

    for _ in range(64):
        P = rnd()
        add("off", P, draw_trap(rng, rN(), P[2], P[3]))
    for _ in range(16):
        P = rnd()
        P[1] = rng.uniform(0.70, 0.78)
        add("tedge", P, draw_trap(rng, rN(), P[2], P[3]))
    for _ in range(10):
        P = rnd()
        P[1] = rng.uniform(1.90, 2.00)
        add("thi", P, draw_trap(rng, rN(), P[2], P[3]))
    for _ in range(8):
        P = rnd()
        P[0] = 0.10
        add("xlo", P, draw_trap(rng, rN(), P[2], P[3]))
    for _ in range(10):
        P = rnd()
        P[0] = 0.50
        add("xhi", P, draw_trap(rng, rN(), P[2], P[3]))
    for k in range(16):
        bits = [(k >> j) & 1 for j in range(4)]
        P = np.where(bits, HI, LO)
        add("corner", P, draw_trap(rng, rN(), P[2], P[3]))
    for _ in range(20):
        P = rnd()
        P[0] = rng.uniform(0.45, 0.50)
        P[1] = rng.uniform(0.70, 0.75)
        add("hard", P, draw_trap(rng, rN(), P[2], P[3]))
    for k in range(10):
        P = rnd()
        add("nuedge", P, draw_trap(rng, rN(), P[2], P[3], nu_mhz=(1.2, 3.0)[k % 2]))
    for _ in range(40):
        P = rnd()
        tr = TC.sample_trap_close(rng, dlo=TR.TWO_PI * 0.08, n_choices=(2, 3, 4), nnear_max=2)
        add("close", P, tr)
    # subsets
    cnt = {}
    for i, r in enumerate(rows):
        st = r["set"]
        cnt[st] = cnt.get(st, 0) + 1
        k = cnt[st]
        r["id"] = f"m{i:03d}"
        g = {"corner": 99, "hard": 99, "tedge": 8, "off": 16, "xhi": 4, "close": 12}
        r["gref"] = bool(k <= g.get(st, 0))
    lim = {"off": (6, 4), "corner": (4, 4), "hard": (4, 4), "close": (6, 3)}
    cc = {}
    for r in rows:
        st, N = r["set"], len(r["trap"]["nus"])
        r["conv"] = False
        if st in lim and N <= lim[st][1] and cc.get(st, 0) < lim[st][0]:
            cc[st] = cc.get(st, 0) + 1
            r["conv"] = True
    return rows


def main():
    rows = build()
    (HERE / "points.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    from collections import Counter

    print("n", len(rows), Counter(r["set"] for r in rows))
    print("N", Counter(len(r["trap"]["nus"]) for r in rows))
    print("kind", Counter(r["trap"]["kind"] for r in rows))
    print("gref", sum(r["gref"] for r in rows), "conv", sum(r["conv"] for r in rows))
    for r in rows:
        if r["set"] == "close":
            tr = TR.Trap.from_dict(r["trap"])
            print(
                r["id"],
                "N",
                tr.N,
                f"dmin {np.min(np.abs(tr.det_s())) / TR.TWO_PI:.3f} MHz",
                end="; ",
            )
    print()


if __name__ == "__main__":
    main()
