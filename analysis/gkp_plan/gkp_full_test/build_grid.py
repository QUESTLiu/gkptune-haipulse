# ruff: noqa: E501
"""Build the EffGrid of the big sBs CD (uni_v5 pulse, effective ion model) for the full test.

Grid (tensor Chebyshev nodes): told eta*Omega e_t, told delta d_t (Hz), true drive scale
a = 1 + e_true, true - told delta m_d (Hz). For each told node the pulse is uni_v5 at told
(s_eta 1, s_delta 1 + d_t / 1e4, s_om 1 + e_t) - a real net input, NEVER a pulse division; the
ion feels limit(a x command) (per-tone cap 1.7, as the compiler); the gate is
propagated in the effective model (bigcd_real BigCDModel, table c<c>) at the true delta
d_t + m_d, written in the told frame, and the m_d turn is taken out. Flip corrections W_k at the
pulse at told (e_t = --flip-et, 0) for every m_d node.

Work is split into parts (one npz per (e_t, d_t) told node, resumable, progress file); --merge
writes grid_T<T>_c<c>.npz.

    python build_grid.py --T 50 --part 0 --n-parts 4 --root D
    python build_grid.py --T 50 --merge --root D
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(ROOT / "analysis/gkp_plan/bigcd_real"), str(ROOT / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from qctrl.gkp.full_test import cheb  # noqa: E402

# grid ranges (fixed before any loop run): told eta*Omega -1 ... +10 % (uni_v5's big CD is ~4 %
# too strong for GKP: the one-time gate calibration sits near +4 %, tracker +-3 % around it +
# dither 0.5 %), told delta +-230 Hz (every told value is clipped to this by the runner), true
# drive scale 1 +- 0.7 % (published Omega drift +-0.25 %), true - told delta +-400 Hz (mains +
# drift + calibration error, fixed pulse included)
GRID = dict(et=(7, -0.01, 0.10), dt=(7, -230.0, 230.0), a=(3, 0.993, 1.007), md=(11, -400.0, 400.0))


def nodes(name, override=None):
    n, lo, hi = override.get(name, GRID[name]) if override else GRID[name]
    return cheb(n, lo, hi)


SUFFIX = ""  # --name: grid variant (e.g. "_aw" = wide true-drive range)


def part_path(root, T, c, i, j):
    return Path(root) / "grid_parts" / f"T{T:g}_c{c}{SUFFIX}" / f"et{i}_dt{j}.npz"


class Builder:
    def __init__(self, T, table, n_slots=400):
        import effgate as G
        from feas_uni5 import compiler

        self.G = G
        self.T = float(T)
        self.M = G.BigCDModel(table, N=n_slots)
        self.c = self.M.c
        self.comp = compiler()
        self.n_slots = n_slots

    def command(self, e_t, d_t):
        """uni_v5 command amplitudes (n_slots, 2) at told (e_t, d_t); returns (A, Ad, info)."""
        from feas_uni5 import trap

        from qctrl.compiler.api import amps_np_u

        G = self.G
        t0 = time.time()
        res = self.comp.compile(trap(1 + d_t / 1e4), "CD", G.X_BIG, self.T,
                                told_hw=dict(omega_scale=1.0 + e_t), verify=False,
                                n_slots=self.n_slots)  # fmt: skip
        _, A, Ad = amps_np_u("CD", res.coef, self.T, self.n_slots, res.info["trap"]["delta"], 0.85)
        return (
            A,
            Ad,
            dict(
                t_net_s=time.time() - t0, warnings=res.warnings, net_input=res.info.get("net_input")
            ),
        )

    def gate(self, A, Ad, d_t, m_d, flips=False):
        from qctrl.compiler.api import limit_np  # noqa: F401  (limit applied by caller)

        G = self.G
        return self.M.gate(A, Ad, self.T, s_eta=1.0, s_delta=G.hz2s(d_t + m_d),
                           s_delta_told=G.hz2s(d_t), flips=flips)  # fmt: skip

    def sectors(self, V):
        from qctrl.gkp.full_test import sector_index

        idx = sector_index(self.c)
        off = np.abs(V[np.ix_(idx[0], idx[1])]).max()
        assert off < 1e-8, f"parity broken {off}"
        return np.stack([V[np.ix_(i, i)] for i in idx])

    def unturn(self, S, m_d):
        from qctrl.gkp.full_test import sector_index

        nn2 = np.r_[np.arange(self.c), np.arange(self.c)].astype(float)
        nsec = np.stack([nn2[i] for i in sector_index(self.c)])
        turn = np.exp(+1j * 2 * math.pi * 1e-6 * m_d * self.T * nsec)
        return (
            turn[..., :, None] * S
            if S.ndim == 3
            else turn[None, :, :, None] * S * np.conj(turn)[None, :, None, :]
        )


def build_part(b: Builder, root, i, j, ov):
    from qctrl.compiler.api import limit_np

    out = part_path(root, b.T, b.c, i, j)
    if out.exists():
        return out
    et, dt, aa, md = (nodes(n, ov) for n in ("et", "dt", "a", "md"))
    e_t, d_t = float(et[i]), float(dt[j])
    t0 = time.time()
    A, Ad, info = b.command(e_t, d_t)
    V = np.zeros((len(aa), len(md), 2, b.c, b.c), dtype=np.complex64)
    peaks = []
    for a_i, r in enumerate(aa):
        Ap, Adp = limit_np(A, Ad, r, 0.85)
        peaks.append(float(2 * np.abs(Ap).max()))
        for m_i, m in enumerate(md):
            S = b.sectors(b.gate(Ap, Adp, d_t, float(m)))
            V[a_i, m_i] = b.unturn(S, float(m))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, V=V, e_t=e_t, d_t=d_t, A=A, Ad=Ad, peaks=np.asarray(peaks),
             info=json.dumps(info, default=str), t_s=time.time() - t0)  # fmt: skip
    os.replace(tmp, out)
    return out


def build_flips(b: Builder, root, ov, e_t=0.04):
    from qctrl.compiler.api import limit_np

    out = Path(root) / "grid_parts" / f"T{b.T:g}_c{b.c}{SUFFIX}" / "flips.npz"
    if out.exists():
        return out
    md = nodes("md", ov)
    A, Ad, _ = b.command(e_t, 0.0)
    Ap, Adp = limit_np(A, Ad, 1.0, 0.85)
    Ws = []
    for m in md:
        V, fl = b.gate(Ap, Adp, 0.0, float(m), flips=True)
        Vh = V.conj().T
        Ws.append(np.stack([b.unturn(b.sectors(F @ Vh), float(m)) for F in fl]))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, W=np.asarray(Ws, dtype=np.complex64), e_t=e_t)
    os.replace(tmp, out)
    return out


def merge(root, T, c, ov):
    et, dt, aa, md = (nodes(n, ov) for n in ("et", "dt", "a", "md"))
    V = np.zeros((len(et), len(dt), len(aa), len(md), 2, c, c), dtype=np.complex64)
    peaks = np.zeros((len(et), len(dt), len(aa)))
    warn = {}
    for i in range(len(et)):
        for j in range(len(dt)):
            z = np.load(part_path(root, T, c, i, j))
            V[i, j] = z["V"]
            peaks[i, j] = z["peaks"]
            w = json.loads(str(z["info"])).get("warnings")
            if w:
                warn[f"{i},{j}"] = w
    W = np.load(Path(root) / "grid_parts" / f"T{T:g}_c{c}{SUFFIX}" / "flips.npz")["W"]
    out = Path(root) / f"grid_T{T:g}_c{c}{SUFFIX}.npz"
    np.savez(out, et=et, dt=dt, a=aa, md=md, V=V, W=W, T=T, peaks=peaks)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    (Path(root) / f"grid_T{T:g}_c{c}{SUFFIX}.json").write_text(json.dumps(dict(
        sha256=sha, nodes={k: nodes(k, ov).tolist() for k in GRID}, peak_max=float(peaks.max()),
        warnings=warn), indent=1))  # fmt: skip
    print(out, sha, "peak max", peaks.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument(
        "--table", default=str(DATA_DIR / "bigcd_real/table_CDbig_c100.npz")
    )
    ap.add_argument("--c", type=int, default=100)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--n-parts", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--small", action="store_true", help="tiny grid (smoke test)")
    ap.add_argument("--flip-et", type=float, default=0.04)
    ap.add_argument("--a-nodes", default=None, help="true drive scale nodes 'n,lo,hi'")
    ap.add_argument("--name", default="", help="grid variant suffix (parts dir + output name)")
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = a.name
    ov = (
        dict(et=(2, 0.02, 0.06), dt=(2, -40.0, 40.0), a=(2, 0.99, 1.01), md=(3, -100.0, 100.0))
        if a.small
        else None
    )
    if a.a_nodes:
        n, lo, hi = a.a_nodes.split(",")
        ov = dict(ov or {}, a=(int(n), float(lo), float(hi)))
    if a.merge:
        merge(a.root, a.T, a.c, ov)
        return
    b = Builder(a.T, a.table)
    et, dt = nodes("et", ov), nodes("dt", ov)
    todo = [(i, j) for i in range(len(et)) for j in range(len(dt))]
    mine = todo[a.part :: a.n_parts]
    prog = a.root / "progress" / f"grid_T{a.T:g}{SUFFIX}_p{a.part}.txt"
    prog.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.part == 0:
        build_flips(b, a.root, ov, a.flip_et)
    for n, (i, j) in enumerate(mine):
        build_part(b, a.root, i, j, ov)
        prog.write_text(f"{n + 1}/{len(mine)} et{i} dt{j} {time.time() - t0:.0f}s\n")
    prog.write_text(f"DONE {len(mine)} in {time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
