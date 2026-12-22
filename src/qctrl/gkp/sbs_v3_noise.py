"""sBs loop v3: drift tracker that LEARNS its noise scale in the loop (nuisance parameter).

Problem (analysis/gkp_plan/sbs_loop_v2/): the v2 tracker ``OursV2`` uses a
fixed noise model that is wrong by +-30 %; the seeds whose model assumes 30 % less noise explain
the extra (mains + white) noise as a delta mismatch and move the told delta by tens of Hz.

Fix: one nuisance parameter s = common scale of every noise strength in the estimator's model
(``NoiseV2.scaled(s)``: white dephasing, mains amplitude, heating, recoil, spin T2, readout
flip). The block likelihood is computed for stationary window tables at fixed nodes s_k and
summed with the SAME forgetting as (eps, delta); the accumulated log-likelihood is splined in
log s onto a fine grid, a weak Gaussian prior in log s is added (centre = the starting model,
i.e. the +-30 % wrong one), and the joint argmax over (eps, delta, s) sets the told values.
No extra settings and no dead time: s is read from the same sBs records (Fisher check: CRB of
s ~0.7 % with the 10 s memory, correlation with (eps, delta) < 0.1 at zero mismatch).

Rules fixed IN ADVANCE (before any v3 test run, not tuned on test seeds):
  * nodes S_NODES = 0.5 x 1.2^k, k = 0..7 (rounded): neither the truth (1.0) nor the starting
    models (0.7, 1.3) is a node, so the truth is reached only by interpolation;
  * fine grid: 71 points uniform in log s over the node range; cubic spline (natural) in log s;
  * prior on log s: N(log s0, 0.5^2), never forgotten (like the (eps, delta) prior);
  * forgetting exp(-T_block / 10 s) for all three parameters (v2 rule), block 250 windows;
  * dither, (eps, delta) prior and grids exactly as v2.
By construction the truth's noise IS a common-scale copy of the model (as in v2's +-30 %
error); a channel-skewed truth (``ETH_SKEW``) checks what happens when it is not.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline

from .sbs_loop import record_index
from .sbs_v2 import ETH_V2, PRIOR

S_NODES = tuple(round(0.5 * 1.2**k, 3) for k in range(8))  # 0.5 ... 1.792
N_S_FINE = 71
PRIOR_LOGS_SIGMA = 0.5

# channel-skewed truth (robustness check, fixed in advance): one scalar s cannot match it
ETH_SKEW = replace(
    ETH_V2,
    gamma_hz=ETH_V2.gamma_hz * 1.5,
    t2_us=ETH_V2.t2_us / 0.8,
    heat_per_s=ETH_V2.heat_per_s * 1.3,
    recoil_var=ETH_V2.recoil_var * 0.7,
    mains_scale=0.8,
    name="eth_skew",
)


def spline_weights(x_nodes, x_fine) -> np.ndarray:
    """W (n_fine, n_nodes) with W @ y_nodes = natural cubic spline of y at x_fine (linear in y)."""
    x_nodes = np.asarray(x_nodes, dtype=float)
    eye = np.eye(len(x_nodes))
    return np.asarray(CubicSpline(x_nodes, eye, axis=0, bc_type="natural")(x_fine))


class OursV3:
    """``OursV2`` + learned noise scale s (see module docstring).

    fe, fd : fine MISMATCH grids of the tables (eps ratio, delta Hz), same for every node
    logPs  : list over S nodes of log P (n_fe, n_fd, n_class, 64) (float32)
    s0     : starting model scale (prior centre), e.g. 0.7 or 1.3
    """

    name, needs_records, ff = "ours3", True, False

    def __init__(
        self,
        fe,
        fd,
        logPs,
        s_nodes,
        dither,
        s0: float,
        block: int = 250,
        forget: float = 1.0,
        prior=PRIOR,
        prior_logs_sigma: float = PRIOR_LOGS_SIGMA,
        n_s_fine: int = N_S_FINE,
        ge_abs=None,
        gd_abs=None,
    ):
        self.fe, self.fd, self.logPs, self.dither = fe, fd, list(logPs), tuple(dither)
        self.s_nodes = np.asarray(s_nodes, dtype=float)
        assert len(self.logPs) == len(self.s_nodes)
        self.block, self.forget = block, forget
        self.E = np.arange(-0.08, 0.08 + 1e-9, 5e-4) if ge_abs is None else ge_abs
        self.Dg = np.arange(-50.0, 50.0 + 1e-9, 0.25) if gd_abs is None else gd_abs
        ls = np.log(self.s_nodes)
        self.ls_fine = np.linspace(ls[0], ls[-1], n_s_fine) if len(ls) > 1 else ls.copy()
        self.s_fine = np.exp(self.ls_fine)
        self.W = spline_weights(ls, self.ls_fine) if len(ls) > 1 else np.ones((1, 1))
        self.acc = np.zeros((len(self.s_nodes), len(self.E), len(self.Dg)))
        self.logprior = -0.5 * (
            (self.E[:, None] / prior[0]) ** 2 + (self.Dg[None, :] / prior[1]) ** 2
        )
        self.logprior_s = -0.5 * ((self.ls_fine - math.log(s0)) / prior_logs_sigma) ** 2
        self.s0 = float(s0)
        self.told = (0.0, 0.0)
        self.s_hat = float(s0)
        self.counts = np.zeros((self.logPs[0].shape[2], self.logPs[0].shape[3]))
        self.n = 0
        self.history = []

    def told_offset(self, k, t, slow):
        return self.told, self.dither[k % len(self.dither)]

    def _mapped_index(self):
        r = (1.0 + self.E) / (1.0 + self.told[0]) - 1.0
        ie = np.clip(np.rint((r - self.fe[0]) / (self.fe[1] - self.fe[0])), 0, len(self.fe) - 1)
        dd = self.Dg - self.told[1]
        idd = np.clip(np.rint((dd - self.fd[0]) / (self.fd[1] - self.fd[0])), 0, len(self.fd) - 1)
        return ie.astype(int), idd.astype(int)

    def update(self, k, rec):
        self.counts[k % len(self.dither), record_index(rec)] += 1
        self.n += 1
        if self.n < self.block:
            return
        ie, idd = self._mapped_index()
        c32 = self.counts.astype(np.float32)
        for i, lp in enumerate(self.logPs):
            ll = np.einsum("ijkq,kq->ij", lp, c32)
            self.acc[i] = self.forget * self.acc[i] + ll[ie[:, None], idd[None, :]]
        tot = np.tensordot(self.W, self.acc, axes=(1, 0))  # (n_s_fine, nE, nD)
        tot += self.logprior[None] + self.logprior_s[:, None, None]
        a, i, j = np.unravel_index(np.argmax(tot), tot.shape)
        self.told = (float(self.E[i]), float(self.Dg[j]))
        self.s_hat = float(self.s_fine[a])
        self.history.append((k, self.told, self.s_hat))
        self.counts[:] = 0
        self.n = 0
