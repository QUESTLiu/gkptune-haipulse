"""Big sBs CD on the real ion (beyond Lamb-Dicke, carrier included) via the all-order effective
model of ``analysis/effective_model`` (imported read-only; tables built by its build_table.py).

Pulses (tone amplitudes the ion sees, A_k, k = +1, -1, balanced tones A_-1 = -conj(A_+1)):
  * ``flat``   flat formula pulse with 1 us sin^2 edges (``score_full.cd_flat_smooth``), times one
               complex calibration factor (amplitude, phase) fitted ONCE at nominal hw in this
               model on the code-space fidelity (``calibrate_flat``);
  * ``net``    effB_CDbig_cap17_v1 raw (smooth spline coefficients);
  * ``net20``  net + 20 Adam steps on the net's own training loss (F45 + 0.3 F4) in the c80
               training model (as ``eval_net.py``).
Old-pulse-kept drift: the commanded drive is unchanged, so the ion-seen A scales with the true
Omega / told Omega; eta and delta enter the model as truth.

Unitaries are returned in the frame that follows the TOLD delta (V = exp(+i delta_told T n) U),
in the (sz = +1, sz = -1) x Fock basis, ancilla first (same as EngineV2's spin index).
"""

from __future__ import annotations

import json
import math
import os
import sys
from functools import cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EFF = ROOT / "analysis/effective_model"
for p in (str(ROOT), str(ROOT / "src"), str(ROOT / "scripts"), str(EFF),
          str(ROOT / "analysis/exact_ham"), str(ROOT / "analysis/robustness_maps")):  # fmt: skip
    if p not in sys.path:
        sys.path.insert(0, p)

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

DATA = Path(os.environ.get("BCR_DATA", DATA_DIR / "bigcd_real"))
TABLE_TRAIN = Path(
    os.environ.get(
        "BCR_TRAIN_TABLE", DATA_DIR / "effective_model/phaseB/table_CDbig_c80.npz"
    )
)
CKPT = ROOT / "checkpoints/fno/effB_CDbig_cap17_v1/best.pkl"
DELTA0 = 2 * math.pi * 0.01  # rad/us
T_NAT = 100.0
X_BIG = math.sqrt(math.pi / 2) * math.cosh(0.09)  # 1.2584 (sBs big CD at Delta 0.3)
P_ROT = np.array([1j, -1j])  # p half: laser phase + pi/2 -> A_+1 x i, A_-1 x (-i)


def hz2s(dhz: float) -> float:
    """Detuning offset in Hz -> s_delta (delta / delta0)."""
    return 1.0 + float(dhz) / 1e4


# --------------------------------------------------------------------------- code space
def code_basis(c: int, delta_gkp: float = 0.30, shift: float = 0.15) -> np.ndarray:
    from qctrl.gkp.states import displacement, gkp_state

    vecs = []
    for lab in ("0", "1"):
        psi = gkp_state(lab, delta_gkp, c)
        for s in (0, shift, -shift, 1j * shift, -1j * shift):
            vecs.append(displacement(s, c + 60)[:c, :c] @ psi)
    Q, _ = np.linalg.qr(np.stack(vecs, axis=1))
    return Q


def cd_target(x: complex, c: int) -> np.ndarray:
    """CD(x) = |+x><+x| D(x) + |-x><-x| D(-x), (2c x 2c), sz basis, ancilla first."""
    from qctrl.gkp.states import displacement

    D = displacement(x, c + 60)[:c, :c]
    Dm = displacement(-x, c + 60)[:c, :c]
    return 0.5 * np.block([[D + Dm, D - Dm], [D - Dm, D + Dm]])


def scores(V: np.ndarray, x: complex, Q: np.ndarray) -> dict:
    """Trace fidelities of V (2c x 2c, told frame) vs CD(x): qubit x code space (F_code),
    qubit x {n < 45} (F45), {n < 4} (F4), and the GKP |0>/|+> state fidelity with the ancilla in
    |+z> (F_state, mean over the two states)."""
    from qctrl.gkp.states import gkp_state

    c = V.shape[0] // 2
    Ut = cd_target(x, c)
    I2 = np.eye(2)
    out = {}
    QQ = np.kron(I2, Q)
    out["F_code"] = float(abs(np.trace(QQ.conj().T @ Ut.conj().T @ V @ QQ)) / QQ.shape[1])
    for K in (45, 4):
        cols = np.r_[np.arange(K), c + np.arange(K)]
        out[f"F{K}"] = float(abs(np.sum(Ut[:, cols].conj() * V[:, cols])) / (2 * K))
    fs = []
    for lab in ("0", "+"):
        v = np.r_[gkp_state(lab, 0.30, c), np.zeros(c)]
        a, b = V @ v, Ut @ v
        fs.append(abs(np.vdot(b, a)) ** 2)
    out["F_state"] = float(np.mean(fs))
    return out


# --------------------------------------------------------------------------- simulator
class BigCDModel:
    """Effective-model big CD at cutoff c (table built for that c), N slots, n_half segments."""

    def __init__(self, table: str | Path, N: int = 400, n_half: int = 16, kb: int = 24,
                 cap: float = 1.7):  # fmt: skip
        import effsim

        self.sim = effsim.EffSim(str(table), K=45, N=N, kb=kb, cap=cap)
        self.c, self.N, self.n_half = self.sim.c, N, n_half
        assert N % n_half == 0
        c = self.c
        self.idx = [np.asarray(i) for i in self.sim.idx]
        self.nn = np.r_[np.arange(c), np.arange(c)].astype(float)
        self._seg = jax.jit(self._segments_impl)

    # --- pulses -> slot arrays
    def A_net(self, coef: np.ndarray, T: float):
        A, Ad = self.sim.pulse(jnp.asarray(coef)[None], jnp.asarray([T]))
        return np.asarray(A[0]), np.asarray(Ad[0])

    def A_fun(self, Af, T: float, eps: float = 1e-4):
        t = (np.arange(self.N) + 0.5) * T / self.N
        A = np.asarray(Af(t))
        Ad = (np.asarray(Af(t + eps)) - np.asarray(Af(t - eps))) / (2 * eps)
        return A, Ad

    # --- propagation
    def _segments_impl(self, A, Ad, T, s_eta, s_delta):
        sim = self.sim
        m = sim.hw_mats(jnp.asarray([s_eta]), jnp.asarray([s_delta]))
        H = sim.heff_batch(m, A[None], Ad[None])[0]  # (N, 2, c, c)
        dt = T / self.N
        E = jax.vmap(jax.vmap(jax.scipy.linalg.expm))(-1j * dt * H)  # (N, 2, c, c)
        E = E.reshape(self.n_half, self.N // self.n_half, 2, self.c, self.c)

        def prod(Es):
            def st(U, e):
                return e @ U, None

            U0 = jnp.broadcast_to(jnp.eye(self.c, dtype=complex), (2, self.c, self.c))
            U, _ = jax.lax.scan(st, U0, Es)
            return U

        return jax.vmap(prod)(E)  # (n_half, 2, c, c) sector products, time order

    def full(self, S: np.ndarray) -> np.ndarray:
        """Sector pair (2, c, c) -> (2c x 2c) in the sz x Fock basis."""
        c = self.c
        U = np.zeros((2 * c, 2 * c), dtype=complex)
        for s, i in enumerate(self.idx):
            U[np.ix_(i, i)] = S[s]
        return U

    def segments(self, A, Ad, T, s_eta=1.0, s_delta=1.0) -> np.ndarray:
        return np.asarray(self._seg(jnp.asarray(A), jnp.asarray(Ad), float(T), float(s_eta),
                                    float(s_delta)))  # fmt: skip

    def gate(self, A, Ad, T, s_eta=1.0, s_delta=1.0, s_delta_told=None, flips=False):
        """V = exp(+i delta_told T n) U (2c x 2c). flips=True also returns the n_half/2 single
        sigma_z-flip unitaries (flip at the middle of each of the n_half/2 equal segments)."""
        Sg = self.segments(A, Ad, T, s_eta, s_delta)
        sd_t = s_delta if s_delta_told is None else s_delta_told
        fr = np.exp(1j * DELTA0 * sd_t * T * self.nn)
        # products in sector form
        c = self.c
        L = np.broadcast_to(np.eye(c, dtype=complex), (2, c, c)).copy()
        pref = []
        for k in range(self.n_half):
            L = Sg[k] @ L
            pref.append(L.copy())
        V = fr[:, None] * self.full(pref[-1])
        if not flips:
            return V
        Z = np.diag(np.r_[np.ones(c), -np.ones(c)])
        out = []
        for j in range(self.n_half // 2):
            k = 2 * j  # flip after half-segment k (middle of segment j)
            R = np.broadcast_to(np.eye(c, dtype=complex), (2, c, c)).copy()
            for q in range(k + 1, self.n_half):
                R = Sg[q] @ R
            Vj = self.full(R) @ Z @ self.full(pref[k])
            out.append(fr[:, None] * Vj)
        return V, out


# --------------------------------------------------------------------------- pulse makers
@cache
def _gate_tm(T: float, s_eta: float, s_delta: float):
    import exact

    p = dict(x=X_BIG, T_frac=T / T_NAT, s_eta=s_eta, s_omega=1.0, s_delta=s_delta)
    G = exact.Gate("CD", p, 12, 4)
    return G, exact.ToneMap(G)


def flat_fun(x: float, T: float, s_eta: float = 1.0, s_delta: float = 1.0, cal: complex = 1.0):
    """Flat formula tone with 1 us sin^2 edges for told (eta, delta) -> A(t) callable (n, 2).
    cal = complex calibration factor on z = A_+1 (A_-1 = -conj(z))."""
    from score_full import cd_flat_smooth

    G, tm = _gate_tm(float(T), float(s_eta), float(s_delta))
    assert list(tm.ks) == [1, -1]
    Af0 = cd_flat_smooth(G, tm, x, T)
    cal = complex(cal)

    def Af(t):
        A = np.asarray(Af0(np.asarray(t, float)))
        return np.stack([cal * A[:, 0], np.conj(cal) * A[:, 1]], 1)

    return Af


class NetCompiler:
    """effB_CDbig_cap17_v1 forward (and its 20-step refine in the c80 training model)."""

    def __init__(self, ckpt=CKPT, table_train=TABLE_TRAIN):
        import effsim
        import train_eff as TE

        self.TE = TE
        params, cfg = TE.load(str(ckpt))
        self.params = jax.tree_util.tree_map(jnp.asarray, params)
        self.cfg = cfg
        self.sim = effsim.EffSim(str(table_train), K=cfg["K"], N=cfg["N"], kb=cfg["kb"],
                                 cap=cfg["cap"])  # fmt: skip
        self.comp = TE.Compiler(cfg, self.sim)
        self._fwd = jax.jit(self.comp.coef)

    def coef(self, x, T, s_eta=1.0, s_delta=1.0) -> np.ndarray:
        P = np.array([[x, T / T_NAT, s_eta, s_delta]])
        f = jnp.asarray(self.TE.features(P, self.cfg["N"], "CDbig"))
        return np.asarray(self._fwd(self.params, f)[0])

    def refine(self, coef, x, T, s_eta=1.0, s_delta=1.0, steps=20, lr=0.01, w4=0.3):
        """Same as eval_net.py: Adam on (1 - F45) + w4 (1 - F4), keep the best-F45 iterate."""
        import optax

        sim = self.sim
        Tj, se, sd = jnp.asarray([T]), jnp.asarray([s_eta]), jnp.asarray([s_delta])
        tgt = jnp.asarray(sim.target_np(x, T, s_delta))[None]

        def fid(cf):
            return sim.score(sim.propagate_fast(cf, Tj, se, sd), tgt)

        opt = optax.adam(lr)

        @jax.jit
        def step(cf, st):
            def lf(c_):
                F, F4 = fid(c_)
                return jnp.sum((1 - F) + w4 * (1 - F4)), (F, F4)

            (_, FF), g = jax.value_and_grad(lf, has_aux=True)(cf)
            up, st = opt.update(g, st, cf)
            return optax.apply_updates(cf, up), st, FF

        cf = jnp.asarray(coef)[None]
        st = opt.init(cf)
        F0, F40 = (float(v[0]) for v in jax.jit(fid)(cf))
        best, bestF = np.asarray(cf[0]), F0  # eval_net.py keeps the best F45 iterate
        hist = [(F0, F40)]
        for _ in range(steps):
            new, st, (F, F4) = step(cf, st)
            if float(F[0]) > bestF:
                best, bestF = np.asarray(cf[0]), float(F[0])
            hist.append((float(F[0]), float(F4[0])))
            cf = new
        F, F4 = (float(v[0]) for v in jax.jit(fid)(cf))
        if bestF < F:
            best = np.asarray(cf[0])
        return best, hist


def info_json(**kw) -> str:
    return json.dumps(kw)
