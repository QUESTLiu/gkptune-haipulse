"""Exact trapped-ion Hamiltonian for our model pulses (closed, one ion, one motional mode).

Exact model (spin in its rotating frame, optical RWA only; motion in the LAB frame; ancilla =
first tensor factor, index 0 = |up> = upper qubit level, sigma_+ = |up><down|):

    H(t) = nu n + f(t) sigma_+ (x) M + f(t)^* sigma_- (x) M^dag,      M = exp(i eta (a + a^dag)),
    f(t) = sum_tones A_k(t) exp(-i k omega_L t),                       omega_L = nu - delta.

One laser tone per k: tone k sits at qubit frequency + k omega_L and has complex amplitude
A_k = (Omega_k / 2) e^{i phi_k} (Omega_k = its carrier Rabi rate). k = +1 / -1 = blue / red first
sideband, k = +2 / -2 = blue / red second sideband (each tone k drives the k-th sideband
resonantly, detuned by k delta in the frame of the mode). M is the matrix exponential of the
truncated i eta (a + a^dag) (exactly unitary in the cutoff), so every carrier, sideband and
Lamb-Dicke order is kept, for every tone. Nothing else is dropped (no motional RWA).

Mapping model -> tones (``ToneMap``). Our model drive is H_mod = s_drive sum_i c_i(t) H_i with
H_i built at the nominal eta0 (docs/physics.md: s_drive = s_eta^p s_Omega, p = 1 CD / CR,
2 CS) plus the drift s_delta delta0 n. Each H_i is sigma_+ (x) O_i + h.c. with O_i a sum of
a^dag, a (CD, CR) or a^dag^2, a^2 (CS) with constant coefficients (checked numerically). In the
frame rotating at omega_L the resonant part of tone k is A_k m_k L_k sigma_+ + h.c., with L_k the
Lamb-Dicke operator (a^dag, a, a^dag^2, a^2) and m_k its Lamb-Dicke coefficient in M
(m_{+-1} = i eta, m_{+-2} = (i eta)^2 / 2 = -eta^2 / 2). So

    A_k(t) = s_drive sum_i c_i(t) coef_{i,k} / m_k(eta_true),    eta_true = s_eta eta0,

and at small eta, with only the resonant terms kept, the exact model is our model exactly.
Result per gate (derived in ``ToneMap.describe``):
  CD  (cd_v2):  A_{+1} = -i u / 2,   A_{-1} = -i u^* / 2,       u = c1 + i c2  (s_Omega x)
  CR  (eq2_cr_v1, phi0 = pi/2, g_eff = eta): A_{+1} = -i (c1 + c2) / 2,  A_{-1} = -i (c1 - c2) / 2
                (two real-amplitude first-sideband tones; c1 = c2 = pure blue tone (sigma_+ a^dag),
                c1 = -c2 = pure red tone (sigma_+ a))
  CS  (cs_v1, controls [Omega_y, Omega_x]):  A_{+2} = -(c2 - i c1) / 2,  A_{-2} = -(c2 + i c1) / 2
All three use symmetric tones at +- k (nu - delta): red + blue first sidebands for CD and CR,
red + blue second sidebands for CS. The model's piecewise-constant slots are kept as the tone
envelope (a staircase, as the model assumes).

Gate score: the lab-frame U, moved to the frame rotating at omega_L (V = exp(+i omega_L T n) U),
is scored exactly like the model: trace F = |Tr(P U_t'^dag V P)| / (2K) with U_t' =
exp(-i delta T n) U_target (docs/physics.md frame target) on qubit (x) {n < K}; also n < 4.

Integrator (full model): 4th-order Yoshida composition of Strang steps A = nu n (diagonal,
exact) and B = f sigma_+ M + h.c.; B is exact because (f sigma_+ M + h.c.)^2 = |f|^2 (M unitary):
exp(-i w B) = cos(w |f|) - i sin(w |f|) / |f| B. Steps are aligned with the slots (integer
substeps per slot); the envelope is constant in a step, the fast phases are evaluated exactly.
Convergence in the step h and the cutoff must be checked (run.py does both).
"""

from __future__ import annotations

import math
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

NU_ETH = 2 * math.pi * 1.7  # rad/us, ETH axial mode (as in analysis/gkp_plan/carrier_cd)
DRIVE_EXP = {"CD": 1, "CR": 1, "CS": 2}
T_REF = {"CD": 100.0, "CR": 300.0, "CS": 1300.0}
_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W0 = 1.0 - 2.0 * _W1
YOSHIDA = (_W1, _W0, _W1)


def _init_trainer():
    """Import trainer helpers once (they switch x64 off on import: switch it back on)."""
    from qctrl.physics.expm import set_expm_mode
    from scripts.train_fno_end2end_lindblad import set_cr_target

    set_expm_mode("accurate")
    set_cr_target("z")
    jax.config.update("jax_enable_x64", True)


def lowering(c: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, c, dtype=np.float64)), 1).astype(np.complex128)


def coupling_M(c: int, eta: float) -> np.ndarray:
    a = lowering(c)
    return expm(1j * eta * (a + a.T))


def ld_ops(c: int) -> dict:
    a = lowering(c)
    ad = a.T.copy()
    return {1: ad, -1: a, 2: ad @ ad, -2: a @ a}


def ld_coef(k: int, eta: float) -> complex:
    return (1j * eta) ** abs(k) / math.factorial(abs(k))


def expmh(H: np.ndarray, t: float) -> np.ndarray:
    """exp(-i t H) for Hermitian H (eigh; faster than scipy expm here, same float64 accuracy)."""
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * t * w)[None, :]) @ V.conj().T


def sideband_part(M: np.ndarray, k: int) -> np.ndarray:
    """Elements of M that raise n by k (M[n + k, n]); all other elements zero."""
    return np.diag(np.diagonal(M, -k), -k)


# --------------------------------------------------------------------------- model gate
class Gate:
    """Our simple model for one (gate, point) at cutoff c: H_d, H_i, drive, target, F."""

    def __init__(self, g: str, p: dict, c: int, K: int = 15):
        _init_trainer()
        from qctrl.physics import build_target
        from scripts.train_fno_end2end_lindblad import _target_kwargs
        from scripts.train_fno_t_cond_v2 import _build_env_ham, nominal_eta

        jax.config.update("jax_enable_x64", True)
        self.g, self.p, self.c, self.K = g, p, int(c), int(K)
        self.T = T_REF[g] * float(p["T_frac"])
        self.eta0 = nominal_eta()
        _, cfg, Hd, H1, H2, dt = _build_env_ham(g, self.T, self.c, self.eta0)
        self.cfg, self.dt, self.N = cfg, float(dt), int(cfg.num_intervals)
        self.Hd = np.asarray(Hd, np.complex128)
        self.Hc = [np.asarray(H1, np.complex128), np.asarray(H2, np.complex128)]
        self.delta0 = float(cfg.delta_rad_per_us)
        self.delta = self.delta0 * float(p["s_delta"])
        self.s_drive = float(p["s_eta"]) ** DRIVE_EXP[g] * float(p["s_omega"])
        self.eta = self.eta0 * float(p["s_eta"])
        Ut = np.asarray(
            build_target(
                cfg.target_name,
                cutoff=self.c,
                dtype=jnp.complex128,
                **_target_kwargs(cfg.target_name, float(p["x"]), 0.0),
            ),
            np.complex128,
        )
        jax.config.update("jax_enable_x64", True)
        nn = np.r_[np.arange(self.c), np.arange(self.c)].astype(np.float64)
        self.nn = nn
        Uf = np.exp(-1j * self.delta * self.T * nn)[:, None] * Ut  # frame target
        self.cols = np.r_[np.arange(self.K), self.c + np.arange(self.K)]
        self.cols4 = np.r_[np.arange(4), self.c + np.arange(4)]
        self.tgt = Uf[:, self.cols]  # (2c, 2K)

    def score_cols(self, out: np.ndarray) -> tuple[float, float]:
        """out (2c, 2K): images of the qubit x {n < K} basis in the model frame -> (F_K, F_4)."""
        ov = np.sum(self.tgt.conj() * out, axis=0)
        K = self.K
        sel4 = np.r_[np.arange(4), K + np.arange(4)]
        return float(abs(ov.sum()) / (2 * K)), float(abs(ov[sel4].sum()) / 8)

    def score_cols_z(self, out: np.ndarray) -> tuple[float, float, float, float]:
        """Best trace F (K and 4) when a software (virtual) qubit Z rotation is allowed before
        and after the gate: max over phi1, phi2 of |Tr(P U_t'^dag Z(phi1) V Z(phi2) P)| / (2K).
        Returns (F_K_z, F_4_z, phi1, phi2) (phases chosen for F_K)."""
        from scipy.optimize import minimize

        c, K = self.c, self.K
        ov = self.tgt.conj() * out  # (2c, 2K)
        res = []
        sgn = np.array([1.0, -1.0])
        for nk in (K, 4):
            cols = np.r_[np.arange(nk), K + np.arange(nk)]
            S = np.array(
                [[ov[r * c : (r + 1) * c][:, cols[q * nk : (q + 1) * nk]].sum() for q in (0, 1)]
                 for r in (0, 1)]
            )  # fmt: skip

            def F(ph, S=S, nk=nk):
                w = np.exp(-0.5j * (sgn[:, None] * ph[0] + sgn[None, :] * ph[1]))
                return abs(np.sum(w * S)) / (2 * nk)

            best = None
            for a0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                for b0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    r = minimize(lambda ph, F=F: -F(ph), [a0, b0], method="Nelder-Mead",
                                 options={"xatol": 1e-10, "fatol": 1e-14})  # fmt: skip
                    if best is None or r.fun < best.fun:
                        best = r
            res.append((-best.fun, best.x))
        return float(res[0][0]), float(res[1][0]), float(res[0][1][0]), float(res[0][1][1])

    def model_U(self, u: np.ndarray, delta_scale: float = 1.0) -> np.ndarray:
        """Piecewise-constant model propagator (scipy expm per slot, float64)."""
        U = np.eye(2 * self.c, dtype=np.complex128)
        Hd = self.Hd * float(self.p["s_delta"]) * delta_scale
        for k in range(u.shape[0]):
            H = Hd + self.s_drive * (u[k, 0] * self.Hc[0] + u[k, 1] * self.Hc[1])
            U = expmh(H, self.dt) @ U
        return U

    def model_F(self, u: np.ndarray) -> tuple[float, float]:
        U = self.model_U(np.asarray(u, np.float64))
        return self.score_cols(U[:, self.cols])


# --------------------------------------------------------------------------- tone mapping
class ToneMap:
    """Model controls -> laser tone amplitudes A_k (see module doc). Checked on construction."""

    def __init__(self, gate: Gate, tol: float = 1e-12):
        c = gate.c
        L = ld_ops(c)
        self.ks, coef = [], []
        for i, H in enumerate(gate.Hc):
            if np.max(np.abs(H[:c, :c])) > tol or np.max(np.abs(H[c:, c:])) > tol:
                raise ValueError(f"control {i}: has sigma_z / identity spin part")
            Op = H[:c, c:]
            if np.max(np.abs(H[c:, :c] - Op.conj().T)) > tol:
                raise ValueError(f"control {i}: not sigma_+ O + h.c.")
            A = np.stack([L[k].ravel() for k in (1, -1, 2, -2)], 1)
            co, *_ = np.linalg.lstsq(A, Op.ravel(), rcond=None)
            res = np.max(np.abs(A @ co - Op.ravel()))
            if res > 1e-10 * max(1.0, np.max(np.abs(Op))):
                raise ValueError(f"control {i}: O is not a sum of a^dag, a, a^dag^2, a^2 ({res})")
            coef.append(co)
        coef = np.array(coef)  # (2 controls, 4 orders)
        keep = np.max(np.abs(coef), 0) > 1e-14 * np.max(np.abs(coef))
        self.ks = [k for k, kp in zip((1, -1, 2, -2), keep, strict=True) if kp]
        self.coef = coef[:, keep]  # model coefficient of L_k per unit control
        self.s_drive, self.eta = gate.s_drive, gate.eta
        self.m = np.array([ld_coef(k, self.eta) for k in self.ks])
        # A_k = s_drive * sum_i c_i coef_{i,k} / m_k
        self.Cmat = self.s_drive * self.coef / self.m[None, :]  # (2, nk)

    def amps(self, u: np.ndarray) -> np.ndarray:
        """(N, 2) controls -> (N, nk) complex tone amplitudes A_k (rad/us)."""
        return np.asarray(u, np.float64) @ self.Cmat

    def describe(self) -> dict:
        """A_k per unit control (rad/us per unit c_i), for the note."""
        out = {}
        for j, k in enumerate(self.ks):
            out[str(k)] = [complex(v) for v in self.Cmat[:, j]]
        return out

    def peak_rabi(self, u: np.ndarray) -> float:
        """Largest single-tone carrier Rabi rate Omega_k = 2 |A_k| (rad/us)."""
        return float(2 * np.max(np.abs(self.amps(u))))


# --------------------------------------------------------------------------- RWA reference
def rwa_U(gate: Gate, tm: ToneMap, u: np.ndarray, eta: float, mode: str = "exact") -> np.ndarray:
    """Frame-of-omega_L propagator keeping only the resonant term of each tone.

    mode 'exact': sideband elements of the exact M at this eta (beyond Lamb-Dicke kept);
    mode 'ld'   : Lamb-Dicke operators m_k L_k (must equal our model exactly).
    eta here is the coupling used for M; the tone amplitudes are rescaled so that m_k A_k is
    unchanged (the eta -> 0 limit at fixed model drive)."""
    c = gate.c
    A = tm.amps(u) * (tm.m / np.array([ld_coef(k, eta) for k in tm.ks]))[None, :]
    if mode == "exact":
        M = coupling_M(c, eta)
        ops = [sideband_part(M, k) for k in tm.ks]
    else:
        L = ld_ops(c)
        ops = [ld_coef(k, eta) * L[k] for k in tm.ks]
    Hd = gate.delta * np.diag(gate.nn).astype(np.complex128)
    U = np.eye(2 * c, dtype=np.complex128)
    z = np.zeros((c, c), np.complex128)
    for s in range(u.shape[0]):
        Op = sum(A[s, j] * ops[j] for j in range(len(ops)))
        Hs = np.block([[z, Op], [Op.conj().T, z]])
        U = expmh(Hd + Hs, gate.dt) @ U
    return U


def rwa_F(gate, tm, u, eta, mode="exact"):
    U = rwa_U(gate, tm, u, eta, mode)
    return gate.score_cols(U[:, gate.cols])


# --------------------------------------------------------------------------- full exact model
class ExactSim:
    """Full exact model for one gate/point: batch of pulses, columns qubit x {n < K}."""

    def __init__(self, gate: Gate, nu: float = NU_ETH, h: float = 0.01, eta: float | None = None):
        self.gate, self.nu = gate, float(nu)
        self.eta = gate.eta if eta is None else float(eta)
        self.tm = ToneMap(gate)
        if eta is not None:  # keep m_k A_k fixed (small-eta checks)
            self.rescale = self.tm.m / np.array([ld_coef(k, self.eta) for k in self.tm.ks])
        else:
            self.rescale = np.ones(len(self.tm.ks))
        c = gate.c
        self.c = c
        self.omega_L = self.nu - gate.delta
        self.M = jnp.asarray(coupling_M(c, self.eta))
        self.Mh = jnp.asarray(np.asarray(self.M).conj().T)
        self.nsub = max(1, int(math.ceil(gate.dt / h - 1e-9)))
        self.h = gate.dt / self.nsub
        self.nsteps = self.nsub * gate.N
        nn = gate.nn
        self.phA = jnp.asarray(np.exp(-0.5j * np.outer(YOSHIDA, self.nu * nn) * self.h))  # (3,2c)
        offs = np.array([_W1 / 2, _W1 + _W0 / 2, _W1 + _W0 + _W1 / 2]) * self.h
        tstep = np.arange(self.nsteps) * self.h
        self.tb = (tstep[:, None] + offs[None, :]).reshape(-1)  # B times (3 nsteps,)
        self.slot_of_step = np.arange(self.nsteps) // self.nsub
        ks = np.array(self.tm.ks, np.float64)
        self.ph_k = np.exp(-1j * np.outer(self.tb, ks) * self.omega_L)  # (3 nsteps, nk)
        psi0 = np.zeros((2 * c, 2 * gate.K), np.complex128)
        psi0[gate.cols, np.arange(2 * gate.K)] = 1.0
        self.psi0 = jnp.asarray(psi0)
        self.frame = jnp.asarray(np.exp(1j * self.omega_L * gate.T * nn))

    def f_values(self, A_slots: np.ndarray) -> np.ndarray:
        """A_slots (N, nk) -> f at the B times (3 nsteps,)."""
        A = A_slots * self.rescale[None, :]
        Ab = np.repeat(A[self.slot_of_step], 3, axis=0)  # (3 nsteps, nk)
        return np.sum(Ab * self.ph_k, axis=1)

    def f_values_jax(self, A_slots):
        A = A_slots * jnp.asarray(self.rescale)[None, :]
        Ab = jnp.repeat(A[jnp.asarray(self.slot_of_step)], 3, axis=0)
        return jnp.sum(Ab * jnp.asarray(self.ph_k), axis=1)

    @partial(jax.jit, static_argnums=(0,))
    def _prop(self, fB):
        """fB (P, 3 nsteps) -> psi (P, 2c, 2K) in the omega_L frame."""
        c = self.c
        P = fB.shape[0]
        psi = jnp.broadcast_to(self.psi0, (P,) + self.psi0.shape)
        w = jnp.asarray(np.array(YOSHIDA) * self.h)
        phA = self.phA

        def sub(psi, j, f):
            psi = phA[j][None, :, None] * psi
            up, dn = psi[:, :c], psi[:, c:]
            af = jnp.abs(f)
            co = jnp.cos(w[j] * af)[:, None, None]
            sn = (w[j] * jnp.sinc(w[j] * af / jnp.pi))[:, None, None]
            Mdn = jnp.einsum("ij,pjm->pim", self.M, dn)
            Mup = jnp.einsum("ij,pjm->pim", self.Mh, up)
            up2 = co * up - 1j * sn * f[:, None, None] * Mdn
            dn2 = co * dn - 1j * sn * jnp.conj(f)[:, None, None] * Mup
            psi = jnp.concatenate([up2, dn2], axis=1)
            return phA[j][None, :, None] * psi

        def body(psi, f3):  # f3 (3, P)
            psi = sub(psi, 0, f3[0])
            psi = sub(psi, 1, f3[1])
            psi = sub(psi, 2, f3[2])
            return psi, None

        f3 = fB.reshape(P, -1, 3).transpose(1, 2, 0)  # (nsteps, 3, P)
        L = f3.shape[0]
        chunk = 200
        pad = (-L) % chunk
        if pad:
            raise ValueError("nsteps must be a multiple of 200 (slots)")

        @jax.checkpoint
        def outer(psi, fc):
            psi, _ = jax.lax.scan(body, psi, fc)
            return psi, None

        psi, _ = jax.lax.scan(outer, psi, f3.reshape(-1, chunk, 3, P))
        return self.frame[None, :, None] * psi

    def stark_phase(self, A_slots: np.ndarray) -> tuple[np.ndarray, float]:
        """Predicted carrier AC Stark phase Phi(t) at the B times and Phi(T) (rad).

        Each tone k (Rabi Omega_k = 2 |A_k|) is off resonance from the carrier by k omega_L and
        shifts the qubit by Omega_k^2 / (2 k omega_L) (second order, Lamb-Dicke factor of the
        carrier ~ 1, cross terms between tones oscillate at 2 omega_L and are dropped).
        Symmetric red + blue tones (CD, CS) cancel; a single sideband tone (CR) does not."""
        A = A_slots * self.rescale[None, :]
        ks = np.array(self.tm.ks, np.float64)
        rate = np.sum((2 * np.abs(A)) ** 2 / (2 * ks[None, :] * self.omega_L), axis=1)
        dt = self.gate.dt
        cum = np.r_[0.0, np.cumsum(rate * dt)]
        sl = np.repeat(self.slot_of_step, 3)
        Phi = cum[sl] + rate[sl] * (self.tb - sl * dt)
        return Phi, float(cum[-1])

    def outputs(self, us: list[np.ndarray], stark: bool = False) -> np.ndarray:
        """Images of qubit x {n < K} in the omega_L frame. stark=True: lab-style Stark
        compensation, no fitted number: tone phase follows the predicted Stark phase,
        f -> f e^{+i Phi(t)}, and the known final qubit phase is undone in software,
        exp(-i Phi(T) sigma_z / 2) (sign checked numerically on CR, check_mapping)."""
        fB, PhiT = [], []
        for u in us:
            A = self.tm.amps(u)
            f = self.f_values(A)
            if stark:
                Phi, pT = self.stark_phase(A)
                f = f * np.exp(1j * Phi)
                PhiT.append(pT)
            fB.append(f)
        out = np.asarray(self._prop(jnp.asarray(np.stack(fB))))
        if stark:
            sz = np.r_[np.ones(self.c), -np.ones(self.c)]
            out = np.stack(
                [np.exp(-0.5j * pT * sz)[:, None] * o for pT, o in zip(PhiT, out, strict=True)]
            )
        return out

    def scores(self, us: list[np.ndarray]) -> list[tuple[float, float]]:
        return [self.gate.score_cols(o) for o in self.outputs(us)]


def carrier_area(gate: Gate, tm: ToneMap, u: np.ndarray, nu: float = NU_ETH, n_sub: int = 64):
    """|int_0^T f(t) dt| (rad): the part of the laser drive that is resonant with the carrier
    (M ~ 1, spin flip without motion). Zero for a smooth envelope far from nu; the slot staircase
    and fast envelope changes put drive power there. Diagnostic only."""
    A = tm.amps(u)
    wl = nu - gate.delta
    h = gate.dt / n_sub
    t = (np.arange(gate.N * n_sub) + 0.5) * h
    As = np.repeat(A, n_sub, axis=0)
    f = np.sum(As * np.exp(-1j * np.outer(t, tm.ks) * wl), axis=1)
    return float(abs(np.sum(f) * h))
