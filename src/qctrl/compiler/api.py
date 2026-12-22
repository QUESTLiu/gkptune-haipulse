"""compile_gate: trap + gate + parameter + T + told hw -> pulse, verified F, timing, warnings.

    from qctrl.compiler import compile_gate, make_trap
    tr = make_trap("axial", 3, 0, 0, 2 * np.pi * 1.7, 0.05)
    res = compile_gate(tr, "CR", 0.3, T=360.0, refine_steps=20)
    res.A, res.F, res.timing, res.warnings

Inside:
  CD, CS   multi-mode linear solve (closed form, sub-ms; Lamb-Dicke conditions on the target and
           every spectator / spectator pair)
  CR       the unified multi-ion net (CR head; config cr_net 'uni'), CR_mm_v1 net (multi-ion, CR
           only) or the single-mode effB_CR_cap17_v1 net
  net_gates  gates also taken from the unified net (CD head for small and big CD, CS head);
           the others use the linear solve
  refine   optional Adam steps on the pulse coefficients in the effective N x M model (JAX)
  calibrate  CD / CS only: one amplitude scale s in [0.9, 1.1] chosen in the effective model
           (bounded scalar search, like the lab's one amplitude calibration; big CD needs it)
  verify   trace F in the effective N x M model (numpy, float64), mean over spectator inputs

Told hardware: the trap carries the told eta matrix and delta; told_hw may scale eta, replace
delta and give the told drive scale omega_scale = Omega / Omega_0. NEVER rescaled 2026-12-01): omega_scale is a net input (nets with omega_input, uni_v4 on) and the model drives
the ion with A_phys = limit(omega_scale x A, cap) per tone; res.A is the command (what the lab
programs), res.A_phys what the ion feels. A pulse source without an Omega input (linear solve,
uni_v3, CR_mm_v1, effB) refuses omega_scale != 1.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .basis import Basis, cap_cr_np, dcap_cr_np
from .effmodel import GATE_TONES, EffModel
from .linear import solve_cd, solve_cs
from .nets import ROOT, CRNet, net_point
from .trap import DELTA0, ETA0, TWO_PI, Trap

DEFAULT_CONFIG = ROOT / "configs/compiler/default.yaml"


def load_config(path=None, **overrides):
    import yaml

    p = Path(path) if path is not None else DEFAULT_CONFIG
    cfg = yaml.safe_load(p.read_text())
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


@dataclass
class ToldHW:
    """Told calibration on top of the trap: eta matrix x eta_scale, delta (rad/us) if given,
    drive Omega / Omega_0 = omega_scale."""

    eta_scale: float = 1.0
    omega_scale: float = 1.0
    delta: float | None = None

    @staticmethod
    def of(x):
        if x is None:
            return ToldHW()
        if isinstance(x, ToldHW):
            return x
        return ToldHW(**x)


@dataclass
class CompileResult:
    gate: str
    param: float
    T: float  # us
    T_frac: float
    method: str
    tones: tuple
    coef: np.ndarray  # CR: (kb, 2) real (pre-cap); CD / CS: (kb,) complex
    t: np.ndarray  # slot midpoints (us)
    A: np.ndarray  # (n_slots, 2) complex command tone amplitudes (what the lab programs)
    A_phys: np.ndarray  # drive the ion feels: limit(omega_scale x A) per tone
    peak_rabi: float  # max_k max_t 2 |A_phys_k| (rad/us)
    F: float | None = None
    F_gs: float | None = None
    F_e: list | None = None
    F_start: float | None = None  # verified F before calibration / refine (if any)
    timing: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def summary(self):
        F = "-" if self.F is None else f"{self.F:.6f}"
        return (f"{self.gate} param {self.param:.4f} T {self.T:.1f} us ({self.T_frac:.3f}x) "
                f"{self.method}: F {F}, peak {self.peak_rabi:.3f} rad/us, "
                f"{len(self.warnings)} warnings")  # fmt: skip


# --------------------------------------------------------------------------- amplitudes
def amps_np(gate, coef, T, n_slots, delta, h=0.85, basis=None):
    """(t, A, Ad) at slot midpoints, numpy float64 (the verify path)."""
    basis = basis or Basis(24)
    x = (np.arange(n_slots) + 0.5) / n_slots
    t = x * T
    Bw, dBw = basis.mats(x)
    if gate == "CR":
        u = Bw @ coef
        ud = dBw @ coef / T
        return t, cap_cr_np(u, h), (dcap_cr_np(u, h) * ud).astype(complex)
    z = Bw @ coef
    dz = dBw @ coef / T
    if gate == "CD":
        return t, np.stack([z, -np.conj(z)], 1), np.stack([dz, -np.conj(dz)], 1)
    ph = np.exp(-2j * delta * t)
    w = ph * z
    dw = ph * (dz - 2j * delta * z)
    return t, np.stack([w, np.conj(w)], 1), np.stack([dw, np.conj(dw)], 1)


def limit_np(A, Ad, s, h=0.85):
    """Physical drive s x command, then the per-tone limit |A_k| <= h (identity below h)."""
    A, Ad = s * np.asarray(A, complex), s * np.asarray(Ad, complex)
    r = np.abs(A)
    big = r > h
    rr = np.where(big, r, 1.0)
    Ad2 = np.where(big, h / rr * (Ad - A * np.real(np.conj(A) * Ad) / rr**2), Ad)
    return np.where(big, A * h / rr, A), Ad2


def amps_np_u(gate, coef, T, n_slots, delta, h=0.85, basis=None):
    """(t, A, Ad) for the unified net's coefficient space u (kb, 2) real, pre-cap (CR: per-tone
    cap h u / sqrt(1 + u^2); CD / CS: z = h w / sqrt(1 + |w|^2), w = u_0 + i u_1)."""
    if gate == "CR":
        return amps_np(gate, coef, T, n_slots, delta, h, basis)
    basis = basis or Basis(24)
    x = (np.arange(n_slots) + 0.5) / n_slots
    t = x * T
    Bw, dBw = basis.mats(x)
    w = Bw @ (coef[:, 0] + 1j * coef[:, 1])
    dw = dBw @ (coef[:, 0] + 1j * coef[:, 1]) / T
    q = 1.0 + np.abs(w) ** 2
    z = h * w / np.sqrt(q)
    dz = h * (dw / np.sqrt(q) - w * np.real(np.conj(w) * dw) / q**1.5)
    if gate == "CD":
        return t, np.stack([z, -np.conj(z)], 1), np.stack([dz, -np.conj(dz)], 1)
    ph = np.exp(-2j * delta * t)
    w2, dw2 = ph * z, ph * (dz - 2j * delta * z)
    return t, np.stack([w2, np.conj(w2)], 1), np.stack([dw2, np.conj(dw2)], 1)


def amp_fn_jax_u(gate, delta, h=0.85, s=1.0):
    """amp_fn for jax_loss in the net's u space, with the physical drive s x command and the
    per-tone limit (same maps as analysis/unified_mm eval_final.amp_fn + umm.drive_view)."""
    import jax
    import jax.numpy as jnp

    base = amp_fn_jax("CR", delta, h)

    def capz(u):
        w = u[..., 0] + 1j * u[..., 1]
        return h * w / jnp.sqrt(1.0 + jnp.real(w * jnp.conj(w)))

    def lim(A):
        r2 = jnp.real(A * jnp.conj(A))
        big = r2 > h * h
        r = jnp.sqrt(jnp.where(big, r2, h * h))
        return A * jnp.where(big, h / r, 1.0)

    def fn(coef, Bw, dBw, T, t):
        if gate == "CR":
            A, Ad = base(coef, Bw, dBw, T, t)
        else:
            u = Bw @ coef
            ud = dBw @ coef / T
            z, dz = jax.jvp(capz, (u,), (ud,))
            if gate == "CD":
                A, Ad = jnp.stack([z, -jnp.conj(z)], 1), jnp.stack([dz, -jnp.conj(dz)], 1)
            else:
                ph = jnp.exp(-2j * delta * t)
                w, dw = ph * z, ph * (dz - 2j * delta * z)
                A, Ad = jnp.stack([w, jnp.conj(w)], 1), jnp.stack([dw, jnp.conj(dw)], 1)
        if s == 1.0:
            return A, Ad
        return jax.jvp(lambda q: lim(s * q), (A,), (Ad,))

    return fn


def amp_fn_jax(gate, delta, h=0.85):
    """amp_fn(coef, Bw, dBw, T, t) for effmodel.jax_loss; coef (kb, 2) real."""
    import jax.numpy as jnp

    def fn(coef, Bw, dBw, T, t):
        if gate == "CR":
            u = Bw @ coef
            ud = dBw @ coef / T
            A = h * u / jnp.sqrt(1.0 + u**2)
            Ad = h / (1.0 + u**2) ** 1.5 * ud
            return A + 0j, Ad + 0j
        cz = coef[:, 0] + 1j * coef[:, 1]
        z = Bw @ cz
        dz = dBw @ cz / T
        if gate == "CD":
            return jnp.stack([z, -jnp.conj(z)], 1), jnp.stack([dz, -jnp.conj(dz)], 1)
        ph = jnp.exp(-2j * delta * t)
        w = ph * z
        dw = ph * (dz - 2j * delta * z)
        return jnp.stack([w, jnp.conj(w)], 1), jnp.stack([dw, jnp.conj(dw)], 1)

    return fn


def _to_real(gate, coef):
    return np.asarray(coef, float) if gate == "CR" else np.stack([coef.real, coef.imag], 1)


def _from_real(gate, c):
    c = np.asarray(c, float)
    return c if gate == "CR" else c[:, 0] + 1j * c[:, 1]


# --------------------------------------------------------------------------- compiler
class Compiler:
    """Holds the config, the CR nets (loaded on first use) and the model cache."""

    def __init__(self, config=None, **overrides):
        if isinstance(config, dict):
            self.cfg = {**config, **overrides}
        else:
            self.cfg = load_config(config, **overrides)
        self._nets = {}
        self._models = {}
        self.basis = Basis(24)

    # ---------------------------------------------------------------- pieces
    def net(self, which=None, gate="CR"):
        which = which or self.cfg["cr_net"]
        key = (which, gate)
        if key not in self._nets:
            p = Path(self.cfg["checkpoints"][which])
            p = p if p.is_absolute() else ROOT / p
            t0 = time.time()
            net = CRNet(p, gate)
            dummy = Trap([TWO_PI * 2.0], [[ETA0]], 0, 0, DELTA0)
            om = 1.0 if net.omega_input else None
            net.coef(net_point(0.3, 1.0, dummy, om)[None], [dummy])  # JIT warm-up
            net.load_s = time.time() - t0
            self._nets[key] = net
        return self._nets[key]

    def cutoff(self, gate, param):
        cut = self.cfg["cutoffs"]
        if gate == "CD":
            if abs(param) > self.cfg["cd_x_validated"]:
                return tuple(cut["CD_huge"])
            if abs(param) > self.cfg["cd_big_from"]:
                return tuple(cut["CD_big"])
        return tuple(cut[gate])

    def model(self, trap, gate, c, K, R=0.9):
        key = (repr(trap.to_dict()), gate, c, K, R, self.cfg["verify"]["L"],
               self.cfg["spectator_close_mhz"])  # fmt: skip
        if key not in self._models:
            thr = TWO_PI * float(self.cfg["spectator_close_mhz"])
            self._models[key] = EffModel(trap, gate, c=c, K=K, R=R, thr=thr,
                                         L=int(self.cfg["verify"]["L"]))  # fmt: skip
        return self._models[key]

    # ---------------------------------------------------------------- checks
    def _check(self, trap, gate, param, T_frac, warn):
        cfg = self.cfg
        strict = bool(cfg["strict"])
        if gate not in GATE_TONES:
            raise ValueError(f"gate must be CD, CR or CS, got {gate!r}")
        if cfg["max_ions"] < trap.N or cfg["max_modes"] < trap.M:
            raise ValueError(f"trap {trap.N} ions x {trap.M} modes exceeds the limit "
                             f"{cfg['max_ions']} x {cfg['max_modes']}")  # fmt: skip
        if not (np.all(np.isfinite(trap.nus)) and np.all(trap.nus > 0)):
            raise ValueError("mode frequencies must be finite and > 0")
        if trap.eta_p <= 0:
            raise ValueError("eta[i0, p] must be > 0 (flip the mode-vector sign)")
        if not math.isfinite(param) or not math.isfinite(T_frac):
            raise ValueError("param and T must be finite")

        def clamp(name, v, lo, hi):
            if lo <= v <= hi:
                return v
            if strict:
                raise ValueError(f"{name} = {v:.6g} outside [{lo}, {hi}]")
            w = min(max(v, lo), hi)
            warn(f"{name} = {v:.6g} outside [{lo}, {hi}]: clamped to {w:.6g}")
            return w

        lo, hi = cfg["param_range"][gate]
        name = {"CR": "theta", "CD": "|x|", "CS": "|r|"}[gate]
        if gate == "CR":
            param = clamp(name, param, lo, hi)
        else:
            if param == 0:
                raise ValueError(f"{gate} parameter must be non-zero")
            param = math.copysign(clamp(name, abs(param), max(lo, 1e-12), hi), param)
        tr_rng = (cfg.get("T_frac_range_gate") or {}).get(gate, cfg["T_frac_range"])
        if gate not in [str(g).upper() for g in cfg.get("net_gates", ["CR"])]:
            tr_rng = cfg["T_frac_range"]
        T_frac = clamp("T / native T", T_frac, *tr_rng)
        if gate == "CD" and abs(param) > cfg["cd_x_validated"]:
            warn(f"|x| = {abs(param):.3f} > {cfg['cd_x_validated']}: beyond the validated range "
                 "(cutoff c100 / K45, not checked against the full model)")  # fmt: skip
        eta_row = np.abs(trap.eta[trap.i0])
        if np.any(eta_row > cfg["eta_max"]):
            msg = f"|eta[i0, k]| up to {eta_row.max():.3f} > {cfg['eta_max']}"
            if gate == "CR" and strict:
                raise ValueError(msg + " (outside the CR net's training traps)")
            warn(msg)
        d = trap.min_spectator_mhz()
        if d < cfg["spectator_warn_mhz"]:
            warn(f"spectator {d:.3f} MHz from the tones (< {cfg['spectator_warn_mhz']} MHz): the "
                 "effective model is not valid there; verified F is not trusted")  # fmt: skip
        elif d < cfg["spectator_close_mhz"]:
            msg = f"close spectator {d:.3f} MHz from the tones: kept explicit in the model"
            if gate == "CR" and cfg["cr_net"] in ("uni", "mm"):
                name = Path(cfg["checkpoints"][cfg["cr_net"]]).parent.name
                msg += f" ({name} was not trained on close modes)"
            warn(msg)
        return param, T_frac

    def _check_cr_net(self, trap, P, warn):
        r = self.cfg["cr_net_inputs"]
        strict = bool(self.cfg["strict"])
        P = P.copy()
        vals = [("s_eta (eta_p / 0.05)", 2, r["s_eta"]), ("s_delta (delta / delta0)", 3,
                r["s_delta"])]  # fmt: skip
        for nm, i, (lo, hi) in vals:
            if not lo <= P[i] <= hi:
                if strict:
                    raise ValueError(f"CR net input {nm} = {P[i]:.4f} outside [{lo}, {hi}]")
                warn(f"CR net input {nm} = {P[i]:.4f} outside [{lo}, {hi}]: net input clamped "
                     "(the model and verify use the true value)")  # fmt: skip
                P[i] = min(max(P[i], lo), hi)
        if len(P) > 4 and not r["s_om"][0] <= P[4] <= r["s_om"][1]:
            lo, hi = r["s_om"]
            if strict:
                raise ValueError(
                    f"net input s_om (Omega / Omega_0) = {P[4]:.4f} outside [{lo}, {hi}]"
                )
            warn(f"net input s_om = {P[4]:.4f} outside [{lo}, {hi}]: net input clamped (the model "
                 "and verify use the true value)")  # fmt: skip
            P[4] = min(max(P[4], lo), hi)
        nu = trap.nu_p / TWO_PI
        lo, hi = r["nu_p_mhz"]
        if not lo <= nu <= hi:
            if strict:
                raise ValueError(f"target mode {nu:.3f} MHz outside the CR net range [{lo}, {hi}]")
            warn(f"target mode {nu:.3f} MHz outside the CR net range [{lo}, {hi}]")
        return P

    def _warn_short_T(self, theta, T_frac, refine_steps, warn):
        for row in self.cfg["cr_short_T"]:
            lo, hi = row["theta"]
            if lo <= theta <= hi:
                key = "refined" if refine_steps >= 20 else "raw"
                if T_frac < row[key]:
                    warn(
                        f"CR short-T region: theta {theta:.3f} at T {T_frac:.3f}x < {row[key]}x "
                        f"({key}; single-mode net certificate, TMIN.md): F >= 0.99 not expected"
                        + ("" if key == "refined" else f"; refine >= 20 steps: {row['refined']}x")
                    )
                break

    # ---------------------------------------------------------------- main
    def compile(self, trap, gate, param, T, told_hw=None, refine_steps=0, verify=True,
                n_slots=None, calibrate=False):  # fmt: skip
        t_all = time.time()
        warnings = []
        warn = warnings.append
        gate = str(gate).upper()
        hw = ToldHW.of(told_hw)
        if not (hw.omega_scale > 0 and hw.eta_scale > 0):
            raise ValueError("told eta_scale and omega_scale must be > 0")
        if gate not in GATE_TONES:
            raise ValueError(f"gate must be CD, CR or CS, got {gate!r}")
        tr = trap if isinstance(trap, Trap) else Trap.from_dict(trap)
        tr = tr.with_told(hw.eta_scale, hw.delta)
        T_nat = float(self.cfg["native_T_us"][gate])
        T_frac_in = float(T) / T_nat
        param, T_frac = self._check(tr, gate, float(param), T_frac_in, warn)
        T = float(T) if T_frac == T_frac_in else T_frac * T_nat
        n_slots = int(n_slots or self.cfg["verify"]["n_slots"])
        h = float(self.cfg["cr_cap_h"])
        c, K = self.cutoff(gate, param)
        timing, info = {}, dict(cutoff=c, K=K, trap=tr.to_dict(), told_hw=vars(hw))

        # ------------------------------------------------ pulse
        s_om = float(hw.omega_scale)
        net_gates = [str(g).upper() for g in self.cfg.get("net_gates", ["CR"])]
        use_net = gate in net_gates
        t0 = time.time()
        if use_net:
            which = self.cfg["cr_net"]
            net = self.net(which, gate)
            if not net.omega_input and s_om != 1.0:
                nm = net.path.parent.name
                raise ValueError(f"{nm} has no Omega input: omega_scale must be 1 "
                                 "(the pulse is never rescaled by Omega)")  # fmt: skip
            P = net_point(param, T_frac, tr, s_om if net.omega_input else None)
            P = self._check_cr_net(tr, P, warn)
            if gate == "CR":
                self._warn_short_T(param, T_frac, refine_steps, warn)
            if not net.multimode and tr.spec:
                warn("single-mode CR net: the spectators are ignored by the pulse")
            t0 = time.time()
            coef = net.coef(P[None], [tr])[0]
            method = f"{net.path.parent.name} net"
            info.update(checkpoint=str(net.path), sha256=net.sha, net_input=P.tolist(),
                        net_load_s=net.load_s)  # fmt: skip
        else:
            if s_om != 1.0:
                raise ValueError("the linear solve has no Omega input: omega_scale must be 1 "
                                 "(the pulse is never rescaled by Omega)")  # fmt: skip
            if gate == "CD":
                coef = solve_cd(self.basis, T, tr.eta_p, tr.delta, param,
                                tr.det_s() if tr.spec else ())  # fmt: skip
                method = "linear solve (CD)"
            else:
                coef = solve_cs(self.basis, T, tr, param)
                method = "linear solve (CS)"
        timing["pulse_s"] = time.time() - t0
        u_space = use_net  # net coefficients: pre-cap u (kb, 2) real; linear solve: complex z

        def amps(cf):
            if u_space:
                t_, A_, Ad_ = amps_np_u(gate, cf, T, n_slots, tr.delta, h, self.basis)
            else:
                t_, A_, Ad_ = amps_np(gate, cf, T, n_slots, tr.delta, h, self.basis)
            Ap, Adp = limit_np(A_, Ad_, s_om, h)
            return t_, A_, Ap, Adp

        # ------------------------------------------------ model (calibrate / refine / verify)
        model, R, F_start = None, None, None

        def get_model(coef_now):
            _, _, A_, _ = amps(coef_now)
            R = 0.9 if gate == "CR" else max(0.9, math.ceil(12.0 * np.abs(A_).max()) / 10.0)
            t1 = time.time()
            m = self.model(tr, gate, c, K, R)
            timing["model_build_s"] = timing.get("model_build_s", 0.0) + time.time() - t1
            return m, R

        if calibrate:
            if gate == "CR" or u_space:
                raise ValueError(
                    "calibrate is for the linear-solve CD / CS (else use refine_steps)"
                )
            from scipy.optimize import minimize_scalar

            model, R = get_model(coef * 1.1)

            def negF(sc):
                _, _, A_, Ad_ = amps(coef * sc)
                return -model.scores(A_, Ad_, T, param)["F"]

            t1 = time.time()
            F_start = -negF(1.0)
            opt = minimize_scalar(negF, bounds=(0.9, 1.1), method="bounded",
                                  options=dict(xatol=2e-4, maxiter=20))  # fmt: skip
            s_cal = float(opt.x) if -opt.fun > F_start else 1.0
            coef = coef * s_cal
            timing["calibrate_s"] = time.time() - t1
            info.update(s_cal=s_cal, n_cal_evals=int(opt.nfev) + 1)
            method += " + amplitude cal"
            if abs(s_cal - 1.0) > 0.099:
                warn(f"amplitude calibration at the edge of [0.9, 1.1] (s = {s_cal:.4f})")
        if refine_steps > 0:
            if model is None:
                model, R = get_model(coef)
            if verify and not calibrate:
                t1 = time.time()
                _, _, A0, Ad0 = amps(coef)
                F_start = model.scores(A0, Ad0, T, param)["F"]
                timing["verify_start_s"] = time.time() - t1
            t1 = time.time()
            coef, t_first = self._refine(model, gate, coef, T, param, tr.delta, refine_steps,
                                         n_slots, h, s_om, u_space)  # fmt: skip
            timing["refine_s"] = time.time() - t1
            timing["refine_first_step_s"] = t_first  # includes the JIT compile
            info["refine"] = dict(steps=refine_steps, **self._last_refine)
            method += f" + {refine_steps} refine"

        t, A, Ap, Adp = amps(coef)
        peak = float(2 * np.abs(Ap).max())
        if gate != "CR" and peak > self.cfg["cap_per_tone"] * (1 + 1e-9):
            warn(f"peak 2|A_k| = {peak:.3f} rad/us above the {self.cfg['cap_per_tone']} cap")
        res = CompileResult(gate=gate, param=float(param), T=float(T), T_frac=float(T_frac),
                            method=method, tones=GATE_TONES[gate]["ks"], coef=coef, t=t, A=A,
                            A_phys=Ap, peak_rabi=peak, F_start=F_start,
                            timing=timing, warnings=warnings, info=info)  # fmt: skip

        if verify:
            if model is None or (gate != "CR" and np.abs(Ap).max() > R):
                model, R = get_model(coef)
            t1 = time.time()
            sc = model.scores(Ap, Adp, T, param)
            timing["verify_s"] = time.time() - t1
            res.F, res.F_gs, res.F_e = sc["F"], sc["F_gs"], sc["F_e"]
            info.update(model=dict(c=c, K=K, R=R, near=model.near, S=model.S,
                                   n_inputs=len(model.env_list()), n_slots=n_slots))  # fmt: skip
            if self.cfg["verify"]["warn_below_F"] > res.F:
                warn(f"verified F {res.F:.5f} < {self.cfg['verify']['warn_below_F']}")
        timing["total_s"] = time.time() - t_all
        return res

    def _refine(self, model, gate, coef, T, param, delta, steps, n_slots, h, s_om=1.0,
                u_space=False):  # fmt: skip
        import jax.numpy as jnp
        import optax

        from .effmodel import jax_loss

        afn = amp_fn_jax_u(gate, delta, h, s_om) if u_space else amp_fn_jax(gate, delta, h)
        vg, _ = jax_loss(model, T, param, afn, n_slots, self.cfg["refine"]["dtype"])
        lr = float(self.cfg["refine"]["lr"])
        lr_min = float(self.cfg["refine"].get("lr_min", 1e-4))
        p = jnp.asarray(coef if u_space else _to_real(gate, coef), jnp.float32)
        best, bestp, bestg = np.inf, p, None
        t0 = time.time()
        t_first = 0.0
        # Adam with backtracking: a step that raises the loss is undone, the Adam state reset and
        # the learning rate divided by 3 (a good net start sits in a narrow valley where a plain
        # lr 0.01 overshoots). Each gradient evaluation counts as one step.
        opt = optax.adam(lr)
        st = opt.init(p)
        for i in range(steps + 1):
            lval, g = vg(p)
            lval = float(lval)
            if i == 0:
                t_first = time.time() - t0
            if lval < best:
                best, bestp, bestg = lval, p, g
            elif lr > lr_min:
                lr = max(lr / 3.0, lr_min)
                opt = optax.adam(lr)
                st = opt.init(bestp)
                p, g = bestp, bestg
            if i == steps:
                break
            up, st = opt.update(g, st, p)
            p = p + up
        self._last_refine = dict(lr_end=lr, loss=best)
        out = np.asarray(bestp, np.float64)
        return (out if u_space else _from_real(gate, out)), t_first


_DEFAULT: Compiler | None = None


def compile_gate(trap, gate, param, T, told_hw=None, refine_steps=0, verify=True, config=None,
                 n_slots=None, calibrate=False):  # fmt: skip
    """One call: see the module docstring. T in microseconds. Returns CompileResult."""
    global _DEFAULT
    if config is not None:
        comp = Compiler(config)
    else:
        if _DEFAULT is None:
            _DEFAULT = Compiler()
        comp = _DEFAULT
    return comp.compile(trap, gate, param, T, told_hw, refine_steps, verify, n_slots, calibrate)
