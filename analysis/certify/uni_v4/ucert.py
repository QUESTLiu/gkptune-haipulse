# ruff: noqa: E501
"""Shared code of the unified-net certificates (uni_v4 now, uni_v5 later: same code, --model).

Object: one unified multi-ion net (shared trunk + per-gate heads), gates CR (new target, software Z),
small CD (x 0.05-0.5), big CD 'CDB' (x 0.5-1.3, CD head, c 80 / K 45), CS (r 0.01-0.5). Told hw
(told = true): eta, delta, Omega. Omega is a REAL net input (5th column of P, s_om = Omega / Omega_0,
feature (s_om - 1) / 0.15). NOTHING divides the pulse by s_om anywhere in this code: the ion feels
the physical drive A_phys = limit(s_om x A_cmd), limit = per-tone hard limiter |A_k| <= h = 0.85
(carrier Rabi rate 2 |A_k| <= 1.7 rad/us), the same physics as the trainer (umm.drive_view).

Paths: net = analysis/unified_mm/eval_final.net (meeting-12 path; CDB uses the CD head). Refine =
compiler refine rule (m12lib.refine_rule) in the compiler effective model (qctrl.compiler.effmodel,
c 30 / 60 / 80, K 15 / 15 / 45), physical drive (limiter inside the loss). Judge = FULL multi-ion
model (fullmm_close: carrier, all sidebands, exact exp(i eta x) on every mode; CR lab Stark
compensation from the PHYSICAL tones + software Z, 0 fitted phases; CD / CS no compensation, CS
tones at +-2 omega_L), physical drive.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))  # data folder (see README)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODE = Path(os.environ.get("CERT_CODE", ROOT))
for p in (
    HERE,
    ROOT / "analysis/certify/cr_mm_v1",
    ROOT / "analysis/certify/effB_cr_cap17",
    ROOT / "analysis/figures_meeting12/unified",
    ROOT / "analysis/unified_mm",
    ROOT / "src",
    ROOT / "analysis/multimode_fno",
    ROOT / "analysis/effective_model",
    ROOT,
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

H = 0.85  # tone amplitude bound; carrier Rabi rate 2|A| <= 1.7 rad/us
CAP = 1.7
GATES = ("CR", "CD", "CDB", "CS")
HEAD = {"CR": "CR", "CD": "CD", "CDB": "CD", "CS": "CS"}
NAT = {"CR": 300.0, "CD": 100.0, "CDB": 100.0, "CS": 1300.0}
XR = {"CR": (0.10, 0.50), "CD": (0.05, 0.50), "CDB": (0.50, 1.30), "CS": (0.01, 0.50)}
OMR = (0.85, 1.15)
FLOOR_US = 10.0
NS = 200

MODELS = {
    # uni_v4: CR T 0.7-2x native; CD / CDB / CS band 0.8-1.2 x T_best(x, trap, s_om), floor 10 us
    "uni_v4": dict(
        seed=20261241,
        ckpts={"best": "checkpoints/fno/uni_v4/best.pkl", "last": "ckpt_extra/uni_v4_last.pkl"},
        tmode="band",
        band=(0.8, 1.2),
    ),
    # uni_v5: CR T 0.7-2x native; CD / CDB / CS T log-U [max(0.85 T_best, 10 us), 2x native]
    "uni_v5": dict(
        seed=20261251,
        # main model = last (step 5000) -> listed first (indep / figure use the first tag);
        # best (step 2000) only raw + 20 (one line in the certificate)
        ckpts={
            "last": "checkpoints/fno/uni_v5/last.pkl",
            "best": "checkpoints/fno/uni_v5/best.pkl",
        },
        forms=["last_raw", "last_r5", "last_r20", "best_raw", "best_r20"],
        tmode="wide",
        band=(0.85, 1.2),
        wide=(0.85, 2.0),
    ),
}
V1 = "checkpoints/fno/CR_mm_v1/best.pkl"  # warm start of the CR GRAPE reference


def model_name():
    return os.environ.get("CERT_MODEL", "uni_v4")


def cfg():
    return MODELS[model_name()]


def ckpt_path(tag):
    env = os.environ.get(f"CERT_CKPT_{tag.upper()}")
    return env if env else str(CODE / cfg()["ckpts"][tag])


def ckpt_tags():
    return list(cfg()["ckpts"])


def out_dir():
    return HERE.parent / model_name()


def data_dir():
    return Path(os.environ.get("CERT_DATA", DATA_DIR / f"certify/{model_name()}"))


def points_file():
    return out_dir() / "points.jsonl"


def load_points(gate=None):
    rows = [json.loads(s) for s in points_file().read_text().splitlines() if s.strip()]
    return [r for r in rows if gate is None or r["gate"] == gate]


def forms():
    if "forms" in cfg():
        return list(cfg()["forms"])
    return [f"{t}_{f}" for t in ckpt_tags() for f in ("raw", "r5", "r20")]


def main_tag():
    return ckpt_tags()[0]


# ----------------------------------------------------------------------------- physics helpers
def cutoff(gate, x=None):
    return {"CR": (30, 15), "CD": (30, 15), "CDB": (80, 45), "CS": (60, 15)}[gate]


def trap_of(r):
    import umm

    return umm.TR.Trap.from_dict(r["trap"])


def cs_of(tr, dcs=0):
    import umm

    return [(4 if abs(dd) < umm.TR.TWO_PI * 0.3 else 3) + dcs for dd in tr.det_s()]


def tbest(gate, x, tr, s_om):
    """T_best (x native T): shortest T at which the multi-mode linear solve (+ 3 % calibration
    margin) fits under the PHYSICAL cap 1.7 min(1, s_om) (umm.Band.tbest, = the trainer's band
    centre). CR: T_best_CR(theta) (effB / uni_v3 certificates)."""
    if gate == "CR":
        return float(np.interp(x, [0.10, 0.30, 0.45, 0.50], [0.70, 0.70, 0.74, 1.00]))
    import umm

    return float(umm.Band(0.8, 1.2, floor_us=FLOOR_US).tbest(HEAD[gate], [x], [tr], [s_om])[0])


def limit_np(A, h=H):
    r = np.abs(A)
    return np.where(r > h, A * h / np.maximum(r, 1e-300), A)


def amp_fn_om(gate, delta, s_om):
    """eff-model amp_fn (coef, Bw, dBw, T, t) -> physical (A, Ad): s_om x command, per-tone limiter."""
    import eval_final as EF
    import jax
    import umm

    base = EF.amp_fn(HEAD[gate], delta)

    def fn(coef, Bw, dBw, T, t):
        A, Ad = base(coef, Bw, dBw, T, t)
        return jax.jvp(lambda q: umm._limit(s_om * q, H), (A,), (Ad,))

    return fn


def afun_phys(gate, coef, T, delta, s_om):
    """t -> (n, 2) complex PHYSICAL tone amplitudes for the full model."""
    import eval_final as EF

    f0 = EF.afun_full(HEAD[gate], np.asarray(coef), T, delta)
    return lambda t: limit_np(s_om * np.asarray(f0(t)))


def net_coef(ckpt, P5, tr, gate):
    import eval_final as EF

    return EF.net(ckpt)(np.asarray(P5, float), tr, HEAD[gate])


def eff_model(r):
    from qctrl.compiler.effmodel import EffModel
    from qctrl.compiler.trap import Trap as CTrap

    g = r["gate"]
    c, K = cutoff(g)
    return EffModel(CTrap.from_dict(r["trap"]), HEAD[g], c=c, K=K, R=0.9, L=2)


def eff_F_np(m, gate, coef, T, x, delta, s_om):
    """eff-model F (numpy float64, model.scores) of a coefficient set at the physical drive."""
    import jax.numpy as jnp

    from qctrl.compiler.basis import Basis

    xs = (np.arange(NS) + 0.5) / NS
    Bw, dBw = Basis(24).mats(xs)
    A, Ad = amp_fn_om(gate, delta, s_om)(
        jnp.asarray(coef, jnp.float64), jnp.asarray(Bw), jnp.asarray(dBw), T, jnp.asarray(xs * T)
    )
    return float(m.scores(np.asarray(A), np.asarray(Ad), T, x)["F"])


# ----------------------------------------------------------------------------- full-model judge
def full_run(r, coefs, cp=None, dcs=0, h=0.01, n_env=None):
    """Full multi-ion model outputs (P, 2, c, D, C) and the simulator, physical drive."""
    import cd_lin_mm
    import fullmm_close

    g = r["gate"]
    tr = trap_of(r)
    x, T, s_om = r["x"], r["T"], r["s_om"]
    c, K = cutoff(g)
    c = c if cp is None else cp
    cs = cs_of(tr, dcs)
    if g == "CR":
        S = fullmm_close.FullMMClose(tr, T, c_p=c, cs=cs, K=K, h=h, n_env=n_env)
    else:
        S = fullmm_close.FullMMClose(tr, T, c_p=c, cs=cs, K=K, h=h, n_env=n_env, comp=False)
        if g == "CS":
            S.ph_k = np.exp(-1j * np.outer(S.tb, (2.0, -2.0)) * S.omega_L)
        _ = cd_lin_mm
    out, PT = S.run([afun_phys(g, cf, T, tr.delta, s_om) for cf in coefs])
    _ = x
    return S, out, PT, cs


def target_full(g, x, delta, T, c):
    """(2c, 2c) target in the model frame exp(-i delta T n) U (ancilla first, index 0 = up)."""
    import cd_lin_mm

    if g == "CR":
        n = np.arange(c)
        d = np.r_[np.exp(-1j * x * (n + 0.5)), np.exp(1j * x * (n + 0.5))]
        return np.diag(np.exp(-1j * delta * T * np.r_[n, n]) * d)
    return cd_lin_mm.cd_target(x, delta, T, c, HEAD[g])


def full_scores(S, out, g, x):
    """F (mean over spectator inputs), F_gs, F4 per pulse (trace F on qubit x n < K, and n < 4)."""
    c, K = S.c_p, S.K
    Ut = target_full(g, x, S.tr.delta, S.T, c)
    cols = np.r_[np.arange(K), c + np.arange(K)]
    tg = Ut[:, cols]
    s4 = np.r_[0:4, K : K + 4]
    res = []
    for o in out:
        Fe, F4e = [], []
        for e, d in enumerate(S.env_d):
            blk = o[:, :, d, e * 2 * K : (e + 1) * 2 * K].reshape(2 * c, 2 * K)
            ov = np.sum(tg.conj() * blk, axis=0)
            Fe.append(float(abs(ov.sum()) / (2 * K)))
            F4e.append(float(abs(ov[s4].sum()) / 8))
        res.append(dict(F=float(np.mean(Fe)), F_gs=Fe[0], F_e=Fe, F4=float(np.mean(F4e))))
    return res


# ----------------------------------------------------------------------------- gate action
def _coh(al, c):
    from scipy.special import gammaln

    n = np.arange(c)
    if abs(al) == 0:
        v = np.zeros(c, complex)
        v[0] = 1
        return v
    v = np.exp(-(abs(al) ** 2) / 2 + n * np.log(complex(al)) - 0.5 * gammaln(n + 1))
    return v / np.linalg.norm(v)


def _fock(k, c):
    v = np.zeros(c, complex)
    v[k] = 1
    return v


ANC = {"0": np.array([1, 0], complex), "1": np.array([0, 1], complex),
       "+": np.array([1, 1], complex) / 2**0.5, "-": np.array([1, -1], complex) / 2**0.5}  # fmt: skip


def _moments(blk, c):
    """blk (c,) motional vector (not normalised) -> <a>, <X>, <P>, var X, var P, cov, norm."""
    a = np.diag(np.sqrt(np.arange(1, c)), 1)
    X = 0.5 * (a + a.T)
    Pm = 0.5j * (a.T - a)
    nb = float(np.vdot(blk, blk).real)
    ev = lambda op: complex(np.vdot(blk, op @ blk) / nb)  # noqa: E731
    mX, mP = ev(X).real, ev(Pm).real
    vX = ev(X @ X).real - mX**2
    vP = ev(Pm @ Pm).real - mP**2
    cXP = (0.5 * (ev(X @ Pm) + ev(Pm @ X))).real - mX * mP
    return dict(a=ev(a), X=mX, P=mP, varX=vX, varP=vP, covXP=cXP, norm=nb)


def _sq_r(m):
    cov = np.array([[m["varX"], m["covXP"]], [m["covXP"], m["varP"]]])
    w, v = np.linalg.eigh(cov)
    ang = float(np.degrees(np.arctan2(v[1, 0], v[0, 0])) % 180)  # axis of the SMALLER variance
    return 0.25 * np.log(w[1] / w[0]), ang, float(w[0]), float(w[1])


def gate_metrics(S, o, g, x):
    """Gate action from one full-model output (2, c, D, C): block with every spectator in the
    ground state at input and output (so state F pays for spectator excitation), derotated by the
    known frame exp(+i delta T n). Test states: ancilla {0, 1, +, -} x motion {vac, |a=0.5>, |a=1>,
    |a=i>, Fock 1, Fock 2, (0+1)/sqrt2} (n < K). Fitted parameter and phase-space moments.
    Leakage: population above n = K (inputs n < 4) and out of the spectator ground state."""
    c, K = S.c_p, S.K
    d0 = S.env_d[0]
    W = o[:, :, d0, : 2 * K].reshape(2 * c, 2 * K)
    n = np.arange(c)
    der = np.exp(1j * S.tr.delta * S.T * np.r_[n, n])
    Wd = der[:, None] * W
    Ut = target_full(g, x, 0.0, S.T, c)  # target without the frame (output derotated)
    mo = {"vac": _fock(0, c), "a.5": _coh(0.5, c), "a1": _coh(1.0, c), "ai": _coh(1j, c),
          "f1": _fock(1, c), "f2": _fock(2, c), "s01": (_fock(0, c) + _fock(1, c)) / 2**0.5}  # fmt: skip
    r = {}
    sf = {}

    def apply(av, mv):
        mv = mv.copy()
        mv[K:] = 0
        mv = mv / np.linalg.norm(mv)
        psi = np.kron(av, mv)
        coef = np.r_[psi[:K], psi[c : c + K]]
        return psi, Wd @ coef

    for an, av in ANC.items():
        for nm, mv in mo.items():
            psi, out = apply(av, mv)
            ideal = Ut @ psi
            sf[f"{an}|{nm}"] = float(abs(np.vdot(ideal, out)) ** 2 / np.vdot(ideal, ideal).real)
    r["sf"] = sf
    r["sf_min"] = float(min(sf.values()))
    r["sf_arg"] = min(sf, key=sf.get)
    # moments
    qp = {}
    if g == "CR":
        a = np.diag(np.sqrt(np.arange(1, c)), 1)
        v = []
        for an, s in (("0", 1), ("1", -1)):
            _, out = apply(ANC[an], mo["a1"])
            blk = out[:c] if an == "0" else out[c:]
            m = _moments(blk, c)
            v.append(-s * np.angle(m["a"]))
            qp[an] = m
        r["fit"] = float(np.mean(v))
        r["fit_branch"] = [float(q) for q in v]
        r["err_abs"] = float(max(abs(q - x) for q in v))
        # local angles from the diagonal (lowest levels)
        col = np.r_[np.arange(K), c + np.arange(K)]
        dg = Wd[col, np.arange(2 * K)]
        d0_, d1_ = dg[:K], dg[K:]
        l0 = -np.angle(d0_[1:] * np.conj(d0_[:-1]))
        l1 = +np.angle(d1_[1:] * np.conj(d1_[:-1]))
        r["loc01_err"] = float(max(abs(l0[0] - x), abs(l1[0] - x)))
        r["loc12_err"] = float(max(abs(l0[1] - x), abs(l1[1] - x)))
        r["angle_err_max"] = float(max(r["err_abs"], r["loc01_err"], r["loc12_err"]))
        pop = np.abs(dg) ** 2
        r["flip"] = float(1 - min(pop[1], pop[K]))
        r["err_rel"] = r["angle_err_max"] / x
        _ = a
    else:
        vals, ax = [], []
        for an, s in (("+", 1), ("-", -1)):
            psi, out = apply(ANC[an], mo["vac"])
            # sigma_x eigenstate in, the motion is the output projected on the same ancilla state
            blk = ANC[an][0].conj() * out[:c] + ANC[an][1].conj() * out[c:]
            m = _moments(blk, c)
            qp[an] = m
            if g in ("CD", "CDB"):
                vals.append(s * m["a"])
            else:
                rr, ang, _, _ = _sq_r(m)
                # S(r) = exp(r/2 (a^2 - a^dag^2)), r > 0 squeezes X; ang = axis of the SMALLER variance
                sgn = 1 if (ang < 45 or ang > 135) else -1
                vals.append(s * sgn * rr)
                ax.append(abs((ang - (0.0 if s * x > 0 else 90.0) + 90) % 180 - 90))
        fit = complex(np.mean(vals))
        r["fit"] = [fit.real, fit.imag]
        r["fit_branch"] = [[complex(v).real, complex(v).imag] for v in vals]
        r["err_abs"] = float(max(abs(v - x) for v in vals))
        r["err_rel"] = r["err_abs"] / x
        if ax:
            r["axis_deg"] = float(max(ax))
    r["qp"] = {k: {q: (float(np.real(v)) if q != "a" else [float(np.real(v)), float(np.imag(v))])
                   for q, v in m.items()} for k, m in qp.items()}  # fmt: skip
    # leakage above n = K for inputs n < 4, and spectator leakage
    P2 = np.abs(W) ** 2
    hi = np.r_[np.arange(K, c), c + np.arange(K, c)]
    s4 = np.r_[0:4, K : K + 4]
    r["leak_low"] = float(P2[hi][:, s4].sum(0).max())
    tot = np.sum(np.abs(o[:, :, :, : 2 * K]) ** 2, axis=(0, 1, 2))
    stay = np.sum(np.abs(o[:, :, d0, : 2 * K]) ** 2, axis=(0, 1))
    r["spec_leak_low"] = float((tot - stay)[s4].max())
    r["spec_leak_all"] = float((tot - stay).max())
    return r


# ----------------------------------------------------------------------------- pulse stats
def pulse_stats(gate, coef, T, delta, s_om, n=4001):
    """Physical pulse (after s_om and the limiter): peaks, ends, clipping, smoothness, band, area."""
    t = np.linspace(0, T, n)
    import eval_final as EF

    Ac = np.asarray(EF.afun_full(HEAD[gate], np.asarray(coef), T, delta)(t))
    A = limit_np(s_om * Ac)
    if gate == "CS":  # remove the known 2 delta t phase ramp for the envelope statistics
        A = (
            A * np.exp(2j * delta * t)[:, None] * np.array([1, 0])[None]
            + A * np.exp(-2j * delta * t)[:, None] * np.array([0, 1])[None]
        )
    Om = 2 * np.abs(A)
    dt = t[1] - t[0]
    r = {}
    r["peak_tone"] = [float(Om[:, 0].max()), float(Om[:, 1].max())]
    r["peak"] = float(Om.max())
    r["peak_sum"] = float((Om[:, 0] + Om[:, 1]).max())
    r["end"] = float(max(Om[0].max(), Om[-1].max()))
    r["clip_frac"] = float((np.abs(s_om * Ac) > H * (1 + 1e-9)).any(1).mean())
    r["clip_any"] = bool(r["clip_frac"] > 0)
    r["frac_near_cap"] = float((Om.max(1) > 0.98 * CAP).mean())
    r["energy"] = float((Om**2).sum() * dt)
    r["area"] = float(Om.sum() * dt)
    d = np.abs(np.diff(2 * A, axis=0)) / dt
    r["slope_max"] = float(d.max())
    r["rise_min_us"] = float(Om.max() / max(d.max(), 1e-300))
    d2 = np.abs(np.diff(2 * A, 2, axis=0)) / dt**2
    r["curv_max"] = float(d2.max())  # kinks at the clip show here
    ts = (np.arange(200) + 0.5) * T / 200
    As = 2 * limit_np(s_om * np.asarray(EF.afun_full(HEAD[gate], np.asarray(coef), T, delta)(ts)))
    if gate == "CS":
        As = (
            As * np.exp(2j * delta * ts)[:, None] * np.array([1, 0])[None]
            + As * np.exp(-2j * delta * ts)[:, None] * np.array([0, 1])[None]
        )
    r["slot_jump"] = float(np.abs(np.diff(As, axis=0)).max() / max(np.abs(As).max(), 1e-300))
    z = 2 * A
    Pw = (np.abs(np.fft.fft(z, 8 * n, axis=0)) ** 2).sum(1)
    fr = np.abs(np.fft.fftfreq(8 * n, dt)) * 1e3
    o = np.argsort(fr)
    cp = np.cumsum(Pw[o]) / Pw.sum()
    r["band99_kHz"] = float(fr[o][np.searchsorted(cp, 0.99)])
    r["band999_kHz"] = float(fr[o][min(np.searchsorted(cp, 0.999), len(o) - 1)])
    return r
