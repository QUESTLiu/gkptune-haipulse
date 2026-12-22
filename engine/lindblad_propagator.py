"""Differentiable JAX Lindblad propagator for cavity-Fock dephasing.

Matches the noise model used by the stochastic propagator
(qctrl/physics/noisy_propagate.py) but integrates the master equation
deterministically — no MC noise in the gradient.

Master equation:

    dρ/dt = -i [H(t), ρ] + L ρ L† − (1/2) {L†L, ρ}

with a single collapse operator
    L = sqrt(2 γ_ang) · n_op,
n_op = I_q ⊗ a†a, γ_ang the angular dephasing rate in rad/µs (HyPulse spec
gives γ in Hz; we convert via γ_ang = 2π · γ_Hz · 1e-6 to match the project's
Hamiltonian-coefficient time unit).

Since L is Hermitian (L = L†), the dissipator reduces to
    D[ρ] = L ρ L − L² ρ/2 − ρ L²/2.
And n_op is diagonal in the joint Fock basis (eigenvalues = cavity Fock number,
n_a = a mod cutoff in joint basis index a), so in the Fock basis the
*dissipator-only* dynamics decouples elementwise:
    dρ_{ab}/dt|_diss = −2γ_ang · (n_a − n_b)² · ρ_{ab} / 2 · 2 = − 2γ_ang(n_a-n_b)² ρ_{ab}
Wait — full derivation:
    L ρ L = 2γ n_op ρ n_op     [matrix]
    L² ρ = 2γ n_op² ρ
    ρ L² = 2γ ρ n_op²
    D[ρ]_{ab} = 2γ [n_a · n_b · ρ_{ab} − ½(n_a² · ρ_{ab} + ρ_{ab} · n_b²)]
              = 2γ · ρ_{ab} · (n_a n_b − ½ n_a² − ½ n_b²)
              = −γ · ρ_{ab} · (n_a − n_b)²
So the dissipator damps the (a,b) coherence with rate γ(n_a−n_b)². Per segment
of duration dt, the dissipator alone gives ρ_{ab} → ρ_{ab} · exp(−γ(n_a−n_b)² dt).

This is exact and elementwise. The unitary part is the usual expm(−i H dt).
We Trotter-split (1st order is sufficient at γ·dt ≪ 1; for γ=18 Hz and
dt=1.5 µs, γ_ang·dt ~ 1.7e-4 ≪ 1).

Per segment:
    ρ' = U ρ U†                    (unitary sandwich)
    ρ'' = ρ' ⊙ D_factor            (elementwise dephasing,
                                    D_factor[a,b] = exp(-γ_ang (n_a-n_b)² dt))

We propagate the channel superoperator as a 4-index tensor
    Λ[a, b, i, j] = ⟨a| E(|i⟩⟨j|) |b⟩
initialized to the identity channel δ_{ai} δ_{bj}, then updated per segment via

    Λ_new[a,b,i,j] = D[a,b] · Σ_{c,d} U[a,c] Λ[c,d,i,j] U*[b,d]

via `jnp.einsum('ac,cdij,bd->abij', U, Λ, U.conj()) * D[:, :, None, None]`.

Cost: O(d^5) per segment with d=2·cutoff. For d=30 and T=200, forward ~5 GFlops.

Channel fidelity to a unitary U_target: with Λ_target_super[a,b,i,j] =
U_target[a,i] U_target*[b,j], the Hilbert–Schmidt inner product gives

    F_proc = (1/d²) · Re(⟨Λ_target, Λ⟩_HS)
           = (1/d²) · Re(Σ_{a,b,i,j} U_target*[a,i] · Λ[a,b,i,j] · U_target[b,j])

(equivalently `einsum('ai,abij,bj->', U_t.conj(), Λ, U_t)`). For unitary E
(γ=0), this reduces to |Tr(U_target† U)|² / d² = closed-system process_fidelity.

We provide:
    propagate_lindblad         (controls, dt, γ) → Λ
    channel_process_fidelity   (Λ, U_target) → F_proc ∈ [0, 1]
    channel_trace_fidelity     (Λ, U_target) → sqrt(F_proc) = trace_F analog

All jit-compiled, fully differentiable end-to-end. The full pipeline takes
controls → Λ → fidelity in a single jax.value_and_grad-capable graph.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from qctrl.physics.expm import slot_expm


def build_dephasing_factor(cutoff: int, gamma_hz: float, dt_us: float) -> jnp.ndarray:
    """Per-segment elementwise dephasing factor D[a,b] = exp(-γ_ang (n_a-n_b)² dt).

    n_a = a mod cutoff (cavity Fock index of joint basis index a; qubit is the
    left tensor factor in this project, so dim=2·cutoff and a = q·cutoff + n).
    """
    dim = 2 * cutoff
    n = jnp.arange(dim) % cutoff
    diff_sq = (n[:, None] - n[None, :]) ** 2
    gamma_ang_per_us = 2.0 * jnp.pi * gamma_hz * 1e-6  # Hz → rad/µs
    return jnp.exp(-gamma_ang_per_us * diff_sq * dt_us).astype(jnp.float64)


def _choose_block(T: int) -> int:
    """Largest divisor of T not exceeding ceil(sqrt(T)).

    For T=200 this returns 10 (→ 20 outer blocks × 10 inner steps), giving the
    sqrt-T minimum of the (n_blocks + block) carry count. For prime T this
    returns 1 and blocked remat collapses to step-level remat.
    """
    import math

    target = int(math.ceil(math.sqrt(T)))
    for b in range(target, 0, -1):
        if T % b == 0:
            return b
    return 1


def propagate_lindblad(
    H_d: jnp.ndarray,
    H1: jnp.ndarray,
    H2: jnp.ndarray,
    controls: jnp.ndarray,
    dt: float,
    gamma_hz: float,
    cutoff: int,
    remat: bool = False,
    heating_per_s=None,
    qubit_t2_us=None,
) -> jnp.ndarray:
    """Propagate the channel-superoperator tensor Λ under H(t) + motional noise.

    Returns: Λ of shape (dim, dim, dim, dim) with dim = 2·cutoff.

    Optional extra noise (None keeps the dephasing-only result byte-for-byte):
      heating_per_s: motional heating rate ṅ (quanta/s). High-temperature bath,
        jump operators sqrt(ṅ)·a† and sqrt(ṅ)·a, so d<n>/dt = ṅ. Applied per
        segment as a first-order dissipator step (ṅ·dt ~ 1e-5 · n per segment).
      qubit_t2_us: qubit (spin) T2 in µs. Pure dephasing in the qubit's z basis:
        coherences between qubit states fade as exp(-t/T2), elementwise like the
        motional dephasing.

    remat=True enables *blocked* remat: the T-step scan is split into
    n_blocks × block_size (both ~sqrt(T)) and jax.checkpoint is applied to the
    outer step. Backward stores ~2·sqrt(T) Λ carries instead of the full T
    trajectory, reducing per-α scan memory from O(T·d^4) to O(sqrt(T)·d^4).
    Step-level remat alone does NOT achieve this — scan's reverse pass still
    needs Λ_k at each step k and stores the full carry trajectory regardless
    of jax.checkpoint on the step body (verified via XLA buffer-assignment
    dumps for jit_loss under mlp_direct: temp allocation held c128[T,d,d,d,d]
    and c128[batch,T,d,d,d,d] regardless of step-level remat).

    Compute cost: ~2× forward (each block's inner scan runs twice — once for
    the saved-carry forward, once for the recompute on backward). Default
    remat=False (unchanged; existing callers are unaffected).
    """
    dim = H_d.shape[0]
    D = build_dephasing_factor(cutoff, gamma_hz, dt)
    if qubit_t2_us is not None:
        q = jnp.arange(dim) // cutoff
        D = D * jnp.exp(-dt / qubit_t2_us * (q[:, None] != q[None, :]))
    D_c = D.astype(H_d.dtype)  # broadcast-friendly cast (still elementwise real-valued)
    eye = jnp.eye(dim, dtype=H_d.dtype)
    Lambda_init = jnp.einsum("ai,bj->abij", eye, eye)  # identity channel
    if heating_per_s is not None:
        a_m = jnp.diag(jnp.sqrt(jnp.arange(1, cutoff, dtype=H_d.real.dtype)), k=1)
        A = jnp.kron(jnp.eye(2, dtype=H_d.dtype), a_m.astype(H_d.dtype))  # I_q ⊗ a
        Ad = A.conj().T
        # Σ_k L†L over both jumps = ṅ (a†a + a a†) = ṅ (2 a†a + 1) away from the cutoff
        K = Ad @ A + A @ Ad
        rate_dt = heating_per_s * 1e-6 * dt

    def step(Lambda, c):
        H = H_d + c[0] * H1 + c[1] * H2
        U = slot_expm(-1j * dt * H)
        Lambda_new = jnp.einsum("ac,cdij,bd->abij", U, Lambda, U.conj())
        Lambda_new = Lambda_new * D_c[:, :, None, None]
        if heating_per_s is not None:
            jumps = jnp.einsum("ac,cdij,bd->abij", A, Lambda_new, A.conj()) + jnp.einsum(
                "ac,cdij,bd->abij", Ad, Lambda_new, Ad.conj()
            )
            anti = jnp.einsum("ac,cbij->abij", K, Lambda_new) + jnp.einsum(
                "adij,db->abij", Lambda_new, K
            )
            Lambda_new = Lambda_new + rate_dt * (jumps - 0.5 * anti)
        return Lambda_new, None

    if remat:
        T = int(controls.shape[0])
        block = _choose_block(T)
        n_blocks = T // block
        controls_blocked = controls.reshape(n_blocks, block, controls.shape[-1])

        def block_step(Lambda, block_controls):
            Lambda_out, _ = jax.lax.scan(step, Lambda, block_controls)
            return Lambda_out, None

        Lambda_final, _ = jax.lax.scan(jax.checkpoint(block_step), Lambda_init, controls_blocked)
    else:
        Lambda_final, _ = jax.lax.scan(step, Lambda_init, controls)
    return Lambda_final


@jax.jit
def channel_process_fidelity(Lambda: jnp.ndarray, U_target: jnp.ndarray) -> jnp.ndarray:
    """F_proc(E, U_target) = (1/d²) · |⟨Λ_target, Λ⟩_HS|.

    For unitary E (γ=0) reduces to |Tr(U_target† U)|² / d² = process_fidelity.
    """
    d = U_target.shape[0]
    overlap = jnp.einsum("ai,abij,bj->", U_target.conj(), Lambda, U_target)
    return jnp.abs(overlap) / (d * d)


@jax.jit
def channel_trace_fidelity(Lambda: jnp.ndarray, U_target: jnp.ndarray) -> jnp.ndarray:
    """sqrt(F_proc) — the deterministic analog of the closed-system trace_F.

    At γ=0 this equals |Tr(U_target† U)| / d = trace_fidelity(U, U_target).
    """
    return jnp.sqrt(channel_process_fidelity(Lambda, U_target))


# Convenience: bundled (build_jit) end-to-end fn for refinement scripts.
def make_loss_grad(H_d, H1, H2, dt, gamma_hz, cutoff, amp_bound):
    """Return jit'd value_and_grad of `-trace_F_channel(u_raw)` over u_raw.

    Closes over H_d/H1/H2/dt/γ/cutoff/amp_bound. U_target is a *traced*
    argument so the same compile reuses across α.
    """

    def _loss(u_raw, U_target):
        u_phys = amp_bound * jnp.tanh(u_raw)
        Lambda = propagate_lindblad(H_d, H1, H2, u_phys, dt, gamma_hz, cutoff)
        return -channel_trace_fidelity(Lambda, U_target)

    return jax.jit(jax.value_and_grad(_loss))


# --------------------------------------------------------------------------------------
# Scored-input channel (fast exact evaluation of the trace F on qubit x {n < K})
# --------------------------------------------------------------------------------------


def scored_inputs(cutoff: int, n_score: int) -> jnp.ndarray:
    """Joint indices q * cutoff + n of the scored inputs qubit x {n < n_score}."""
    return jnp.asarray([q * int(cutoff) + n for q in (0, 1) for n in range(int(n_score))])


def propagate_lindblad_inputs(
    H_d: jnp.ndarray,
    H1: jnp.ndarray,
    H2: jnp.ndarray,
    controls: jnp.ndarray,
    dt: float,
    cutoff: int,
    n_score: int,
    gamma_hz: float = 0.0,
    heating_per_s: float | None = None,
    qubit_t2_us: float | None = None,
    remat: bool = False,
) -> jnp.ndarray:
    """Channel tensor L[a, b, i, j] = <a| E(|i><j|) |b> for the scored inputs only.

    Same physics as propagate_lindblad (motional dephasing gamma_hz, heating ṅ with jumps
    sqrt(ṅ) a and sqrt(ṅ) a†, qubit z dephasing T2; Trotter order: unitary, dephasing,
    heating step), but the input indices i, j run over qubit x {n < n_score} only
    (shape (d, d, m, m), m = 2 n_score). Exact for any score on these inputs. The heating
    jumps (a is a shift) and the anticommutator (a†a + a a† is diagonal) are applied by
    slicing, so a slot costs two (d x d) x (d x d m^2) products instead of six.
    remat=True: blocked rematerialisation as propagate_lindblad (~sqrt(T) stored carries).
    """
    c = int(cutoff)
    dim = H_d.shape[0]
    rdt = H_d.real.dtype
    controls = controls.astype(rdt)  # keep the H dtype (x64 line searches promote z)
    D = build_dephasing_factor(c, gamma_hz, dt).astype(rdt)
    if qubit_t2_us is not None:
        q = jnp.arange(dim) // c
        D = D * jnp.exp(-dt / qubit_t2_us * (q[:, None] != q[None, :])).astype(rdt)
    idx = scored_inputs(c, n_score)
    E = jnp.eye(dim, dtype=H_d.dtype)[:, idx]
    L0 = jnp.einsum("ai,bj->abij", E, E)
    m = idx.shape[0]
    if heating_per_s is not None:
        rate = heating_per_s * 1e-6 * dt
        s = jnp.sqrt(jnp.arange(1, c, dtype=rdt))  # <n-1|a|n> = sqrt(n), n = 1..c-1
        ss = (s[:, None] * s[None, :]).astype(H_d.dtype)
        n = jnp.arange(c, dtype=rdt)
        kd = n + jnp.where(n < c - 1, n + 1, 0.0)  # diag of a†a + a a† in the truncated space
        kd = jnp.concatenate([kd, kd])
        anti = (kd[:, None] + kd[None, :]).astype(H_d.dtype)

    def heat(L):
        L6 = L.reshape(2, c, 2, c, m, m)
        low = (
            jnp.zeros_like(L6)
            .at[:, : c - 1, :, : c - 1]
            .set(ss[None, :, None, :, None, None] * L6[:, 1:, :, 1:])
        )  # a L a†
        up = (
            jnp.zeros_like(L6)
            .at[:, 1:, :, 1:]
            .set(ss[None, :, None, :, None, None] * L6[:, : c - 1, :, : c - 1])
        )  # a† L a
        jumps = (low + up).reshape(L.shape)
        return L + rate * (jumps - 0.5 * anti[:, :, None, None] * L)

    def step(L, u):
        U = slot_expm(-1j * dt * (H_d + u[0] * H1 + u[1] * H2))
        L = jnp.einsum("ac,cdij,bd->abij", U, L, U.conj()) * D[:, :, None, None]
        if heating_per_s is not None:
            L = heat(L)
        return L, None

    if remat:
        n = int(controls.shape[0])
        b = _choose_block(n)
        blocks = controls.reshape(n // b, b, controls.shape[-1])

        def block_step(L, bc):
            return jax.lax.scan(step, L, bc)[0], None

        L, _ = jax.lax.scan(jax.checkpoint(block_step), L0, blocks)
        return L
    L, _ = jax.lax.scan(step, L0, controls)
    return L


def inputs_trace_fidelity(L: jnp.ndarray, U_target: jnp.ndarray, cutoff: int, n_low: int):
    """sqrt(|Tr-overlap|) / (2 n_low) on qubit x {n < n_low} from an inputs channel L.

    L from propagate_lindblad_inputs (inputs qubit x {n < n_score}, n_low <= n_score).
    U_target is the full (d, d) target WITHOUT the subspace scaling (raw frame target).
    Equals channel_trace_fidelity(full channel, subspace_target(U_target, c, n_low)) and,
    for a unitary channel, |Tr(P U_t† U P)| / (2 n_low).
    """
    c = int(cutoff)
    m_all = L.shape[-1] // 2  # n_score
    sel = jnp.asarray([q * m_all + n for q in (0, 1) for n in range(int(n_low))])
    Ls = L[:, :, sel][:, :, :, sel]
    Ut = U_target[:, scored_inputs(c, n_low)]
    ov = jnp.einsum("ai,abij,bj->", Ut.conj(), Ls, Ut)
    return jnp.sqrt(jnp.abs(ov)) / (2 * int(n_low))
