# Physics models

## Conventions

- Ancilla (qubit) is the first tensor factor. `q = (a + a†)/√2`, `p = i(a† − a)/√2`.
- Nominal platform: one ⁴⁰Ca⁺ ion, Lamb–Dicke parameter η = 0.05, motional frequency
  ν = 2π × 1.7 MHz, nominal detuning δ₀ = 2π × 10 kHz.
- Calibration errors scale the drive. The detuning δ enters the free term δ a†a. The told
  values of η, Ω and δ are inputs to the synthesizer. Pulses are never divided by Ω or η after
  synthesis.
- The free motional rotation by δT is tracked in software. Gate fidelities are scored against
  exp(−iδT a†a) U_target.

## Lamb–Dicke model (small CDs, synthesizer training for CD/CR/CS)

    H(t)/ħ = δ a†a + (η Ω(t)/√2) σ_φs q_φm(t)

with σ_φs = σx cos φs + σy sin φs and q_φm = q cos φm − p sin φm
(`src/qctrl/physics/hamiltonian.py`).

## Full ion Hamiltonian (reference model)

One ion driven by two tones at the red and blue motional sidebands, in the rotating frame of the
qubit and with the motion in the lab frame (Wineland et al., J. Res. NIST 103, 259 (1998)):

    H(t)/ħ = ν a†a + [ f(t) σ₊ exp(iη(a + a†)) + h.c. ],
    f(t)   = Σ_{k=±1} A_k(t) exp(−i k ω_d t),   ω_d = ν − δ.

`exp(iη(a + a†))` is the exact matrix exponential in the truncated Fock space, so every carrier,
sideband and Lamb–Dicke order is kept. Implementation: `analysis/exact_ham/exact.py`
(single ion) and `analysis/multimode_fno/fullmm.py` (multi-ion, multi-mode).

## Effective Hamiltonian (large CD)

The full Hamiltonian contains terms oscillating at ν, which need time steps much shorter than
1/ν. For a constant envelope it is periodic, and the large CD is simulated with an effective
Hamiltonian obtained by Floquet (van Vleck) block diagonalization of the Sambe matrix onto its
m = 0 block (Shirley 1965; Sambe 1973; Eckardt & Anisimovas 2015; Goldman & Dalibard 2014;
Bravyi, DiVincenzo & Loss 2011). It keeps the nonlinear (Laguerre / Debye–Waller) sideband
coupling and the carrier and off-resonant AC Stark shifts, exact in η.

Settings used in the paper (`analysis/effective_model/eff.py`, `build_table.py`):

| Setting | Value |
|---|---|
| Floquet sectors | \|m\| ≤ 4 |
| Second-order part | closed form, exact denominators |
| Terms beyond second order | degree-12 polynomials in the tone amplitudes |
| Fit range | per-tone amplitude up to 0.9 rad/µs, 21-point Chebyshev grid |
| Fock cutoff (large CD) | 100 |
| Calibration grid of the table | η ±15 %, δ ±5 % |

## Validation

Large CD of the GKP cycle (x = 1.2584, T = 50 µs), nominal detuning, no noise, small CDs simulated
identically in both models (`analysis/gkp_plan/gkp_full_test/fullcheck50.py`, results in
`data/validation/fullcheck50_results.json`):

| Quantity | Effective model | Full model | Relative difference |
|---|---|---|---|
| Logical error per cycle | 6.2286 × 10⁻⁵ | 6.2345 × 10⁻⁵ | 0.095 % |

The full-model number omits a small carrier spin flip. Including a bound on it, the difference
stays below 0.5 %. The gate unitaries agree to better than 3 × 10⁻⁷.

For the synthesizer benchmark on multi-ion traps, the effective N-ion, N-mode model differs from
the full multi-ion model by at most 1.4 × 10⁻³ in gate fidelity on all benchmark pulses with
full-model F > 0.9.
