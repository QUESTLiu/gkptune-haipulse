# GKPTune and HAIPulse

Code and data for the paper

> M. Hakimi Heris, Y. Liu, and F. Mueller, "GKPTune: Syndrome-Driven Autorecalibration for GKP QEC
> with HAIPulse, an AI Pulse Synthesizer" (2026).

- **GKPTune** estimates the motional detuning of a trapped-ion GKP qubit from the ancilla reset
  record of running small–Big–small (sBs) error correction and updates the gate pulses without
  stopping error correction.
- **HAIPulse** is a Fourier neural operator that synthesizes conditional displacement (CD),
  conditional rotation (CR) and conditional squeezing (CS) pulses for multi-ion, multimode traps
  from the trap, the requested gate, the gate time and the calibrated η, Ω and δ.

All results are from simulation.

## Install

Python 3.11 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -e .            # CPU
.venv/bin/pip install -e ".[gpu]"     # optional, CUDA 12
```

Run every command from the repository root.

## Reproduce the paper figures

The small result files the figures read are included in `data/` and `analysis/`.

```bash
python paper/figures/fig1_map.py        # Fig. 1, related-work map
python paper/figures/fig_synth_fid.py   # synthesizer fidelity vs GRAPE
python paper/figures/fig_synth_ttt.py   # time to target fidelity
python paper/figures/setup_excluded.py  # timing with setup excluded (prints the numbers)
python paper/figures/fig_robust.py      # robustness to calibration errors
python paper/figures/fig_main.py        # main GKP result and its table
python paper/figures/fig_traj.py        # one-hour detuning trajectories
python paper/figures/fig_estimator.py   # estimator sketch (illustrative)
python paper/figures/fig_synth_pulses.py  # example waveforms, synthesizer vs piecewise-constant GRAPE
```

Figures are written to `paper/`. `paper/figures/fig2_circuit.tex` (sBs circuit) and
`paper/figures/fig_synth_schematic.tex` (synthesizer schematic) are LaTeX sources
(build with `tectonic`).

## Repository layout

| Path | Contents |
|---|---|
| `src/qctrl/physics/` | Lamb–Dicke Hamiltonians, targets, propagators, fidelity |
| `src/qctrl/compiler/` | pulse synthesis API (`compile_gate`), spline basis, effective N-ion model, refinement |
| `src/qctrl/gkp/` | GKP states, sBs cycle, noise model, probes, detuning estimator, recalibration loop |
| `models/fno_jax.py` | Fourier neural operator |
| `checkpoints/fno/uni_v5/last.pkl` | trained HAIPulse weights used in the paper |
| `configs/compiler/default.yaml` | synthesizer settings and validated input ranges |
| `analysis/exact_ham/`, `analysis/multimode_fno/` | full ion Hamiltonian, single- and multi-ion |
| `analysis/effective_model/` | Floquet effective Hamiltonian for the large CD |
| `analysis/unified_mm/` | synthesizer training and evaluation |
| `analysis/speed_final/`, `analysis/speed_running/` | synthesizer vs GRAPE benchmark and timing |
| `analysis/robust_v5/` | robustness to calibration errors |
| `analysis/gkp_plan/gkp_full_test/` | GKPTune runs (10 min and 1 h), baselines, summaries, halved-mains check (`compare_mains_half.py`) |
| `analysis/unified_mm/open_v5/` | synthesizer under noise (noisy-gate table) |
| `analysis/speed_final/pwc_grape/` | piecewise-constant GRAPE for the example-waveform figure |
| `analysis/loop_extra/gkp/` | controller timing on one CPU core (`latency_bench.py`, results `latency_bench_*.json`) |
| `analysis/loop_extra/delay/` | update-delay test |
| `data/` | benchmark and trajectory results read by the figure scripts |
| `docs/physics.md` | Hamiltonians, effective-model settings and validation |

## Regenerating the simulations

The full GKP runs and the synthesizer benchmark are compute heavy (cluster scale). Each script
documents its arguments with `--help`. The run scripts write one result file per run and resume
after an interruption. Results go to `data/` (override with the environment variable `DATA_DIR`).

1. Effective-model table of the large CD: `analysis/effective_model/build_table.py --gate CDbig --c 100`.
2. Large-CD grid with the synthesizer: `analysis/gkp_plan/gkp_full_test/build_grid.py`.
3. Estimator tables: `analysis/gkp_plan/gkp_full_test/build_tables_ft.py`.
4. Runs: `analysis/gkp_plan/gkp_full_test/run_ft.py` (GKPTune, fixed, oracle, periodic
   recalibration, SPSA), then `summarize.py`, `make_long.py`, `labperiod.py`, `sp_select.py`.
5. Synthesizer benchmark: `analysis/speed_final/spd.py`, then `make_final.py`.
6. Effective vs full model check: `analysis/gkp_plan/gkp_full_test/fullcheck50.py`.
7. Lab columns without a pause cost (main table): `analysis/gkp_plan/gkp_full_test/nocharge.py`.
8. Synthesizer under noise: `analysis/unified_mm/open_v5/ov5.py`.
9. Controller timing: `analysis/loop_extra/gkp/latency_bench.py`.
10. Update delay: `analysis/loop_extra/delay/run_dly.py`, then `summarize_dly.py`.

The raw run data (about 3.5 GB) will be archived separately.

## Physics model

See [docs/physics.md](docs/physics.md) for the Lamb–Dicke model, the full ion Hamiltonian, the
effective Hamiltonian of the large CD (Floquet sectors |m| ≤ 4, degree-12 fit up to 0.9 rad/µs,
Fock cutoff 100) and its validation (0.095 % difference in logical error per cycle).

## License

MIT, see [LICENSE](LICENSE).
