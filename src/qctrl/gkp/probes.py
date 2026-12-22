"""Direct logical-error probes inside a running QEC sequence ("shadow" density matrices).

A probe is a FRESH code state (|0_L> read with Z_bin, |+_L> read with X_bin) inserted at a
chosen cycle of the real running sequence. From then on it gets exactly the same per-half
channels as the running state (same told values, dither, true drift incl. fast noise, same
noise model; outcomes averaged = unconditional channel), for ``n_cycles`` cycles. At the
checkpoints we store the decoded logical value

    P(n) = s0 (-1)^n Tr(P_bin rho_n) / Tr(rho_n)

(nearest-lattice binned Pauli = ideal homodyne decoder; (-1)^n = Pauli frame, every sBs cycle
flips the logical Paulis; s0 = +1 for |0_L>, |+_L>). The logical error per cycle of one probe
is read from the decay between cycle ``n0`` (after the first-cycle transient) and the end:

    eps = (1 - (P(N) / P(n0))^(1 / (N - n0))) / 2,

and the failure probability after N cycles is p_fail(N) = (1 - P(N)) / 2 (includes the
imperfect fresh state). The running oscillator state is never touched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .states import gkp_state


@dataclass
class ProbeSet:
    starts: list[int]  # start cycle of each probe (two DMs per probe: Z and X)
    n_cycles: int
    delta_gkp: float
    cutoff: int
    B: dict  # binned Paulis {"Z", "X"}
    checkpoints: tuple[int, ...] = (0, 1, 2, 5, 10, 20, 40)
    active: list = field(default_factory=list)
    done: list = field(default_factory=list)

    def __post_init__(self):
        self.starts = sorted(int(s) for s in self.starts)
        self.checkpoints = tuple(sorted({c for c in self.checkpoints if c <= self.n_cycles}))
        if self.checkpoints[-1] != self.n_cycles:
            self.checkpoints = self.checkpoints + (self.n_cycles,)
        self._next = 0
        self._rho0 = {}
        for lab in ("0", "+"):
            v = gkp_state(lab, self.delta_gkp, self.cutoff)
            self._rho0[lab] = np.outer(v, v.conj())

    @property
    def busy(self) -> bool:
        return bool(self.active)

    def begin_cycle(self, cycle: int) -> bool:
        """Start the probes due at ``cycle``; True if any probe is active this cycle."""
        while self._next < len(self.starts) and self.starts[self._next] <= cycle:
            s = self.starts[self._next]
            for lab, P in (("0", "Z"), ("+", "X")):
                rho = self._rho0[lab].copy()
                rec = {"start": s, "label": lab, "n": [0], "P": [self._val(rho, P, 0)]}
                self.active.append({"rho": rho, "P": P, "age": 0, "rec": rec})
            self._next += 1
        return self.busy

    def apply(self, channel) -> None:
        for pr in self.active:
            r = channel(pr["rho"])
            pr["rho"] = r / np.trace(r).real

    def end_cycle(self, cycle: int) -> None:
        keep = []
        for pr in self.active:
            pr["age"] += 1
            if pr["age"] in self.checkpoints:
                pr["rec"]["n"].append(pr["age"])
                pr["rec"]["P"].append(self._val(pr["rho"], pr["P"], pr["age"]))
            if pr["age"] >= self.n_cycles:
                self.done.append(pr["rec"])
            else:
                keep.append(pr)
        self.active = keep

    def _val(self, rho, P, n) -> float:
        return float((-1) ** n * np.trace(self.B[P] @ rho).real / np.trace(rho).real)

    def records(self) -> list[dict]:
        return list(self.done)


def probe_eps(n, P, n0: int = 2, p_min: float = 0.1) -> float:
    """Logical error per cycle of one probe from its decay between cycle n0 and the LAST
    checkpoint where P > ``p_min`` (so a probe that has decayed to ~0 still gives a finite,
    well-defined rate; if it is below p_min already at the first checkpoint after n0, that
    checkpoint is used with P clipped at 1e-12)."""
    n, P = list(n), list(P)
    i0 = n.index(n0) if n0 in n else 0
    later = [i for i in range(i0 + 1, len(n))]
    if not later:
        return float("nan")
    good = [i for i in later if P[i] > p_min]
    i1 = good[-1] if good else later[0]
    P0, P1 = max(P[i0], 1e-12), max(P[i1], 1e-12)
    return float(min(0.5, (1.0 - min(P1 / P0, 1.0) ** (1.0 / (n[i1] - n[i0]))) / 2.0))


def random_starts(n_cycles_run: int, n_probe_cycles: int, n_probes: int, rng, lo: int = 0):
    """Uniform random probe start cycles in [lo, n_cycles_run - n_probe_cycles]."""
    hi = n_cycles_run - n_probe_cycles
    if hi <= lo:
        return []
    return sorted(int(x) for x in rng.integers(lo, hi + 1, n_probes))


def cluster_mean_se(values_by_cluster: list[list[float]]) -> tuple[float, float, int]:
    """Mean over clusters (seeds) of per-cluster means, and its standard error."""
    m = [float(np.mean(v)) for v in values_by_cluster if len(v)]
    if not m:
        return float("nan"), float("nan"), 0
    se = float(np.std(m, ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("nan")
    return float(np.mean(m)), se, len(m)
