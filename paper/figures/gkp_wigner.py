"""Small Wigner-function icon of the square GKP |0> (Delta 0.3) for Fig. 2.

Run from the repo root: .venv/bin/python paper/figures/gkp_wigner.py paper/figures/gkp_wigner.png
"""

import sys

import matplotlib
import numpy as np
import qutip as qt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, "src")
from qctrl.gkp.states import gkp_state  # noqa: E402


def main(out: str) -> None:
    psi = gkp_state("0", delta=0.3, cutoff=80)
    st = qt.Qobj(np.asarray(psi).reshape(-1, 1))
    x = np.linspace(-2.9, 2.9, 300)
    w = qt.wigner(st, x, x, g=2)  # g = 2: axes are q, p with a = (q + i p)/sqrt(2)
    w = np.sign(w) * np.abs(w) ** 0.55  # contrast only, sign kept
    m = np.abs(w).max()
    cm = LinearSegmentedColormap.from_list("w", ["#1B7F4B", "#FFFFFF", "#8E7CC3"])
    fig = plt.figure(figsize=(1, 1), dpi=600)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.imshow(
        w,
        extent=[x[0], x[-1], x[0], x[-1]],
        origin="lower",
        cmap=cm,
        vmin=-m,
        vmax=m,
        interpolation="bilinear",
    )
    fig.savefig(out, dpi=600, transparent=True)


if __name__ == "__main__":
    main(sys.argv[1])
