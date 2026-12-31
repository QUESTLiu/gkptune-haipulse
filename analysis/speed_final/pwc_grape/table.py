# ruff: noqa: E501
"""Summary table of the plain piecewise-constant GRAPE runs (reads out/<pid>.json); prints markdown.

python analysis/speed_final/pwc_grape/table.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = ("s00_CD", "s00_CDB", "s00_CR", "s00_CS")
SMOOTH = Path(os.environ.get("DATA_DIR", "data")) / "speed_final"


def smooth_full(pid):
    """Full-model F of the stored smooth-basis random-start GRAPE (speed study) for comparison."""
    import hashlib

    import numpy as np

    try:
        r = json.loads((SMOOTH / "run_gpu/grape" / f"{pid}.json").read_text())
        J = json.loads((SMOOTH / "judge" / f"{pid}.json").read_text())
    except FileNotFoundError:
        return None, None
    c = np.round(np.asarray(r["best_coef"], float), 7)
    k = hashlib.sha1(c.tobytes()).hexdigest()[:16]
    return J["res"][k]["F_eff64"], J["res"][k]["F_full"]


def main():
    print(
        "| request | x | T (us) | s_om | slots | starts | wall opt (s) | F eff | F full (h 0.01 / 0.005) "
        "| peak blue/red or +1/-1 (rad/us) | limit | at limit | mean jump / peak | smooth GRAPE F eff / full |"
    )
    print("|" + "---|" * 14)
    for pid in IDS:
        f = HERE / "out" / f"{pid}.json"
        if not f.exists():
            print(f"| {pid} | not done |")
            continue
        r = json.loads(f.read_text())
        se, sf = smooth_full(pid)
        sm = "-" if se is None else f"{se:.5f} / {sf:.5f}"
        print(
            f"| {pid} | {r['x']:.3f} | {r['T_us']:.1f} | {r['s_om']:.3f} | {r['n_slots']} | {r['n_starts']} "
            f"| {r['wall_opt_s']:.0f} | {r['F_eff64']:.5f} | {r['F_full']:.5f} / {r['F_full_h0005']:.5f} "
            f"| {r['peak_per_tone'][0]:.2f} / {r['peak_per_tone'][1]:.2f} | {r['limit']:.2f} "
            f"| {r['at_cap_frac']:.2f} | {r['mean_jump_rel']:.2f} | {sm} |"
        )


if __name__ == "__main__":
    main()
