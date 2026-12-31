"""Task lists (one line = one 10-min run), seeds interleaved so partial data stay paired.
python gen_tasks.py --out tasks/ --n-chunks 24"""

import argparse
from pathlib import Path

H = "data"
G = f"--grid {H}/gkp_full_test/grid_T50_c100.npz --tables {H}/gkp_full_test/tables"
C = (f"--cal eth20 {G} --root {H}/loop_extra/delay --workers 1 --ckpt-min 100000 --t-run 600 "
     "--m k1=2,k0.3=1.5 --ecal k1=0.03,k0.3=0.03 --log-every 500")  # fmt: skip
DR = {"pub": "", "j50": "--jump 50 --t-jump 300", "w1": "--walk 1"}
OURS = "--ctrls oursF --q 3e-4,0.3"


def lines():
    ours, plain = [], []
    for s in range(20):
        for row in ("k1", "k0.3"):
            for dn, dr in DR.items():
                b = f"run_dly.py --setting {row} {dr} --seed-list {s} {C}"
                if dn == "w1":  # pub / j50: stored zero-delay, fixed, oracle runs
                    ours.append(f"{b} --mode block --delay 0 {OURS}")
                    plain.append(f"{b} --ctrls fixed,oracle")
                for m in ("block", "pipe"):
                    ours += [f"{b} --mode {m} --delay {d} {OURS}" for d in (10, 60, 180)]
    return ours, plain


ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--n-chunks", type=int, default=24)
a = ap.parse_args()
ours, plain = lines()
a.out.mkdir(exist_ok=True)
for i in range(a.n_chunks):
    ch = ours[i :: a.n_chunks] + plain[i :: a.n_chunks]
    (a.out / f"chunk_{i:02d}.txt").write_text("\n".join(ch) + "\n")
rep = [f"run_dly.py --setting {r} {DR[d]} --seed-list 0 {C} --mode {m} --delay 0 {OURS}"
       for r in ("k1", "k0.3") for d in ("pub", "j50") for m in ("block", "pipe")]  # fmt: skip
(a.out / "repro.txt").write_text("\n".join(rep) + "\n")
print(len(ours), len(plain))
