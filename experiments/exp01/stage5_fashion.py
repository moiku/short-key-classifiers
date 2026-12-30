"""Q4 on Fashion-MNIST. FEATURE is fashion (57 Cranmer features) or fashion_pca (57 principal components).

python stage5_fashion.py FEATURE temp FACTOR 1 THREADS    temperature trial, U at M=93
python stage5_fashion.py FEATURE pilot KIND:M TABLES THREADS
python stage5_fashion.py FEATURE main KIND:M TABLES THREADS
The temperature factor for pilot and main is read from data/exp01/FEATURE_temp.txt.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import data
from search import SCHEDULES, Problem
from stage1_pilot import SWEEPS, make

RUNS = 40
OFFSET = {"temp": 40_000, "pilot": 41_000, "main": 50_000}

if __name__ == "__main__":
    feat, stage, what, n, threads = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    if stage == "temp":
        kind, M, c, n = "U", 93, float(what), 10
    else:
        (kind, M), c = what.split(":"), float((data.CACHE / f"{feat}_temp.txt").read_text())
    X, y, _, _ = data.load(feat)
    P, D, xs = Problem(X, y), np.empty((n, RUNS)), np.empty((n, 57), np.int32)
    sch = [{**s, "T0": s["T0"] * c, "T1": 2e-4 * c} for s in SCHEDULES[:2]]
    with ThreadPoolExecutor(threads) as ex:
        for t in range(n):
            s = OFFSET[stage] + t
            C = make(kind, int(M), s)
            r = list(ex.map(lambda i: P.anneal(C, SWEEPS, 1000 * s + i, **sch[i % 2]), range(RUNS)))
            D[t], xs[t] = [v[0] for v in r], min(r, key=lambda v: v[0])[1]
    np.savez(data.CACHE / f"{feat}_{stage}_{what.replace(':', '_')}.npz", D=D, x=xs)
    print(feat, stage, what, "done" if stage != "temp" else f"mean log D {np.log(D.min(1)).mean():.4f}", flush=True)
