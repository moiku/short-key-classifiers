"""Main run A at M=93: best D of 40 annealing runs for each of 200 fresh tables.

python stage2_main.py KIND THREADS   -> data/exp01/mainA_KIND.npz   (KIND in P U I G)
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import data
from search import SCHEDULES, Problem
from stage1_pilot import SWEEPS, make

TABLES, RUNS, M, FIRST = 200, 40, 93, 10_000  # FIRST keeps these tables disjoint from the pilot

if __name__ == "__main__":
    kind, threads = sys.argv[1], int(sys.argv[2])
    X, y, _, _ = data.load()
    P, D, X40, t0 = Problem(X, y), np.empty((TABLES, RUNS)), np.empty((TABLES, 57), np.int32), time.time()
    with ThreadPoolExecutor(threads) as ex:
        for t in range(TABLES):
            C = make(kind, M, FIRST + t)
            r = list(ex.map(lambda i: P.anneal(C, SWEEPS, 1000 * (FIRST + t) + i, **SCHEDULES[i % 2]), range(RUNS)))
            D[t] = [v[0] for v in r]
            X40[t] = r[int(D[t].argmin())][1]
            if t % 20 == 19:
                print(kind, t + 1, f"{time.time() - t0:.0f}s", flush=True)  # progress only, no results
    np.savez(data.CACHE / f"mainA_{kind}.npz", D=D, x=X40)
    print(kind, "done", flush=True)
