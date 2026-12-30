"""Stage 1 pilot: spread between tables, slope of log D per bit, and whether D ranks solutions like the true loss.

python stage1_pilot.py KIND M TABLES RUNS THREADS   -> data/exp01/pilot_KIND_M.npz
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import data
import tables
from search import SCHEDULES, Problem, accuracy, weights

SWEEPS = 10_000


def make(kind, M, t):
    rng = np.random.default_rng([{"P": 1, "U": 2, "I": 3, "G": 4}[kind], M, t])
    if kind == "P":  # a random window of consecutive integers
        s = int(rng.integers(200, 1_000_000))
        return tables.power(57, np.arange(s, s + M))
    if kind == "G":
        return tables.gauss(57, M, rng)
    return tables.uniform(57, M, rng, shared=kind == "U")


if __name__ == "__main__":
    kind, (M, T, R, threads) = sys.argv[1], map(int, sys.argv[2:])
    X, y, _, _ = data.load()
    P = Problem(X, y)
    D, ce, acc = np.empty((T, R)), np.empty((T, 6)), np.empty((T, 6))
    with ThreadPoolExecutor(threads) as ex:
        for t in range(T):
            C = make(kind, M, t)
            r = list(ex.map(lambda i: P.anneal(C, SWEEPS, 1000 * t + i, **SCHEDULES[i % 2]), range(R)))
            D[t] = [v[0] for v in r]
            pick = [int(D[t].argmin()), *range(5)]
            true = list(ex.map(lambda i: P.refine(C, r[i][1], r[i][2], 0, 0, 0), pick))
            ce[t] = [v[0] for v in true]
            acc[t] = [accuracy(X, y, weights(C, r[i][1])) for i in pick]
            np.savez(data.CACHE / f"pilot_{kind}_{M}.npz", D=D[: t + 1], ce=ce[: t + 1], acc=acc[: t + 1])
    print(kind, M, "best-of-all mean %.4f, CE %.4f, acc %.2f" % (D.min(1).mean(), ce[:, 0].mean(), acc[:, 0].mean()))
