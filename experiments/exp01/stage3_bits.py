"""Q2: storing +-1 weights directly (S) against choosing from a uniform table (U) over the number of bits.

python stage3_bits.py U M REPS THREADS | S COLUMNS REPS THREADS   -> data/exp01/bits_KIND_N.npz
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import data
import tables
from search import SCHEDULES, Problem
from stage1_pilot import SWEEPS, make

FIRST, RUNS = 30_000, 40


def keep_columns(P, m):
    """Backward elimination on the teacher: drop the column whose loss, after refitting the others, grows least."""
    H, w0, K = P.H.astype(float), P.W0.ravel().astype(float), P.K
    keep, h = list(range(P.d)), H @ w0
    while len(keep) > m:
        def left(cols):
            ix = np.concatenate([np.arange(c * K, c * K + K) for c in cols])
            return h[ix] @ np.linalg.lstsq(H[np.ix_(ix, ix)], h[ix], rcond=1e-9)[0]  # explained part
        keep.remove(max(keep, key=lambda c: left([k for k in keep if k != c])))
    return keep


if __name__ == "__main__":
    kind, (N, reps, threads) = sys.argv[1], map(int, sys.argv[2:])
    X, y, _, _ = data.load()
    P, D, xs = Problem(X, y), np.empty((reps, RUNS)), np.empty((reps, 57), np.int32)
    cols = keep_columns(P, N) if kind == "S" else list(range(57))
    with ThreadPoolExecutor(threads) as ex:
        for t in range(reps):
            if kind == "S":
                C = tables.signs(57)
                C[np.setdiff1d(np.arange(57), cols)] = 0
            else:
                C = make("U", N, FIRST + t)
            r = list(ex.map(lambda i: P.anneal(C, SWEEPS, 1000 * (FIRST + t) + i, **SCHEDULES[i % 2]), range(RUNS)))
            D[t], xs[t] = [v[0] for v in r], min(r, key=lambda v: v[0])[1]
    np.savez(data.CACHE / f"bits_{kind}_{N}.npz", D=D, x=xs, cols=cols)
    print(kind, N, "done", flush=True)
