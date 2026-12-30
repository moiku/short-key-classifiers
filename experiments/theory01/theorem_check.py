"""Checks for the candidate main theorem (exploratory).

Converse: columns j have independent tables of M candidates, w_xA ~ P_A for every partial key. Whatever rule picks the key,
Q_A(S) <= sum over partial keys = M^|A| P_A(S), hence KL(Q_A || P_A) <= |A| log M, for every set A of columns and every loss.
python theorem_check.py small          exhaustive search over all keys, two columns, k classes directions, M = 2^(kR)
python theorem_check.py real FEATURES  the bound with b = log2 93 against the best keys found (Gaussian tables)
"""
import os
import sys

for v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "2"

import numpy as np

from column_exact import Exact

L = np.array([[10.0, 1.0], [1.0, 1.0]])  # the first column matters ten times more


def small(k, R, runs):
    rng, M = np.random.default_rng(k), int(round(2 ** (k * R)))
    c = np.linalg.qr(rng.standard_normal((k, 2)))[0].T * np.sqrt(k)  # target rows of mean square 1, orthogonal
    P = Exact(np.kron(L, np.eye(k)) / k, c)
    lo = P.solve(np.log2(M), 1.0)
    # one limit only, on both columns together: the largest dual value over a single temperature
    pooled = max(P.dual(np.full(2, T), np.arange(2), 1.0)[0] - 2 * np.log(M) * T for T in np.geomspace(1e-4, 10, 400))
    D = []
    for _ in range(runs):
        e = rng.standard_normal((2, M, k)) - c[:, None]
        n = (e**2).sum(-1) / (2 * k)
        best = np.inf
        for i in range(0, M, 512):
            best = min(best, (L[0, 0] * n[0, i : i + 512, None] + L[1, 1] * n[1] + L[0, 1] * (e[0, i : i + 512] @ e[1].T) / k).min())
        D.append(best)
    print(f"R {R} k {k:2d} M {M:5d}: exhaustive mean D {np.mean(D):.4f} +- {np.std(D) / np.sqrt(runs):.4f}, bound {lo['E']:.4f} (over {lo['over']:.2f}), ratio {np.mean(D) / lo['E']:.3f}; bound with the total only {pooled:.4f}", flush=True)


def real(name):
    from pair_theory import Noise, data
    from search import Problem

    X, y, _, _ = data.load(name)
    Q = Problem(X, y)
    N = Noise(Q.H, Q.W0)
    C = Exact((N.U * N.l) @ N.U.T, Q.W0 @ N.B)
    f = np.load(data.CACHE / ("mainA_G.npz" if name == "mnist" else f"{name}_main_G_93.npz"))["D"].min(1).mean()
    r = C.best(np.log2(93))
    print(f"{name}: bound {r['E']:.4f} (over {r['over']:.2f}), total only {N.prior_bound(57 * np.log2(93)) if hasattr(N, 'prior_bound') else float('nan'):.4f}, best keys found (G) {f:.4f}, found / bound {f / r['E']:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "small":
        R = float(sys.argv[2])
        for k in (3, 5, 7, 9, 11, 13):
            if k * R <= 13:
                small(k, R, 200 if k * R <= 9 else 40)
    else:
        real(sys.argv[2])
