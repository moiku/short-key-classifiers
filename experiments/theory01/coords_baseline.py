"""Do the simple known formulas order the 18 coordinate conditions of section 25 as well as our prediction? Section 26.
All use the pivots of the Cholesky factor (distortion per column once later columns compensate) and the column variances of the teacher.
python coords_baseline.py DATASET COORDS SEED   -> one line of scores;   python coords_baseline.py table FILE"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

NAMES = ["gap", "equal", "entropy", "fixed", "equal_H", "fixed_H"]


def scores(name, how, seed):
    from coords import features
    from margin_keys import Problem

    X, y, _, _ = features(name, how, seed)
    P = Problem(X, y)
    X = X.astype(float)
    n, W, H = 57, P.W0.astype(float), P.H.astype(float)
    W = W - W.mean(1, keepdims=True)  # adding the same vector to all classes changes nothing
    S = X.T @ X / len(X)
    v = (W**2).mean(1)
    live = np.diag(S) > 1e-12
    D0 = 0.5 * W.ravel() @ H @ W.ravel()
    S1, H1 = S + 1e-2 * np.trace(S) / n * np.eye(n), H
    rng, out = np.random.default_rng(0), []
    for r in range(50):
        o = np.arange(n) if r == 0 else rng.permutation(n)  # r = 0 is the native order
        p = np.diag(np.linalg.cholesky(S1[np.ix_(o, o)])) ** 2
        oo = (o[:, None] * 10 + np.arange(10)).ravel()
        h = np.diag(np.linalg.cholesky(H1[np.ix_(oo, oo)] + 1e-2 * np.trace(H) / 570 * np.eye(570))) ** 2
        h = h.reshape(n, 10).sum(1)
        u, a = v[o], live[o]
        out.append([0.5 * np.log2(p.mean() / np.exp(np.log(p).mean())),  # Li: rate gap to WaterSIC, bits
                    np.log(v.mean() * p.sum() / D0),  # WaterSIC paper: distortion of GPTQ at equal rate
                    np.log(np.exp(np.log(u[a]).mean()) * p.sum() / D0),  # Li: with the weight-side term of entropy coding
                    np.log((u * p).sum() / D0),  # ours: fixed rate, each column with its own range
                    np.log(v.mean() * h.sum() / D0), np.log((u * h).sum() / D0)])  # the same with the full Hessian
    out = np.array(out)
    print(name, how, seed, *np.round(out[0], 4), *np.round(out[1:].mean(0), 4))


def table(f):
    rd = lambda g: {tuple(l.split()[:3]): l.split() for l in open(g)}
    d = Path(__file__).parent
    b, p, m = rd(f), rd(d / "coords_predicted.txt"), rd(d / "coords_measured.txt")
    ks = sorted(m)
    err, se = np.array([float(m[k][7]) for k in ks]), np.array([float(m[k][9]) for k in ks])
    cols = {"our error prediction": [float(p[k][5]) for k in ks], "our D/D0": [float(p[k][7]) for k in ks]}
    for i, x in enumerate(NAMES):
        cols[x + ", native order"] = [float(b[k][3 + i]) for k in ks]
        cols[x + ", random orders"] = [float(b[k][9 + i]) for k in ks]
    rk = lambda v: np.argsort(np.argsort(v))
    print("score | rank corr MNIST, Fashion, all 18 | pairs in the right order (within a data set, error differs by > 3 se) | both unit rotations below unit PCA (MNIST, Fashion)")
    for c, x in cols.items():
        x = np.array(x)
        g = [[i for i, k in enumerate(ks) if k[0] == s] for s in ("mnist", "fashion")]
        r = [np.corrcoef(rk(x[i]), rk(err[i]))[0, 1] for i in (*g, list(range(18)))]
        pr = [(i, j) for q in g for i, j in combinations(q, 2) if abs(err[i] - err[j]) > 3 * np.hypot(se[i], se[j])]
        ok = sum((x[i] - x[j]) * (err[i] - err[j]) > 0 for i, j in pr)
        at = lambda s, h, z: x[ks.index((s, h, z))]
        u = [max(at(s, "unit_rot", "1"), at(s, "unit_rot", "2")) < at(s, "pca_unit", "0") for s in ("mnist", "fashion")]
        print(f"{c:26s} {r[0]:5.2f} {r[1]:5.2f} {r[2]:5.2f} | {ok:2d}/{len(pr)} | {u[0]} {u[1]}")


if __name__ == "__main__":
    table(sys.argv[2]) if sys.argv[1] == "table" else scores(sys.argv[1], sys.argv[2], int(sys.argv[3]))
