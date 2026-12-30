"""How many bits per column do real keys use? Section 30. The theory is run on a grid of b; the b that gives the measured D is read off.
python used_bits.py curve DATASET COORDS SEED B      python used_bits.py table CURVES"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def curve(name, how, seed, b):
    from column_exact import Exact
    from coords import setting
    from pair_theory import NX, Noise, count_errors

    X, y, _, _, P = setting(name, how, seed)
    N = Noise(P.H, P.W0)
    r = Exact((N.U * N.l) @ N.U.T, P.W0 @ N.B).best(b)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(X), NX, replace=False)
    Ws = [(r["m"] + r["B"] @ rng.standard_normal(len(r["m"]))).reshape(57, 9) @ N.B.T for _ in range(100)]
    print(name, how, seed, b, f"{r['E'] / N.D0:.5f} {100 * count_errors(X[pick].astype(float), y[pick], Ws)[1]:.3f} {r['over']:.2f}")


def table(f):
    from column_bits import bits

    C, K = {}, {}
    for l in open(f):
        q = l.split()
        C.setdefault(tuple(q[:3]), []).append([float(v) for v in q[3:6]])
    for l in open(HERE / "split_effects.txt"):
        q = l.split()
        if q[4] == "shared":
            K.setdefault(tuple(q[:3]), {})[q[3]] = float(q[8])
    coop = {k: np.log(v["block"] / v["full"]) for k, v in K.items()}
    rows = []
    for l in [*open(HERE / "coords_measured.txt"), *open(HERE / "choices_measured.txt")]:
        q = l.split()
        k, M = tuple(q[:3]), int(q[4]) if q[3] == "M" else 93
        if k not in C:
            continue
        q = q[q.index("measured") :]
        err, D, c = float(q[2]), float(q[6]), np.array(sorted(C[k]))
        b = np.interp(-np.log(D), -np.log(c[:, 1]), c[:, 0])
        e = np.interp(b, c[:, 0], c[:, 2])
        lo = bits(M)[0]
        rows.append((k, M, lo, b, np.log2(M), (b - lo) / (np.log2(M) - lo), coop[k], e / err, c[0, 1] >= D >= c[-1, 1]))
    rk = lambda v: np.argsort(np.argsort(v))
    for r in sorted(rows, key=lambda r: (r[1], -r[6])):
        print(f"M {r[1]:3d} {' '.join(r[0]):20s} b(M) {r[2]:.2f} used {r[3]:.2f} log2M {r[4]:.2f} | share of the gap {r[5]:5.2f} | cooperation {r[6]:.2f} | error at the measured D / measured {r[7]:.2f}{'' if r[8] else '  OUTSIDE GRID'}")
    for M in (16, 32, 93, 256):
        q = [r for r in rows if r[1] == M]
        print(f"M {M}: rank corr of share and cooperation {np.corrcoef(rk([r[5] for r in q]), rk([r[6] for r in q]))[0, 1]:.2f} (n = {len(q)})")


if __name__ == "__main__":
    table(sys.argv[2]) if sys.argv[1] == "table" else curve(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))
