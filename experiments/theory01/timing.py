"""Computing time of a prediction and of the key search it replaces, one process on an otherwise idle machine. Training images only.
python timing.py DATASET COORDS SEED"""
import sys
import time

import numpy as np

import margin_keys as mk
from column_bits import bits
from column_exact import Exact
from coords import setting
from finite_choice import ground
from margin_keys import Lab, make
from pair_theory import NX, Noise, count_errors

name, how, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
clock = time.perf_counter
t = clock()
X, y, _, _, P = setting(name, how, seed)
N = Noise(P.H, P.W0)
J, c = (N.U * N.l) @ N.U.T, P.W0 @ N.B
J = (J + J.T) / 2
print(name, how, seed, f"| teacher and Hessian (needed by both) {clock() - t:.1f} s", end="", flush=True)
C, rng, curve = Exact(J, c), np.random.default_rng(1), []
pick = rng.choice(len(X), NX, replace=False)
for b in (2.1, 2.8, 3.6, 4.5, 5.4, 6.5):
    t = clock()
    r = C.best(b)
    count_errors(X[pick].astype(float), y[pick], [(r["m"] + r["B"] @ rng.standard_normal(513)).reshape(57, 9) @ N.B.T for _ in range(100)])
    curve.append(clock() - t)
print(f" | curve, 6 budgets {sum(curve):.0f} s", end="", flush=True)
t = clock(); bits(93); print(f" | b(93) {clock() - t:.1f} s", end="", flush=True)
for M in (16, 93, 256):
    e = []
    for i in range(3):
        t = clock(); ground(J, c, make("U", M, 91_000 + i)[0].astype(float) @ N.B, N.D0); e.append(clock() - t)
    print(f" | M {M}: coupled estimate {np.mean(e):.1f} s a table", end="", flush=True)
    lab = Lab.__new__(Lab)
    lab.f, lab.name, lab.P = mk.engine(), name, P
    lab.mu = np.stack([X[y == c_].astype(float).mean(0) for c_ in range(10)], 1)
    lab.it, lab.pr = np.zeros((10, 10), np.float32), np.full(10, 0.1, np.float32)
    mk.STARTS, s = 6, []
    for i in range(3):
        T0, t = make("U", M, 990_000 + i), clock()
        for T in ((3e-3, 2e-4), (9e-3, 6e-4)):
            lab.T = T
            lab.key(T0, 0.0, 100 + i)
        s.append(clock() - t)
    print(f", key search {np.mean(s):.1f} s a table", end="", flush=True)
print()
