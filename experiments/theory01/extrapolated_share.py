"""How much of each predicted distortion is extrapolated, for each of the three tables of a test condition (at the grid scale with the
smallest value). python extrapolated_share.py DATASET COORDS SEED M"""
import sys

import numpy as np

from coords import setting
from finite_choice import ground
from margin_keys import make
from pair_theory import Noise

name, how, seed, M = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
P = setting(name, how, seed)[4]
N = Noise(P.H, P.W0)
J, c = (N.U * N.l) @ N.U.T, P.W0 @ N.B
J = (J + J.T) / 2
R = [ground(J, c, make("U", M, 91_000 + t)[0].astype(float) @ N.B, N.D0) for t in range(3)]
print(name, how, M, " | ".join(f"D/D0 {r[0]:.4f} added {r[2]:.4f} share {r[2] / r[0]:.2f} entropy {r[3]:.2f}" for r in R), f"| mean {np.mean([r[0] for r in R]):.4f}")
