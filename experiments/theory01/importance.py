"""Share of the total importance held by the ten most important columns (training images only, no key).
Importance of column j: distortion caused by setting its teacher weights to zero, W0_j' H_jj W0_j / 2.  python importance.py"""
import numpy as np
from coords import setting
from pair_theory import Noise

for d in ("mnist", "fashion"):
    for how, seed in (("own", 0), ("pca", 0), ("pca_rot", 1), ("pca_unit", 0)):
        P = setting(d, how, seed)[4]
        N = Noise(P.H, P.W0)
        H, w = (N.U * N.l) @ N.U.T, (P.W0 @ N.B).reshape(57, 9)
        v = np.array([0.5 * w[j] @ H[9 * j : 9 * j + 9, 9 * j : 9 * j + 9] @ w[j] for j in range(57)])
        print(d, how, seed, "top ten share %.3f" % (np.sort(v)[-10:].sum() / v.sum()), flush=True)
