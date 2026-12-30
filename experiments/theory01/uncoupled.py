"""The uncoupled predictions of the 18 test conditions, read off the stored curves at b(M) without intermediate rounding. python uncoupled.py"""
from pathlib import Path

import numpy as np

from column_bits import bits

HERE, C = Path(__file__).parent, {}
for l in open(HERE / "used_bits_curves.txt"):
    q = l.split()
    C.setdefault(tuple(q[:3]), []).append([float(v) for v in q[3:6]])
b = {M: bits(M)[0] for M in (16, 93, 256)}
for d in ("mnist", "fashion"):
    for h, s in (("own", "0"), ("pca", "0"), ("pca_rot", "1")):
        for M in b:
            c = np.array(sorted(C[d, h, s]))
            print(f"{d}:{h}:{s}:{M}:U:joint {np.interp(b[M], c[:, 0], c[:, 2]):.3f}")
