"""Keys whose columns are chosen one by one, blind to the other columns, on the tables of coords.py. Section 35.
python separate_keys.py DATASET COORDS SEED TABLES"""
import sys

import numpy as np

from coords import setting
from margin_keys import make
from pair_theory import Noise

name, how, seed, tables = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
X, y, V, v, P = setting(name, how, seed)
N = Noise(P.H, P.W0)
J, c, D0, n = (N.U * N.l) @ N.U.T, P.W0 @ N.B, N.D0, 57
Jb = J.reshape(n, 9, n, 9)[np.arange(n), :, np.arange(n), :]  # own block of every column
g = np.einsum("jab,jb->ja", Jb, c)
out = []
for t in range(tables):
    C = make("U", 93, 61_000 + t)[0].astype(float)
    T = C @ N.B
    q, l = 0.5 * np.einsum("ia,jab,ib->ji", T, Jb, T), g @ T.T
    sizes = np.sqrt((c**2).mean() / (T**2).mean()) * np.geomspace(0.05, 5, 400)
    a = min(sizes, key=lambda a: (a * a * q - a * l).min(1).sum())  # one candidate size for all columns, as for real keys
    x = (a * a * q - a * l).argmin(1)
    e = (a * T[x] - c).ravel()
    out.append((100 * ((V.astype(float) @ C[x]).argmax(1) != v).mean(), 0.5 * e @ J @ e / D0))
o = np.array(out)
print(f"{name} {how} {seed} separate error {o[:, 0].mean():.2f} se {o[:, 0].std(ddof=1) / len(o) ** 0.5:.2f} D/D0 {o[:, 1].mean():.3f}")
