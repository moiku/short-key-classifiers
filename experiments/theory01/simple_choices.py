"""Do the simple formulas of section 26 still order the conditions when the number of candidates M varies? Section 38.
log D = score - (2 / 9) log M: log2 M bits spread over the 9 free class directions of a column.
python simple_choices.py"""
from itertools import combinations
from pathlib import Path

import numpy as np

from coords_baseline import NAMES

HERE = Path(__file__).parent
rd = lambda g: [l.split() for l in open(HERE / g)]
key = lambda q: (*q[:3], int(q[4]) if q[3] == "M" else 93)
base = {tuple(q[:3]): np.array(q[3:], float) for q in rd("coords_baseline_scores.txt")}
meas = {}
for g in ("coords_measured.txt", "choices_measured.txt", "choices24_measured.txt"):
    for q in rd(g):
        i = q.index("measured")
        meas[key(q)] = float(q[i + 2]), float(q[i + 4])
ours = {}
for l in open(HERE / "finite_choice_table.txt"):
    if l.startswith("M "):
        q = l.split()
        ours[(*q[2:5], int(q[1]))] = float(q[q.index("error") + 1]), float(l.split("with b(M) ")[1])
COORDS = [("own", "0"), ("pca", "0"), ("pca_rot", "1")]
ks = [(d, *c, M) for d in ("mnist", "fashion") for c in COORDS for M in (16, 24, 32, 93, 256)]
err, se = np.array([meas[k] for k in ks]).T
rk = lambda v: np.argsort(np.argsort(v))
G = [[i for i, k in enumerate(ks) if k[0] == d] for d in ("mnist", "fashion")]
pairs = [(i, j) for g in G for i, j in combinations(g, 2) if abs(err[i] - err[j]) > 3 * np.hypot(se[i], se[j])]
cal = [k for k in meas if k[3] == 93]  # the simple formulas may be fitted to all 18 measurements at M = 93
new = np.array([k[3] != 93 for k in ks])


def row(name, x, val=None):
    r = [np.corrcoef(rk(x[g]), rk(err[g]))[0, 1] for g in G]
    ok = sum((x[i] - x[j]) * (err[i] - err[j]) > 0 for i, j in pairs)
    t = f"{name:26s} {r[0]:5.2f} {r[1]:5.2f} | {ok:3d}/{len(pairs)}"
    if val is not None:
        z = (val / err)[new]
        t += f" | {((z > 0.8) & (z < 1.25)).sum():2d}/{len(z)}, ratio {z.min():.2f}-{z.max():.2f}, rms log ratio {np.sqrt((np.log(z) ** 2).mean()):.3f}"
    print(t)


print("score | rank corr MNIST, Fashion (15 conditions each) | pairs in the right order (error differs by > 3 se) | error value at M other than 93: within 0.8-1.25")
o = np.array([ours[k][0] for k in ks])
row("finite choice, no fit", o, o)
b = np.array([ours[k][1] for k in ks]) * err
row("b(M), no fit", b, b)
for i, n in enumerate(NAMES):
    for j, t in ((i, "native order"), (i + 6, "random orders")):
        x = np.array([base[k[:3]][j] - 2 / 9 * np.log(k[3]) for k in ks])
        p = np.polyfit([base[k[:3]][j] - 2 / 9 * np.log(93) for k in cal], [np.log(meas[k][0]) for k in cal], 1)
        row(f"{n}, {t}", x, np.exp(np.polyval(p, x)))
