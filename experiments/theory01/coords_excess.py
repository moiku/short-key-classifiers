"""Exploratory follow-up to coords_baseline.py: the simple formulas do not know the teacher's error, so judge them on the error added by the key,
and on the PCA family alone (same teacher). Pairs: within a data set, difference > 3 se."""
from itertools import combinations

import numpy as np

from coords_baseline import NAMES

rd = lambda g: {tuple(l.split()[:3]): l.split() for l in open(g)}
b, p, m = rd("coords_baseline_scores.txt"), rd("coords_predicted.txt"), rd("coords_measured.txt")
ks = sorted(m)
f = lambda d, i: np.array([float(d[k][i]) for k in ks])
err, se, tea = f(m, 7), f(m, 9), f(m, 4)
cols = {"our error prediction": f(p, 5) - tea, "our D/D0": f(p, 7)}
for i, x in enumerate(NAMES):
    cols[x + ", native"], cols[x + ", random"] = f(b, 3 + i), f(b, 9 + i)
rk = lambda v: np.argsort(np.argsort(v))
print("score | added error: rank corr MNIST, Fashion, pairs | PCA family only: rank corr MNIST, Fashion, pairs")
for c, x in cols.items():
    line = f"{c:22s}"
    for keep in (lambda k: True, lambda k: not k[1].startswith("own")):
        g = [[i for i, k in enumerate(ks) if k[0] == s and keep(k)] for s in ("mnist", "fashion")]
        y = err - tea
        pr = [(i, j) for q in g for i, j in combinations(q, 2) if abs(y[i] - y[j]) > 3 * np.hypot(se[i], se[j])]
        r = [np.corrcoef(rk(x[q]), rk(y[q]))[0, 1] for q in g]
        line += f" | {r[0]:5.2f} {r[1]:5.2f}  {sum((x[i] - x[j]) * (y[i] - y[j]) > 0 for i, j in pr)}/{len(pr)}"
    print(line)
