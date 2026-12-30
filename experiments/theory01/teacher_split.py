"""Follow-up to section 40, after the test run: the prediction counts errors on 10,000 fit images, so its part above the teacher
should use the teacher's error on the same images. No test image is read; test values come from final_scores.txt. python teacher_split.py"""
import numpy as np

from coords import setting
from pair_theory import NX

T, M, P = {}, {}, {}
for l in open("final_scores.txt"):
    q = l.split()
    if q[1] in ("qmnist50k", "test") and q[2] == "teacher" and q[0] not in T:
        T[q[0]], M[q[0]] = float(q[3]), float(q[5])
for l in open("final_predictions.txt"):
    P[l.split()[0]] = float(l.split()[1])
R = []
for d in ("mnist", "fashion"):
    for h, s in (("own", 0), ("pca", 0), ("pca_rot", 1)):
        X, y, V, v, p = setting(d, h, s)
        pick = np.random.default_rng(1).choice(len(X), NX, replace=False)  # the images of the curves in used_bits.py
        e = lambda A, b: 100 * ((A.astype(float) @ p.W0).argmax(1) != b).mean()
        t, a, w = e(X[pick], y[pick]), e(X, y), e(V, v)
        for m in (16, 93, 256):
            j = f"{d}:{h}:{s}:{m}:U:joint"
            old, new = (P[j] - T[j]) / (M[j] - T[j]), (P[j] - t) / (M[j] - T[j])
            R.append((old, new, P[j] + T[j] - t, M[j]))
            print(f"{j} teacher: curve images {t:.2f} fit {a:.2f} validation {w:.2f} test {T[j]:.2f} | excess ratio, test teacher {old:.2f} same-image teacher {new:.2f} | shifted prediction {P[j] + T[j] - t:.1f} measured {M[j]:.1f} ratio {(P[j] + T[j] - t) / M[j]:.2f}")
for h, s in (("own", 0), ("pca", 0), ("pca_rot", 1)):  # KMNIST, for the validation points of the figure
    X, y, _, _, p = setting("kmnist", h, s)
    pick = np.random.default_rng(1).choice(len(X), NX, replace=False)
    print(f"kmnist:{h}:{s} teacher: curve images {100 * ((X[pick].astype(float) @ p.W0).argmax(1) != y[pick]).mean():.2f}")
R = np.array(R)
for n, x in (("test teacher", R[:, 0]), ("same-image teacher", R[:, 1]), ("shifted prediction / measured", R[:, 2] / R[:, 3])):
    print(f"{n}: {x.min():.2f}-{x.max():.2f}, within 0.8-1.25 {((x >= 0.8) & (x <= 1.25)).sum()}/18, below 1 {(x < 1).sum()}")
