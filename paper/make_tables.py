"""Tables of numbers for the paper, from the result files. python paper/make_tables.py"""
import re
from pathlib import Path

R, OUT = Path(__file__).parents[1] / "experiments/theory01", Path(__file__).parent
T = {}
for l in open(R / "final_scores.txt"):
    q = l.split()
    if q[1] in ("qmnist50k", "test") and q[2] == "teacher" and q[0] not in T:
        T[q[0]] = q[5], q[7], q[3]
P = {l.split()[0]: float(l.split()[1]) for l in open(R / "final_predictions.txt")}
G = {}  # teacher's error on the 10,000 training images of the conversion curve
for l in open(R / "teacher_split.txt"):
    m = re.match(r"(\S+?:\S+?:\d)\S* teacher: curve images (\S+)", l)
    if m:
        G[m[1]] = float(m[2])
B = {l.split()[0]: float(l.split()[1]) for l in open(R / "uncoupled.txt")}
L = []
for d, D in (("mnist", "MNIST"), ("fashion", "Fashion")):
    for h, s, H in (("own", 0, "57 features"), ("pca", 0, "PCA"), ("pca_rot", 1, "rotated PCA")):
        for M in (16, 93, 256):
            j = f"{d}:{h}:{s}:{M}:U:joint"
            m, se, t = map(float, T[j])
            c = f"{d}:{h}:{s}"
            a = rf"{D}, {H} ({t:.1f})" if M == 16 else ""
            L.append(rf"{a} & {M} & {m:.1f} $\pm$ {se:.2f} & {P[j]:.1f} & {P[j] / m:.2f} & {(P[j] - G[c]) / (m - t):.2f} & {B[j]:.1f} & {B[j] / m:.2f} \\")
        L.append(r"\addlinespace[2pt]")
(OUT / "table_test.tex").write_text("\n".join(L[:-1] + [r"\bottomrule"]) + "\n")
print("\n".join(L))

C = {(q[0], q[1], q[2]): q for q in map(str.split, open(R / "coords_measured.txt"))}
N = []
for h, s, n in (("own", "0", "57 features"), ("pca", "0", "PCA"), ("pca_rot", "1", "rotated PCA"), ("pca_unit", "0", "whitened PCA"), ("unit_rot", "1", "whitened PCA, rotated")):
    N.append(n + "".join(rf" & {float(q[q.index('D/D0') + 1]):.2f} & {float(q[q.index('error') + 1]):.1f} & {float(q[q.index('cross-entropy') + 1]):.1f}" for d in ("mnist", "fashion") for q in [C[d, h, s]]) + r" \\")
(OUT / "table_refine.tex").write_text("\n".join(N + [r"\bottomrule"]) + "\n")
print("\n".join(N))

# summary of both estimates over the 18 test conditions
import math

J = [f"{d}:{h}:{s}:{M}:U:joint" for d in ("mnist", "fashion") for h, s in (("own", 0), ("pca", 0), ("pca_rot", 1)) for M in (16, 93, 256)]
rank = lambda v: [sorted(v).index(x) for x in v]


def corr(a, b):
    a, b = rank(a), rank(b)
    c = lambda u, v: sum((x - sum(u) / len(u)) * (y - sum(v) / len(v)) for x, y in zip(u, v))
    return c(a, b) / math.sqrt(c(a, a) * c(b, b))


E = [float(T[j][0]) for j in J]
col = []
for q in ([P[j] for j in J], [B[j] for j in J]):
    x = [p / m for p, m in zip(q, E)]
    a = [abs(v - 1) for v in x]
    col.append((f"{sum(0.8 <= v <= 1.25 for v in x)} of 18", f"{100 * sum(a) / 18:.1f}\\%", f"{sum(abs(p - m) for p, m in zip(q, E)) / 18:.1f} points", f"{100 * max(a):.0f}\\%", f"{sum((p - m) for p, m in zip(q, E)) / 18:+.1f} points".replace("-", "$-$").replace("+", "$+$"), f"{corr(q, E):.3f}"))
near = sum(abs(P[j] - m) < abs(B[j] - m) for j, m in zip(J, E))
col = [c + (f"{k} of 18",) for c, k in zip(col, (near, 18 - near))]
rows = ("ratio in $[0.8,1.25]$", "mean absolute relative deviation", "mean absolute deviation", "largest absolute relative deviation", "mean signed deviation", "rank correlation", "closer to the measurement")
(OUT / "table_summary.tex").write_text("\n".join(rf"{n} & {a} & {b} \\" for n, a, b in zip(rows, *col)) + "\n\\bottomrule\n")
print(open(OUT / "table_summary.tex").read())

# unequal bits and refinement on the exact loss, paired by table
R4 = {}
for l in open(R / "allocate_refine.txt"):
    q = l.split()
    R4.setdefault((q[0], q[1]), []).append([float(q[i]) for i in (6, 8, 11, 13)])


def mean_se(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))


L = []
for d, h, n in (("mnist", "pca", "MNIST & PCA"), ("fashion", "pca", "Fashion-MNIST & PCA"), ("mnist", "own", "MNIST & 57 features"), ("fashion", "own", "Fashion-MNIST & 57 features")):
    e = list(zip(*R4[d, h]))
    assert len(e[0]) == 24
    cells = [mean_se(e[i]) for i in (0, 1, 2, 3)] + [mean_se([a - b for a, b in zip(e[i], e[j])]) for i, j in ((0, 2), (1, 3))]
    L.append(n + "".join(rf" & ${m:.1f}\pm{s:.1f}$" for m, s in cells) + r" \\")
(OUT / "table_both.tex").write_text("\n".join(L + [r"\bottomrule"]) + "\n")
print("\n".join(L))
