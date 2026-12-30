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
B = {}
for l in open(R / "finite_choice_table.txt"):  # same values as final_compare.py
    m = re.match(r"M\s+(\d+) (\S+) (\S+) (\d) .*\| measured .* error (\S+) \| .*with b\(M\) (\S+)", l)
    if m:
        B[f"{m[2]}:{m[3]}:{m[4]}:{m[1]}:U:joint"] = float(m[5]) * float(m[6])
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
