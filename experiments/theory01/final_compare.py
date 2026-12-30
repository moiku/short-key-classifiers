"""Side values promised or useful for reading the test result; no new measurement. python final_compare.py"""
import re

import numpy as np

old = {}
for l in open("finite_choice_table.txt"):
    m = re.match(r"M\s+(\d+) (\S+) (\S+) (\d) .*\| measured .* error (\S+) \| .*with b\(M\) (\S+)", l)
    if m:
        old[f"{m[2]}:{m[3]}:{m[4]}:{m[1]}:U:joint"] = float(m[5]) * float(m[6])
T, R = {}, []
for l in open("final_scores.txt"):
    q = l.split()
    if q[1] in ("qmnist50k", "test") and q[2] == "teacher":
        T.setdefault(q[0], float(q[3]))
    if q[0] == "T1" and q[2] == "predicted":
        p, m, t = float(q[3]), float(q[5]), T[q[1]]
        R.append((p / m, old[q[1]] / m, (p - t) / (m - t)))
        print(q[1], f"ratio {p / m:.2f} | b(M) {old[q[1]] / m:.2f} | error above the teacher {(p - t) / (m - t):.2f}")
R = np.array(R)
for i, n in enumerate(("section 31", "b(M)", "above the teacher")):
    print(f"{n}: {R[:, i].min():.2f}-{R[:, i].max():.2f}, within 0.8-1.25 {((R[:, i] >= 0.8) & (R[:, i] <= 1.25)).sum()}/18, below 1: {(R[:, i] < 1).sum()}, rms log ratio {np.sqrt((np.log(R[:, i]) ** 2).mean()):.3f}")
