"""Recompute the numbers quoted in the text of main.tex from the stored outputs (consistency audit). python paper/check_numbers.py"""
import json
import math
import re
from pathlib import Path

import numpy as np

R = Path(__file__).parents[1] / "experiments/theory01"
rd = lambda f: [l.rstrip("\n") for l in open(R / f)]
rank = lambda a: np.argsort(np.argsort(a))
sp = lambda a, b: np.corrcoef(rank(a), rank(b))[0, 1]

test, te = {}, {}
for l in rd("final_scores.txt"):
    q = l.split()
    if len(q) > 7 and q[2] == "teacher" and q[1] in ("qmnist50k", "test") and q[0] not in test:
        test[q[0]], te[q[0]] = float(q[5]), float(q[3])
usual = {l.split()[0]: float(l.split()[5]) for l in rd("final_scores.txt") if l.split()[1:3] == ["test", "teacher"]}
pred = {l.split()[0]: float(l.split()[1]) for l in rd("final_predictions.txt")}
C = [f"{d}:{h}:{s}:{M}:U:joint" for d in ("mnist", "fashion") for h, s in (("own", 0), ("pca", 0), ("pca_rot", 1)) for M in (16, 93, 256)]
r = np.array([pred[c] / test[c] for c in C])
print("5.3 coupled ratios", r.min().round(3), r.max().round(3), "below one", (r < 1).sum(), "inside", ((r >= .8) & (r <= 1.25)).sum(), "rank corr", round(sp([pred[c] for c in C], [test[c] for c in C]), 4))
unc = {l.split()[0]: float(l.split()[1]) / test[l.split()[0]] for l in rd("uncoupled.txt")}
u = np.array([unc[c] for c in C])
print("5.3 uncoupled", u.min().round(3), u.max().round(3), "inside", ((u >= .8) & (u <= 1.25)).sum(), "closer (|log|)", (abs(np.log(u)) < abs(np.log(r))).sum(), "closer (abs)", (abs(u - 1) < abs(r - 1)).sum())
ex, sh, first, gap = [], [], [], {"mnist": [], "fashion": []}
for l in rd("teacher_split.txt"):
    m = re.match(r"(\S+) teacher: curve images (\S+) fit (\S+) validation (\S+) test (\S+) \| excess ratio, test teacher (\S+) same-image teacher (\S+) \| shifted prediction \S+ measured \S+ ratio (\S+)", l)
    if m and m[1] in C:
        ex.append(float(m[7])); first.append(float(m[6])); sh.append(float(m[8])); gap[m[1].split(":")[0]].append(float(m[5]) - float(m[2]))
ex, first, sh = map(np.array, (ex, first, sh))
print("5.3 excess", ex.min(), ex.max(), ((ex >= .8) & (ex <= 1.25)).sum(), "| first version", first.min(), first.max(), ((first >= .8) & (first <= 1.25)).sum(), "| 7 shifted", sh.min(), sh.max(), "below one", (sh < 1).sum(), "| teacher gap", {k: (round(min(v), 2), round(max(v), 2)) for k, v in gap.items()})
g = lambda k: test[k]
for d in ("mnist", "fashion"):
    k = lambda h, e="joint", t="U": f"{d}:{h}:0:93:{t}:{e}"
    print("6", d, "57: joint", g(k("own")), "separate", g(k("own", "separate")), "| PCA rise", round(g(k("pca", "separate")) - g(k("pca")), 2), "| whitened", g(k("pca_unit")), "tuned", g(k("pca_unit_tuned")), "| overflow", g(k("own", t="P")), "ratio", round(pred[k("own", t="P")] / g(k("own", t="P")), 3))
print("5.3 strings", [l[:150] for l in rd("final_scores.txt") if "string" in l.lower()][:8])


def table(f):
    out = []
    for l in rd(f):
        m = re.match(r"M\s+(\d+) (\S+) (\S+) (\d) +D/D0 (\S+) bits (\S+) \(b\(M\) (\S+)\) error (\S+) \| measured D/D0 (\S+) error (\S+) \| ratio D (\S+) error (\S+), with b\(M\) (\S+)", l)
        if m:
            out.append((int(m[1]), m[2], m[3], int(m[4]), *map(float, m.groups()[4:])))
    return out


T = table("finite_choice_table.txt")
e = np.array([t[11] for t in T])
print("5.2 validation conditions", len(T), "coupled", e.min(), e.max(), "M=24:", sum(t[0] == 24 for t in T))
S = [t for t in T if t[0] != 93 and t[2] in ("own", "pca", "pca_rot")]
b = np.array([t[12] for t in S])
print("5.2 uncoupled", len(S), "inside", ((b >= .8) & (b <= 1.25)).sum(), b.min(), b.max(), "| coupled inside", sum(.8 <= t[11] <= 1.25 for t in S))
o = [(t[0], t[1], t[10]) for t in T if t[2] == "own"]
print("7 distortion ratio of the 57 features", len(o), sorted(o))
K = np.array([t[11] for t in table("kmnist_table.txt")]); print("5.2 KMNIST", len(K), K.min(), K.max())
U = [(float(m[1]), float(m[2]), float(m[3])) for m in (re.search(r"b\(M\) (\S+) used (\S+) .*cooperation (\S+)", l) for l in rd("used_bits_table.txt")) if m]
print("4.2 conditions with used bits above b(M)", sum(q[1] > q[0] for q in U), "of", len(U))


def meas(f):
    return {" ".join(l.split(" teacher")[0].split()): tuple(map(float, re.search(r"measured error (\S+) se (\S+)", l).groups())) for l in rd(f)}


c, t = meas("coords_measured.txt"), meas("tuned_measured.txt")
for d in ("mnist", "fashion"):
    rot = np.mean([c[f"{d} unit_rot {s}"][0] for s in (1, 2)])
    print("6.2", d, "whitened", c[f"{d} pca_unit 0"], "rotated (mean of 2)", round(rot, 2), "gain", round(c[f"{d} pca_unit 0"][0] - rot, 2), "gain with rotation 1", round(c[f"{d} pca_unit 0"][0] - c[f"{d} unit_rot 1"][0], 2), "| tuned", {k: v for k, v in t.items() if k.startswith(d)})
for d in ("mnist", "fashion"):
    for h in ("own", "pca"):
        j = json.load(open(R / f"allocate_{d}_{h}_0.json"))
        M = {l.split(":")[0].split()[-1]: float(l.split("measured error ")[1].split()[0]) for l in rd("allocate_measured.txt") if l.startswith(f"{d} {h} 0 ") and ":" in l}
        q = (j["equal_error"], j["error"], j["shuffled_error"])
        print("6.3", d, h, "predicted", [round(v, 2) for v in q], "measured", c[f"{d} {h} 0"], M, "ratios", round(q[1] / M["m"], 3), round(q[2] / M["shuffled"], 3), "gain", round(c[f"{d} {h} 0"][0] - M["m"], 2), "sum m", sum(j["m"]), "at 10:", j["m"].count(10), "same multiset", sorted(j["m"]) == sorted(j["shuffled"]))
for l in rd("chain_levels.txt"):
    if "total only D/D0" in l:
        print("6.3", l.split(" | levels")[0], "|", l.split("share in dependence ")[1][:4])
sd = {}
for l in rd("final_scores.txt"):
    q = l.split()
    if q[0] in C and q[1] in ("qmnist50k", "test") and q[2] == "teacher" and q[0] not in sd:
        sd[q[0]] = float(q[7]) * 24**0.5
print("5.3 sd between tables", {k: (round(min(v), 1), round(max(v), 1)) for k in ("mnist:own", "mnist:pca:", "fashion:own", "fashion:pca:") for v in [[x for c, x in sd.items() if c.startswith(k)]]})
print("5.3 mean relative deviation: coupled %.1f%% uncoupled %.1f%%" % (100 * abs(r - 1).mean(), 100 * abs(u - 1).mean()))
print("B bits for storing the allocation", round(57 * math.log2(10), 1))
A = {}
for l in rd("allocate_refine.txt"):
    q = l.split()
    A.setdefault((q[0], q[1]), []).append([float(q[i]) for i in (6, 8, 11, 13)])
for k, v in A.items():
    e = np.array(v); a, b = e[:, 0] - e[:, 2], e[:, 1] - e[:, 3]
    print("6.3", *k, "gain of bits %.2f, refined %.2f, overlap %.0f%%" % (a.mean(), b.mean(), 100 * (1 - b.mean() / a.mean())))
X = [(l.split()[0], l.split()[1], int(l.split()[2]), float(f.split()[1]), float(f.split()[3])) for l in rd("extrapolated_share.txt") for f in l.split(" | ")[:3] for f in [f[f.index("D/D0"):]]]
big = [x for x in X if x[4] / x[3] > 0.1]
print("4.3 extrapolated part: tables", len(X), "above 10%", {h: sum(x[1] == h for x in big) for h in ("own", "pca", "pca_rot")}, "largest share", max(X, key=lambda x: x[4] / x[3]), "rotated at most %.3f" % max(x[4] / x[3] for x in X if x[1] == "pca_rot"))
e = np.array(A["mnist", "pca"]), np.array(A["fashion", "pca"])
print("6.3 refining after moving bits", [(round((v[:, 2] - v[:, 3]).mean(), 2), round((v[:, 2] - v[:, 3]).std(ddof=1) / 24**0.5, 2)) for v in e])
