"""Do unequal bits still help after refining on the exact cross-entropy? Four keys on the same table: equal or chosen bits, smallest
distortion or refined (section 43 of the theory note). One table of 1024 uniform rows per repetition: equal bits use its first 93 rows
in every column, chosen bits the first 2^m_j rows of column j (m_j of allocate.py, unchanged). Validation images.
python allocate_refine.py run DATASET COORDS SEED FROM TO   -> one line per table      python allocate_refine.py judge FILE"""
import json
import sys
from pathlib import Path

import numpy as np

HERE, FIRST = Path(__file__).parent, 73_000


def run(name, how, seed, lo, hi):
    import margin_keys as mk
    from coords import setting
    from margin_keys import Lab, make

    m = np.array(json.load(open(HERE / f"allocate_{name}_{how}_{seed}.json"))["m"])
    X, y, V, v, P = setting(name, how, seed)
    lab = Lab.__new__(Lab)
    lab.f, lab.name, lab.P, lab.X, lab.y, lab.V, lab.v = mk.engine(), name, P, X, y, V, v
    lab.mu = np.stack([X[y == c].astype(float).mean(0) for c in range(10)], 1)
    lab.it, lab.pr = np.zeros((10, 10), np.float32), np.full(10, 0.1, np.float32)
    mk.STARTS = 6
    for t in range(lo, hi):
        B, e = make("U", 1024, FIRST + t), []
        for size in (np.full(57, 93), 2**m):  # the search of coords.py, then its refinement
            C, best = np.ascontiguousarray(np.stack([B[j][np.arange(size.max()) % size[j]] for j in range(57)])), None
            for T in ((3e-3, 2e-4), (9e-3, 6e-4)):
                L = Lab.__new__(Lab)
                L.__dict__.update(lab.__dict__, T=T)
                k = L.key(C, 0.0, 100 + t)
                best = k if best is None or k[0] < best[0] else best
            x = (best[1] % size).astype(np.int32)
            e += [lab.measure(C, z)[0] for z in (x, P.refine(C, x, best[2], 6, 300, t)[1])]
        print(name, how, seed, "table", t, "equal %.2f refined %.2f | chosen %.2f refined %.2f" % tuple(e), flush=True)


def judge(f):
    R = {}
    for l in open(f):
        q = l.split()
        R.setdefault(" ".join(q[:3]), {})[int(q[4])] = [float(q[i]) for i in (6, 8, 11, 13)]
    ok = {"A": [], "B": []}
    for c in sorted(R):
        E = np.array([R[c][t] for t in sorted(R[c])])
        n = len(E)
        s = lambda d: (d.mean(), d.std(ddof=1) / n**0.5)
        e0, e1, u0, u1 = E.T
        print(c, "tables", n, "| equal %.2f±%.2f refined %.2f±%.2f | chosen %.2f±%.2f refined %.2f±%.2f" % sum((s(d) for d in (e0, e1, u0, u1)), ()))
        D = {"gain of bits, smallest D": e0 - u0, "gain of bits, refined": e1 - u1, "gain of refining, equal": e0 - e1, "gain of refining, chosen": u0 - u1, "overlap": (e0 - u0) - (e1 - u1)}
        for k, d in D.items():
            print("   %-26s %6.2f ± %.2f" % (k, *s(d)))
        if " pca " in c:
            hit = lambda k: s(D[k])[0] > 2 * s(D[k])[1]
            ok["A"].append(hit("gain of bits, refined"))
            ok["B"].append(hit("gain of bits, refined") and hit("gain of refining, chosen"))
    for k, v in ok.items():
        print(f"criterion {k}: {v} -> {'PASS' if len(v) == 2 and all(v) else 'FAIL'}")


if __name__ == "__main__":
    judge(sys.argv[2]) if sys.argv[1] == "judge" else run(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:7]))
