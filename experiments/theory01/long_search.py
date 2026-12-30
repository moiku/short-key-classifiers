"""Is the gap between theory and keys for the original features caused by the search? Section 32.
python long_search.py search DATASET M TABLE SWEEPS   (12 anneals, as in coords.py; prints D/D0 and validation error)
python long_search.py theory DATASET M TABLE          (finite_choice.py on the very same table)
python long_search.py judge FILE"""
import sys

import numpy as np


def search(name, M, t, sweeps):
    import ctypes

    import margin_keys as mk
    from coords import setting

    X, y, V, v, P = setting(name, "own", 0)
    f, C, W0 = mk.engine(), mk.make("U", M, 61_000 + t), np.ascontiguousarray(P.W0, np.float32)
    zero, D0 = np.zeros((10, 10), np.float32), 0.5 * P.W0.ravel() @ P.H.astype(float) @ P.W0.ravel()
    mu, out = np.zeros((57, 10), np.float32), []
    for s in range(6):
        for T in ((3e-3, 2e-4), (9e-3, 6e-4)):  # the two schedules of coords.py
            x = np.random.default_rng([100 + t, s]).integers(0, M, 57).astype(np.int32)
            a = ctypes.c_double(float(np.sqrt((P.W0**2).mean())))
            f(57, M, C, P.G, P.S, W0, mu, zero, np.full(10, 0.1, np.float32), 0.0, sweeps, T[0] * (1, 10 / 3)[s % 2], T[1], 4e-3, 1000 * (100 + t) + s, x, a)
            W = mk.weights(C, x).astype(float)
            out.append((P.quad(W) / D0, 100 * ((V @ W).argmax(1) != v).mean()))
    out.sort()
    print("search", name, M, t, sweeps, f"{out[0][0]:.5f} {out[0][1]:.3f} median {np.median([o[0] for o in out]):.5f} second {out[1][0]:.5f}", flush=True)


def theory(name, M, t):
    from coords import setting
    from finite_choice import ground
    from margin_keys import make
    from pair_theory import Noise

    P = setting(name, "own", 0)[4]
    N = Noise(P.H, P.W0)
    J = (N.U * N.l) @ N.U.T
    r = ground((J + J.T) / 2, P.W0 @ N.B, make("U", M, 61_000 + t)[0].astype(float) @ N.B, N.D0)
    print("theory", name, M, t, 0, f"{r[0]:.5f} extrapolated {r[2]:.4f}", flush=True)


def judge(f):
    R = {}
    for l in open(f):
        q = l.split()
        R.setdefault((q[1], int(q[2])), {}).setdefault((q[0], int(q[4])), {})[int(q[3])] = [float(q[5])] + ([float(q[6]), float(q[10])] if q[0] == "search" else [float(q[7])])
    for k in sorted(R):
        g = R[k]
        ts = sorted(set.intersection(*(set(v) for v in g.values())))
        A = {j: np.array([v[t] for t in ts]) for j, v in sorted(g.items())}
        th, base = A.get(("theory", 0)), A[("search", 5000)]
        print(k[0], "M", k[1], "tables", len(ts), "| theory D/D0 %.4f (largest extrapolated part %.3f)" % (th[:, 0].mean(), th[:, 1].max()))
        for (kind, sw), a in A.items():
            if kind == "search":
                d = base[:, 0] - a[:, 0]
                print(f"   sweeps {sw:6d}  D/D0 {a[:, 0].mean():.4f}  drop {d.mean():.4f} +- {d.std(ddof=1) / np.sqrt(len(d)):.4f}  theory/search {th[:, 0].mean() / a[:, 0].mean():.2f}  share of the gap closed {d.mean() / (base[:, 0].mean() - th[:, 0].mean()):.2f}  error {a[:, 1].mean():.2f} (change {(a[:, 1] - base[:, 1]).mean():+.2f} +- {(a[:, 1] - base[:, 1]).std(ddof=1) / np.sqrt(len(d)):.2f})  best to second {(a[:, 2] - a[:, 0]).mean():.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        judge(sys.argv[2])
    else:
        dict(search=search, theory=theory)[sys.argv[1]](sys.argv[2], *map(int, sys.argv[3:]))
