"""Can the per-column limit predict which coordinates suit a key? Section 25 of the theory note.
python coords.py predict DATASET COORDS SEED | measure DATASET COORDS SEED TABLES      (optional last arguments: number of candidates M, default 93; for measure also the kind of table, default U)
COORDS: own, own_unit, pca, pca_unit (columns scaled to unit variance), pca_rot, unit_rot (random rotation by SEED of pca / pca_unit); any of them + _tuned"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import margin_keys as mk
from margin_keys import Lab, Problem, data, make


def features(name, how, seed):
    if how.startswith("own"):
        X, y, V, v = data.load(name)
    else:
        d = data.RAW[name]
        img = data._read(d / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784) / 255.0
        y0 = data._read(d / "train-labels-idx1-ubyte.gz", 8)
        fit, val = data.split_indices(y0)
        m = img[fit].mean(0)
        F = (img - m) @ np.linalg.eigh(np.cov((img[fit] - m).T))[1][:, ::-1][:, :57]
        F /= np.linalg.norm(F, axis=1, keepdims=True)
        X, y, V, v = F[fit], y0[fit], F[val], y0[val]
    X, V = X.astype(np.float64), V.astype(np.float64)
    if "unit" in how:
        s = X.std(0)
        s = np.where(s > 1e-9, s, 1)
        X, V = X / s, V / s
    if "rot" in how:
        R = np.linalg.qr(np.random.default_rng([77, seed]).standard_normal((57, 57)))[0]
        X, V = X @ R, V @ R
    r = np.sqrt((X**2).sum(1).mean())
    return (X / r).astype(np.float32), y.astype(np.int64), (V / r).astype(np.float32), v


def setting(name, how, seed):
    """Features and Problem. _tuned: each column is multiplied by the candidate size the theory asks for (split_effects.py, no key
    involved). The teacher is carried over, not trained again: its small ridge penalty depends on the column sizes."""
    if not how.endswith("_tuned"):
        X, y, V, v = features(name, how, seed)
        return X, y, V, v, Problem(X, y)
    X, y, V, v = features(name, how[:-6], seed)
    P = Problem(X, y)
    g = np.load(data.CACHE / f"sizes_{name}_{how[:-6]}_{seed}.npy")
    g = g / np.sqrt(((X.astype(float) * g) ** 2).sum(1).mean())
    f32, k = lambda m: np.ascontiguousarray(m, np.float32), g.repeat(10)
    P.X, P.W0, P.R = f32(X * g), P.W0 / g[:, None], f32(P.R * k[:, None])
    P.H, P.G, P.S = (f32(m * k * k[:, None]) for m in (P.H, P.G, P.S))
    return P.X, y, f32(V * g), v, P


if __name__ == "__main__":
    mode, name, how, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    rest = sys.argv[5:] if mode == "predict" else sys.argv[6:]
    M = int(rest[0]) if rest else 93
    kind = rest[1] if mode == "measure" and len(rest) > 1 else "U"
    tag = (f"{seed}" if M == 93 else f"{seed} M {M}") + ("" if kind == "U" else f" table {kind}")
    X, y, V, v, P = setting(name, how, seed)
    if mode == "predict":
        from column_bits import bits
        from column_exact import Exact
        from pair_theory import NX, Noise, count_errors

        N = Noise(P.H, P.W0)
        C = Exact((N.U * N.l) @ N.U.T, P.W0 @ N.B)
        r = C.best(bits(M)[0])
        rng = np.random.default_rng(1)
        pick = rng.choice(len(X), NX, replace=False)
        Ws = [(r["m"] + r["B"] @ rng.standard_normal(len(r["m"]))).reshape(57, 9) @ N.B.T for _ in range(100)]
        e = 100 * count_errors(X[pick].astype(float), y[pick], Ws)[1]
        Z = np.corrcoef(X[:, X.std(0) > 1e-9].T)
        c = np.sqrt((Z[~np.eye(len(Z), dtype=bool)] ** 2).mean())
        print(f"{name} {how} {tag} predicted error {e:.2f} D/D0 {r['E'] / N.D0:.3f} over {r['over']:.2f} rms correlation of columns {c:.2f}")
    else:
        lab = Lab.__new__(Lab)
        lab.f, lab.name, lab.P, lab.X, lab.y, lab.V, lab.v = mk.engine(), name, P, X, y, V, v
        lab.mu = np.stack([X[y == c].astype(float).mean(0) for c in range(10)], 1)
        lab.it, lab.pr = np.zeros((10, 10), np.float32), np.full(10, 0.1, np.float32)
        mk.STARTS = 6
        D0 = 0.5 * P.W0.ravel() @ P.H.astype(float) @ P.W0.ravel()

        def one(t):
            C, best = make(kind, M, 61_000 + t), None
            for T in ((3e-3, 2e-4), (9e-3, 6e-4)):
                L = Lab.__new__(Lab)
                L.__dict__.update(lab.__dict__, T=T)
                k = L.key(C, 0.0, 100 + t)
                best = k if best is None or k[0] < best[0] else best
            return [lab.measure(C, x) for x in (best[1], P.refine(C, best[1], best[2], 6, 300, t)[1])]

        with ThreadPoolExecutor(2) as ex:
            q = np.array(list(ex.map(one, range(int(sys.argv[5])))))
        se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
        print(f"{name} {how} {tag} teacher {100 * ((V.astype(float) @ P.W0).argmax(1) != v).mean():.2f} measured error {q[:, 0, 0].mean():.2f} se {se(q[:, 0, 0]):.2f} D/D0 {q[:, 0, 3].mean() / D0:.3f} cross-entropy {q[:, 1, 0].mean():.2f} se {se(q[:, 1, 0]):.2f}")
