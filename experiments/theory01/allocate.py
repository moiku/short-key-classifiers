"""Unequal numbers of candidates per column, same total number of bits (section 42 of the theory note).
Column j picks one of 2^m_j candidates (the first 2^m_j of a shared table), sum m_j = 372 <= 57 log2 93 = 372.73.
The m_j come from the theory alone (training images; no key, no test image): move bits to the columns where they are worth most.
python allocate.py bits | choose DATASET COORDS SEED | coupled DATASET COORDS SEED m|shuffled TABLES | measure (same arguments)"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TOTAL, MAX = 372, 10


def table():
    return np.array(json.load(open(HERE / "allocate_bits.json")))


def choose(name, how, seed):
    from column_exact import Exact
    from coords import setting
    from pair_theory import NX, Noise, count_errors

    X, y, _, _, P = setting(name, how, seed)
    N = Noise(P.H, P.W0)
    C = Exact((N.U * N.l) @ N.U.T, P.W0 @ N.B)
    b, t0 = table(), time.time()
    r = C.best(4.5506)
    equal, t2, warm = r["E"], r["t2"], (r["order"], r["lam"])
    by_col = lambda r: r["T"][np.argsort(r["order"])]
    m = np.full(57, 6)
    m[np.argsort(-by_col(r))[: TOTAL - 342]] += 1
    cur = C.solve(b[m], t2, warm)
    for _ in range(3):  # alternate: exchanges at fixed candidate size, then the size
        s = 16
        while s:
            T = by_col(cur)
            up = np.where(m < MAX, T * (b[np.minimum(m + 1, MAX)] - b[m]), -1)
            down = np.where(m > 1, T * (b[m] - b[np.maximum(m - 1, 0)]), np.inf)
            u, d = np.argsort(-up)[:s], np.argsort(down)[:s]
            ok = (up[u] > down[d]) & ~np.isin(u, d) & ~np.isin(d, u)
            new = m.copy()
            new[u[ok]] += 1
            new[d[ok]] -= 1
            q = C.solve(b[new], cur["t2"], (cur["order"], cur["lam"])) if ok.any() else None
            if q and q["E"] < cur["E"] * (1 - 1e-5):
                m, cur = new, q
            else:
                s //= 2
        E = cur["E"]
        for lt in (0.4, -0.4, 0.2, -0.2, 0.1, -0.1):
            q = C.solve(b[m], cur["t2"] * np.exp(lt), (cur["order"], cur["lam"]))
            cur = q if q["E"] < cur["E"] else cur
        if cur["E"] > E * (1 - 1e-4):
            break
    rng = np.random.default_rng(1)
    pick = rng.choice(len(X), NX, replace=False)

    def error(r):
        return 100 * count_errors(X[pick].astype(float), y[pick], [(r["m"] + r["B"] @ rng.standard_normal(513)).reshape(57, 9) @ N.B.T for _ in range(100)])[1]

    perm = np.random.default_rng([5, seed]).permutation(57)
    out = dict(name=name, how=how, seed=seed, m=m.tolist(), equal_D=equal / N.D0, D=cur["E"] / N.D0, equal_error=error(r), error=error(cur))
    q = C.best(b[m[perm]])
    out |= dict(shuffled=m[perm].tolist(), shuffled_D=q["E"] / N.D0, shuffled_error=error(q))
    assert m.sum() == TOTAL
    json.dump(out, open(HERE / f"allocate_{name}_{how}_{seed}.json", "w"))
    print(f"{name} {how} {seed}: equal D/D0 {out['equal_D']:.4f} error {out['equal_error']:.1f} | chosen {out['D']:.4f} {out['error']:.1f} | shuffled {out['shuffled_D']:.4f} {out['shuffled_error']:.1f} | over {cur['over']:.2f} mean b {b[m].mean():.2f} | columns with m=1..{MAX}: {np.bincount(m, minlength=MAX + 1)[1:].tolist()} | {time.time() - t0:.0f}s", flush=True)


def tables(m, t):
    """The first 2^m_j rows of a shared table for column j, repeated to a common length so that the search code runs unchanged."""
    from margin_keys import make

    C = make("U", 2 ** int(m.max()), t)
    return np.ascontiguousarray(np.stack([C[j][np.arange(C.shape[1]) % 2 ** m[j]] for j in range(57)]))


def coupled(name, how, seed, which, count):
    from column_exact import Exact
    from coords import setting
    from finite_choice import ground
    from pair_theory import NX, Noise, count_errors

    X, y, _, _, P = setting(name, how, seed)
    N, b = Noise(P.H, P.W0), table()
    m = np.array(json.load(open(HERE / f"allocate_{name}_{how}_{seed}.json"))[which])
    J, c = (N.U * N.l) @ N.U.T, P.W0 @ N.B
    J = (J + J.T) / 2
    cop = float(((m.max() - m) * np.log(2)).sum())
    R = np.array([ground(J, c, tables(m, 91_000 + t).astype(float) @ N.B, N.D0, copies=cop) for t in range(count)])  # never searched
    C, rng = Exact(J, c), np.random.default_rng(1)
    pick, curve = rng.choice(len(X), NX, replace=False), []
    for f in (0.75, 1.0, 1.3):  # D -> error, for this allocation, by scaling its bits
        r = C.best(f * b[m])
        W = [(r["m"] + r["B"] @ rng.standard_normal(513)).reshape(57, 9) @ N.B.T for _ in range(100)]
        curve.append((-np.log(r["E"] / N.D0), 100 * count_errors(X[pick].astype(float), y[pick], W)[1]))
    D = R[:, 0].mean()
    e = np.exp(np.interp(-np.log(D), [a for a, _ in curve], [np.log(v) for _, v in curve]))
    print(f"{name} {how} {seed} {which}: coupled D/D0 {D:.4f} sd {R[:, 0].std(ddof=1):.4f} error {e:.2f} | extrapolated part {R[:, 2].max():.4f} | curve " + " ".join(f"{np.exp(-a):.3f}:{v:.1f}" for a, v in curve), flush=True)


def measure(name, how, seed, which, count):
    from concurrent.futures import ThreadPoolExecutor

    import margin_keys as mk
    from coords import setting
    from margin_keys import Lab

    m = np.array(json.load(open(HERE / f"allocate_{name}_{how}_{seed}.json"))[which])
    X, y, V, v, P = setting(name, how, seed)
    lab = Lab.__new__(Lab)
    lab.f, lab.name, lab.P, lab.X, lab.y, lab.V, lab.v = mk.engine(), name, P, X, y, V, v
    lab.mu = np.stack([X[y == c].astype(float).mean(0) for c in range(10)], 1)
    lab.it, lab.pr = np.zeros((10, 10), np.float32), np.full(10, 0.1, np.float32)
    mk.STARTS = 6
    D0 = 0.5 * P.W0.ravel() @ P.H.astype(float) @ P.W0.ravel()

    def one(t):  # the search of coords.py
        C, best = tables(m, 61_000 + t), None
        for T in ((3e-3, 2e-4), (9e-3, 6e-4)):
            L = Lab.__new__(Lab)
            L.__dict__.update(lab.__dict__, T=T)
            k = L.key(C, 0.0, 100 + t)
            best = k if best is None or k[0] < best[0] else best
        return lab.measure(C, best[1])

    with ThreadPoolExecutor(2) as ex:
        q = np.array(list(ex.map(one, range(count))))
    print(f"{name} {how} {seed} {which}: measured error {q[:, 0].mean():.2f} se {q[:, 0].std(ddof=1) / np.sqrt(count):.2f} D/D0 {q[:, 3].mean() / D0:.4f} tables {count}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "bits":
        from concurrent.futures import ProcessPoolExecutor

        from column_bits import bits

        with ProcessPoolExecutor(4) as ex:
            json.dump([0.0, *(float(v[0]) for v in ex.map(bits, [2**m for m in range(1, MAX + 1)]))], open(HERE / "allocate_bits.json", "w"))
    elif sys.argv[1] in ("coupled", "measure"):
        globals()[sys.argv[1]](sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]))
    else:
        choose(sys.argv[2], sys.argv[3], int(sys.argv[4]))
