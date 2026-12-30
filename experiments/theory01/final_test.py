"""The single test run (plan: docs/構成_01, section 6). Three stages; only the last one reads any test file.
python final_test.py keys JOB        choose the keys of one job from the training images (JOB: see jobs())
python final_test.py collect         put all keys and teachers in final_keys.npz (committed and tagged before the test)
python final_test.py rehearse        the whole scoring path on the validation images
python final_test.py score           opens the test files, once; refuses to run when final_scores.txt exists"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import margin_keys as mk
from coords import setting
from margin_keys import Lab, data, make

HERE, TABLES, FIRST = Path(__file__).parent, 24, 71_000
KEYS, SCORES, TMP = HERE / "final_keys.npz", HERE / "final_scores.txt", data.ROOT / "data/final"
C3 = [("own", 0), ("pca", 0), ("pca_rot", 1)]


def jobs():
    J = [f"{d}:{h}:{s}:{M}:U:joint" for d in ("mnist", "fashion", "kmnist") for h, s in C3 for M in (16, 93, 256)]
    J += [f"{d}:{h}:0:93:U:{w}" for d in ("mnist", "fashion") for h, w in (("own", "separate"), ("pca", "separate"), ("pca_unit", "joint"), ("pca_unit_tuned", "joint"))]
    return J + [f"{d}:own:0:93:P:joint" for d in ("mnist", "fashion")] + [f"{d}:own:0:93:ascii:text" for d in ("mnist", "fashion")]


def table(kind, M, t):
    if kind == "ascii":
        import tables

        return tables.power(57)  # the 93 printable characters
    return make(kind, M, FIRST + t)


def choose(job):
    name, how, seed, M, kind, way = job.split(":")
    X, y, _, _, P = setting(name, how, int(seed))
    if way == "separate":
        from pair_theory import Noise

        N = Noise(P.H, P.W0)
        J, c, n = (N.U * N.l) @ N.U.T, P.W0 @ N.B, 57
        Jb = J.reshape(n, 9, n, 9)[np.arange(n), :, np.arange(n), :]
        g = np.einsum("jab,jb->ja", Jb, c)

        def one(t):  # separate_keys.py
            T = table(kind, int(M), t)[0].astype(float) @ N.B
            q, l = 0.5 * np.einsum("ia,jab,ib->ji", T, Jb, T), g @ T.T
            a = min(np.sqrt((c**2).mean() / (T**2).mean()) * np.geomspace(0.05, 5, 400), key=lambda a: (a * a * q - a * l).min(1).sum())
            return (a * a * q - a * l).argmin(1)
    else:
        lab = Lab.__new__(Lab)
        lab.f, lab.name, lab.P = mk.engine(), name, P
        lab.mu = np.stack([X[y == c].astype(float).mean(0) for c in range(10)], 1)
        lab.it, lab.pr = np.zeros((10, 10), np.float32), np.full(10, 0.1, np.float32)
        mk.STARTS = 6

        def search(C, s):  # coords.py
            best = None
            for T in ((3e-3, 2e-4), (9e-3, 6e-4)):
                L = Lab.__new__(Lab)
                L.__dict__.update(lab.__dict__, T=T)
                k = L.key(C, 0.0, 100 + s)
                best = k if best is None or k[0] < best[0] else best
            return best

        def one(t):
            C = table(kind, int(M), t)
            k = search(C, t)
            return P.refine(C, k[1], k[2], 6, 300, t) if way == "text" else k[1]

    n = 8 if way == "text" else TABLES
    with ThreadPoolExecutor(2) as ex:
        r = list(ex.map(one, range(n)))
    x = np.array([min(r, key=lambda q: q[0])[1]] if way == "text" else r)  # text: one key, lowest cross-entropy on the training images
    TMP.mkdir(parents=True, exist_ok=True)
    np.savez(TMP / (job.replace(":", "_") + ".npz"), x=x.astype(np.int16), W0=P.W0.astype(np.float32))
    print(job, x.shape, "".join(chr(c) for c in __import__("tables").PRINTABLE[x[0]]) if way == "text" else "", flush=True)


def transform(name, how, seed):
    """The map from raw images to features, fixed by the training images. Checked against the validation features of setting()."""
    d = data.RAW[name]
    img = data._read(d / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    fit, val = data.split_indices(data._read(d / "train-labels-idx1-ubyte.gz", 8))
    unit = lambda F: F / np.linalg.norm(F, axis=1, keepdims=True)
    base = how.removesuffix("_tuned")
    if base == "own":
        f = lambda I: unit(data.cranmer57(I.reshape(-1, 28, 28)))
    else:
        A = img[fit] / 255.0
        m = (img / 255.0)[fit].mean(0)
        B = np.linalg.eigh(np.cov((A - m).T))[1][:, ::-1][:, :57]
        s = unit((A - m) @ B).std(0) if "unit" in base else np.ones(57)
        R = np.linalg.qr(np.random.default_rng([77, seed]).standard_normal((57, 57)))[0] if "rot" in base else np.eye(57)
        g = np.load(data.CACHE / f"sizes_{name}_{base}_{seed}.npy") if how != base else np.ones(57)
        f = lambda I: unit((I / 255.0 - m) @ B) / s @ R * g
    V = setting(name, how, seed)[2].astype(float)
    F = f(img[val])
    F *= np.linalg.norm(V) / np.linalg.norm(F)
    assert np.abs(F - V).max() < 1e-4 * np.abs(V).max(), (name, how, np.abs(F - V).max())
    return f


def sets(stage):
    """Test images by data set: list of (label, images, labels, main?)."""
    out = {}
    for n in ("mnist", "fashion", "kmnist"):
        d = data.RAW[n]
        if stage == "rehearse":
            I, y = data._read(d / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784), data._read(d / "train-labels-idx1-ubyte.gz", 8)
            v = data.split_indices(y)[1]
            out[n] = [("validation", I[v], y[v])]
        else:
            out[n] = [("test", data._read(d / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784), data._read(d / "t10k-labels-idx1-ubyte.gz", 8))]
    if stage == "score":
        q = data.ROOT / "data/raw/qmnist"
        import gzip

        I = data._read(q / "qmnist-test-images-idx3-ubyte.gz", 16).reshape(-1, 784)
        y = np.frombuffer(gzip.open(q / "qmnist-test-labels-idx2-int.gz").read()[12:], ">i4").reshape(-1, 8)[:, 0]
        assert len(I) == len(y) == 60_000
        out["mnist"].insert(0, ("qmnist50k", I[10_000:], y[10_000:]))
    for n in out:
        for l, I, y in out[n]:
            assert I.shape[1] == 784 and len(I) == len(y) in (10_000, 50_000) and set(np.unique(y)) == set(range(10)), (n, l)
    return out


def score(stage):
    if stage == "score" and SCORES.exists():
        sys.exit("already measured")
    Z = np.load(KEYS)
    conds = sorted({tuple(j.split(":")[:3]) for j in jobs()})
    with ThreadPoolExecutor(6) as ex:
        F = dict(zip(conds, ex.map(lambda c: transform(c[0], c[1], int(c[2])), conds)))  # every check runs before the test files are read
    D, E, lines = sets(stage), {}, []
    feat = {(c, l): F[c](I) for c in conds for l, I, _ in D[c[0]]}
    for j in jobs():
        name, how, seed, M, kind, way = j.split(":")
        x, W0 = Z[j + "|x"], Z[j + "|W0"].astype(float)
        for i, (l, _, y) in enumerate(D[name]):
            V = feat[((name, how, seed), l)]
            e = np.array([100 * ((V @ table(kind, int(M), t)[0][k].astype(float)).argmax(1) != y).mean() for t, k in enumerate(x)])
            se = e.std(ddof=1) / len(e) ** 0.5 if len(e) > 1 else np.nan
            t0 = 100 * ((V @ W0).argmax(1) != y).mean()
            E[j, i] = e.mean()
            lines.append(f"{j} {l} teacher {t0:.2f} error {e.mean():.3f} se {se:.3f} tables {len(e)}")
    lines += verdict(E)
    (SCORES if stage == "score" else TMP / "rehearsal.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def verdict(E):
    P = {l.split()[0]: float(l.split()[1]) for l in open(HERE / "final_predictions.txt")}
    rk, out = lambda v: np.argsort(np.argsort(v)), []
    T1 = [f"{d}:{h}:{s}:{M}:U:joint" for d in ("mnist", "fashion") for h, s in C3 for M in (16, 93, 256)]
    p, m = np.array([P[j] for j in T1]), np.array([E[j, 0] for j in T1])
    r, c = p / m, np.corrcoef(rk(p), rk(m))[0, 1]
    n = int(((r >= 0.8) & (r <= 1.25)).sum())
    out += [f"T1 {j} predicted {a:.2f} measured {b:.2f} ratio {a / b:.3f}" for j, a, b in zip(T1, p, m)]
    out.append(f"T1 within 0.8-1.25: {n}/18, rank corr {c:.3f} -> {'PASS' if n >= 16 and c >= 0.95 else 'FAIL'}")
    up = {(d, h): E[f"{d}:{h}:0:93:U:separate", 0] - E[f"{d}:{h}:0:93:U:joint", 0] for d in ("mnist", "fashion") for h in ("own", "pca")}
    out.append(f"T2 worse by {({' '.join(k): round(float(v), 2) for k, v in up.items()})} -> {'PASS' if all(v >= 22 if k[1] == 'own' else v < 10 for k, v in up.items()) else 'FAIL'}")
    dn = {d: E[f"{d}:pca_unit:0:93:U:joint", 0] - E[f"{d}:pca_unit_tuned:0:93:U:joint", 0] for d in ("mnist", "fashion")}
    out.append(f"T3 better by {({k: round(float(v), 2) for k, v in dn.items()})} -> {'PASS' if min(dn.values()) >= 6 else 'FAIL'}")
    t4 = {d: P[f"{d}:own:0:93:P:joint"] / E[f"{d}:own:0:93:P:joint", 0] for d in ("mnist", "fashion")}
    out.append(f"T4 ratio {({k: round(float(v), 3) for k, v in t4.items()})} -> {'PASS' if all(0.8 <= v <= 1.25 for v in t4.values()) else 'FAIL'}")
    out += [f"reference {j} predicted {P[j]:.2f} measured {E[j, 0]:.2f} ratio {P[j] / E[j, 0]:.3f}" for j in jobs() if j.startswith("kmnist")]
    return out


if __name__ == "__main__":
    if sys.argv[1] == "jobs":
        print("\n".join(jobs()))
    elif sys.argv[1] == "keys":
        choose(sys.argv[2])
    elif sys.argv[1] == "collect":
        np.savez_compressed(KEYS, **{f"{j}|{k}": np.load(TMP / (j.replace(":", "_") + ".npz"))[k] for j in jobs() for k in ("x", "W0")})
    elif sys.argv[1] in ("rehearse", "score"):
        score(sys.argv[1])
