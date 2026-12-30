"""Teacher, quadratic model and the search shared by every table."""
import ctypes
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
RIDGE = 1e-5  # on L2-normalised features; chosen on the fit split (stage 0)


def _engine():
    src = HERE / "engine.cpp"
    lib = HERE / "work" / f"engine-{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}.so"
    if not lib.exists():
        lib.parent.mkdir(exist_ok=True)
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffast-math", "-march=native", "-shared", "-fPIC",
                        str(src), "-o", str(lib)], check=True)
    e = ctypes.CDLL(str(lib))
    f = np.ctypeslib.ndpointer(np.float32, flags="C")
    i = np.ctypeslib.ndpointer(np.int32, flags="C")
    I, F, U, P = ctypes.c_int, ctypes.c_float, ctypes.c_uint64, ctypes.POINTER
    e.anneal_quad.argtypes = [I, I, I, f, f, f, f, I, F, F, F, F, U, i, P(F)]
    e.refine.argtypes = [I, I, I, I, f, f, f, f, f, i, I, I, I, F, F, I, U, i, P(F), P(I)]
    e.anneal_quad.restype = e.refine.restype = ctypes.c_double
    return e


ENGINE = _engine()


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def cross_entropy(X, y, W):
    z = (X @ W).astype(float)
    z -= z.max(1, keepdims=True)
    return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]).mean())


def accuracy(X, y, W):
    return 100 * float(((X @ W).argmax(1) == y).mean())


class Problem:
    """Unconstrained teacher W0 (d,K) and curvature H (dK,dK) of the fit loss around it."""

    def __init__(self, X, y, K=10, ridge=RIDGE):
        self.X, self.y, self.K, self.d = np.ascontiguousarray(X, np.float32), np.ascontiguousarray(y, np.int32), K, X.shape[1]
        X, T = X.astype(np.float32), np.eye(K, dtype=np.float32)[y]
        # Whitening makes L-BFGS converge quickly; the penalty is expressed in original coordinates.
        S = (X.T.astype(float) @ X) / len(X)
        U = np.linalg.inv(np.linalg.cholesky(S + ridge * np.eye(self.d))).T
        A, R = (X @ U).astype(np.float32), ridge * U.T @ U

        def fg(v):
            v = v.reshape(-1, K)
            z = A @ v.astype(np.float32)
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            s = p.sum(1, keepdims=True)
            Rv = R @ v
            loss = float((np.log(s[:, 0]) - (T * z).sum(1)).mean()) + 0.5 * float((v * Rv).sum())
            return loss, (A.T @ (p / s - T) / len(A) + Rv).ravel().astype(float)

        r = minimize(fg, np.zeros(self.d * K), jac=True, method="L-BFGS-B", options={"maxiter": 400})
        W = U @ r.x.reshape(-1, K)
        self.W0 = W - W.mean(1, keepdims=True)
        p = softmax(X @ self.W0).astype(np.float32)
        # Curvature with an extra all-ones feature, so that a uniform class-score shift can be projected out.
        n, F = self.d + 1, np.c_[X, np.ones(len(X), np.float32)]
        Z = np.empty((n, K, n, K))
        for a in range(K):
            for b in range(a, K):
                B = (F * (p[:, a] * ((a == b) - p[:, b]))[:, None]).T @ F / len(X)
                Z[:, a, :, b] = B
                Z[:, b, :, a] = B
        Z, D = Z.reshape(n * K, -1), self.d * K
        R = Z[:D, D:] @ np.linalg.pinv(Z[D:, D:], rcond=1e-6)
        S = R @ Z[D:, :D]
        f32 = lambda m: np.ascontiguousarray(m, np.float32)
        self.H, self.G, self.S, self.R = f32(Z[:D, :D]), f32(Z[:D, :D] - S), f32(S), f32(R)

    def quad(self, W):
        """1/2 (aW-W0)'H(aW-W0) with the best a >= 0."""
        w, w0, H = W.ravel().astype(float), self.W0.ravel(), self.H.astype(float)
        Hw = H @ w
        b, q, c = w0 @ Hw, w @ Hw, w0 @ H @ w0
        return 0.5 * (c - max(b, 0) ** 2 / q) if q > 0 else 0.5 * c

    def anneal(self, C, sweeps, seed, T0=3e-3, T1=2e-4, beta0=4e-3, pairs=0.0):
        x = np.zeros(self.d, np.int32)
        a = ctypes.c_float(float(np.sqrt((self.W0**2).mean())))
        D = ENGINE.anneal_quad(self.d, C.shape[1], self.K, C, self.G, self.S, self.W0.astype(np.float32), sweeps, T0, T1, beta0, pairs, seed, x, a)
        return D, x, a.value

    def refine(self, C, x, a, rounds, steps, seed, batch=8192, T0=5e-3, T1=5e-4, maxblock=57):
        x, a, n = x.copy(), ctypes.c_float(a), ctypes.c_int()
        L = ENGINE.refine(self.d, C.shape[1], self.K, len(self.X), C, self.G, self.S, self.R, self.X, self.y,
                          rounds, steps, batch, T0, T1, maxblock, seed, x, a, n)
        return L, x, a.value


def weights(C, x):
    return C[np.arange(len(x)), x]


# Annealing schedules cycled over the starts. The soft-to-stiff ramp (beta0 << 1) wins at d=57; the hot,
# unramped ones are needed on small problems, where the ramp sends every start to the same solution.
SCHEDULES = [dict(T0=3e-3, beta0=4e-3), dict(T0=1e-2, beta0=4e-3), dict(T0=1e-2, beta0=0.1), dict(T0=5e-2, beta0=1.0)]


def anneal_many(prob, C, seed, starts, sweeps, ex):
    f = lambda i: prob.anneal(C, sweeps, seed * 100_003 + i, **SCHEDULES[i % len(SCHEDULES)])
    return sorted(ex.map(f, range(starts)), key=lambda t: t[0])


def evolve(prob, C, seed, pop=32, gens=30, sweeps=4000, parents=4, extra=6, first=5000, ex=None):
    """Minimise the quadratic error by recombination.

    Each child is annealed on a reduced table holding, per column, the choices of a few parents plus `extra`
    random candidates. Returns [(D, x, alpha)] sorted, all distinct, and the best D after every generation.
    """
    rng, d, M = np.random.default_rng([seed, 77]), prob.d, C.shape[1]
    key = lambda t: t[0]
    P = {tuple(t[1]): t for t in anneal_many(prob, C, seed, 2 * pop, first, ex)}
    P = sorted(P.values(), key=key)[:pop]
    trace = [P[0][0]]
    for g in range(gens):
        jobs = []
        for c in range(pop):
            who = rng.choice(len(P), min(parents, len(P)), replace=False)
            idx = np.concatenate([np.stack([P[i][1] for i in who], 1), rng.integers(0, M, (d, extra))], 1)
            jobs.append((idx, int(rng.integers(2**31)), float(rng.choice([5e-4, 1e-3, 3e-3]))))

        def child(job):
            idx, s, T0 = job
            sub = np.ascontiguousarray(C[np.arange(d)[:, None], idx])
            D, x, a = prob.anneal(sub, sweeps, s, T0=T0, T1=1e-4)
            return D, idx[np.arange(d), x].astype(np.int32), a

        for t in ex.map(child, jobs):
            P.append(t)
        P = sorted({tuple(t[1]): t for t in P}.values(), key=key)[:pop]
        trace.append(P[0][0])
    return P, trace


def solve(prob, C, seed, starts=32, sweeps=20000, keep=8, rounds=40, steps=250, threads=8, **kw):
    """starts annealed solutions -> best `keep` by quadratic error -> true-loss block refinement."""
    with ThreadPoolExecutor(threads) as ex:
        A = anneal_many(prob, C, seed, starts, sweeps, ex)
        # Distinct strings only, otherwise the refinement budget is spent on duplicates.
        uniq = list({tuple(t[1]): t for t in reversed(A)}.values())[::-1]
        uniq.sort(key=lambda t: t[0])
        B = list(ex.map(lambda t: prob.refine(C, t[1][1], t[1][2], rounds, steps, seed * 100_003 + 5000 + t[0], **kw),
                        enumerate(uniq[:keep])))
    L, x, a = min(B, key=lambda t: t[0])
    return {"quad": A[0], "ce": L, "x": x, "alpha": a, "all_ce": sorted(b[0] for b in B)}
