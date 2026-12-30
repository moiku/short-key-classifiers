"""Lower bound of E min D by Gaussian comparison, against theorem 1, theorem 1' (one number per column) and enumeration. Section 34.
Independent standard Gaussian tables. python gordon_bound.py N K MIX TARGET SEED"""
import sys

import numpy as np
from scipy.stats import norm

from column_exact import Exact


def logmean(a):
    return a.max() + np.log(np.exp(a - a.max()).mean())


def log_mgf_max(t, M):
    """log E exp(t H), H the largest of M standard normals, by quadrature."""
    x = np.linspace(-10, 12 + t, 4000)
    a = t * x + np.log(M) + norm.logpdf(x) + (M - 1) * norm.logcdf(x)
    return a.max() + np.log(np.exp(a - a.max()).sum() * (x[1] - x[0]))


def inner(s, b, Ji, k, rounds=40):
    """max over |a_j| = s_j of a'b - a'J^-1 a / 2 by ascent; any feasible a keeps the bound valid."""
    n = len(s)
    a = b.reshape(-1, n, k) / np.linalg.norm(b.reshape(-1, n, k), axis=2, keepdims=True) * s[:, None]
    top = [np.linalg.eigvalsh(Ji[j * k : j * k + k, j * k : j * k + k])[-1] for j in range(n)]
    for _ in range(rounds):
        for j in range(n):
            v = (b - a.reshape(len(b), -1) @ Ji)[:, j * k : j * k + k] + top[j] * a[:, j]
            a[:, j] = v / np.linalg.norm(v, axis=1, keepdims=True) * s[j]
    A = a.reshape(len(b), -1)
    return (A * b).sum(1) - 0.5 * ((A @ Ji) * A).sum(1)


def gordon(J, c, M, k, rng, lift=True):
    n, Ji, H = len(c) // k, np.linalg.inv(J), rng.standard_normal((200000, M)).max(1)
    g = rng.standard_normal((1500, len(c)))

    def f(q, g):
        s, A = q[:-1], inner(q[:-1], g - c, Ji, k)
        if not lift:
            return A.mean() - H.mean() * s.sum()
        l = q[-1]
        if l * A.std() > 1.5:  # beyond this, rare samples decide the average of exp(-l A)
            return -np.inf
        return l * (s @ s) / 2 - logmean(-l * A) / l - sum(log_mgf_max(l * v, M) for v in s) / l

    q = np.r_[np.full(n, 0.5 * np.abs(c).mean() + 0.1), 0.05]
    best = f(q, g)
    for i in range(400):
        p = q * np.exp((0.4 if i < 200 else 0.1) * rng.standard_normal(n + 1) * (rng.random(n + 1) < 0.5))
        v = f(p, g)
        if v > best:
            q, best = p, v
    q[-1] *= 0.97
    return max(0.0, f(q, rng.standard_normal((20000, len(c))))), q  # fresh sample, parameters frozen


def nested(J, c, M):
    """Theorem 1' for three columns of one number each."""
    w = np.linspace(-6, 6, 301)
    p = norm.pdf(w)
    p /= p.sum()
    h = lambda s: -np.expm1(M * np.log1p(-np.minimum(s, 1 - 1e-15)))
    d = np.stack(np.meshgrid(w - c[0], w - c[1], indexing="ij"), -1)
    lin, quad = d @ J[:2, 2], np.einsum("abi,ij,abj->ab", d, J[:2, :2], d)
    ts = np.linspace(0, 1, 400) ** 2 * 0.5 * (c @ J @ c + 4 * np.trace(J))
    out = []
    for t in ts:
        disc = lin**2 - J[2, 2] * (quad - 2 * t)
        r = np.sqrt(np.maximum(disc, 0))
        q = np.where(disc > 0, norm.cdf((-lin + r) / J[2, 2] + c[2]) - norm.cdf((-lin - r) / J[2, 2] + c[2]), 0)
        out.append(h((p * h((p * h(q)).sum(1))).sum()))
    return np.trapezoid(1 - np.array(out), ts)


if __name__ == "__main__":
    n, k, mix, size, seed = int(sys.argv[1]), int(sys.argv[2]), *map(float, sys.argv[3:5]), int(sys.argv[5])
    rng, M, N = np.random.default_rng(seed), 8, n * k
    A = rng.standard_normal((N, max(N // 2, 1))) * np.sqrt(mix)
    J, c = np.eye(N) + A @ A.T / max(N // 2, 1), rng.standard_normal(N) * size
    ix, ex = np.stack(np.meshgrid(*[np.arange(M)] * n, indexing="ij"), -1).reshape(-1, n), []
    for _ in range(1500):
        w = rng.standard_normal((n, M, k))[np.arange(n), ix].reshape(len(ix), -1) - c
        ex.append(0.5 * ((w @ J) * w).sum(1).min())
    e = np.mean(ex)
    t1 = max(0.0, Exact(J, c.reshape(n, k)).solve(np.log2(M), 1.0)["E"])
    a, (b, q) = gordon(J, c, M, k, rng, False)[0], gordon(J, c, M, k, rng)
    t2 = nested(J, c, M) if (n, k) == (3, 1) else np.nan
    print(f"n {n} k {k} mix {mix:g} target {size:g} seed {seed} | exact {e:.3f} +- {np.std(ex) / 1500**0.5:.3f} | theorem 1 {t1 / e:.3f} theorem 1' {t2 / e:.3f} comparison {a / e:.3f} lifted {b / e:.3f} (ratios to exact) lambda {q[-1]:.2f}", flush=True)
