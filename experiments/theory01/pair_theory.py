"""From the key's quadratic error D to the errors of the ten-class decision, without looking at any key.

An average key is replaced by  aW = mean + Gaussian noise. No fitted constants. D0 = 1/2 W0'H W0, s = D / D0.
iso   : mean (1-s) W0, noise covariance 2 D (1-s) / rank(H) * pinv(H)        (the shift spreads evenly in the H metric)
prior : posterior of a Gaussian prior N(0, tau^2) at inverse temperature beta: V = (beta H + 1/tau^2)^-1, mean beta V H W0;
        beta and tau give the wanted D at the smallest KL divergence          (directions that matter little get noise tau^2)
Features: `real` = feature vectors of the fit split; `gauss` = N(mu_c, S), closed form.
closed form for sending c against b, e = W_c - W_b:  Q( e_mean.mu_c / sqrt(e_mean' S e_mean + tr(C_cb (S + mu_c mu_c'))) )

python pair_theory.py white                        reduces to the formula of section 3 for orthogonal code words and white noise
python pair_theory.py judge FEATURES               mnist | fashion | fashion_pca; compares with the saved keys (validation split)
"""
import os
import sys
from pathlib import Path

for v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "4")

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp01"))
import data

KEYS, NX = 200, 10_000  # Gaussian keys and fit images used for `real`


class Noise:
    """Mean and covariance of an average key, in the (d*9) space of zero-mean class weights."""

    def __init__(self, H, W0):
        self.d, self.K = W0.shape
        self.B = B = np.linalg.svd(np.eye(self.K) - 1 / self.K)[0][:, : self.K - 1]
        J = np.einsum("pa,ipjq,qb->iajb", B, H.reshape(self.d, self.K, self.d, self.K).astype(float), B)
        J = J.reshape(self.d * (self.K - 1), -1)
        self.l, self.U = np.linalg.eigh((J + J.T) / 2)
        self.l = np.where(self.l > 1e-6 * self.l[-1], self.l, 0.0)
        self.c = self.U.T @ (W0 @ B).ravel()  # teacher in the eigenbasis of H
        self.D0, self.rank = 0.5 * (self.l * self.c**2).sum(), int((self.l > 0).sum())

    def iso(self, D):
        s = D / self.D0
        return (1 - s) * self.c, np.where(self.l > 0, 2 * D * (1 - s) / self.rank / np.where(self.l > 0, self.l, 1), 0), np.nan

    def prior(self, D):
        l, c = self.l, self.c

        def at(lb, t2):
            V = 1 / (np.exp(lb) * l + 1 / t2)
            return np.exp(lb) * l * V * c, V

        def err(lb, t2):
            m, V = at(lb, t2)
            return 0.5 * (l * ((m - c) ** 2 + V)).sum()

        def kl(lt):
            t2 = np.exp(lt)
            if err(-30, t2) < D:  # prior already too good: not reached in practice
                return np.inf
            lb = brentq(lambda q: err(q, t2) - D, -30, 40)
            m, V = at(lb, t2)
            return 0.5 * ((V + m**2) / t2 - 1 - np.log(V / t2)).sum()

        r = np.log((c**2).mean())
        lt = minimize_scalar(kl, bounds=(r - 4, r + 3), method="bounded").x
        t2 = np.exp(lt)
        m, V = at(brentq(lambda q: err(q, t2) - D, -30, 40), t2)
        return m, V, kl(lt) / np.log(2)

    def moments(self, m, V):
        """Mean weights (d,K) and covariance (d,K,d,K)."""
        n = (self.d, self.K - 1)
        C = ((self.U * V) @ self.U.T).reshape(*n, *n)
        return (self.U @ m).reshape(n) @ self.B.T, np.einsum("pa,iajb,qb->ipjq", self.B, C, self.B, optimize=True)

    def draw(self, m, V, rng):
        return (self.U @ (m + np.sqrt(V) * rng.standard_normal(len(m)))).reshape(self.d, -1) @ self.B.T


def gauss_errors(W, C, mu, S, prior, rng, n=20_000):
    """Pair errors [sent, other] (closed form) and ten-class error (sampled scores) for x ~ N(mu_c, S), key ~ (W, C)."""
    K = len(mu)
    pair, wrong = np.zeros((K, K)), 0.0
    for c in range(K):
        N = np.einsum("ipjq,ij->pq", C, S + np.outer(mu[c], mu[c]), optimize=True) + W.T @ S @ W
        a = W.T @ mu[c]
        for b in range(K):
            if b != c:
                pair[c, b] = norm.sf((a[c] - a[b]) / np.sqrt(N[c, c] + N[b, b] - 2 * N[c, b]))
        l, U = np.linalg.eigh((N + N.T) / 2)
        z = a + (rng.standard_normal((n, K)) * np.sqrt(np.maximum(l, 0))) @ U.T
        wrong += prior[c] * (z.argmax(1) != c).mean()
    return pair, wrong


def count_errors(X, y, Ws):
    """The same two quantities, counted on feature vectors and averaged over weights."""
    pair, wrong = np.zeros((10, 10)), 0.0
    at = [np.flatnonzero(y == c) for c in range(10)]
    for W in Ws:
        Z = X @ W
        wrong += (Z.argmax(1) != y).mean() / len(Ws)
        for c in range(10):
            pair[c] += (Z[at[c]] > Z[at[c]][:, [c]]).mean(0) / len(Ws)
    return pair, wrong


def white():
    rng, n, K = np.random.default_rng(0), 57, 10
    u = np.linspace(-9, 9, 4001)
    for rho, s in ((3, 0.4933), (4, 0.4933), (4, 0.2973)):
        mu = rho * np.linalg.qr(rng.standard_normal((n, K)))[0].T
        W0 = mu.T - mu.T.mean(1, keepdims=True)
        N = Noise(np.eye(n * K), W0)
        m, V, _ = N.iso(s * N.D0)
        pair, wrong = gauss_errors(*N.moments(m, V), mu, np.eye(n), np.full(K, 0.1), rng, 200_000)
        r = np.sqrt(rho**2 * (1 - s) / (1 + rho**2 * s / n))
        old = 1 - np.trapezoid(norm.pdf(u - r) * norm.cdf(u) ** (K - 1), u)
        print(f"rho0 {rho} sin2 {s}: ten-class {100 * wrong:.2f}% section 3 {100 * old:.2f}%   pair {100 * pair[0, 1]:.3f}% section 3 {100 * norm.sf(r / np.sqrt(2)):.3f}%")


def judge(name):
    from search import Problem, weights
    from stage1_pilot import make

    X, y, V, v = data.load(name)
    P, rng = Problem(X, y), np.random.default_rng(1)
    F = X.astype(float)
    mu = np.stack([F[y == c].mean(0) for c in range(10)])
    R = F - mu[y]
    S, cls = R.T @ R / len(F), np.bincount(y) / len(y)
    N = Noise(P.H, P.W0)
    pick = rng.choice(len(X), NX, replace=False)
    Xf, yf, off = F[pick], y[pick], ~np.eye(10, dtype=bool)
    if name == "mnist":
        jobs = [(k, 93, f"mainA_{k}", 10_000) for k in "PUIG"] + [("U", M, f"bits_U_{M}", None) for M in (16, 64, 256, 1024)]
    else:
        jobs = [(k, 93, f"{name}_main_{k}_93", 50_000) for k in "PUIG"]
    t = count_errors(V.astype(float), v, [P.W0])
    print(f"{name}: teacher error on validation {100 * t[1]:.2f}%, rank of H {N.rank}, D0 {N.D0:.4f}")
    for kind, M, f, first in jobs:
        if first is None:
            from stage3_bits import FIRST as first
        x = np.load(data.CACHE / f"{f}.npz")["x"]
        Ws = [weights(make(kind, M, first + i), x[i]).astype(float) for i in range(len(x))]
        D = float(np.mean([P.quad(W) for W in Ws]))
        ep, ew = count_errors(V.astype(float), v, Ws)
        print(f"\n{kind} M={M}  D {D:.4f}  measured: ten-class {100 * ew:.2f}%  pairs {100 * ep[off].mean():.3f}%")
        for shape in ("iso", "prior"):
            m, C, bits = getattr(N, shape)(D)
            a = count_errors(Xf, yf, [N.draw(m, C, rng) for _ in range(KEYS)])
            b = gauss_errors(*N.moments(m, C), mu, S, cls, rng)
            for feat, (pp, pw) in (("real", a), ("gauss", b)):
                print(f"   {shape:5s} {feat:5s} ten-class {100 * pw:6.2f}%  ratio {pw / ew:.3f} | pairs {100 * pp[off].mean():.3f}%  ratio {pp[off].mean() / ep[off].mean():.3f}"
                      f"  rank corr {spearmanr(pp[off], ep[off])[0]:.3f}" + (f" | KL {bits:.0f} bits, used {57 * np.log2(M):.0f}" if shape == "prior" and feat == "real" else ""), flush=True)


if __name__ == "__main__":
    white() if sys.argv[1] == "white" else judge(sys.argv[2])
