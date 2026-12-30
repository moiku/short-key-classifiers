"""Best quadratic error when every column carries at most b bits, for candidates drawn from N(0, tau^2 I).

A set A of columns offers only M^|A| partial keys, so the law Q of a good key must satisfy KL(Q_A || prior) <= |A| b for every A.
min_Q E_Q[ 1/2 (w-c)'H(w-c) ] under these limits is convex. For a nested chain A_1 < A_2 < ... (heavy columns first) the dual is
G_0(T) - b sum_j T_j with temperatures T_1 >= T_2 >= ... >= 0, where G_0 eliminates the columns one by one, lightest first
(the structure of a generalised random energy model). The chain is reordered until no tested set breaks its limit.
Finite M: b(M) = -(k/2) log2 sin^2(M), the bits that would give the exact error of the white problem (section 2 of the theory note).

python column_bits.py test
"""
import os

for v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

LN2 = np.log(2)


class Columns:
    """J: curvature on (n columns) x (k class directions); c: teacher (n,k)."""

    def __init__(self, J, c):
        self.n, self.k = c.shape
        self.J, self.c = (J + J.T) / 2, c.ravel()
        self.g = self.J @ self.c
        self.e0 = 0.5 * self.c @ self.g

    def dual(self, T, order, t2, full=False):
        """Value of the elimination and the average KL (nats) of every column given the heavier ones, in chain order."""
        n, k = self.n, self.k
        ix = (order[:, None] * k + np.arange(k)).ravel()
        A, g, G = self.J[np.ix_(ix, ix)], self.g[ix].copy(), self.e0
        R, r, ld = np.zeros((n * k, n * k)), np.empty(n * k), np.empty(n)
        for j in range(n - 1, -1, -1):
            s, h = slice(j * k, j * k + k), j * k
            L = np.linalg.cholesky(A[s, s] + T[j] / t2 * np.eye(k))
            X = np.linalg.solve(L, np.c_[A[s, :h], g[s]])  # L^-1 [A_j<  g_j]
            G -= 0.5 * X[:, -1] @ X[:, -1]
            ld[j] = 2 * np.log(np.diag(L)).sum() - k * np.log(T[j] / t2)  # logdet(1 + tau^2 A / T)
            G += 0.5 * T[j] * ld[j]
            A[:h, :h] -= X[:, :h].T @ X[:, :h]
            g[:h] -= X[:, :h].T @ X[:, -1]
            Li = np.linalg.inv(L)
            R[s, :h], r[s] = -Li.T @ X[:, :h], Li.T @ X[:, -1]  # w_j = r + R w_< + sqrt(T) Li' z
            R[s, s] = np.sqrt(T[j]) * Li.T
        m, B = np.empty(n * k), np.zeros((n * k, n * k))  # w = m + B z
        for j in range(n):
            s, h = slice(j * k, j * k + k), j * k
            m[s] = r[s] + R[s, :h] @ m[:h]
            B[s, :h] = R[s, :h] @ B[:h, :h]
            B[s, s] = R[s, s]
        sq = (m**2 + (B**2).sum(1)).reshape(n, k).sum(1)
        kl = 0.5 * (sq / t2 - k + ld)  # the conditional covariance is T (A + T/t2)^-1 = t2 (1 + t2 A / T)^-1
        if not full:
            return G, kl
        back = np.argsort(ix)
        return m[back], B[back]

    def chain(self, b, t2, order, lam=None):
        """Maximise the dual over T_j = sum_{i>=j} lam_i."""
        n, bn = self.n, np.broadcast_to(b, self.n)[order] * LN2  # b: one number, or one per column
        unit = self.e0 / (n * bn.mean())

        def f(q):
            T = np.cumsum(q[::-1])[::-1] * unit
            G, kl = self.dual(T, order, t2)
            return -(G - bn @ T) / self.e0, -np.cumsum(kl - bn) * unit / self.e0

        x0 = np.r_[np.full(n - 1, 1e-3), 0.05] if lam is None else np.maximum(lam, 0)
        r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * (n - 1) + [(1e-7, None)], options={"maxiter": 400, "ftol": 1e-9, "gtol": 1e-6, "maxcor": 30})
        return -r.fun * self.e0, r.x, np.cumsum(r.x[::-1])[::-1] * unit

    def excess(self, m, B, b, t2):
        """Bits above the limit for single columns, and for sets grown greedily from the worst column; returns that order too."""
        n, k, V = self.n, self.k, B @ B.T
        block = V.reshape(n, k, n, k)
        ld = lambda C: np.linalg.slogdet(C / t2)[1]
        sq = ((m**2).reshape(n, k).sum(1) + np.einsum("jaja->j", block)) / t2 - k
        one = np.array([0.5 * (sq[j] - ld(block[j, :, j])) for j in range(n)]) / LN2 - b
        left, order, tot, worst, C = list(range(n)), [], 0.0, -np.inf, V.copy()
        for _ in range(n):  # C holds the covariance conditional on the chosen columns
            gain = [0.5 * (sq[j] - ld(C[j * k : j * k + k, j * k : j * k + k])) for j in left]
            j = left.pop(int(np.argmax(gain)))
            tot += max(gain) / LN2 - b
            worst = max(worst, tot)
            order.append(j)
            s = slice(j * k, j * k + k)
            C = C - C[:, s] @ np.linalg.solve(C[s, s] + 1e-13 * np.trace(C[s, s]) * np.eye(k), C[s])
        return one.max(), worst, np.array(order)

    def solve(self, b, t2, order=None, rounds=4):
        if order is None:
            order = np.argsort(-np.array([self.c[j * self.k : (j + 1) * self.k] @ self.J[j * self.k : (j + 1) * self.k, j * self.k : (j + 1) * self.k] @ self.c[j * self.k : (j + 1) * self.k] for j in range(self.n)]))
        best = None
        for _ in range(rounds):  # any chain gives a lower bound on the constrained optimum: keep the highest
            E, lam, T = self.chain(b, t2, order, None)
            m, B = self.dual(T, order, t2, full=True)
            one, worst, new = self.excess(m, B, b, t2)
            if best is None or E > best["E"] + 1e-7 * self.e0:
                best = dict(E=E, m=m, B=B, T=T, order=order, over=max(one, worst), t2=t2, b=b)
            if max(one, worst) < 0.1 or np.array_equal(new, order):
                break
            order = new
        return best

    def best(self, b, order=None, span=(-3.0, 1.0)):
        """Also choose the common candidate size tau (the free scale a)."""
        r, seen = np.log((self.c**2).mean()), {}

        def f(lt):
            seen[lt] = self.solve(b, np.exp(lt), order, rounds=2)
            return seen[lt]["E"]

        q = minimize_scalar(f, bounds=(r + span[0], r + span[1]), method="bounded", options={"xatol": 0.03})
        return self.solve(b, np.exp(q.x), seen[q.x]["order"])


def bits(M, k=9, n=57):
    """b(M) from the exact white problem: pick the nearest of M Gaussian candidates in every column, with the best scale."""
    rng = np.random.default_rng(0)
    w = rng.standard_normal((n * 40, k))
    w *= np.sqrt(n * k / (w.reshape(40, -1) ** 2).sum(1)).repeat(n)[:, None]
    from scipy.stats import ncx2

    x = np.linspace(0, 60, 1201)
    nw = (w**2).sum(1)[:, None]

    def s2(a):
        return np.trapezoid(((1 - ncx2.cdf(x / a**2, k, nw / a**2)) ** M).mean(0), x) / k

    s = minimize_scalar(s2, bounds=(0.1, 1.2), method="bounded").fun
    return -k / 2 * np.log2(s), s


def test():
    import time

    rng, n, k = np.random.default_rng(0), 20, 3
    c = rng.standard_normal((n, k))
    Q = rng.standard_normal((n * k, n * k + 10))
    P = Columns(Q @ Q.T / (n * k), c)
    T = np.sort(rng.uniform(0.01, 0.2, n))[::-1]
    o = rng.permutation(n)
    _, kl = P.dual(T, o, 0.7)
    num = [(P.dual(T + 1e-6 * np.eye(n)[j], o, 0.7)[0] - P.dual(T - 1e-6 * np.eye(n)[j], o, 0.7)[0]) / 2e-6 for j in range(n)]
    print("gradient check, largest gap", np.abs(kl - num).max())
    W = Columns(np.eye(57 * 9), rng.standard_normal((57, 9)))
    t0 = time.time()
    r = W.best(4.59)
    print(f"white: E/E0 {r['E'] / W.e0:.4f}, all bits pooled 2^(-2b/9) = {2 ** (-2 * 4.59 / 9):.4f}, sets over the limit by {r['over']:.2f} bits, {time.time() - t0:.0f}s")
    d = np.r_[np.full(1, 30.0), np.ones(56)]  # one column worth 30 others: it cannot have more than b bits
    H = Columns(np.diag(d.repeat(9)), rng.standard_normal((57, 9)))
    t0, r = time.time(), H.best(4.59)
    e = 0.5 * d.repeat(9) * ((r["m"] - H.c) ** 2 + (r["B"] ** 2).sum(1))
    print(f"one heavy column: its error / its size {e[:9].sum() / (0.5 * 30 * (H.c[:9] ** 2).sum()):.4f}, E {r['E']:.3f} = {e.sum():.3f} (primal), over by {r['over']:.2f}, {time.time() - t0:.0f}s")
    print("b(M):", {M: tuple(np.round(bits(M), 4)) for M in (16, 64, 93, 256, 1024)})


if __name__ == "__main__":
    test()
