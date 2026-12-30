"""column_bits.py with an order search that converges.

f(A) = KL(Q_A || prior) - |A| b is supermodular (the prior is a product), so the sets at the limit are closed under union and
intersection and one nested chain is enough. Rounds: solve on the chain, find the set that breaks its limit most, refine the
blocks of the chain by that set (the dual never decreases). The search for the worst set is the minimum-norm point of the core
of f (Frank-Wolfe); it also gives an upper bound on the largest excess, so convergence is certified.
python column_exact.py test
"""
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from column_bits import LN2, Columns


class Exact(Columns):
    def worst(self, m, B, b, t2, iters=150):
        """Set with the largest excess found (bits), and an upper bound on the excess of any set."""
        n, k, V = self.n, self.k, B @ B.T / t2
        base = 0.5 * ((m**2).reshape(n, k).sum(1) / t2 + np.diag(V).reshape(n, k).sum(1) - k) / LN2 - b

        def gains(o):
            ix = (o[:, None] * k + np.arange(k)).ravel()
            x = np.empty(n)
            x[o] = -np.log2(np.diag(np.linalg.cholesky(V[np.ix_(ix, ix)]))).reshape(n, k).sum(1)
            return x + base

        x, low, up, best = gains(np.argsort(-base)), 0.0, np.inf, np.zeros(n, bool)
        for _ in range(iters):
            o = np.argsort(-x)
            s = gains(o)
            c = np.cumsum(s[o])
            if c.max() > low:
                low, best = c.max(), np.isin(np.arange(n), o[: c.argmax() + 1])
            up = min(up, np.maximum(x, 0).sum())
            d = s - x
            if up - low < 0.05 or d @ d < 1e-12:
                break
            x = x + np.clip(-(x @ d) / (d @ d), 0, 1) * d
        return best, low, up

    def solve(self, b, t2, warm=None, rounds=40, tol=0.1):
        if warm is None:
            order = np.argsort(-np.einsum("ja,jakb,kb->j", *(lambda c, J: (c, J, c))(self.c.reshape(self.n, -1), self.J.reshape(self.n, self.k, self.n, self.k))))
            lam = np.r_[np.zeros(self.n - 1), 0.05]
        else:
            order, lam = warm
        trace = []
        for _ in range(rounds):
            E, lam, T = self.chain(b, t2, order, lam)
            m, B = self.dual(T, order, t2, full=True)
            A, low, up = self.worst(m, B, b, t2)
            trace.append((E, low))
            if low < tol:
                break
            ends = np.flatnonzero(lam > 1e-6)  # the chain keeps the sets that carry weight
            new, start = [], 0
            for e in np.r_[ends, self.n - 1] if ends[-1] != self.n - 1 else ends:
                part = order[start : e + 1]
                new += [part[A[part]], part[~A[part]]]
                start = e + 1
            order, lam = np.concatenate(new), np.where(lam > 1e-6, lam, 0)
        return dict(E=E, m=m, B=B, T=T, order=order, lam=lam, over=low, bound=up, t2=t2, b=b, trace=trace)

    def best(self, b, span=(-3.0, 1.0)):
        r, warm = np.log((self.c**2).mean()), [None]

        def f(lt):
            q = self.solve(b, np.exp(lt), warm[0])
            warm[0] = (q["order"], q["lam"])
            return q["E"]

        q = minimize_scalar(f, bounds=(r + span[0], r + span[1]), method="bounded", options={"xatol": 0.05})
        return self.solve(b, np.exp(q.x), warm[0])


def test():
    rng, n, k = np.random.default_rng(0), 5, 2
    from itertools import combinations

    for t in range(4):  # small problems: every set can be listed, and the primal error must equal the dual value
        Q, c = rng.standard_normal((n * k, n * k + 3)), rng.standard_normal((n, k)) * np.exp(rng.standard_normal((n, 1)))
        P = Exact(Q @ Q.T / (n * k), c)
        r = P.solve(1.5, 0.8)
        V = r["B"] @ r["B"].T
        ex = []
        for q in range(1, n + 1):
            for A in combinations(range(n), q):
                ix = (np.array(A)[:, None] * k + np.arange(k)).ravel()
                C = V[np.ix_(ix, ix)] / 0.8
                ex.append(0.5 * ((r["m"][ix] ** 2).sum() / 0.8 + np.trace(C) - q * k - np.linalg.slogdet(C)[1]) / LN2 - 1.5 * q)
        e = r["m"] - P.c
        print(f"small {t}: rounds {len(r['trace'])}, largest excess listed {max(ex):.3f}, search {r['over']:.3f}, bound {r['bound']:.3f}; dual {r['E']:.4f} primal {0.5 * (e @ P.J @ e + np.trace(P.J @ V)):.4f}")


def real(name):
    import time

    from pair_theory import Noise, data
    from search import Problem

    X, y, _, _ = data.load(name)
    P = Problem(X, y)
    N = Noise(P.H, P.W0)
    C = Exact((N.U * N.l) @ N.U.T, P.W0 @ N.B)
    t = time.time()
    r = C.solve(4.5506, np.exp(np.log((C.c**2).mean()) - 1))
    print(f"{name}: {time.time() - t:.0f}s, bound on excess {r['bound']:.2f}; E(over):", " ".join(f"{e:.4f}({w:.1f})" for e, w in r["trace"]))


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else real(sys.argv[2])
