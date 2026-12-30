"""Which constraints of the set bound are active on the real problems (for the guide to Theorem 3; exploratory, no test image, no key).
T_j = value of one more nat in column j. Equal T_j: the columns share their bits. The value with the total constraint alone says
what the caps on smaller sets cost.  python chain_levels.py toy | python chain_levels.py DATASET COORDS SEED BITS"""
import sys

import numpy as np


def toy():
    from scipy.optimize import minimize

    L = np.log(4)
    print("two columns, one weight each, target 0, H = [[4, 2r], [2r, 1]], M = 4")
    kl = lambda S: 0.5 * (np.trace(S) - len(S) - np.linalg.slogdet(S)[1])

    def solve(H, caps):
        def S(p):
            A = np.array([[np.exp(p[0]), 0], [p[1], np.exp(p[2])]])
            return A @ A.T

        con = [dict(type="ineq", fun=lambda p: 2 * L - kl(S(p)))]
        if caps:
            con += [dict(type="ineq", fun=lambda p, j=j: L - kl(S(p)[j : j + 1, j : j + 1])) for j in (0, 1)]
        q = min((minimize(lambda p: 0.5 * np.trace(H @ S(p)), x0, constraints=con, method="SLSQP", options=dict(maxiter=500, ftol=1e-13)) for x0 in ([-0.5, 0, -0.5], [-1, -0.3, -0.5], [-0.5, -0.5, -1])), key=lambda q: q.fun if q.success else 9)
        return q.fun, S(q.x)

    for r in (0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        H = np.array([[4, 2 * r], [2 * r, 1]])
        (v, S), (u, U) = solve(H, True), solve(H, False)
        K = [kl(S[j : j + 1, j : j + 1]) / np.log(2) for j in (0, 1)]
        print(f"r {r:.2f}: V {v:.4f} | total only {u:.4f} | bits column 1 {K[0]:.2f} column 2 {K[1]:.2f} mutual {kl(S) / np.log(2) - sum(K):.2f} of 4 | total only: column 1 would take {kl(U[:1, :1]) / np.log(2):.2f}")


def real(name, how, seed, b):
    from scipy.optimize import minimize_scalar

    from column_bits import LN2
    from column_exact import Exact
    from coords import setting
    from pair_theory import NX, Noise, count_errors

    X, y, _, _, P = setting(name, how, seed)
    N = Noise(P.H, P.W0)
    C = Exact((N.U * N.l) @ N.U.T, P.W0 @ N.B)
    r = C.best(b)
    T = r["T"][np.argsort(-r["T"])]
    cut = np.flatnonzero(np.diff(np.log(np.maximum(T, 1e-30))) < -1e-3)
    size = np.diff(np.r_[0, cut + 1, 57])
    cov = r["B"] @ r["B"].T / r["t2"]
    m2 = (r["m"] ** 2).reshape(57, 9).sum(1) / r["t2"]
    own = np.array([0.5 * (m2[j] + np.trace(G := cov[9 * j : 9 * j + 9, 9 * j : 9 * j + 9]) - 9 - np.linalg.slogdet(G)[1]) for j in range(57)]) / LN2
    o = np.arange(57)
    f = lambda lt, t2: -(C.dual(np.full(57, np.exp(lt)), o, t2)[0] - 57 * b * LN2 * np.exp(lt))
    lT = np.log(T.mean())
    g = lambda lt2: minimize_scalar(f, bounds=(lT - 6, lT + 5), args=(np.exp(lt2),), method="bounded")
    q = minimize_scalar(lambda lt2: -g(lt2).fun, bounds=(np.log(r["t2"]) - 2, np.log(r["t2"]) + 2), method="bounded", options={"xatol": 0.05})
    t2 = np.exp(q.x)
    m, B = C.dual(np.full(57, np.exp(g(q.x).x)), o, t2, full=True)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(X), NX, replace=False)
    err = lambda m, B: 100 * count_errors(X[pick].astype(float), y[pick], [(m + B @ rng.standard_normal(513)).reshape(57, 9) @ N.B.T for _ in range(50)])[1]
    print(f"{name} {how} {seed} b {b}: D/D0 {r['E'] / N.D0:.4f} error {err(r['m'], r['B']):.1f} | total only D/D0 {q.fun / N.D0:.4f} error {err(m, B):.1f} | levels {len(size)} block sizes {size.tolist()} T first/last {T[0] / T[-1]:.1f} | bits spent by a column alone: mean {own.mean():.2f} min {own.min():.2f} max {own.max():.2f}, share in dependence {1 - own.sum() / (57 * b):.2f} | over {r['over']:.2f}", flush=True)


if __name__ == "__main__":
    toy() if sys.argv[1] == "toy" else real(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
