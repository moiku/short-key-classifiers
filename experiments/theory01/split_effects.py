"""Which part of the theory makes a rotation help? Section 27: switch off cooperation between columns and the shared candidate size.
python split_effects.py DATASET COORDS SEED SELECT(full|block) SIZE(shared|own)      python split_effects.py test"""
import sys

import numpy as np

from column_bits import bits
from column_exact import Exact


def own_sizes(J, c, b, rounds=40, tol=2e-4):
    """Candidate size of every column free. For a fixed law Q, tau_j^2 = E|w_j|^2 / k minimises KL(Q_A || prior) for all sets A at once,
    so alternating never raises the error. Columns are rescaled so that Exact can keep its common size 1."""
    n, k = c.shape
    r = Exact(J, c).best(b)
    Q, last, D = (r["m"], r["B"]), r["E"], [r["E"]]
    warm = (r["order"], r["lam"])
    for _ in range(rounds):
        t = np.sqrt(np.maximum((Q[0] ** 2 + (Q[1] ** 2).sum(1)).reshape(n, k).mean(1), 1e-12 * (c**2).mean()))
        s = t.repeat(k)
        r = Exact(J * s * s[:, None], c / t[:, None]).solve(b, 1.0, warm)
        Q, warm = (r["m"] * s, r["B"] * s[:, None]), (r["order"], r["lam"])
        D.append(r["E"])
        if last - r["E"] < tol * last:
            break
        last = r["E"]
    r.update(m=Q[0], B=Q[1], steps=D, sizes=t)
    return r


def test():
    rng = np.random.default_rng(0)
    c = rng.standard_normal((20, 3)) * np.exp(rng.standard_normal((20, 1)))  # white curvature, uneven columns: closed form with own sizes
    r = own_sizes(np.eye(60), c, 3.0, rounds=60, tol=1e-6)
    lo = 0.5 * (c**2).sum() * 2 ** (-2 * 3.0 / 3)
    print("uneven columns, own sizes: D", np.round(r["steps"][-1], 4), "from shared", np.round(r["steps"][0], 4), "| D0 2^(-2b/k) =", round(lo, 4), "steps", len(r["steps"]))


if __name__ == "__main__":
    if sys.argv[1] == "test":
        sys.exit(test())
    from coords import features
    from margin_keys import Problem, data
    from pair_theory import NX, Noise, count_errors

    name, how, seed, select, size = sys.argv[1:]
    X, y, _, _ = features(name, how, int(seed))
    P = Problem(X, y)
    N = Noise(P.H, P.W0)
    J, c, b = (N.U * N.l) @ N.U.T, P.W0 @ N.B, bits(93)[0]
    Js = J
    if select == "block":
        Js = np.where(np.kron(np.eye(57), np.ones((9, 9))) > 0, J, 0)
    r = own_sizes(Js, c, b) if size == "own" else Exact(Js, c).best(b)
    if (select, size) == ("full", "own"):
        np.save(data.CACHE / f"sizes_{name}_{how}_{seed}.npy", r["sizes"])
    e = r["m"] - c.ravel()
    D = 0.5 * (e @ J @ e + np.einsum("ij,ij->", J @ r["B"], r["B"]))
    rng = np.random.default_rng(1)
    pick = rng.choice(len(X), NX, replace=False)
    Ws = [(r["m"] + r["B"] @ rng.standard_normal(len(r["m"]))).reshape(57, 9) @ N.B.T for _ in range(100)]
    err = 100 * count_errors(X[pick].astype(float), y[pick], Ws)[1]
    v = (c**2).sum(1)
    print(name, how, seed, select, size, f"error {err:.2f} D/D0 {D / N.D0:.3f} over {r['over']:.2f} effective columns by weight {v.sum() ** 2 / (v**2).sum():.1f} steps {len(r.get('steps', [0]))} last {-np.diff(r['steps'])[-1] / r['steps'][-1] if 'steps' in r else 0:.4f}")
