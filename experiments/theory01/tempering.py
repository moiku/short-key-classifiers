"""F(beta) of the keys without approximation, by replica exchange, against expectation propagation. Section 33.
python tempering.py test
python tempering.py run DATASET COORDS SEED M TABLE SWEEPS B1"""
import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np

from finite_choice import free_energy, limit

src = Path(__file__).with_name("tempering.cpp")


def engine():
    so = Path(__file__).parents[1] / "exp01" / "work" / "tempering.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffast-math", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    f = ctypes.CDLL(str(so)).temper
    D, I = np.ctypeslib.ndpointer(np.float64, flags="C"), ctypes.c_int
    f.argtypes, f.restype = [I, I, I, I, D, D, D, D, D, D, I, ctypes.c_uint64, np.ctypeslib.ndpointer(np.int32, flags="C"), D, D], None
    return f


def sample(J0, J1, c, T, B, L, sweeps, seed, x0=None):
    n, k = c.shape
    x = np.random.default_rng(seed).integers(0, len(T), (len(B), n)).astype(np.int32) if x0 is None else np.tile(x0, (len(B), 1)).astype(np.int32)
    E, sw = np.empty((sweeps, len(B), 2)), np.empty(len(B) - 1)
    a = lambda m: np.ascontiguousarray(m, np.float64)
    engine()(n, k, len(T), len(B), a(J0), a(J1), a(c), a(T), a(B), a(L), sweeps, seed, x, E, sw)
    return E, sw, x


def log_z(E, B, L, n, M):
    """log Z on the ladder: exact at beta = 0, then ratios of neighbours through the point halfway. Independent of the path."""
    u = lambda b, l, E: b * (E[..., 0] + l * E[..., 1])
    lm = lambda a: a.max(0) + np.log(np.exp(a - a.max(0)).mean(0))
    A, C = E[:, :-1], E[:, 1:]
    return n * np.log(M) + np.r_[0, np.cumsum(lm(-0.5 * (u(B[1:], L[1:], A) - u(B[:-1], L[:-1], A))) - lm(0.5 * (u(B[1:], L[1:], C) - u(B[:-1], L[:-1], C))))]


def ladder(b1, top, step, soft):
    """beta up to b1 with the stiff part weakened, then the stiff part to full strength, then beta up to top."""
    g = lambda a, b: np.geomspace(a, b, int(np.ceil(np.log(b / a) / step)) + 1)
    u, s, v = g(1e-4 * b1, b1), g(soft, 1), g(b1, top)[1:]
    s = s[1:]
    return np.r_[0, u, np.full(len(s), b1), v], np.r_[np.full(len(u) + 1, soft), s, np.ones(len(v))], len(u) + len(s)


def test():
    rng = np.random.default_rng(0)
    n, M, k = 6, 8, 3
    for mix in (0.0, 1.0, 5.0):
        A = rng.standard_normal((n * k, n * k // 2)) * np.sqrt(mix)
        J, c, T = np.eye(n * k) + A @ A.T / (n * k // 2), rng.standard_normal((n, k)) * 0.7, rng.standard_normal((M, k))
        X = np.zeros((1, 0, k))
        for j in range(n):
            X = np.concatenate([np.repeat(X, M, 0), np.tile(T, (len(X), 1))[:, None]], 1)
        R = X.reshape(len(X), -1) - c.ravel()
        D = 0.5 * np.einsum("ij,ij->i", R @ J, R)
        B, L, i = ladder(1.0, 20, 0.2, 0.05)
        E, sw, _ = sample(np.eye(n * k), J - np.eye(n * k), c, T, B, L, 10000, 1)
        l, B, E = log_z(E[2000:], B, L, n, M)[i:], B[i:], E.sum(2)
        ex = np.array([-b * D.min() + np.log(np.exp(-b * (D - D.min())).sum()) for b in B])
        print(f"mix {mix}: largest error of log Z {abs(l - ex).max():.3f} (log Z runs {ex.max():.1f} to {ex.min():.1f}), lowest energy {E.min():.4f} exact {D.min():.4f}, swaps {sw.min():.2f}")


def run(name, how, seed, M, t, sweeps, b1):
    """b1: beta * D0 at which the stiff part is switched on."""
    from coords import setting
    from margin_keys import make
    from pair_theory import Noise

    P = setting(name, how, seed)[4]
    N = Noise(P.H, P.W0)
    J, c, n, D0 = (N.U * N.l) @ N.U.T, P.W0 @ N.B, 57, N.D0
    J = (J + J.T) / 2
    J1 = np.einsum("ca,icjd,db->iajb", N.B, P.S.astype(float).reshape(n, 10, n, 10), N.B, optimize=True).reshape(J.shape)
    J1 = (J1 + J1.T) / 2
    for l in open(Path(__file__).with_name("finite_choice_all.txt")):
        q = l.split()
        if q[:3] == [name, how, str(seed)] and int(q[4]) == M:
            la = float(q[11])
    C = make("U", M, 61_000 + t)[0].astype(float) @ N.B
    T = np.exp(la) * np.sqrt((c**2).mean() / (C**2).mean()) * C
    B, L, i0 = ladder(b1 / D0, 2500 / D0, 0.07, 0.004)
    E, sw, x = sample(J - J1, J1, c, T, B, L, sweeps, 1 + t)
    h, out = sweeps // 3, []
    for part in (E[h : 2 * h], E[2 * h :]):  # two halves of the run
        l, e = log_z(part, B, L, n, M)[i0:], part.sum(2).mean(0)[i0:]
        out.append((-l / B[i0:] / D0, e / D0, (l + B[i0:] * e) / n / np.log(2)))
    out, b = np.array(out), B[i0:]
    o = free_energy(J, c, np.broadcast_to(T, (n, *T.shape)), np.geomspace(60, 30000, 22) / D0, tol=1e-3, stop=-0.02)
    print(f"# {name} {how} {seed} M {M} table {t} b1 {b1} rungs {len(B)} swaps {sw.min():.2f} smallest eigenvalue of the soft part {np.linalg.eigvalsh(J - J1)[0]:.1e}")
    print("# beta*D0 | F/D0 ep, sampling (two halves) | E/D0 | entropy per column")
    for r in o[o[:, 0] >= b[0]]:
        q = [[np.interp(np.log(r[0]), np.log(b), v) for v in w] for w in out]
        print(f"{r[0] * D0:.0f} | {r[1] / D0:.4f}  {q[0][0]:.4f} {q[1][0]:.4f} | {r[2] / D0:.4f}  {q[0][1]:.4f} {q[1][1]:.4f} | {r[3]:.3f}  {q[0][2]:.3f} {q[1][2]:.3f}")
    F = out[:, 0].max(1)
    print(f"RESULT {name} {how} {seed} M {M} table {t} b1 {b1} | largest F/D0 sampling {F[0]:.4f} {F[1]:.4f} coldest entropy {out[0, 2, -1]:.2f} {out[1, 2, -1]:.2f} | ep {limit(o, n)[0] / D0:.4f} (added {limit(o, n)[1] / D0:.4f}) | best energy seen {E[:, i0:].sum(2).min() / D0:.4f}", flush=True)


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else run(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
