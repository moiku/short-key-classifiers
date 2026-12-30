"""Ground-state distortion when every column picks one of M actual candidates (section 31).
Expectation propagation: exact sum over the M candidates of a column, Gaussian influence from the other columns.
F(beta) = -log Z / beta, with Z the sum over all M^n keys, rises while the entropy is positive; its maximum estimates min D. No fitted constant.
python finite_choice.py test
python finite_choice.py real DATASET COORDS SEED M TABLES [KIND]      (KIND of table: U, or P for the overflowing powers)
python finite_choice.py table REAL_OUTPUT [MEASURED ...]        (D -> error by the curves of used_bits.py)"""
import sys

import numpy as np

INV = np.linalg.inv


def free_energy(J, c, T, betas, tol=1e-5, stop=-np.inf, copies=0.0):
    """J (nk,nk), target c (n,k), candidates T (n,M,k). Returns rows (beta, F, E, entropy per column in bits, residual).
    copies: sum over columns of log(number of times each distinct candidate is listed), for columns with fewer candidates."""
    n, M, k = T.shape
    I, idx = np.eye(k), np.arange(n)
    C0 = np.einsum("nmi,nmj->nij", T, T) / M - np.einsum("ni,nj->nij", T.mean(1), T.mean(1))
    eps = 1e-6 * np.trace(C0, axis1=1, axis2=2).mean() / k
    L = INV(C0 + eps * I)
    h = np.einsum("nij,nj->ni", L, T.mean(1))
    Jc, out = J @ c.ravel(), []
    c0 = c.ravel() @ Jc

    def glob(b, L, h):
        A = b * J.copy()
        A.reshape(n, k, n, k)[idx, :, idx, :] += L
        R = np.linalg.cholesky(A)
        Ri = np.linalg.solve(R, np.eye(n * k))
        S = Ri.T @ Ri
        v = b * Jc + h.ravel()
        return S, S @ v, 0.5 * v @ (S @ v) - np.log(np.diag(R)).sum() + 0.5 * n * k * np.log(2 * np.pi) - 0.5 * b * c0

    def site(P, m, L, h):
        """Exact sum over the candidates of every column; returns log Z of the column, its mean, and the matching Gaussian influence."""
        Lc, hc = P - L, np.einsum("nij,nj->ni", P, m) - h
        e = -0.5 * ((T @ Lc) * T).sum(2) + np.einsum("nmi,ni->nm", T, hc)
        top = e.max(1)
        p = np.exp(e - top[:, None])
        z = p.sum(1)
        p /= z[:, None]
        mt = np.einsum("nm,nmi->ni", p, T)
        Pt = INV((T * p[:, :, None]).transpose(0, 2, 1) @ T - mt[:, :, None] * mt[:, None, :] + eps * I)
        return (top + np.log(z)).sum(), mt, Pt - Lc, np.einsum("nij,nj->ni", Pt, mt) - hc

    size = np.sqrt((T**2).sum(2).mean() * n)
    for b in betas:
        start, done = (L, h), False
        for d, most in ((0.5, 80), (0.2, 160), (0.07, 400)):  # from the last converged state, with smaller and smaller steps
            (L, h), least = start, np.inf
            for it in range(most):
                try:
                    S, m, lz = glob(b, L, h)
                    V, m = S.reshape(n, k, n, k)[idx, :, idx, :], m.reshape(n, k)
                    P = INV(V)
                    ls, mt, Ln, hn = site(P, m, L, h)
                except np.linalg.LinAlgError:
                    break
                res = np.sqrt(((mt - m) ** 2).sum()) / size
                done, least = res < tol, min(res, least)
                if done or not res < max(20 * least, 0.3):
                    break
                L, h = (1 - d) * L + d * Ln, (1 - d) * h + d * hn
            if done:
                break
        if not done:
            break
        sg, ld = np.linalg.slogdet(P)
        lz += ls - (0.5 * np.einsum("ni,nij,nj->", m, P, m) - 0.5 * ld.sum() + 0.5 * n * k * np.log(2 * np.pi)) + copies
        r = m.ravel() - c.ravel()
        E = 0.5 * (r @ J @ r + (J * S).sum())
        out.append((b, -lz / b, E, (lz + b * E) / n / np.log(2), res))
        if out[-1][3] < stop:
            break
    return np.array(out)


def limit(o, n):
    """max of F. If the iteration stops converging while the entropy is still positive, continue the entropy linearly in log beta
    (last three points) down to zero and add the integral of S / beta^2. Returns the value and the added part."""
    S = o[-1, 3]
    if S <= 0.02:
        return o[:, 1].max(), 0.0
    g = -np.polyfit(np.log(o[-3:, 0]), o[-3:, 3], 1)[0]
    u = np.linspace(0, S / max(g, 1e-3), 400)
    add = n * np.log(2) * np.trapezoid((S - g * u) * np.exp(-u), u) / o[-1, 0]
    return o[-1, 1] + add, add


def test():
    rng = np.random.default_rng(0)
    n, M, k = 6, 8, 3  # 8^6 keys: exhaustive
    for name, mix in (("independent columns", 0.0), ("coupled", 1.0), ("strongly coupled", 5.0)):
        a, b, w = [], [], 0
        for t in range(24):
            A = rng.standard_normal((n * k, n * k // 2)) * np.sqrt(mix)
            J = np.eye(n * k) + A @ A.T / (n * k // 2)
            c, T = rng.standard_normal((n, k)) * 0.7, rng.standard_normal((n, M, k))
            E = np.zeros(1)
            X = np.zeros((1, 0, k))
            for j in range(n):
                X = np.concatenate([np.repeat(X, M, 0), np.tile(T[j], (len(X), 1))[:, None]], 1)
            R = X.reshape(len(X), -1) - c.ravel()
            a.append(0.5 * np.einsum("ij,ij->i", R @ J, R).min())
            o = free_energy(J, c, T, np.geomspace(0.05, 60, 30))
            b.append(limit(o, n)[0]); w += len(o)
        a, b = np.array(a), np.array(b)
        print(f"{name:20s} exhaustive min D {a.mean():.4f}  estimate {b.mean():.4f}  ratio {b.mean() / a.mean():.3f}  per-table rms gap {np.sqrt(((b - a) ** 2).mean()):.4f}  converged betas {w / 24:.1f}/30")


def ground(J, c, C, D0, tol=1e-3, copies=0.0):
    """min over the common scale of max over beta of F. C: candidates, shared (M,k) or per column (n,M,k)."""
    n, r = len(c), np.sqrt((c**2).mean() / (C**2).mean())
    B = np.geomspace(60, 30000, 22) / D0

    def F(la):
        o = free_energy(J, c, np.broadcast_to(np.exp(la) * r * C, (n, *C.shape[-2:])), B, tol=tol, stop=-0.02, copies=copies)
        f, add = limit(o, n)
        return f, add / D0, o[-1, 3]

    las = [-1.2, -0.8, -0.4]
    v = {l: F(l) for l in las}
    for _ in range(5):  # widen until the minimum is inside
        l = min(v, key=lambda l: v[l][0])
        if l not in (min(v), max(v)):
            break
        l = round(l + (0.4 if l == max(v) else -0.4), 3)
        v[l] = F(l)
    l = min(v, key=lambda l: v[l][0])
    q = np.polyfit([l - 0.4, l, l + 0.4], [v[round(l + d, 3)][0] for d in (-0.4, 0, 0.4)], 2)
    return (q[2] - q[1] ** 2 / (4 * q[0])) / D0, -q[1] / (2 * q[0]), v[l][1], v[l][2]


def real(name, how, seed, M, tables, kind="U"):
    from coords import setting
    from margin_keys import make
    from pair_theory import Noise

    P = setting(name, how, seed)[4]
    N = Noise(P.H, P.W0)
    J, c = (N.U * N.l) @ N.U.T, P.W0 @ N.B
    R = np.array([ground((J + J.T) / 2, c, make(kind, M, 91_000 + t)[0].astype(float) @ N.B, N.D0) for t in range(tables)])  # fresh tables, never searched
    print(name, how, seed, "M", M, f"D/D0 {R[:, 0].mean():.4f} sd {R[:, 0].std(ddof=1):.4f} log scale {R[:, 1].mean():.2f} extrapolated part of D/D0 {R[:, 2].max():.4f} last entropy {R[:, 3].max():.2f}{"" if kind == "U" else " table " + kind}", flush=True)


def table(f, files):
    from pathlib import Path

    from functools import lru_cache

    from column_bits import bits as slow

    bits = lru_cache(None)(slow)

    here, C, meas = Path(__file__).parent, {}, {}
    for l in open(here / "used_bits_curves.txt"):
        q = l.split()
        C.setdefault(tuple(q[:3]), []).append([float(v) for v in q[3:6]])
    for g in files or ("coords_measured.txt", "choices_measured.txt", "choices24_measured.txt"):
        for l in open(here / g) if (here / g).exists() else []:
            q = l.split()
            k = (*q[:3], int(q[4]) if q[3] == "M" else 93)
            q = q[q.index("measured") :]
            meas[k] = float(q[2]), float(q[6])
    A = []
    for l in sorted(open(f), key=lambda l: (int(l.split()[4]), l)):
        q = l.split()
        k, M, D = tuple(q[:3]), int(q[4]), float(q[6])
        c = np.array(sorted(C[k]))
        e_of = lambda D: np.interp(-np.log(D), -np.log(c[:, 1]), c[:, 2])
        b, old = np.interp(-np.log(D), -np.log(c[:, 1]), c[:, 0]), np.interp(bits(M)[0], c[:, 0], c[:, 2])
        t = f"M {M:3d} {' '.join(k):20s} D/D0 {D:.3f} bits {b:.2f} (b(M) {bits(M)[0]:.2f}) error {e_of(D):.2f}"
        if (*k, M) in meas:
            e, d = meas[(*k, M)]
            A.append((D / d, e_of(D) / e, old / e))
            t += f" | measured D/D0 {d:.3f} error {e:.2f} | ratio D {A[-1][0]:.2f} error {A[-1][1]:.2f}, with b(M) {A[-1][2]:.2f}"
        print(t)
    if A:
        A = np.array(A)
        for i, n in enumerate(("D", "error", "error with b(M)")):
            print(f"{n}: ratio {A[:, i].min():.2f}-{A[:, i].max():.2f}, rms log ratio {np.sqrt((np.log(A[:, i]) ** 2).mean()):.3f}, within 0.8-1.25 {((A[:, i] > 0.8) & (A[:, i] < 1.25)).sum()}/{len(A)}")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    elif sys.argv[1] == "table":
        table(sys.argv[2], sys.argv[3:])
    else:
        real(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), *sys.argv[7:])
