"""Does choosing keys with the margins in mind lower the error? Same tables, same bits; only the objective changes (section 23).
python margin_keys.py tune FEATURES | run FEATURES KIND TABLES LAMBDA | judge"""
import ctypes
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import pair_theory  # noqa: F401  (path and thread settings)
import data
from search import HERE, Problem, weights
from stage1_pilot import make

STARTS, SWEEPS, WORKERS = 12, 5000, 3
so = HERE / "work" / "margin_search.so"
src = Path(__file__).with_name("margin_search.cpp")


def engine():
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffast-math", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    f = ctypes.CDLL(str(so)).margin_search
    F, I, D = np.ctypeslib.ndpointer(np.float32, flags="C"), ctypes.c_int, ctypes.c_double
    f.argtypes, f.restype = [I, I, F, F, F, F, F, F, F, D, I, D, D, D, ctypes.c_uint64, np.ctypeslib.ndpointer(np.int32, flags="C"), ctypes.POINTER(D)], D
    return f


class Lab:
    def __init__(self, name):
        self.f, self.name = engine(), name
        self.X, self.y, self.V, self.v = data.load(name)
        self.P = Problem(self.X, self.y)
        self.mu = np.stack([self.X[self.y == c].astype(float).mean(0) for c in range(10)], 1)
        A = self.P.W0.T @ self.mu
        t = np.diag(A)[:, None] - A.T  # teacher's margins [sent, other]
        self.it = np.ascontiguousarray(np.where(np.eye(10) > 0, 0, 1 / np.where(t > 0, t, 1)), np.float32)
        self.pr = np.ascontiguousarray(np.bincount(self.y) / len(self.y), np.float32)
        self.T = (9e-3, 6e-4) if name == "fashion_pca" else (3e-3, 2e-4)  # the temperatures of exp01

    def key(self, C, lam, seed):
        out = []
        for s in range(STARTS):
            x = np.random.default_rng([seed, s]).integers(0, C.shape[1], 57).astype(np.int32)
            a = ctypes.c_double(float(np.sqrt((self.P.W0**2).mean())))
            E = self.f(57, C.shape[1], C, self.P.G, self.P.S, np.ascontiguousarray(self.P.W0, np.float32), np.ascontiguousarray(self.mu, np.float32), self.it, self.pr, lam, SWEEPS, self.T[0] * (1, 10 / 3)[s % 2], self.T[1], 4e-3, 1000 * seed + s, x, a)
            out.append((E, x, a.value))
        return min(out, key=lambda q: q[0])

    def measure(self, C, x):
        W = weights(C, x).astype(float)
        A = W.T @ self.mu
        return 100 * ((self.V @ W).argmax(1) != self.v).mean(), 100 * ((self.X @ W).argmax(1) != self.y).mean(), (A.argmax(0) != np.arange(10)).sum(), self.P.quad(W)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "tune":
        lab = Lab(sys.argv[2])
        for lam in (map(float, sys.argv[3:]) if len(sys.argv) > 3 else (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)):
            with ThreadPoolExecutor(WORKERS) as ex:
                r = np.array(list(ex.map(lambda t: (lambda C: lab.measure(C, lab.key(C, lam, t)[1]))(make("U", 93, 41_000 + t)), range(10))))
            print(f"{lab.name} lambda {lam}: fit error {r[:, 1].mean():.2f}%, class means wrong {r[:, 2].mean():.2f} of 10, D {r[:, 3].mean():.4f} (engine of exp01 on these tables {np.load(data.CACHE / f'{lab.name}_pilot_U_93.npz')['D'].min(1)[:10].mean():.4f})", flush=True)
    elif mode == "run":
        lab, kind, T, lam = Lab(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
        first = 10_000 if lab.name == "mnist" else 50_000

        def one(t):
            C = make(kind, 93, first + t)
            k0, k1 = lab.key(C, 0.0, t), lab.key(C, lam, t)
            ce = lab.P.refine(C, k0[1], k0[2], 6, 300, t)
            return [lab.measure(C, q) for q in (k0[1], k1[1], ce[1])]

        with ThreadPoolExecutor(WORKERS) as ex:
            np.savez(data.CACHE / f"margin_{lab.name}_{kind}.npz", r=np.array(list(ex.map(one, range(T)))), lam=lam)
    else:
        rng = np.random.default_rng(0)
        for name in ("fashion_pca", "mnist"):
            f = ("mainA_{}", "") if name == "mnist" else (name + "_main_{}_93", "")
            for kind in "PU":
                p = data.CACHE / f"margin_{name}_{kind}.npz"
                if not p.exists():
                    continue
                r = np.load(p)["r"]
                old = np.load(data.CACHE / (f[0].format(kind) + ".npz"))["D"].min(1)[: len(r)].mean()
                print(f"{name} {kind}, {len(r)} tables (D of the saved keys {old:.4f})")
                for i, tag in enumerate(("D only", "D + margins", "cross-entropy")):
                    d = r[:, i, 0] - r[:, 0, 0]
                    b = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
                    print(f"   {tag:14s} validation error {r[:, i, 0].mean():6.2f}% (against D only {d.mean():+.2f} [{b[0]:+.2f}, {b[1]:+.2f}]), keys with a class mean wrong {100 * (r[:, i, 2] > 0).mean():3.0f}%, D {r[:, i, 3].mean():.4f}")
