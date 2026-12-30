"""How much do the coupled predictions depend on the extrapolation of the entropy? The same tables and iterations as finite_choice.py real;
only the rule that continues the entropy to zero changes. No image beyond the training images, no key.
python extrapolation.py run DATASET COORDS SEED M   -> one line per rule      python extrapolation.py table FILE"""
import sys
from pathlib import Path

import numpy as np

import finite_choice as fc

HERE = Path(__file__).parent


def rule(points, curve):
    def limit(o, n):
        S = o[-1, 3]
        if S <= 0.02:
            return o[:, 1].max(), 0.0
        if not points:  # no continuation: F at the last converged temperature, a lower value
            return o[:, 1].max(), 0.0
        l, s = np.log(o[-points:, 0]), o[-points:, 3]
        if curve == "linear":  # S falls linearly in log beta (the rule of the paper, with 3 points)
            g = max(-np.polyfit(l, s, 1)[0], 1e-3)
            u = np.linspace(0, S / g, 400)
            v = S - g * u
        else:  # S falls exponentially in log beta: never reaches zero, slower
            g = max(-np.polyfit(l, np.log(s), 1)[0], 1e-3)
            u = np.linspace(0, 12, 2000)
            v = S * np.exp(-g * u)
        add = n * np.log(2) * np.trapezoid(v * np.exp(-u), u) / o[-1, 0]
        return o[-1, 1] + add, add

    return limit


RULES = {"linear 3 (paper)": (3, "linear"), "linear 2": (2, "linear"), "linear 5": (5, "linear"), "exponential 3": (3, "exp"), "none": (0, "")}


def ground(J, c, C, D0, limit, free_energy):
    """fc.ground with another rule. A scale at which not even the first temperature converges is skipped (never the case for the rule of
    the paper); if it is next to the best scale, the best value on the grid is taken instead of the parabola."""
    n, r = len(c), np.sqrt((c**2).mean() / (C**2).mean())
    B, v = np.geomspace(60, 30000, 22) / D0, {}

    def F(la):
        o = free_energy(J, c, np.broadcast_to(np.exp(la) * r * C, (n, *C.shape[-2:])), B, tol=1e-3, stop=-0.02)
        return limit(o, n) if len(o) else (np.inf, 0.0)

    for l in (-1.2, -0.8, -0.4):
        v[l] = F(l)
    for _ in range(5):
        l = min(v, key=lambda l: v[l][0])
        if l not in (min(v), max(v)):
            break
        l = round(l + (0.4 if l == max(v) else -0.4), 3)
        v[l] = F(l)
    l = min(v, key=lambda l: v[l][0])
    y = [v[round(l + d, 3)][0] if round(l + d, 3) in v else np.inf for d in (-0.4, 0, 0.4)]
    if not np.isfinite(y).all():
        return y[1] / D0, v[l][1] / D0, 1
    q = np.polyfit([l - 0.4, l, l + 0.4], y, 2)
    return (q[2] - q[1] ** 2 / (4 * q[0])) / D0, v[l][1] / D0, 0


def run(name, how, seed, M):
    from coords import setting
    from margin_keys import make
    from pair_theory import Noise

    P = setting(name, how, seed)[4]
    N = Noise(P.H, P.W0)
    J, c = (N.U * N.l) @ N.U.T, P.W0 @ N.B
    J, slow, out = (J + J.T) / 2, fc.free_energy, {r: [] for r in RULES}
    for t in range(3):
        C, seen = make("U", M, 91_000 + t)[0].astype(float) @ N.B, {}

        def free_energy(J, c, T, B, **k):  # the iterations do not depend on the rule: keep them
            key = round(float(np.abs(T).sum()), 6)
            if key not in seen:
                seen[key] = slow(J, c, T, B, **k)
            return seen[key]

        for r, a in RULES.items():
            out[r].append(ground(J, c, C, N.D0, rule(*a), free_energy))
    for r, v in out.items():
        v = np.array(v)
        print(name, how, seed, "M", M, f"D/D0 {v[:, 0].mean():.4f} extrapolated {v[:, 1].max():.3f} without parabola {int(v[:, 2].sum())} rule {r}", flush=True)


def table(f):
    C, meas, old = {}, {}, {}
    for l in open(HERE / "used_bits_curves.txt"):
        q = l.split()
        C.setdefault(tuple(q[:3]), []).append([float(v) for v in q[3:6]])
    for l in open(HERE / "final_scores.txt"):
        q = l.split()
        if l.startswith("T1 ") and q[2] == "predicted":
            d, h, s, M = q[1].split(":")[:4]
            meas[d, h, s, int(M)], old[d, h, s, int(M)] = float(q[5]), float(q[3])
    R = {}
    for l in open(f):
        q = l.split()
        k, c = (*q[:3], int(q[4])), np.array(sorted(C[tuple(q[:3])]))
        R.setdefault(l.split("rule ")[1].strip(), {})[k] = np.interp(-np.log(float(q[6])), -np.log(c[:, 1]), c[:, 2])
    base = R["linear 3 (paper)"]
    print("largest difference of the first rule from the frozen predictions: %.2f points" % max(abs(base[k] - old[k]) for k in base))
    for r, e in R.items():
        x = np.array([e[k] / meas[k] for k in e])
        d = {k: e[k] - base[k] for k in e}
        w = max(d, key=lambda k: abs(d[k]))
        print(f"{r:17s} conditions {len(x)} ratio {x.min():.2f}-{x.max():.2f} inside {((x >= 0.8) & (x <= 1.25)).sum()} | change of the prediction: largest {d[w]:+.1f} points ({' '.join(map(str, w))}), others up to {max([abs(v) for k, v in d.items() if k != w]):.1f}")


if __name__ == "__main__":
    table(sys.argv[2]) if sys.argv[1] == "table" else run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
