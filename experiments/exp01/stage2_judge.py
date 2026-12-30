"""Pre-registered decision for Q1, written before any main-run result was read. Plan 01, section 8."""
import numpy as np
from scipy.stats import t as student

from data import CACHE

SLOPE, SLOPE_SE = -0.00471, 0.00039  # d log D / d bit, pilot (best of 40)
CHAR = np.log2(93)


def compare(a, b, level=0.90, draws=400_000, seed=0):
    """Difference a - b of mean log D, and in bits (positive: a is better), with intervals."""
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se, df = np.sqrt(va + vb), (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    rng, q = np.random.default_rng(seed), [(1 - level) / 2, (1 + level) / 2]
    # slope from 30 pilot tables and 2 fitted parameters: 28 degrees of freedom
    bits = (d + se * rng.standard_t(df, draws)) / (SLOPE + SLOPE_SE * rng.standard_t(28, draws))
    return d, d + se * student.ppf(q, df), d / SLOPE, np.quantile(bits, q)


if __name__ == "__main__":
    D = {k: np.load(CACHE / f"mainA_{k}.npz")["D"] for k in "PUIG"}
    assert all(v.shape == (200, 40) and np.isfinite(v).all() for v in D.values())
    L = {k: np.log(v.min(1)) for k, v in D.items()}
    for k, v in L.items():
        print(f"{k}: D {np.exp(v.mean()):.5f}  sd of log D {100 * v.std(ddof=1):.2f}%")
    for a, b in ["PU", "IU", "GI", "GU"]:
        d, ci, bit, cb = compare(L[a], L[b])
        print(f"{a}-{b}: {100 * d:+.2f}% [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] = {bit:+.2f} bit [{cb[0]:+.2f}, {cb[1]:+.2f}] (90% intervals)")
        if a + b == "PU":
            v = "same in practice" if max(abs(cb)) <= CHAR else "different" if min(cb) > CHAR or max(cb) < -CHAR else "undecided"
            print(f"   Q1 (margin +-{CHAR:.2f} bit): {v}")
    for n in (10, 20, 40):
        g = [np.log(D[k].reshape(200, 40 // n, n).min(2)).mean() for k in "PU"]
        print(f"best of {n}: P-U {100 * (g[0] - g[1]):+.2f}%")
