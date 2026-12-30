"""Candidate tables, always shaped (columns d, candidates M, classes K). Highest score wins."""
import itertools

import numpy as np

PRINTABLE = np.array([c for c in range(32, 127) if c not in (34, 92)], dtype=np.int64)


def power(d, codes=PRINTABLE, K=10, start=11):
    with np.errstate(over="ignore"):
        w = np.asarray(codes, np.int64)[:, None] ** np.arange(start, start + K, dtype=np.int64)
    return _finish(np.broadcast_to(-w.astype(float), (d, *w.shape)))  # argmin -> argmax


def uniform(d, M, rng, K=10, shared=True):
    t = rng.uniform(-1, 1, (1 if shared else d, M, K))
    return _finish(np.broadcast_to(t, (d, M, K)))


def gauss(d, M, rng, K=10):
    return _finish(rng.standard_normal((d, M, K)))


def signs(d, K=10):
    t = np.array(list(itertools.product((-1.0, 1.0), repeat=K)))
    return _finish(np.broadcast_to(t, (d, *t.shape)))


def _finish(t):
    """Remove the per-candidate class mean (no effect on decisions); one global scale."""
    t = t - t.mean(-1, keepdims=True)
    return np.ascontiguousarray(t / np.sqrt((t**2).mean()), dtype=np.float32)
