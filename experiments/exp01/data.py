"""Data split and features. Only the official *training* files are ever opened here."""
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = {n: ROOT / "data/raw" / n for n in ("mnist", "fashion", "kmnist")}
CACHE = ROOT / "data/exp01"
SPLIT_SEED = 20261229
N_VAL_PER_10 = 10_000


def _read(path, skip):
    return np.frombuffer(gzip.open(path).read()[skip:], np.uint8)


def split_indices(y):
    """Stratified 50k/10k split; class proportions match to within one image."""
    rng = np.random.default_rng(SPLIT_SEED)
    val = []
    counts = np.bincount(y, minlength=10)
    quota = np.floor(counts * N_VAL_PER_10 / len(y)).astype(int)
    rest = counts * N_VAL_PER_10 / len(y) - quota
    quota[np.argsort(-rest)[: N_VAL_PER_10 - quota.sum()]] += 1
    for k in range(10):
        val.append(rng.permutation(np.flatnonzero(y == k))[: quota[k]])
    val = np.sort(np.concatenate(val))
    return np.setdiff1d(np.arange(len(y)), val), val


def cranmer57(images):
    d = np.gradient
    out = np.empty((len(images), 57))
    for i, x in enumerate(images.astype(float)):
        out[i] = np.fft.irfftn(x * np.array(d(d(x)))).T[:, :3].flat[:57]
    return out


def load(name="mnist"):
    """Return X_fit, y_fit, X_val, y_val. Rows are L2-normalised, which never changes a decision."""
    if name == "fashion_pca":  # first 57 principal components of the pixels, from the fit images only
        cache = CACHE / "fashion_pca57.npz"
        if not cache.exists():
            img = _read(RAW["fashion"] / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784) / 255.0
            y = _read(RAW["fashion"] / "train-labels-idx1-ubyte.gz", 8)
            fit, val = split_indices(y)
            mu = img[fit].mean(0)
            _, V = np.linalg.eigh(np.cov((img[fit] - mu).T))
            np.savez(cache, F=(img - mu) @ V[:, ::-1][:, :57], y=y, fit=fit, val=val)
        return _finish(np.load(cache))
    cache = CACHE / f"{name}_f57.npz"
    if not cache.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        img = _read(RAW[name] / "train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
        y = _read(RAW[name] / "train-labels-idx1-ubyte.gz", 8)
        fit, val = split_indices(y)
        np.savez(cache, F=cranmer57(img), y=y, fit=fit, val=val)
    return _finish(np.load(cache))


def _finish(z):
    F = z["F"] / np.linalg.norm(z["F"], axis=1, keepdims=True)
    F, y = F.astype(np.float32), z["y"].astype(np.int32)
    return F[z["fit"]], y[z["fit"]], F[z["val"]], y[z["val"]]
