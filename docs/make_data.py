"""Pack what the browser needs: the quadratic model, 10,000 images' features for the search and 10,000 others for the accuracy."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments/exp01"))
import data
from search import Problem

X, y, V, v = data.load("mnist")
P = Problem(X, y)
j = np.sort(np.random.default_rng(0).choice(len(X), 10_000, replace=False))
raw = data._read(data.RAW["mnist"] / "train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
_, val = data.split_indices(data._read(data.RAW["mnist"] / "train-labels-idx1-ubyte.gz", 8))
scale = (np.maximum(np.abs(X[j]).max(0), np.abs(V).max(0)) / 32767).astype(np.float32)
q = lambda A: np.round(A / scale).astype("<i2")
Z = np.linalg.pinv(P.R.astype(float)) @ P.S.astype(float) @ np.linalg.pinv(P.R.astype(float)).T
assert np.abs(P.R @ Z @ P.R.T - P.S).max() < 1e-4 * np.abs(P.S).max()
parts = dict(G=P.G, R=P.R, Z=Z, W0=P.W0, scale=scale)
parts = {k: np.ascontiguousarray(a, "<f4") for k, a in parts.items()} | dict(X=q(X[j]), V=q(V), y=y[j].astype(np.uint8), v=v.astype(np.uint8), img=raw[val[:60]])
buf, meta = b"", {}
for k, a in parts.items():
    buf += b"\0" * (-len(buf) % 4)
    meta[k] = dict(at=len(buf), n=int(a.size))
    buf += a.tobytes()
(HERE / "data/model.bin").write_bytes(buf)
(HERE / "data/meta.json").write_text(json.dumps(meta))
print(len(buf) / 1e6, "MB")
