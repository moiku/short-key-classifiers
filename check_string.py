"""Accuracy of the published 57-character string on the 10,000 MNIST test images (95.11% in the paper).
Program and string: Miles Cranmer, https://x.com/MilesCranmer/status/2137236204248764563
python get_data.py --test && python check_string.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "experiments/exp01"))
import data

KEY = b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"
W = np.array([[(v := pow(c, e, 2**64)) - (v >> 63 << 64) for e in range(11, 21)] for c in KEY], float)  # signed 64-bit overflow
d = data.RAW["mnist"]
X = data.cranmer57(data._read(d / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28))
y = data._read(d / "t10k-labels-idx1-ubyte.gz", 8)
print(f"accuracy {100 * ((X @ W).argmin(1) == y).mean():.2f}%")
