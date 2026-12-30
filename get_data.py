"""Download the image files into data/raw/ and check them against known SHA-256 sums. No image is part of this repository.
python get_data.py            training files only (enough for keys and predictions)
python get_data.py --test     also the test files"""
import hashlib
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).parent / "data/raw"
URL = {
    "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "fashion": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "kmnist": "http://codh.rois.ac.jp/kmnist/dataset/kmnist/",
    "qmnist": "https://raw.githubusercontent.com/facebookresearch/qmnist/master/",
}
SUMS = """
8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6 mnist/t10k-images-idx3-ubyte.gz
f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6 mnist/t10k-labels-idx1-ubyte.gz
440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609 mnist/train-images-idx3-ubyte.gz
3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c mnist/train-labels-idx1-ubyte.gz
346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073 fashion/t10k-images-idx3-ubyte.gz
67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5 fashion/t10k-labels-idx1-ubyte.gz
3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84 fashion/train-images-idx3-ubyte.gz
a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845 fashion/train-labels-idx1-ubyte.gz
edd7a857845ad6bb1d0ba43fe7e794d164fe2dce499a1694695a792adfac43c5 kmnist/t10k-images-idx3-ubyte.gz
20bb9a0ef54c7db3efc55a92eef5582c109615df22683c380526788f98e42a1c kmnist/t10k-labels-idx1-ubyte.gz
51467d22d8cc72929e2a028a0428f2086b092bb31cfb79c69cc0a90ce135fde4 kmnist/train-images-idx3-ubyte.gz
e38f9ebcd0f3ebcdec7fc8eabdcdaef93bb0df8ea12bee65224341c8183d8e17 kmnist/train-labels-idx1-ubyte.gz
43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375 qmnist/qmnist-test-images-idx3-ubyte.gz
9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06 qmnist/qmnist-test-labels-idx2-int.gz
"""

for line in SUMS.split("\n"):
    if not line:
        continue
    want, name = line.split()
    if "--test" not in sys.argv and "/train-" not in name:
        continue
    path = RAW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = path.read_bytes() if path.exists() else urllib.request.urlopen(URL[name.split("/")[0]] + path.name, timeout=120).read()
    if hashlib.sha256(blob).hexdigest() != want:
        sys.exit(f"{name}: unexpected content")
    path.write_bytes(blob)
    print("ok", name, flush=True)
