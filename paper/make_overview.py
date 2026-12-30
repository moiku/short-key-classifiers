"""Figure 1 (overview of all claims) and the 660 x 295 px graphical abstract for the submission form.
uv run python paper/make_overview.py
(a) real overflow table; (b) the 18 test conditions; (c) toy problem with two columns, solved exactly;
(d) measured errors with and without the two restrictions."""
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import make_figures as mf
from make_figures import COL, INK, MARK, OUT, SUB, rows, test

A, B = "#5a3d9a", "#bba9e0"  # good / bad choice: dark / light, apart from the colours of the data sets
bare = lambda a: (a.grid(False), a.set_xticks([]), a.set_yticks([]), [s.set_visible(False) for s in a.spines.values()])


def key_panel(a):
    key = "Short"
    T = lambda c: np.array([(lambda v: v - 2**64 if v >= 2**63 else v)(pow(c, e, 2**64)) for e in range(11, 21)], float) / 2**63
    bare(a)
    a.set(xlim=(0, 25), ylim=(-1.9, 6.4))
    im = dict(cmap="PuOr", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    for i, c in enumerate(key):
        y = 5 - i
        a.text(1.4, y, c, ha="center", va="center", family="monospace", fontsize=11, weight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#999999", lw=0.8))
        a.annotate("", (7.8, y), (2.6, y), arrowprops=dict(arrowstyle="->", color=SUB, lw=0.9))
        a.imshow(T(ord(c))[None], extent=(8, 24, y - 0.4, y + 0.4), **im)
    a.text(5.2, 5.25, r"$u^{\,11..20}$", ha="center", va="bottom", fontsize=7.5, color=SUB)
    a.text(1.4, 0.15, "⋮", ha="center", va="center", color=SUB); a.text(16, 0.15, "⋮", ha="center", va="center", color=SUB)
    a.text(1.4, -0.65, "57 char.", ha="center", va="center", fontsize=7.5)
    a.text(16, -0.65, "57 columns × 10 class weights", ha="center", va="center", fontsize=7.5)
    a.text(12.5, -1.55, "6.5 bits per column, 0.65 per weight", ha="center", va="center", fontsize=8, weight="bold")


def toy():
    """Two columns with one weight each, 8 candidates per column, D = (w - t)' H (w - t) / 2, correlation 0.9."""
    H, t = np.array([[1, 0.9], [0.9, 1]]), np.array([0.25, 0.22])
    c = np.array([-1.25, -0.95, -0.6, -0.2, 0.62, 0.85, 1.1, 1.35])
    D = lambda w: 0.5 * np.einsum("...i,ij,...j", w - t, H, w - t)
    W = np.stack(np.meshgrid(c, c, indexing="ij"), -1)
    i, s = np.unravel_index(D(W).argmin(), (8, 8)), [np.abs(c - x).argmin() for x in t]
    return t, c, D, W, W[i], np.array([c[s[0]], c[s[1]]])


def cooperation(a, small=False):
    t, c, D, W, J, S = toy()
    g = np.linspace(-1.5, 1.6, 300)
    X, Y = np.meshgrid(g, g)
    Z = D(np.stack([X, Y], -1))
    a.contour(X, Y, Z, levels=np.unique([D(J), 0.08, D(S), 0.6, 1.2]), colors="#bbbbbb", linewidths=0.8)
    a.plot(*W.reshape(-1, 2).T, "o", color="#999999", ms=2.6)
    a.plot(*t, "*", color=INK, ms=11, zorder=4); a.plot(*J, "o", color=A, ms=9, mec="white", zorder=5); a.plot(*S, "s", color=B, ms=8, mec="white", zorder=5)
    a.grid(False); a.set(xlim=(-1.5, 1.6), ylim=(-1.5, 1.6), xticks=[], yticks=[], xlabel="weight of column 1", ylabel="weight of column 2")
    return D(S) / D(J)


def pairs(a, P, size=7.5, w=0.36):
    """Horizontal bars, restricted (orange) above relaxed (blue); P: label, restricted, relaxed."""
    for i, (label, x, y) in enumerate(P):
        for q, v, c in ((-w / 2, x, B), (w / 2, y, A)):
            a.barh(i + q, v, w * 0.92, color=c)
            a.text(v + 1, i + q, f"{v:.0f}", va="center", ha="left", fontsize=size)
    a.set(yticks=range(len(P)), ylim=(len(P) - 0.5, -0.5), xlim=(0, 1.13 * max(v for p in P for v in p[1:])))
    a.set_yticklabels([p[0] for p in P], fontsize=size)
    a.grid(False); a.tick_params(length=0); a.set_xticks([])


def prediction(a, ms=6):
    lim = (4, 90); g = np.array(lim)
    a.fill_between(g, g * 0.8, g * 1.25, color="#efefef", lw=0, zorder=0); a.plot(g, g, color=SUB, lw=1, zorder=1)
    for d, h, M, p, m, *_ in rows[:18]:
        a.plot(m, p, MARK[h], color=COL[d], ms=ms, mec="white", mew=0.8, zorder=3)
    a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="error of the key found (%)", ylabel="predicted, no key (%)")
    tk = (5, 10, 20, 40, 80)
    for x in (a.xaxis, a.yaxis):
        x.set_major_locator(plt.FixedLocator(tk)); x.set_major_formatter(plt.FixedFormatter([str(k) for k in tk])); x.set_minor_locator(plt.NullLocator())
    a.plot([], [], "o", color=COL["mnist"], label="MNIST"); a.plot([], [], "o", color=COL["fashion"], label="Fashion-MNIST")
    a.legend(loc="upper left", fontsize=7.5, handletextpad=0.1, borderaxespad=0.1)


e = lambda j: test[j][0]
J, S = e("mnist:own:0:93:U:joint"), e("mnist:own:0:93:U:separate")
U = lambda d: (e(f"{d}:pca_unit:0:93:U:joint"), e(f"{d}:pca_unit_tuned:0:93:U:joint"))
TH = Path(__file__).parents[1] / "experiments/theory01"
word = lambda f, start: next(float(l.split("measured error ")[1].split()[0]) for l in open(TH / f) if l.startswith(start))
BITS = lambda d: (word("coords_measured.txt", f"{d} pca 0 "), word("allocate_measured.txt", f"{d} pca 0 m:"))  # validation images


def overview():
    fig, ax = plt.subplots(2, 2, figsize=(6.5, 5.3))
    (a, d), (b, c) = ax
    key_panel(a); r = cooperation(b); prediction(d)
    pairs(c, [("one scale\nMNIST, test", *U("mnist")), ("one scale\nFashion, test", *U("fashion")), ("equal bits\nMNIST, val.", *BITS("mnist")), ("equal bits\nFashion, val.", *BITS("fashion"))])
    a.set_title("(a) a short key picks all the weights", loc="left", fontsize=9)
    b.set_title("(c) why it works: joint choice", loc="left", fontsize=9)
    c.set_title("(d) two costs, error (%)", loc="left", fontsize=9)
    d.set_title("(b) error predicted before any search", loc="left", fontsize=9)
    H = [plt.Line2D([], [], marker=m, ls="", color=k, ms=s, label=l) for m, k, s, l in (("*", INK, 9, "target"), ("o", A, 7, "best joint choice"), ("s", B, 6, "best separate choices"))]
    b.legend(handles=H, loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", handletextpad=0.2, borderpad=0.2)
    b.text(0.02, 0.03, f"57 features, MNIST error\njoint: {J:.0f}%   separate: {S:.0f}%", transform=b.transAxes, ha="left", va="bottom", fontsize=7.5, bbox=dict(fc="white", ec="none", alpha=0.92, pad=1.5))
    c.set_xlim(0, 88)
    c.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=k) for k in (B, A)], labels=["restricted", "relaxed"], loc="center right", fontsize=7.5)
    d.text(0.97, 0.06, "18 test conditions\npredicted / measured: 0.83–1.03", transform=d.transAxes, ha="right", va="bottom", fontsize=7.5)
    fig.tight_layout(h_pad=1.4, w_pad=1.6)
    fig.savefig(OUT / "overview.pdf")
    print("toy: separate / joint distortion %.1f" % r)


def abstract(W=660, H=295):
    fig, (b, a) = plt.subplots(1, 2, figsize=(W / 100, H / 100), gridspec_kw={"width_ratios": [1, 1.0]})
    prediction(b, 6.5)
    b.set_title("Error predicted without the key", loc="left", fontsize=10); a.set_title("Why a short key works; two costs", loc="left", fontsize=10)
    b.set_xlabel("measured error (%)", fontsize=9); b.set_ylabel("predicted (%)", fontsize=9); b.tick_params(labelsize=8.5); b.legend(loc="upper left", fontsize=9, handletextpad=0.1, borderaxespad=0.1)
    pairs(a, [("characters\nchosen", S, J), ("scale", *U("mnist")), ("bits per\ncolumn", *BITS("mnist"))], size=9, w=0.4)
    a.set_xlim(0, 100); a.set_xlabel("MNIST error (%)", fontsize=9)
    for i, (x, y) in enumerate((("separately", "jointly"), ("shared", "tuned"), ("equal", "by importance"))):
        for q, v, t in ((-0.2, (S, U("mnist")[0], BITS("mnist")[0])[i], x), (0.2, (J, U("mnist")[1], BITS("mnist")[1])[i], y)):
            a.text(v + 9, i + q, t, va="center", ha="left", fontsize=9, color=SUB)
    fig.tight_layout(pad=0.5, w_pad=1.2)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=300)
    img = Image.open(buf).convert("RGB").resize((W, H), Image.LANCZOS)
    for q in range(95, 40, -5):
        out = io.BytesIO(); img.save(out, format="JPEG", quality=q, optimize=True)
        if out.tell() < 45_000:
            break
    (OUT.parent / "graphical_abstract.jpg").write_bytes(out.getvalue()); print("graphical abstract", out.tell(), "bytes, quality", q)


overview(); abstract()
