"""All data figures of the paper, drawn from the result files. uv run python paper/make_figures.py"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, OUT = Path(__file__).parents[1] / "experiments/theory01", Path(__file__).parent / "figures"
COL = {"mnist": "#257de0", "fashion": "#f47230", "kmnist": "#00b894"}
NAME = {"mnist": "MNIST", "fashion": "Fashion", "kmnist": "KMNIST (validation)"}
MARK = {"own": "o", "pca": "s", "pca_rot": "^"}
FEAT = {"own": "57 features", "pca": "PCA", "pca_rot": "rotated PCA"}
INK, SUB, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK, "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})

test, teacher = {}, {}
for l in open(R / "final_scores.txt"):
    q = l.split()
    if q[1] in ("qmnist50k", "test") and q[2] == "teacher" and q[0] not in test:
        test[q[0]], teacher[q[0]] = (float(q[5]), float(q[7])), float(q[3])
pred = {l.split()[0]: float(l.split()[1]) for l in open(R / "final_predictions.txt")}
val, vt = {}, {}  # KMNIST: validation images (section 39)
for l in open(R / "kmnist_measured.txt"):
    q = l.split()
    i = q.index("measured")
    k = (q[1], int(q[4]) if q[3] == "M" else 93)
    val[k], vt[k] = (float(q[i + 2]), float(q[i + 4])), float(q[q.index("teacher") + 1])
own = {}  # teacher's error on the training images on which the prediction counts errors
for l in open(R / "teacher_split.txt"):
    if " teacher: curve images " in l:
        q = l.split()
        own[":".join(q[0].split(":")[:3])] = float(q[4])
C3 = [("own", 0), ("pca", 0), ("pca_rot", 1)]
rows = [(d, h, M, pred[j], *test[j], teacher[j], own[f"{d}:{h}:{s}"]) for d in ("mnist", "fashion") for h, s in C3 for M in (16, 93, 256) for j in [f"{d}:{h}:{s}:{M}:U:joint"]]
rows += [("kmnist", h, M, pred[f"kmnist:{h}:{s}:{M}:U:joint"], *val[h, M], vt[h, M], own[f"kmnist:{h}:{s}"]) for h, s in C3 for M in (16, 93, 256)]


def scatter():
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.25))
    for a, sub, lim, t in ((ax[0], 0, (4, 90), "(a) error rate"), (ax[1], 1, (0.8, 70), "(b) error above the teacher")):
        g = np.array(lim)
        a.fill_between(g, g * 0.8, g * 1.25, color="#efefef", lw=0, zorder=0)
        a.plot(g, g, color=SUB, lw=1, zorder=1)
        for d, h, M, p, m, se, te, tc in rows:
            a.plot(m - sub * te, p - sub * tc, MARK[h], color=COL[d], ms=6.5, mec="white", mew=0.9, zorder=3)
        a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="measured (%)" if not sub else "measured (points)", ylabel="predicted (%)" if not sub else "predicted (points)")
        tk = (5, 10, 20, 40, 80) if not sub else (1, 3, 10, 30)
        for x in (a.xaxis, a.yaxis):
            x.set_major_locator(matplotlib.ticker.FixedLocator(tk)); x.set_major_formatter(matplotlib.ticker.FixedFormatter([str(k) for k in tk])); x.set_minor_locator(matplotlib.ticker.NullLocator())
        a.set_title(t, loc="left", fontsize=8.5)
    H = [plt.Line2D([], [], marker="o", ls="", color=COL[d], label=NAME[d], ms=6) for d in COL]
    F = [plt.Line2D([], [], marker=MARK[h], ls="", color=SUB, label=FEAT[h], ms=6) for h in MARK]
    fig.legend(handles=H + F, ncol=6, loc="lower center", fontsize=7.5, columnspacing=1.2, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "scatter.pdf")


def curves():
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.7), sharey=True)
    for a, d in zip(ax, COL):
        for h, _ in C3:
            q = [r for r in rows if r[0] == d and r[1] == h]
            a.plot([r[2] for r in q], [r[3] for r in q], color=COL[d], lw=1.6, zorder=2)
            a.errorbar([r[2] for r in q], [r[4] for r in q], [r[5] for r in q], fmt=MARK[h], color=COL[d], ms=6.5, mec="white", mew=0.9, elinewidth=1, zorder=3)
        t = [r[6] for r in rows if r[0] == d]
        a.axhspan(min(t), max(t), color="#dddddd", lw=0, zorder=0)
        a.text(*((13, np.mean(t)) if d == "mnist" else (256, min(t) - 0.8)), "teacher", ha="left" if d == "mnist" else "right", va="center" if d == "mnist" else "top", fontsize=7, color=SUB)
        a.set(xscale="log", xlabel="candidates per column, $M$", ylim=(0, 72), xlim=(12, 340))
        a.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([16, 93, 256])); a.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["16", "93", "256"])); a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.set_title(NAME[d] if d == "kmnist" else NAME[d] + " (test)", loc="left", fontsize=8.5)
    ax[0].set_ylabel("error rate (%)")
    F = [plt.Line2D([], [], marker=MARK[h], ls="", color=SUB, label=f"{FEAT[h]}, measured", ms=6) for h in MARK] + [plt.Line2D([], [], color=SUB, lw=1.6, label="predicted")]
    fig.legend(handles=F, ncol=4, loc="lower center", fontsize=7.5, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "curves.pdf")


def reasons():
    A, B = "#5a3d9a", "#bba9e0"
    sep = {tuple(l.split()[:2]): float(l.split()[5]) for l in open(R / "kmnist_separate.txt")}
    g = lambda d, h, w: test[f"{d}:{h}:0:93:U:{w}"][0]
    left = [(NAME[d].split()[0] + "\n" + n, g(d, h, "joint"), g(d, h, "separate")) for d in ("mnist", "fashion") for h, n in (("own", "57 feat."), ("pca", "PCA"))]
    left += [("KMNIST\n" + n, val[h, 93][0], sep["kmnist", h]) for h, n in (("own", "57 feat."), ("pca", "PCA"))]
    right = [(NAME[d].split()[0], g(d, "pca_unit_tuned", "joint"), g(d, "pca_unit", "joint")) for d in ("mnist", "fashion")]
    right += [("KMNIST", val["pca_unit_tuned", 93][0], val["pca_unit", 93][0])]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True, gridspec_kw={"width_ratios": [2, 1]})
    for a, D, lab, t in ((ax[0], left, ("chosen jointly", "chosen separately"), "(a) cooperation between columns"), (ax[1], right, ("column scales tuned", "one shared scale"), "(b) shared scale, whitened PCA")):
        for i, (n, x, y) in enumerate(D):
            for dx, v, c in ((-0.19, x, A), (0.19, y, B)):
                a.bar(i + dx, v, 0.34, color=c, lw=0)
                a.text(i + dx, v + 1, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", fontsize=7)
        a.set_xticks(range(len(D)), [r[0] for r in D], fontsize=7)
        a.grid(axis="x", visible=False); a.set_ylim(0, 95); a.tick_params(length=0)
        a.set_title(t, loc="left", fontsize=8.5)
        a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in zip((A, B), lab)], loc="upper right", ncol=2 if a is ax[0] else 1, fontsize=7.5, handlelength=0.9, handleheight=0.9)
    ax[0].set_ylabel("error rate (%)")
    fig.tight_layout()
    fig.savefig(OUT / "reasons.pdf")


if __name__ == "__main__":
    for f in (scatter, curves, reasons):
        f()
    x = np.array([(r[3] - r[7]) / (r[4] - r[6]) for r in rows]); y = np.array([r[3] / r[4] for r in rows])
    print("test ratio", y[:18].min(), y[:18].max(), "above teacher", x[:18].min(), x[:18].max(), ((x[:18] >= 0.8) & (x[:18] <= 1.25)).sum(), "KMNIST validation", y[18:].min(), y[18:].max(), x[18:].min(), x[18:].max())
