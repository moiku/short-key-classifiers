# Short-key classifiers

Code, frozen predictions, raw outputs and formal proofs for the paper

> Gendo Kumoi, *Why Classifiers from Short Keys Work: Predicting Their Error Without Key Search*, 2026. [arXiv:2612.48763](https://arxiv.org/abs/2612.48763)

A 57-character string can hold a digit classifier: every character, raised to ten powers in overflowing 64-bit integers, gives the ten weights of one feature. The paper predicts the error rate of the key with the smallest distortion without searching for it, and explains why such short keys work and what costs them accuracy.

**Try it: [put your own name into a key](https://moiku.github.io/short-key-classifiers/)** (runs in the browser; source in `docs/`).

## Setup

Python 3.13 with [uv](https://docs.astral.sh/uv/), and a C++ compiler (`c++`) for the key search. Developed on macOS (Apple silicon).

```bash
uv sync
uv run python get_data.py            # training images (add --test for the test images)
```

## Quick checks

These need no images:

```bash
uv run python paper/check_numbers.py   # recomputes numbers quoted in the text from the stored outputs
uv run python paper/make_tables.py     # Tables 1, 2, 4 and 5
uv run python paper/make_figures.py    # Figures 2 to 4
uv run python paper/make_overview.py   # Figure 1
shasum -a 256 -c experiments/theory01/final_sha256.txt   # the files frozen before the test
```

`uv run python check_string.py` reproduces the accuracy of the published string (needs the MNIST test images).

## Where things are

Run the scripts of `experiments/theory01/` inside that folder. Their first lines give the arguments, and the `.txt` files beside them are the stored outputs.

| paper | script |
|---|---|
| 4.1 curve from distortion to error | `column_bits.py`, `column_exact.py`, `used_bits.py`, `pair_theory.py` |
| 4.2 uncoupled estimate | `coords.py predict`, `uncoupled.py` |
| 4.3 coupled estimate | `finite_choice.py`; other rules of extrapolation: `extrapolation.py`; extrapolated part of each table: `extrapolated_share.py` |
| 5.1 key search on validation images | `coords.py measure`, `../exp01/engine.cpp`, `margin_search.cpp` |
| 5.3 test run | `final_test.py`, `final_compare.py`, `teacher_split.py`; plan in `TEST_PLAN.md` |
| 5.4 overflowing powers, 200 tables of each kind | `../exp01/stage2_main.py`, `stage2_judge.py`, `stage5_fashion.py`; error rates with `pair_theory.py judge` |
| 5.5 known formulas | `coords_baseline.py`, `coords_excess.py`, `simple_choices.py` |
| 6.1 joint against separate choice | `separate_keys.py`, `split_effects.py` |
| 6.2 shared scale | `split_effects.py`, `coords.py` with `_tuned` features |
| 6.3 bits cannot move | `chain_levels.py`, `importance.py`, `allocate.py` |
| 6.3 unequal bits and refinement combined | `allocate_refine.py` |
| 7 origin of the bias | `long_search.py`, `tempering.py` |
| Appendix B computing time | `timing.py` |
| Appendix A | `lean/` (Proposition 1), `theorem_check.py`, `gordon_bound.py`, `nested_vs_sidorenko.py` |

`data/exp01/sizes_*.npy` hold the tuned column scales. They were computed from the training images by `split_effects.py DATASET COORDS SEED full own` and are stored because the frozen program reads them.

Results can depend slightly on rounding, and so on the number of BLAS threads. With the default setting `allocate.py choose mnist pca 0` reproduced the stored allocation exactly. With one or two threads the bits of 2 or 6 of the 57 columns changed by one, the distortion by about 0.01%, and the predicted error rates by up to one point. The stored `allocate_*.json` are the ones used in the paper.

Feature names in the code: `own` = the 57 features, `pca`, `pca_rot` = rotated PCA, `pca_unit` = whitened PCA, `unit_rot` = whitened and rotated, `_tuned` = with tuned column scales. Kinds of tables: `P` = overflowing powers, `U` = one uniform table, `I` = independent uniform tables, `G` = Gaussian tables.

Some comments cite numbered sections or theorems of internal working notes, which are not part of this repository and do not match the numbering of the paper.

## The single test run

Keys, predictions, criteria and the scoring program were fixed before any test file was opened. This happened in a private working repository (commit `e967829`, tag `final-test-frozen`, 30 December 2026). Its history is not published, so the date cannot be verified from here. `final_sha256.txt` lists the hashes of the frozen files, and `final_test.py` is kept byte for byte, including a reference to an internal Japanese document. `python final_test.py score` refuses to run while `final_scores.txt` exists.

## Data and credits

- The 57 features, the overflowing powers and the published string are by [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563).
- Splitting and ramping the curvature in the search follows an idea of the public programs ajanraj/mnist and [paul-tian/mnist-154](https://github.com/paul-tian/mnist-154). The implementation here is new.
- "KMNIST Dataset" (created by CODH), adapted from "Kuzushiji Dataset" (created by NIJL and others), doi:10.20676/00000341, licensed under CC BY-SA 4.0.
- MNIST, Fashion-MNIST and QMNIST: see the references of the paper. The page in `docs/` contains 60 MNIST images and the features of 20,000; no other images are included.
- Claude (Anthropic) and Codex (OpenAI) assisted in writing the code and the proofs. The author checked all content and takes responsibility for it.

## License

MIT, see `LICENSE`.
