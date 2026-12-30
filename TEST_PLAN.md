# Plan of the single test run

English translation of the plan that was fixed on 30 December 2026, before any test file was opened. The original is in Japanese, in the private working repository.

## Procedure

1. Write the scoring program and rehearse it on the validation images. No test file is read.
2. Choose all keys from the training images only. Commit the hashes of the keys and the predictions below, and tag that state.
3. Open the test files and measure everything once. The program refuses to run if the result file exists.
4. Report failures too, and do not measure again. Only an error in the program may be corrected, keeping the reason and both values.

Teachers, features and PCA come from the 50,000 fitting images. Tables have uniform random entries (overflowing powers for T4 only): 24 tables from seed 71,000 on, never used before. Keys are chosen by the distortion D. The coupled estimate is the primary prediction. The uncoupled estimate is listed beside it and decides nothing.

## Data

| | primary test images | for reference |
|---|---|---|
| MNIST | the 50,000 additional QMNIST digits | the 10,000 MNIST test images |
| Fashion-MNIST | its 10,000 test images | |
| KMNIST | none (not part of any criterion) | its 10,000 test images |

The KMNIST test images are excluded because there is evidence that their distribution differs from that of the training images. We expected the predictions to miss there by a wide margin.

## Criteria

| | compared | conditions | criterion |
|---|---|---|---|
| **T1 (primary)** | predicted and measured error rate | 57 features, PCA, rotated PCA × MNIST, Fashion-MNIST × M = 16, 93, 256 (18) | at least 16 ratios in 0.8–1.25, and rank correlation at least 0.95 |
| T2 | keys chosen jointly and column by column | 57 features, PCA × 2 data sets, M = 93 | 57 features worse by at least 22 points and PCA by less than 10, on both data sets |
| T3 | column scales before and after tuning | whitened PCA × 2 data sets, M = 93 | better by at least 6 points on both |
| T4 | overflow tables | 57 features × 2 data sets, M = 93 | ratio in 0.8–1.25 on both |
| reference | one actual 57-character string per data set, MNIST test images, KMNIST test images | | none |

The main conclusion rests on T1 alone.

Predictions in percent (`final_predictions.txt`):

| | M = 16 | M = 93 | M = 256 |
|---|---:|---:|---:|
| MNIST, 57 features | 13.61 | 6.16 | 5.03 |
| MNIST, PCA | 56.74 | 35.37 | 30.52 |
| MNIST, rotated PCA | 33.89 | 19.88 | 16.00 |
| Fashion-MNIST, 57 features | 35.78 | 23.29 | 21.53 |
| Fashion-MNIST, PCA | 62.38 | 50.45 | 39.79 |
| Fashion-MNIST, rotated PCA | 29.44 | 21.00 | 19.45 |

T4: MNIST 6.03, Fashion-MNIST 23.09.

## Outcome

All four criteria were met (`final_scores.txt`). The limits of this success are discussed in the paper.
