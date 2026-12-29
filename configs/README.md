# Shared experiment protocol

These are the shared settings used across all Pavia University open-set
experiments. Shared spatial indices are saved in `configs/splits.json` (`spatial_b30_buf3_seed81`).
The real-data runners audit them before fitting; see `ANOMALY_RUNS.md`.

## Scenarios

| Scenario | Stage | Withheld unknown class | Known classes |
| --- | --- | --- | --- |
| A | Primary | Bitumen (7) | All other 8 labeled classes |
| B | Primary | Painted metal sheets (5) | All other 8 labeled classes |
| C | Extension | Asphalt (1) | All other 8 labeled classes |
| D | Extension | Meadows (2) | All other 8 labeled classes |
| E | Extension | Gravel (3) | All other 8 labeled classes |

Each scenario withholds one class, leaving eight known classes (5 scenarios × 3 budgets × 3 seeds = 45 conditions, 225 method runs). The primary pair (A, B) contrasts a surface with a close known spectral counterpart (Bitumen vs. Asphalt) with a spectrally distinct material (Painted metal sheets). The three extension scenarios (C, D, E) were selected by a blind lowest-unused-class-ID rule without inspecting detector performance. Label 0 is unlabeled and never becomes the unknown class; withheld-class pixels never enter training or validation in their respective scenario.

## Spatial partition and sampling

| Setting | Value |
| --- | --- |
| Block dimensions | 30 x 30 pixels |
| Target train/validation/test proportions | 60% / 20% / 20% |
| Buffer width | 3 pixels |
| Fixed spatial seed | 81 |
| Experiment seeds | 0, 1, 2 |
| Training budgets | 10, 30, 100 labeled pixels per known class |
| Training totals per scenario | 80, 240, 800 |
| Validation samples | 100 per known class; 800 per scenario |

Save exact partition indices, excluded buffer pixels, block assignments,
buffer semantics, and a stable split identifier in the shared split artifact.
Both teammates must load that artifact instead of independently reconstructing
the split from percentages. Check class counts after buffering. Actual pixel
proportions may differ from the target allocation.

Keep the spatial partition fixed. Experiment seeds change training subsamples
and RF randomness. For a seed, the 10-sample training subset is contained in
the 30-sample subset, which is contained in the 100-sample subset, per class.
Validation sampling uses fixed seed 123, recorded with the shared
indices; validation samples remain unchanged across budgets and experiment
seeds. Report training and validation label counts separately.

## Method settings

| Method or operation | Shared setting |
| --- | --- |
| Random Forest | 100 trees; experiment seed controls randomness |
| Band scaling | StandardScaler fitted on budgeted known training samples |
| Global PCA | 95% explained training variance; no whitening |
| Centroid distance | Nearest known-class centroid, Euclidean distance in standardized PCA space |
| PCA unknownness score | Mean squared reconstruction error in standardized band space |
| RX | Global Ledoit-Wolf covariance in standardized 103-band space; relative diagonal ridge 1e-6 |
| Combined score | Known-validation z-score normalization; centroid/PCA weights 0.5 / 0.5 |
| Score direction | Higher means more unknown |
| Rejection threshold | Calibrated only on known validation data; at most 5% rejection |

For centroid distance, standardize input bands first, then apply PCA; do not
add another scaling or whitening step to the PCA coordinates. Share the same
fitted scaler/PCA with the reconstruction method. Record the actual retained
PCA dimension per run. The same RF predictions are used by all rejection
methods in a given run. No unknown/test data may fit preprocessing, models,
score normalization, or rejection thresholds.

## Evaluation and first integration run

Report unknown-detection AUROC, known-class macro-F1, unknown precision/recall,
and known-class false-rejection rate. Rejected known pixels count as errors.
Test false rejection is measured separately from the validation target.
Summarize variability across matching experiment seeds; keep scenarios and
budgets separate. Record settings, sample counts, split ID, and code version.

All 90 primary runs, 135 extended runs (225 total), and budget-30 post-hoc threshold-sensitivity and failure analyses are completed and archived under `results/spatial_b30_buf3_seed81/`.
