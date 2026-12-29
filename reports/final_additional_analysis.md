# Additional Scientific Validation and Failure Analysis

## Purpose

These analyses address the instructor's progress-report feedback
regarding score direction, threshold selection, unknown-class tuning,
and class-level score distributions.

## Scientific validity

The complete test suite contains 83 passing tests, including
17 additional tests covering scientific validity, threshold sensitivity,
and class-level failure analysis.

All anomaly scores retain their original direction: higher values
indicate greater unknownness. Scores are not reversed based on
test AUROC.

Models are fitted using known training samples. Fusion normalization
and rejection thresholds use known validation scores only.

## Experimental protocol

- Dataset: Pavia University
- Spatial split: spatial_b30_buf3_seed81
- Training budget: 30 labels per known class
- Training seeds: 0, 1, 2
- Validation labels: 800 per scenario
- Unknown classes: Bitumen, Painted metal sheets, Asphalt,
  Meadows, and Gravel
- Methods: RF confidence, centroid distance, PCA reconstruction,
  RX Mahalanobis, and combined score

All additional analyses are post-hoc and descriptive.
They are not used for model or threshold selection.

## Threshold sensitivity

Validation false rejection rate targets:

1%, 2.5%, 5%, 10%, and 20%.

The original 5% target remains the primary operating point.
Models and scores are held fixed across threshold targets.

The analysis contains 375 evaluation rows and 125 aggregated rows.
Every aggregated condition contains three training seeds.

### Main findings

- Painted metal sheets exhibit threshold-robust detection.
  RX achieves 100% unknown recall across the evaluated targets.

- Meadows exhibits threshold-sensitive detection.
  PCA recall increases from approximately 24.3% at the 5%
  validation target to 82.5% at the 20% target, accompanied
  by increased known-test false rejection.

- Bitumen and Asphalt exhibit insufficient score separation
  for several anomaly detection methods. Relaxing the threshold
  does not resolve these failures without substantial costs.

These observations distinguish operating-point limitations
from limitations in the underlying score distributions.

## Extended failure analysis

The analysis contains:

- 600 pairwise AUROC records
- 120 RF assignment records
- 600 missed-unknown assignment records

The pooled AUROC equals the known-class-size-weighted average
of the pairwise AUROCs.

All 75 reconstructed AUROC values agree with the corresponding
threshold sensitivity results within a tolerance of 1e-12.

Missed-unknown fractions also agree with one minus unknown recall.

### RF assignments before rejection

Mean fractions across three training seeds:

| Unknown class | Dominant RF assignment | Fraction |
|---|---|---:|
| Bitumen | Asphalt | 50.31% |
| Painted metal sheets | Bare soil | 62.85% |
| Asphalt | Bitumen | 62.06% |
| Meadows | Bare soil | 71.00% |
| Gravel | Self-blocking bricks | 61.35% |

These assignments describe classifier behavior before rejection,
rather than final open-set predictions.

### Pairwise AUROC findings

For Bitumen, PCA reconstruction achieves a pairwise AUROC
of only 0.0741 against Meadows.

For withheld Meadows, the lowest PCA pairwise AUROC is
0.7557 against Bare soil.

These results demonstrate that detection performance depends
on the score distributions of multiple known classes, not
only on the most spectrally similar material.

Spectral similarity provides a plausible interpretation,
but these descriptive analyses do not establish causality.

## Reproduction and platform differences

The additional experiments were executed on macOS ARM64.

At the budget-30, 5% primary operating point, non-RF detectors
(centroid distance, PCA reconstruction, RX Mahalanobis, and combined
score) match the archived Windows reference within floating-point
tolerance (`<= 1.11e-16`) for AUROC, unknown precision, unknown recall,
and known false rejection rate, with minor differences in thresholds
(`<= 4.76e-13`) and known macro-F1 (`<= 0.000892`, inherited from shared
RF classifier predictions).

For RF confidence, the maximum AUROC difference is approximately
0.011037 (0.01104), and the maximum unknown recall difference is
0.048387 (4.84 percentage points).

The exact cause of the RF discrepancy remains unverified.
The archived reference results have not been overwritten.

## Limitations

- One hyperspectral scene and one spatial partition.
- Training seeds are not independent scene-level replications.
- Additional analyses are restricted to budget 30.
- Error bars represent sample standard deviation across seeds,
  not confidence intervals.
- Previously inspected test data is used for descriptive
  analysis, not for independent confirmation of new methods.

## Reproduction commands

Run from the repository root with the project environment active.

    python -m pytest tests/ -q

    python -m src.threshold_sensitivity \
      --output-dir data/processed/threshold-sensitivity-reproduction

    python -m src.extended_failure_analysis \
      --output-dir data/processed/extended-failure-reproduction

Use new output directories to avoid overwriting existing evidence.

## Evidence directories

- results/spatial_b30_buf3_seed81/threshold_sensitivity/
- results/spatial_b30_buf3_seed81/extended_failure_analysis/
