# Preliminary real-data findings (archived two-class progress note)

> **Note:** This file preserves the initial two-class progress-report summary (`spatial_b30_buf3_seed81`, 90 primary runs). For the complete five-class evaluation (225 runs), post-hoc threshold sensitivity, and class-level failure analysis used in the final report and presentation, see [final_evidence/README.md](final_evidence/README.md) and [final_additional_analysis.md](final_additional_analysis.md).

Source commit: `aa1597de8815838aa03371321eefafc13d6de0e7`. Split: `spatial_b30_buf3_seed81`.

All 18 conditions and five methods were evaluated (90 method-condition rows). All models used budgeted known training samples; calibration used known validation samples only.

## Fixed representative budget: 30 labels per known class

| Scenario | Method | AUROC mean +/- SD | Known F1 | Unknown precision | Unknown recall | Known test FRR |
| --- | --- | --- | --- | --- | --- | --- |
| A | RF confidence | 0.564942 +/- 0.0286 | 0.7139 | 0.0175 | 0.0184 | 0.0905 |
| A | Centroid distance | 0.257862 +/- 0.0417 | 0.7040 | 0.0000 | 0.0000 | 0.0382 |
| A | PCA residual | 0.237927 +/- 0.0138 | 0.6998 | 0.0027 | 0.0017 | 0.0434 |
| A | Global RX | 0.200657 +/- 0.00479 | 0.7039 | 0.0032 | 0.0017 | 0.0376 |
| A | Combined | 0.179801 +/- 0.0188 | 0.7074 | 0.0000 | 0.0000 | 0.0387 |
| B | RF confidence | 0.698735 +/- 0.0452 | 0.6643 | 0.1713 | 0.1828 | 0.0889 |
| B | Centroid distance | 0.989612 +/- 0.000501 | 0.6378 | 0.5700 | 0.9871 | 0.0860 |
| B | PCA residual | 0.999339 +/- 2.97e-05 | 0.6439 | 0.7780 | 0.9984 | 0.0328 |
| B | Global RX | 0.999999 +/- 4.57e-07 | 0.6402 | 0.7875 | 1.0000 | 0.0311 |
| B | Combined | 0.999315 +/- 4.49e-05 | 0.6401 | 0.7530 | 0.9984 | 0.0377 |

## Interpretation

- **Withheld-class identity dominates.** In scenario A, PCA/RX/centroid scores largely fail to reject Bitumen; AUROC can be below 0.5. This means the prespecified scores often rank unknown pixels as more familiar than known pixels. Score directions were not reversed after inspection.
- **Scenario B is substantially easier.** PCA and RX nearly separate Painted metal sheets from known test pixels in this split. This does not imply equally strong known-class classification or generalization.
- **Equal-weight fusion is not consistently beneficial.** It performs poorly on Bitumen and does not improve PCA AUROC at the representative budget for Painted metal sheets. Negative results are retained.
- **Label budget effects are method-dependent.** More labels do not monotonically improve every detector. RF confidence improves overall at the largest budget but can still miss many unknowns at the calibrated threshold.
- **Calibration and testing differ.** Known validation rejection is at most 5%; test rejection may be higher or lower. Unknown precision also depends on the different unknown prevalences.
- **Macro-F1 nuance.** Rejected known pixels are always errors. Macro-F1 can nevertheless increase when rejection changes class precision; metrics are never computed only on accepted known pixels.

## Split and supervision accounting

- Audited conditions: 18; validation seed: 123.
- Excluded labeled pixels: 9553 / 42776 (22.33%).
- Training labels per scenario: 80 / 240 / 800. Additional known validation labels: 800.
- Test pixels: 6014; unknowns A: 381, unknowns B: 620.

## Reproducibility and remaining team work

All 90 method-condition rows were compared against the saved shared grid. Centroid/PCA/RX/combined unknown-detection AUROC, unknown precision/recall and known rejection rates agree within 1e-12. Small known-F1 differences also occur because all methods use RF class predictions. RF results differ across the saved runs: maximum absolute AUROC difference 0.011037, and unknown-recall difference 0.048387. The current audited runner matches the shared runner locally in A/30/0 and B/30/1, including the largest cross-run RF discrepancy. Its cause is not established; check source, data and environment records on both laptops before claiming cross-machine reproducibility. Use one identified result set for group tables; do not mix runs or tune scores to force agreement. See `shared_grid_comparison.json` for every difference.

Centroid and reconstruction scores use the shared CentroidDetector and the same fitted PCA model. Assemble these sections with the group data/setup and result narrative in the instructor template. This is not the complete five-page group submission.

Only one scene and one fixed spatial partition were studied. Three seeds describe conditional training/RF variability, not independent geographic replications. Spatial correlation, validation-label cost, and two selected unknown categories limit claims.
