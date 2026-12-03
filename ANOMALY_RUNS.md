# Reproducing the real-data experiments

This workflow reuses the shared RF code without changing the data/baseline
contributor's files or the earlier RF pilot. Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.anomaly_experiments --scenario A --budget 10 --seed 0
.\.venv\Scripts\python.exe -m src.anomaly_experiments --all
.\.venv\Scripts\python.exe -m src.anomaly_analysis
```

The full grid has 18 conditions and five methods: RF confidence, reference
centroid distance, PCA residual, RX, and the fixed centroid/PCA combination.
Each condition shares the same RF predictions, training indices and test set.
Preprocessing and models use budgeted known training data only. Normalization
and thresholds use known validation data only; no test-based tuning is used.

The `centroid_reference` adapter follows the agreed nearest Euclidean centroid
formula in the reconstruction detector's retained PCA space. It is explicitly
labeled as a reference until the dedicated centroid module is integrated.
Verify equivalence before replacing it; do not mix implementations silently.

## Outputs

- `results/spatial_b30_buf3_seed81/anomaly/`: 90 per-method result files,
  combined metrics, mean/sample-SD summaries, per-class outcomes, split audit,
  source manifest and a comparison with the earlier RF pilot.
- `data/processed/anomaly_runs/spatial_b30_buf3_seed81/`: compressed per-pixel
  scores, indices, thresholds and predictions. Ignored by Git; rerun the grid
  to recreate them before regenerating figures on another laptop.
- `figures/spatial_b30_buf3_seed81/anomaly/`: exportable PNG/PDF figures.
- `reports/`: working report sections, verified references and findings.

Use a committed source tree. Manifests record source/split/raw-data hashes,
code version, settings and environment information. Original data and saved
split indices are not modified. The prior RF pilot is preserved unchanged;
any difference is recorded, not used as a tuning target. Local RF agreement
is checked directly against the shared experiment runner.

Error bars are sample standard deviations across seeds 0/1/2, not confidence
intervals. Only one spatial partition and one scene are studied. AUROC measures
ranking; recall/precision depend on the chosen operating threshold. An AUROC
improvement need not improve recall at that threshold.

Representative maps always use A/B, budget 30, seed 0; cases are not selected
by performance. Gray means outside labeled test pixels. Heatmap clipping uses
known-validation percentiles for display only; metrics and decisions use the
original, unclipped scores. The dedicated centroid module and the final group
report still require team integration and review.
