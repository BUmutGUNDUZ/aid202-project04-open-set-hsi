# Result format

Use one CSV per method/scenario/budget/seed. Include a split identifier in the filename or directory so different spatial partitions cannot overwrite one another.

Example naming pattern:

```text
{split_id}/{method}_{scenario}_{budget}_{seed}.csv
```

One row describes one completed run. Suggested columns:

```text
split_id,scenario,withheld_classes,budget,seed,method,n_train,n_val_known,n_test_known,n_test_unknown,threshold,auroc,known_macro_f1,unknown_precision,unknown_recall,known_false_rejection_rate
```

Quote `withheld_classes` if it contains commas. Keep this column as a consistent serialized list.

- AUROC treats unknown as the positive class and uses continuous anomaly scores.
- Unknown precision and recall use the chosen rejection threshold.
- Known macro-F1 averages over the explicitly listed known labels and includes rejected known pixels as mistakes. Do not calculate it only on accepted pixels.
- Known false rejection is rejected known test pixels divided by all known test pixels.
- Thresholds target 5% rejection on known validation data only.
- Missing or undefined metrics must be recorded explicitly rather than silently dropping runs.

Store the full run settings and code commit identifier alongside results. Summarize mean and standard deviation over matching seeds, keeping different scenarios and spatial partitions separate.


## Frozen reference, extension, and post-hoc runs

- `spatial_b30_buf3_seed81/`: saved per-run CSVs for the primary two-class experiment grid (90 rows).
- `spatial_b30_buf3_seed81/anomaly/`: frozen primary reference from the audited scoring pipeline (Bitumen and Painted metal sheets), including `summary.csv`, per-class diagnostics, `run_manifest.json`, and `shared_grid_comparison.json`.
- `spatial_b30_buf3_seed81/class_extension/`: expanded five-class evaluation (225 rows adding Asphalt, Meadows, and Gravel), including `extension_summary.csv`, budget-30 score distributions, raw spectral proximity summary, and `extension_score_distributions.pdf`.
- `spatial_b30_buf3_seed81/threshold_sensitivity/`: budget-30 post-hoc threshold sweep across 1%, 2.5%, 5%, 10%, and 20% known-validation FRR targets (375 evaluation rows, 125 aggregated rows, and `reference_comparison.csv`).
- `spatial_b30_buf3_seed81/extended_failure_analysis/`: budget-30 class-level failure diagnostics (600 pairwise AUROC records, 120 pre-rejection RF assignment records, and 600 missed-unknown assignment records).
- `spatial_b30_buf3_seed81/reference_run_10d5084/`: historical earlier local run that used a temporary centroid adapter; preserved for provenance only (use `anomaly/`, `class_extension/`, `threshold_sensitivity/`, and `extended_failure_analysis/` for final report and presentation numbers).

Fresh reproductions go to an ignored run directory under `data/processed/`. See [verification and reproduction](../ANOMALY_RUNS.md) for the commands and output layout.
