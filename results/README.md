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


## Frozen reference and historical runs

`spatial_b30_buf3_seed81/` contains the teammate's saved full experiment grid.
`spatial_b30_buf3_seed81/anomaly/` contains the frozen final reference from
the audited scoring pipeline, plus summaries, per-class diagnostics and provenance.
`shared_grid_comparison.json` records metric differences across all 90 rows;
original teammate results are preserved unchanged.

`spatial_b30_buf3_seed81/reference_run_10d5084/` preserves the earlier local
run that used a temporary centroid adapter. Its method IDs are historical;
use the current `anomaly/` outputs for report tables and figures.

Fresh reproductions go to an ignored run directory. See [verification and
reproduction](../ANOMALY_RUNS.md) for the commands and output layout.
