# Verify and reproduce the real-data experiments

Start from a Git clone and use the environment in the [setup guide](README.md). A Git clone supplies the original data, split file, and historical commit used to verify the results. The commands below use `python` from the project's virtual environment. On Windows you can also replace `python` with `.\.venv\Scripts\python.exe`.

## Verify the final reference results

```text
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m src.final_review --output-dir data/processed/final-review
```

The last command audits the data and spatial split, verifies the historical source hashes and all 90 saved result rows, and checks the class counts, calibration limits and aggregate rates. It creates class-level diagnostics and an exploratory spectral-angle table. See the [final evidence guide](reports/final_evidence/README.md) for the data used in the report and presentation.

## Run all experiments again

```text
python -m src.anomaly_experiments --all --output-dir data/processed/reproduction-1
python -m src.anomaly_analysis --output-dir data/processed/reproduction-1
python -m src.final_review --rerun data/processed/reproduction-1 --output-dir data/processed/review-reproduction-1
```

To run one case, use `python -m src.anomaly_experiments --scenario A --budget 10 --seed 0 --output-dir data/processed/smoke-1`. Choose a fresh directory for the next run. The analysis command expects the full grid. It reads that run's scores and stores the summaries, diagnostics and figures in the same run directory. `src.final_review --rerun` compares metrics and decision counts against the frozen results. The older baseline runner stores its local output in `data/processed/shared_runner/`.

Each experiment logs the code version, source and data hashes, split, settings and environment. A completed run contains `results/`, `scores/` and, after analysis, `figures/`. Per-pixel caches remain in ignored `data/processed/` directories. The frozen reference is `results/spatial_b30_buf3_seed81/anomaly/`. The neighboring historical runs document earlier results and the cross-platform comparison.

All five methods share the same saved train, validation, and test indices for each of the 18 conditions. Scaling and detectors use budgeted known training samples. Normalization and thresholds use known validation samples. Error bars are sample standard deviations across seeds 0, 1 and 2 on one fixed spatial partition. Representative maps use budget 30 and seed 0 in both scenarios. Gray denotes pixels outside the labeled test set. Heatmap color ranges use the 1st and 99th validation percentiles. Decisions use the original scores.

## Reproduce the expanded five-class evaluation

Run the following from the repository root with the locked Python environment on Windows:

```powershell
python -m src.class_extension --output-dir data/processed/class-extension
```

Use a new or empty output directory. The extension evaluates Asphalt, Meadows, and Gravel alongside the two frozen scenarios. It uses the original spatial partition, nested training budgets, three training seeds, and 800 known validation labels per run. It checks the known-only split, the empirical rejection cap, and AUROC computed directly from score ranks. It also compares all 90 original method rows with the frozen Windows reference.

The [archived extension evidence](results/spatial_b30_buf3_seed81/class_extension/) includes 225 per-seed method rows, their summaries, the split audit, the budget-30 score distributions, the raw spectral proximity summary, and the score-distribution figure. The runner reproduces those files in the separate output directory.

## Reproduce threshold sensitivity and extended failure analysis

Run the full automated test suite (83 passing tests, including 17 scientific-validity, threshold-sensitivity, and failure-analysis tests) and the budget-30 post-hoc diagnostics into fresh output directories:

```powershell
python -m pytest tests/ -q
python -m src.threshold_sensitivity --output-dir data/processed/threshold-sensitivity-reproduction
python -m src.extended_failure_analysis --output-dir data/processed/extended-failure-reproduction
```

These commands reproduce the archived post-hoc evidence under `results/spatial_b30_buf3_seed81/threshold_sensitivity/` (375 evaluations across 1%, 2.5%, 5%, 10%, and 20% validation FRR targets) and `results/spatial_b30_buf3_seed81/extended_failure_analysis/` (600 pairwise AUROC records, 120 RF assignment records, and 600 missed-unknown assignment records) without overwriting existing files. See [reports/final_additional_analysis.md](reports/final_additional_analysis.md) for full findings and cross-platform notes.
