# Project 04: Detecting Unknown Land-Cover Classes under Limited Supervision

AID202 Foundations of Machine Learning, Fall 2026 · Hacettepe University, Ankara, Turkey. Team: Baki Umut Gündüz and Sude Gündüz.

## Final experiments and reproduction

The final evaluation covers five individually withheld classes in the Pavia University hyperspectral scene (`spatial_b30_buf3_seed81`, 42,776 labeled pixels total and 6,014 spatially buffered test pixels). It compares five rejection scores across three training-label budgets (10, 30, 100 per known class) and three seeds (0, 1, 2), yielding 45 conditions and 225 method runs, backed by 83 passing automated tests.

- **Primary two-class reference (90 runs):** [summary.csv](results/spatial_b30_buf3_seed81/anomaly/summary.csv) covers Bitumen (Scenario A) and Painted metal sheets (Scenario B).
- **Expanded five-class evaluation (225 runs):** [extension_summary.csv](results/spatial_b30_buf3_seed81/class_extension/extension_summary.csv) adds Asphalt (C), Meadows (D), and Gravel (E), paired with the [score-distribution figure](results/spatial_b30_buf3_seed81/class_extension/extension_score_distributions.pdf).
- **Post-hoc threshold sensitivity and failure analysis (budget 30):** [final_additional_analysis.md](reports/final_additional_analysis.md), [threshold_sensitivity/](results/spatial_b30_buf3_seed81/threshold_sensitivity/) (375 evaluations across 1%–20% validation FRR targets), and [extended_failure_analysis/](results/spatial_b30_buf3_seed81/extended_failure_analysis/) (600 pairwise AUROC and 120 RF assignment records).

See the [reproduction instructions](ANOMALY_RUNS.md) and the [class-level evidence guide](reports/final_evidence/README.md).

## Goal and evaluated methods

Classify known land-cover categories while rejecting withheld categories as unknown using Pavia University hyperspectral data.

- Random Forest confidence
- Known-class centroid distance
- PCA reconstruction error
- Regularized Mahalanobis / RX baseline
- Combined centroid distance and PCA reconstruction error

## First-time setup on Windows

Install Git and Python 3.9 first. The Windows reference and clean installation were verified with Python 3.9.13.

```powershell
git clone https://github.com/BUmutGUNDUZ/aid202-project04-open-set-hsi.git
cd aid202-project04-open-set-hsi
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

On macOS or Linux, create the virtual environment with `python3.9 -m venv .venv` and invoke `.venv/bin/python`. The frozen primary reference was generated on Windows AMD64. In the budget-30, 5%-target cross-platform check on macOS ARM64, non-RF detectors match archived AUROC, unknown precision, unknown recall, and known FRR within `<= 1.11e-16` (with minor threshold differences `<= 4.76e-13` and known macro-F1 differences `<= 0.000892` from shared RF predictions), while RF confidence differs by up to `0.01104` AUROC and `4.84` recall percentage points. See [reports/final_additional_analysis.md](reports/final_additional_analysis.md) and [reports/final_evidence/README.md](reports/final_evidence/README.md) for details.

If the repository already exists on your laptop, run the setup commands inside that existing folder instead of cloning again. Calling the environment's Python directly avoids requiring PowerShell activation-policy changes.

The original `PaviaU.mat` and `PaviaU_gt.mat` files are included under `data/raw/` and arrive with the repository clone. See [the data guide](data/README.md) for shapes, labels, source and checksums.

`requirements.txt` lists direct dependencies. `requirements-lock.txt` records the full package snapshot used for initial verification.

## Experiment rules

- Exclude label 0 from quantitative evaluation. It means unlabeled, not unknown.
- Withheld classes must be absent from training and validation.
- Fit scaling, class centroids, PCA, covariance estimators and classifiers on the known training samples available under that run's label budget.
- Fit score normalization and choose rejection thresholds using known validation examples only. The two original scenarios were motivated by exploratory class means computed over the labeled scene, which included test-region labels. The extension uses the three lowest previously unused class IDs. Detector performance played no role in choosing scenarios.
- Target 5% rejection of known validation examples; measure actual test false rejection separately.
- All methods use the same samples and base classifier for a given scenario, budget and seed. Rejected known samples count as errors.
- Define and save spatial partitions before the main experiments. Blocks alone do not eliminate all spatial dependence.

See [experiment decisions](configs/README.md), [result format](results/README.md), and [collaboration steps](CONTRIBUTING.md).

Install test dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` before running pytest.

## Evaluation utilities

Run these commands from the repository root after installing the shared environment:

```powershell
.\.venv\Scripts\python.exe -m examples.example_usage
.\.venv\Scripts\python.exe -m pytest -q
```

- `src/evaluation.py`: calibrates a rejection threshold on known validation pixels and computes open-set metrics on test pixels.
- `examples/example_usage.py`: demonstrates the inputs and outputs using small synthetic arrays. Its CSV is written to `data/processed/evaluation_demo/demo_metrics.csv`, which is ignored by Git. These values are not Pavia results.
- `tests/test_evaluation.py`: checks hand-calculated metrics, threshold ties, background exclusion, and invalid inputs.

Import the evaluation functions in experiment code with:

```python
from src.evaluation import calibrate_threshold, evaluate_open_set
```

Supply one-dimensional arrays in the same pixel order. Pass the classifier's known-class predictions **before rejection** and continuous anomaly scores where higher means more unknown. For the RF confidence baseline, use `1 - predict_proba(X).max(axis=1)` as the anomaly score.

Calibrate using known validation labels and scores only, then pass the returned fixed threshold to test evaluation. Rejection uses `score > threshold`. Calibration permits at most `floor(0.05 * n_val_known)` rejections by default; tied scores or small validation sets may produce a lower validation rejection rate. This does not guarantee a 5% rejection rate on test data.

Label 0 is excluded. Every declared known class must occur in validation, and every declared known and unknown class must occur in test. Invalid or missing-class inputs raise errors so split problems are visible. These utilities evaluate predictions; they do not train models or define the final splits and scenarios.

## Unknown-detection methods

`src/methods.py` provides `PCADetector`, `MahalanobisDetector`, and `WeightedScoreCombiner`. Feature detectors learn from known training samples only. The combiner accepts ready-made centroid and PCA scores, so the shared CentroidDetector supplies its centroid and reconstruction components.

See [real-data experiments](ANOMALY_RUNS.md) and [the method guide](METHODS.md) for method descriptions, formulas, input contracts, shared settings, and integration with evaluation.

```powershell
.\.venv\Scripts\python.exe -m examples.methods_example
.\.venv\Scripts\python.exe -m pytest -q
```

The example uses synthetic 103-feature data with the shared 100-tree RF, 95% PCA variance target, and 100 known validation samples per class. It demonstrates one 10-sample-per-class training run with seed 0. Its outputs under `data/processed/methods_demo/` are ignored by Git and must not be reported as Pavia results. Spatial splits and shared experiment decisions are not set by this example.

## Folders

| Folder | Purpose |
| --- | --- |
| `src/` | Core models, evaluation, and experiment runners |
| `scripts/` | Helper scripts for split inspection and utilities |
| `examples/` | Synthetic usage examples |
| `tests/` | 83 automated unit and scientific-validity tests |
| `configs/` | Shared experiment protocol and saved split indices |
| `data/raw/` | The two versioned original Pavia University files |
| `data/processed/` | Local derived outputs, ignored by Git |
| `results/` | Archived result tables, manifests, and post-hoc diagnostics |
| `figures/` | Report and presentation figures |
| `reports/` | Evidence guides, validation notes, and archived draft material |

## Data source

[Pavia University files](https://huggingface.co/datasets/danaroth/pavia/tree/main) (original acquisition documentation: [UPV/EHU Hyperspectral Remote Sensing Scenes](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)).

Use `PaviaU.mat` and `PaviaU_gt.mat`. `Pavia.mat` is a different scene.

## Additional scientific validation

The final evaluation includes post-hoc threshold sensitivity (1%, 2.5%, 5%, 10%, and 20% known-validation FRR targets at budget 30) and class-level failure analyses (pre-rejection RF assignments, pairwise AUROCs, and missed-unknown breakdowns):

- [Scientific validation and findings](reports/final_additional_analysis.md)
- [Threshold sensitivity results](results/spatial_b30_buf3_seed81/threshold_sensitivity/)
- [Extended failure analysis](results/spatial_b30_buf3_seed81/extended_failure_analysis/)

These post-hoc analyses preserve the 5% known-validation false-rejection target as the primary operating point and never tune models or score directions using unknown test classes.
