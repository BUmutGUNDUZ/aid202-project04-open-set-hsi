# Project 04: Detecting Unknown Land-Cover Classes under Limited Supervision

AID202, Fall 2026. Team: Baki Umut Gündüz and Sude Gündüz.

## Current status

The repository contains the shared environment and project structure. Experiment code, final spatial splits, withheld-class scenarios, and training budgets still need to be implemented or agreed upon. No experimental results are claimed yet.

## Goal and planned comparisons

Classify known land-cover categories while rejecting withheld categories as unknown using Pavia University hyperspectral data.

- Random Forest confidence
- Known-class centroid distance
- PCA reconstruction error
- Regularized Mahalanobis / RX baseline
- Combined centroid distance and PCA reconstruction error

## First-time setup on Windows

Install Git and Python first. The initial environment was verified with Python 3.9.13. Before formal shared runs, agree on the same Python major/minor version on both laptops. Coordinate version changes and recheck dependencies together.

```powershell
git clone https://github.com/BUmutGUNDUZ/aid202-project04-open-set-hsi.git
cd aid202-project04-open-set-hsi
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

If the repository already exists on your laptop, run the setup commands inside that existing folder instead of cloning again. Calling the environment's Python directly avoids requiring PowerShell activation-policy changes.

The original `PaviaU.mat` and `PaviaU_gt.mat` files are included under `data/raw/` and arrive with the repository clone. See [the data guide](data/README.md) for shapes, labels, source and checksums.

`requirements.txt` lists direct dependencies. `requirements-lock.txt` records the full package snapshot used for initial verification.

## Experiment rules

- Exclude label 0 from quantitative evaluation. It means unlabeled, not unknown.
- Withheld classes must be absent from training and validation.
- Fit scaling, class centroids, PCA, covariance estimators and classifiers on the known training samples available under that run's label budget.
- Choose settings and rejection thresholds using known validation examples only. Keep unknown test labels and the test region out of model selection.
- Target 5% rejection of known validation examples; measure actual test false rejection separately.
- All methods use the same samples and base classifier for a given scenario, budget and seed. Rejected known samples count as errors.
- Define and save spatial partitions before the main experiments. Blocks alone do not eliminate all spatial dependence.

See [experiment decisions](configs/README.md), [result format](results/README.md), and [collaboration steps](CONTRIBUTING.md).

## Folders

| Folder | Purpose |
| --- | --- |
| `src/` | Implementation |
| `configs/` | Shared settings and split definitions |
| `notebooks/` | Exploration |
| `data/raw/` | The two versioned original Pavia University files |
| `data/processed/` | Local derived data, ignored by Git |
| `results/` | Compact result tables and run metadata |
| `figures/` | Report figures |

## Data source

[Pavia University files](https://huggingface.co/datasets/danaroth/pavia/tree/main)

Use `PaviaU.mat` and `PaviaU_gt.mat`. `Pavia.mat` is a different scene.
