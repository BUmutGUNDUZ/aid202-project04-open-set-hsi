# Project 04: Detecting Unknown Land-Cover Classes under Limited Supervision

AID202, Fall 2026. Team: Baki Umut Gündüz and Sude Gündüz.

## Goal
Classify known land-cover categories while rejecting withheld categories as unknown using Pavia University hyperspectral data.

## Planned comparisons
- Random Forest confidence
- Known-class centroid distance
- PCA reconstruction error
- Regularized Mahalanobis / RX baseline
- Combined centroid distance and PCA reconstruction error

## Experiment rules
Fit preprocessing and models on known training examples only. Choose settings and rejection thresholds using known validation examples only. Keep test examples out of model selection. Exclude label 0 from evaluation.

Spatial partitions, withheld classes and training budgets must be agreed upon and saved before the main experiments.

## Folders
- src/: implementation
- configs/: shared experiment settings and split definitions
- notebooks/: exploratory work
- data/raw/: local dataset files (not tracked)
- data/processed/: derived local data (not tracked)
- results/: compact experiment tables
- figures/: report figures

## Data source
https://huggingface.co/datasets/danaroth/pavia/tree/main
Use PaviaU.mat and PaviaU_gt.mat for Pavia University.

## Collaboration
Use separate branches and review changes before merging into main. Agree on one Python version and a dependency file before running shared experiments.
