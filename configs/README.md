# Experiment decisions

Create the executable experiment configuration only after agreeing on the pending items. This file documents the contract; it is not a finalized split or a runnable experiment.

## Agreed starting protocol

- Random seeds: 0, 1, 2.
- Number of training budgets: three. Exact counts remain pending.
- Higher anomaly score means more unknown.
- Target known-validation rejection rate: 0.05.
- Label 0 is excluded from evaluation.

## Decisions to save before the main runs

1. Spatial block size, any buffer rule, partition indices and a stable split identifier.
2. Withheld class IDs and the known class IDs for every scenario.
3. Exact training budgets, whether they are per class or total, and validation label counts.
4. Whether seeds change training subsamples, classifier randomness or spatial partitions. Record these separately if more than one source varies.
5. Shared train/validation/test indices. For a scenario, budget and seed, reuse these indices for every method.
6. Scaling, centroid feature space, PCA settings and regularized covariance settings.
7. Combined-score normalization and weights. Do not select these using unknown test examples.

The planned `splits.json` should store real indices or unambiguous block definitions, not just percentages. Check class counts in each partition and ensure unknown classes never enter training or validation.
