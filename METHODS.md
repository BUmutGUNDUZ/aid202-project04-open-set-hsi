# Unknown-detection methods

The implementation provides PCA reconstruction error, regularized Mahalanobis
distance, and a centroid/PCA score combiner. The current shared settings are
recorded in [the experiment protocol](configs/README.md). The shared spatial
indices are available. See ANOMALY_RUNS.md for the real-data runner and analyses.
Synthetic examples remain separate from real results.

## Run the checks and synthetic example

Run from the repository root using the existing environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m examples.methods_example
```

The example uses independent synthetic samples with 103 features, eight known
classes, and one unknown class. It demonstrates the smallest training budget:
10 training samples and 100 validation samples per known class. The RF uses
100 trees; PCA retains at least 95% of training variance; centroid distance is
computed in the same standardized PCA space used by the reconstruction method.
RX uses global regularized covariance in the standardized 103-feature space.

The example compares RF confidence, demo centroid distance, PCA, global RX,
and the combined score using the same RF predictions. It runs one synthetic
case with seed 0, not the full scenario/budget/seed experiment grid. Class IDs
in the example are fictional and do not represent the Pavia scenarios.
Its CSV under `data/processed/methods_demo/` is ignored by Git and records
the method settings and retained PCA dimension alongside the metrics.
**Synthetic results must never be reported as Pavia results.**

## 1. PCA reconstruction error

```python
from src.methods import PCADetector

pca = PCADetector(n_components=0.95, standardize=True)
pca.fit(X_train_known, y_train_known)
pca_val = pca.score(X_val_known)
pca_test = pca.score(X_test)
```

Fit one global PCA model on all known training samples available under the
current budget. Standardization uses training means and standard deviations
only. PCA then operates on those standardized features without whitening.

For each pixel, the score is the **mean squared reconstruction error across
bands in standardized feature space**. If standardization is disabled for a
separate experiment, features are only centered and the error is expressed in
**squared raw measurement units**, not raw measurement units. Neither the
scaler nor PCA is refitted on validation or test samples.

The shared variance target is `n_components=0.95`. The actual number of
retained components can vary with scenario, budget, and seed; record
`n_components_` for every run. The class also accepts an explicit component
count for controlled checks. Settings retaining every feature raise an error
because full-dimensional PCA can reconstruct any input. Spectrally similar
unknown pixels may still reconstruct well; low reconstruction error alone
does not establish that a pixel belongs to a known class.

## 2. Regularized Mahalanobis / RX

```python
from src.methods import MahalanobisDetector

rx = MahalanobisDetector(mode='global', standardize=True, ridge=1e-6)
rx.fit(X_train_known, y_train_known)
rx_val = rx.score(X_val_known)
rx_test = rx.score(X_test)
```

The shared RX setting is `global`: fit one distribution on all known training
samples in the standardized 103-band space, without PCA projection. The score
is **squared Mahalanobis distance**; no square root is taken.

Covariance is estimated with Ledoit-Wolf shrinkage. For numerical stability,
`ridge * mean_variance` is added to its diagonal, with `ridge=1e-6` in the
current implementation. Distances use a Cholesky solve rather than an explicit
inverse. Covariance estimation requires at least two samples and nonzero
total variance.

The optional `classwise` mode fits a distribution per known class and returns
the minimum squared distance. It is available for separate checks but is
**not part of the current main comparison**. It requires at least two samples
and nonzero variation in every class.

## 3. Centroid/PCA score combination

```python
from src.methods import WeightedScoreCombiner

# Supply centroid scores from the shared centroid method.
combiner = WeightedScoreCombiner(centroid_weight=0.5, normalization='zscore')
combiner.fit(centroid_val, pca_val)  # Known validation samples only.
combined_val = combiner.score(centroid_val, pca_val)
combined_test = combiner.score(centroid_test, pca_test)
```

The shared centroid definition standardizes the input bands, projects them
through global PCA retaining 95% of training variance, and measures Euclidean
distance to the nearest known-class centroid. Do not additionally standardize
or whiten PCA coordinates. Use the same fitted scaler and PCA model as the
reconstruction detector for a given run.

The combiner accepts two one-dimensional arrays in identical pixel order,
not pixel features or class predictions. Its fixed rule is:

```text
combined = 0.5 * zscore(centroid_distance) + 0.5 * zscore(pca_error)
```

Fit each z-score mean and standard deviation on known validation scores only.
Apply that fixed transformation to test scores. The same known validation
samples are used to calibrate the rejection threshold; their label cost must
be reported separately from the training budget. Do not choose weights or
normalization using unknown/test examples.

Constant reference components use a scale of 1 and are identified by
`constant_components_`. Record any such occurrence before interpreting a
run. The API retains configurable weights and a `none` normalization option
for controlled checks; the main comparison uses z-score and equal weights.

The synthetic example contains a small centroid adapter to demonstrate this
interface. Real experiments currently use an explicitly labeled reference adapter for
the same formula; verify equivalence when the dedicated centroid module arrives.

## 4. Evaluation and input rules

```python
from src.evaluation import calibrate_threshold, evaluate_open_set

calibration = calibrate_threshold(combined_val, y_val_known, known_classes)
metrics = evaluate_open_set(
    y_test, rf_predictions, combined_test,
    known_classes, unknown_classes, calibration['threshold'],
)
```

- `X` has shape `(n_samples, n_bands)`; `y` contains matching integer labels.
- Fit detectors only on known training samples from the current label budget.
  Label 0 is rejected during fitting and excluded from quantitative evaluation.
- Positive withheld labels cannot be identified by the detector itself;
  excluding them from training/validation is the data-splitting code's job.
- All methods use the same training indices, validation indices, test indices,
  and underlying RF predictions for a scenario, budget, and seed.
- Higher scores indicate greater unknownness. Negative combined scores after
  z-score normalization are valid; higher still means more unknown.
- After fitting, `score` never relearns model or normalization parameters.
- Reject when `score > threshold`. Calibration allows at most 5% rejection
  of known validation samples; ties can yield a lower rate. Test false
  rejection is measured separately and need not equal 5%.
- Rejected known samples count as errors in known-class macro-F1.
- Shape mismatches, missing declared evaluation classes, NaN, and infinite
  scores raise errors instead of silently producing misleading metrics.

## Implementation references

The pinned environment uses the scikit-learn 1.6.1 APIs:

- [PCA](https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.PCA.html)
- [LedoitWolf](https://scikit-learn.org/1.6/modules/generated/sklearn.covariance.LedoitWolf.html)
- [StandardScaler](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.StandardScaler.html)
