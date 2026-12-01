"""End-to-end example on synthetic 103-feature data; NOT a Pavia experiment.

Run from the repository root: python -m examples.methods_example
Class IDs here are fictional and do not represent actual Pavia classes.
Method settings follow the shared protocol; spatial splits are not simulated.
"""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.evaluation import calibrate_threshold, evaluate_open_set
from src.methods import PCADetector, MahalanobisDetector, WeightedScoreCombiner


def _synthetic_data():
    rng = np.random.default_rng(0)
    basis, _ = np.linalg.qr(rng.normal(size=(103, 4)))
    centers = rng.normal(size=(8, 3)) * 2

    def known_set(per_class):
        y = np.repeat(np.arange(1, 9), per_class)
        latent = centers[y - 1] + rng.normal(scale=0.3, size=(len(y), 3))
        X = latent @ basis[:, :3].T + rng.normal(scale=0.01, size=(len(y), 103))
        return X, y

    X_train, y_train = known_set(10)
    X_val, y_val = known_set(100)
    X_known, y_known = known_set(10)
    # The novel direction appears only in test data and is never passed to model.fit.
    X_unknown = rng.normal(size=(20, 3)) @ basis[:, :3].T + 3 * basis[:, 3]
    X_test = np.vstack([X_known, X_unknown])
    y_test = np.concatenate([y_known, np.full(20, 9)])
    return X_train, y_train, X_val, y_val, X_test, y_test


def _demo_centroid_scores(pca, X_train, y_train, X_val, X_test):
    """Demo adapter for Euclidean distance in the shared standardized PCA space.

    Reuse the reconstruction detector's scaler and PCA fitted on the same
    80 known training samples. Do not rescale or whiten PCA coordinates.
    Connect the shared centroid implementation for the actual Pavia runs.
    """
    def transform(X):
        return pca.pca_.transform(pca.scaler_.transform(X))

    Z_train = transform(X_train)
    centroids = np.asarray([Z_train[y_train == c].mean(axis=0) for c in np.unique(y_train)])

    def score(X):
        differences = transform(X)[:, None, :] - centroids[None, :, :]
        return np.sqrt(np.sum(differences ** 2, axis=2)).min(axis=1)

    return score(X_val), score(X_test)


def run_demo():
    X_train, y_train, X_val, y_val, X_test, y_test = _synthetic_data()
    known_classes = np.arange(1, 9)
    unknown_classes = [9]
    rf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1).fit(X_train, y_train)
    predictions = rf.predict(X_test)
    pca = PCADetector(n_components=0.95, standardize=True).fit(X_train, y_train)
    mahalanobis = MahalanobisDetector(mode='global', standardize=True).fit(X_train, y_train)
    centroid_val, centroid_test = _demo_centroid_scores(pca, X_train, y_train, X_val, X_test)
    pca_val, pca_test = pca.score(X_val), pca.score(X_test)

    # Learn score normalization from known validation samples only.
    combiner = WeightedScoreCombiner(centroid_weight=0.5, normalization='zscore')
    combiner.fit(centroid_val, pca_val)
    method_scores = {
        'rf_confidence': (1 - rf.predict_proba(X_val).max(axis=1),
                          1 - rf.predict_proba(X_test).max(axis=1)),
        'demo_centroid': (centroid_val, centroid_test),
        'pca': (pca_val, pca_test),
        'mahalanobis_global': (mahalanobis.score(X_val), mahalanobis.score(X_test)),
        'combined': (combiner.score(centroid_val, pca_val),
                     combiner.score(centroid_test, pca_test)),
    }
    rows = []
    for method, (val_scores, test_scores) in method_scores.items():
        calibration = calibrate_threshold(val_scores, y_val, known_classes)
        metrics = evaluate_open_set(y_test, predictions, test_scores, known_classes,
                                    unknown_classes, calibration['threshold'])
        rows.append({
            'split_id': 'synthetic_independent_samples',
            'scenario': 'synthetic_only_not_pavia',
            'withheld_classes': json.dumps(unknown_classes),
            'budget': 10,
            'seed': 0,
            'method': method,
            'n_train': len(y_train),
            'validation_per_class': 100,
            'rf_n_estimators': rf.n_estimators,
            'pca_variance_target': pca.n_components,
            'pca_n_components': pca.n_components_,
            'centroid_space': 'standardized_pca',
            'rx_mode': mahalanobis.mode,
            'centroid_weight': combiner.centroid_weight,
            'score_normalization': combiner.normalization,
            **calibration,
            **metrics,
        })
    return rows


def main():
    rows = run_demo()
    destination = Path(__file__).resolve().parents[1] / 'data' / 'processed' / 'methods_demo'
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / 'synthetic_metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('SYNTHETIC DEMO ONLY - shared method settings, synthetic data; not Pavia results.')
    for row in rows:
        print(f"{row['method']}: AUROC={row['auroc']:.3f}, "
              f"known macro-F1={row['known_macro_f1']:.3f}, "
              f"validation FRR={row['actual_val_false_rejection_rate']:.3f}")
    print(f'CSV: {destination / "synthetic_metrics.csv"}')


if __name__ == '__main__':
    main()
