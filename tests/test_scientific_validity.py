"""Additional scientific validity checks for the final evaluation."""

import numpy as np
import pytest

from src.evaluation import calibrate_threshold, evaluate_open_set
from src.methods import WeightedScoreCombiner
from src.baselines import train_random_forest
from src.experiments import METHODS, compute_method_scores


TARGET_FRRS = (0.01, 0.025, 0.05, 0.10, 0.20)


@pytest.mark.parametrize("target", TARGET_FRRS)
def test_calibration_at_multiple_frr_targets(target):
    scores = np.arange(800, dtype=float)
    labels = np.repeat(np.arange(1, 9), 100)

    result = calibrate_threshold(
        scores, labels, list(range(1, 9)),
        target_frr=target
    )

    allowed = int(round(target * 800))

    assert result["threshold"] == scores[-allowed - 1]
    assert np.count_nonzero(
        scores > result["threshold"]
    ) == allowed

    assert result["actual_val_false_rejection_rate"] <= target


def test_thresholds_are_monotonic():
    scores = np.arange(800, dtype=float)
    labels = np.repeat(np.arange(1, 9), 100)

    thresholds = [
        calibrate_threshold(
            scores, labels, list(range(1, 9)),
            target_frr=target
        )["threshold"]
        for target in TARGET_FRRS
    ]

    assert np.all(np.diff(thresholds) <= 0)


def test_auroc_score_direction():
    arguments = {
        "y_true": [1, 1, 2, 2, 3, 3],
        "known_predictions": [1, 1, 2, 2, 1, 2],
        "known_classes": [1, 2],
        "unknown_classes": [3],
        "threshold": 0.5
    }

    scores = np.array([0.1, 0.2, 0.2, 0.3, 0.8, 0.9])

    correct = evaluate_open_set(
        anomaly_scores=scores, **arguments
    )

    reversed_scores = evaluate_open_set(
        anomaly_scores=-scores, **arguments
    )

    assert correct["auroc"] == 1.0
    assert reversed_scores["auroc"] == 0.0


def test_combined_score_increases_with_each_component():
    model = WeightedScoreCombiner(
        centroid_weight=0.5,
        normalization="zscore"
    ).fit([1, 2, 3], [10, 20, 30])

    centroid_increase = model.score(
        [1, 2, 3], [20, 20, 20]
    )

    pca_increase = model.score(
        [2, 2, 2], [10, 20, 30]
    )

    assert np.all(np.diff(centroid_increase) > 0)
    assert np.all(np.diff(pca_increase) > 0)


def test_threshold_changes_do_not_change_auroc():
    scores = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.9])

    results = [
        evaluate_open_set(
            y_true=[1, 1, 2, 2, 3, 3],
            known_predictions=[1, 1, 2, 2, 1, 2],
            anomaly_scores=scores,
            known_classes=[1, 2],
            unknown_classes=[3],
            threshold=threshold
        )
        for threshold in [0.2, 0.5, 0.8]
    ]

    assert len({r["auroc"] for r in results}) == 1

    recall = [r["unknown_recall"] for r in results]
    frr = [r["known_false_rejection_rate"] for r in results]

    assert np.all(np.diff(recall) <= 0)
    assert np.all(np.diff(frr) <= 0)


def test_test_labels_and_batch_do_not_influence_scores():
    rng = np.random.default_rng(42)

    X_train = np.vstack([
        rng.normal(-2, 0.3, size=(30, 10)),
        rng.normal(2, 0.3, size=(30, 10))
    ])

    y_train = np.repeat([1, 2], 30)

    data = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": rng.normal(size=(20, 10)),
        "y_val": np.repeat([1, 2], 10),
        "X_test": rng.normal(size=(12, 10)),
        "y_test": np.repeat([1, 2, 3], 4),
        "known_classes": [1, 2],
        "unknown_classes": [3]
    }

    rf = train_random_forest(X_train, y_train, seed=0)

    original = compute_method_scores(data, rf, METHODS)

    modified = {
        **data,
        "X_test": np.vstack([
            data["X_test"],
            np.full((5, 10), 10000.0)
        ]),
        "y_test": np.full(17, 3)
    }

    changed = compute_method_scores(modified, rf, METHODS)

    for method in METHODS:
        np.testing.assert_allclose(
            original[method]["val"],
            changed[method]["val"],
            rtol=1e-10,
            atol=1e-10
        )

        np.testing.assert_allclose(
            original[method]["test"],
            changed[method]["test"][:12],
            rtol=1e-10,
            atol=1e-10
        )
