"""Tests for the fixed-score threshold sensitivity analysis."""

import numpy as np

from src.threshold_sensitivity import (
    TARGET_FRRS,
    evaluate_threshold_grid
)


def test_threshold_grid_with_fixed_scores():
    data = {
        "known_classes": [1, 2],
        "unknown_classes": [3],
        "y_val": np.repeat([1, 2], 400),
        "y_test": np.array([1, 1, 2, 2, 3, 3]),
    }

    predictions = np.array([1, 1, 2, 2, 1, 2])
    val_scores = np.linspace(0, 1, 800)
    test_scores = np.array([0.1, 0.9, 0.2, 0.95, 0.85, 0.99])

    rows = evaluate_threshold_grid(
        data, predictions, val_scores, test_scores
    )

    assert len(rows) == len(TARGET_FRRS)

    assert [
        r["target_val_false_rejection_rate"]
        for r in rows
    ] == list(TARGET_FRRS)

    assert len({r["auroc"] for r in rows}) == 1

    assert rows[-1]["unknown_recall"] >= rows[0]["unknown_recall"]


def test_threshold_grid_with_tied_validation_scores():
    data = {
        "known_classes": [1, 2],
        "unknown_classes": [3],
        "y_val": np.repeat([1, 2], 400),
        "y_test": np.array([1, 2, 3]),
    }

    rows = evaluate_threshold_grid(
        data,
        np.array([1, 2, 1]),
        np.ones(800),
        np.array([0.5, 1.0, 1.5])
    )

    for row in rows:
        assert row["threshold"] == 1.0
        assert row["actual_val_false_rejection_rate"] == 0.0
        assert row["unknown_recall"] == 1.0
        assert row["known_false_rejection_rate"] == 0.0
