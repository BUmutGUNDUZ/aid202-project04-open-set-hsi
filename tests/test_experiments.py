"""Unit tests for the experiment pipeline."""

import csv
import json

import numpy as np
import pytest

from src import experiments


def test_closed_set_evaluation():
    """Ensure unknown pixels are excluded from closed-set metrics."""

    data = {
        "y_test": np.array([1, 1, 2, 2, 3, 3]),
        "known_classes": [1, 2],
        "unknown_classes": [3]
    }

    predictions = np.array([1, 1, 2, 2, 1, 2])

    results = experiments.evaluate_closed_set(
        data, predictions
    )

    assert results["accuracy"] == pytest.approx(1.0)
    assert results["closed_set_known_macro_f1"] == pytest.approx(1.0)
    assert results["n_test_known"] == 4
    assert results["n_test_unknown"] == 2


def test_valid_scores():
    """Accept finite RF scores within the valid range."""

    scores = np.array([0.0, 0.5, 1.0])
    labels = np.array([1, 2, 1])

    experiments.validate_scores(scores, labels)


@pytest.mark.parametrize("scores", [
    np.array([0.1, 0.2]),
    np.array([0.1, np.nan, 0.3]),
    np.array([0.1, np.inf, 0.3]),
    np.array([-0.1, 0.2, 0.3]),
    np.array([0.1, 0.2, 1.1])
])
def test_invalid_scores(scores):
    """Reject invalid shapes, non-finite and out-of-range scores."""

    labels = np.array([1, 2, 1])

    with pytest.raises(AssertionError):
        experiments.validate_scores(scores, labels)


def test_rejection_evaluation():
    """Verify calibration and unknown detection counts."""

    data = {
        "y_val": np.repeat([1, 2], 10),
        "y_test": np.array([1, 2, 3, 3]),
        "known_classes": [1, 2],
        "unknown_classes": [3]
    }

    val_scores = np.linspace(0.0, 0.19, 20)
    test_scores = np.array([0.05, 0.40, 0.10, 0.80])
    predictions = np.array([1, 2, 1, 2])

    results = experiments.evaluate_rejection(
        data,
        predictions,
        val_scores,
        test_scores
    )

    assert results["threshold"] == pytest.approx(0.18)
    assert results["actual_val_false_rejection_rate"] == pytest.approx(0.05)

    assert results["tp"] == 1
    assert results["fp"] == 1
    assert results["fn"] == 1
    assert results["tn"] == 1

    assert results["unknown_precision"] == pytest.approx(0.5)
    assert results["unknown_recall"] == pytest.approx(0.5)
    assert results["known_false_rejection_rate"] == pytest.approx(0.5)


def test_save_experiment_results(tmp_path, monkeypatch):
    """Verify result directory, filename and CSV contents."""

    monkeypatch.setattr(
        experiments, "RESULTS_DIR", tmp_path
    )

    results = {
        "method": "rf_confidence",
        "split_id": "test_split",
        "scenario": "A",
        "withheld_classes": json.dumps([7]),
        "budget": 30,
        "seed": 0,
        "auroc": 0.75
    }

    output_path = experiments.save_experiment_results(results)

    expected_path = (
        tmp_path
        / "test_split"
        / "rf_confidence_A_30_0.csv"
    )

    assert output_path == expected_path
    assert output_path.exists()

    with output_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["method"] == "rf_confidence"
    assert json.loads(rows[0]["withheld_classes"]) == [7]
    assert float(rows[0]["auroc"]) == pytest.approx(0.75)