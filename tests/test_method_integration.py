"""Integration tests for the shared experiment pipeline."""

import numpy as np
import pytest

from src.baselines import train_random_forest
from src.experiments import METHODS, compute_method_scores


@pytest.fixture
def experiment_data():
    rng = np.random.default_rng(0)

    X_train = np.vstack([
        rng.normal(-2, 0.3, size=(30, 10)),
        rng.normal(2, 0.3, size=(30, 10))
    ])

    y_train = np.repeat([1, 2], 30)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_train[::3].copy(),
        "X_test": rng.normal(0, 3, size=(25, 10)),
        "known_classes": [1, 2]
    }


@pytest.fixture
def rf_model(experiment_data):
    return train_random_forest(
        experiment_data["X_train"],
        experiment_data["y_train"],
        seed=0
    )


def test_all_methods(experiment_data, rf_model):
    scores = compute_method_scores(
        experiment_data, rf_model, METHODS
    )

    assert set(scores) == set(METHODS)

    for method in METHODS:
        assert scores[method]["val"].shape == (20,)
        assert scores[method]["test"].shape == (25,)
        assert np.all(np.isfinite(scores[method]["val"]))
        assert np.all(np.isfinite(scores[method]["test"]))


def test_combined_matches_manual_calculation(
    experiment_data, rf_model
):
    scores = compute_method_scores(
        experiment_data, rf_model, METHODS
    )

    val = np.column_stack([
        scores["centroid_distance"]["val"],
        scores["pca_reconstruction"]["val"]
    ])

    test = np.column_stack([
        scores["centroid_distance"]["test"],
        scores["pca_reconstruction"]["test"]
    ])

    mean = val.mean(axis=0)
    scale = val.std(axis=0)

    scale[scale == 0] = 1.0

    expected = ((test - mean) / scale).mean(axis=1)

    np.testing.assert_allclose(
        scores["combined"]["test"],
        expected
    )


@pytest.mark.parametrize("method", METHODS)
def test_individual_matches_shared_run(
    experiment_data, rf_model, method
):
    all_scores = compute_method_scores(
        experiment_data, rf_model, METHODS
    )

    single_scores = compute_method_scores(
        experiment_data, rf_model, (method,)
    )

    for partition in ("val", "test"):
        np.testing.assert_allclose(
            single_scores[method][partition],
            all_scores[method][partition]
        )


def test_test_data_does_not_change_validation_scores(
    experiment_data, rf_model
):
    original = compute_method_scores(
        experiment_data, rf_model, METHODS
    )

    modified = {
        **experiment_data,
        "X_test": experiment_data["X_test"] + 100
    }

    changed = compute_method_scores(
        modified, rf_model, METHODS
    )

    for method in METHODS:
        np.testing.assert_allclose(
            original[method]["val"],
            changed[method]["val"]
        )