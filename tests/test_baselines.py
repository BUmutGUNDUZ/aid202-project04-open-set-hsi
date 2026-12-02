"""Unit tests for Random Forest baseline methods."""

import numpy as np
import pytest

from src.baselines import (
    train_random_forest,
    rf_confidence_scores
)


@pytest.fixture
def training_data():
    """Create a small reproducible synthetic dataset."""

    rng = np.random.default_rng(0)

    X = rng.normal(size=(40, 103))
    y = np.repeat([1, 2], 20)

    return X, y


def test_random_forest_configuration(training_data):
    """Verify the agreed Random Forest configuration."""

    X, y = training_data
    model = train_random_forest(X, y, seed=0)

    assert model.n_estimators == 100
    assert model.random_state == 0
    assert model.n_features_in_ == 103

    np.testing.assert_array_equal(
        model.classes_,
        np.array([1, 2])
    )


def test_random_forest_predictions(training_data):
    """Ensure predictions contain only known classes."""

    X, y = training_data
    model = train_random_forest(X, y, seed=0)

    predictions = model.predict(X)

    assert predictions.shape == (40,)
    assert np.all(np.isin(predictions, [1, 2]))


def test_rf_confidence_score_values():
    """Verify the exact unknownness score definition."""

    class DummyModel:
        def predict_proba(self, X):
            return np.array([
                [0.90, 0.10],
                [0.50, 0.50],
                [1.00, 0.00],
                [0.20, 0.80]
            ])

    X = np.zeros((4, 103))

    scores = rf_confidence_scores(DummyModel(), X)

    np.testing.assert_allclose(
        scores,
        np.array([0.10, 0.50, 0.00, 0.20])
    )


def test_rf_confidence_score_range(training_data):
    """Ensure scores are finite and bounded."""

    X, y = training_data
    model = train_random_forest(X, y, seed=0)

    scores = rf_confidence_scores(model, X)

    assert scores.shape == (40,)
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0) & (scores <= 1))


def test_random_forest_reproducibility(training_data):
    """Verify reproducibility with the same random seed."""

    X, y = training_data

    model1 = train_random_forest(X, y, seed=0)
    model2 = train_random_forest(X, y, seed=0)

    np.testing.assert_array_equal(
        model1.predict(X),
        model2.predict(X)
    )

    np.testing.assert_allclose(
        rf_confidence_scores(model1, X),
        rf_confidence_scores(model2, X)
    )