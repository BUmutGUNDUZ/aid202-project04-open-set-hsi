"""Unit tests for the PCA-based centroid detector."""

import numpy as np
import pytest

from src.baselines import CentroidDetector
from src.methods import PCADetector


@pytest.fixture
def training_data():
    rng = np.random.default_rng(0)

    X = np.vstack([
        rng.normal(-2, 0.2, size=(20, 10)),
        rng.normal(2, 0.2, size=(20, 10))
    ])

    y = np.repeat([1, 2], 20)

    return X, y


def test_centroid_configuration(training_data):
    X, y = training_data

    detector = CentroidDetector().fit(X, y)

    np.testing.assert_array_equal(
        detector.classes_, [1, 2]
    )

    assert detector.centroids_.shape == (
        2, detector.n_components_
    )

    assert detector.pca_.explained_variance_ratio_.sum() >= 0.95


def test_centroid_score_values(training_data):
    X, y = training_data

    detector = CentroidDetector().fit(X, y)

    Z = detector.pca_.transform(
        detector.scaler_.transform(X)
    )

    centroids = np.array([
        Z[y == class_id].mean(axis=0)
        for class_id in detector.classes_
    ])

    expected = np.array([
        min(np.linalg.norm(pixel - center)
            for center in centroids)
        for pixel in Z
    ])

    np.testing.assert_allclose(
        detector.score(X), expected
    )


def test_distant_samples_have_higher_scores(training_data):
    X, y = training_data

    detector = CentroidDetector().fit(X, y)

    known_samples = np.array([
        [-2.0] * 10,
        [2.0] * 10
    ])

    distant_samples = np.array([
        [-20.0] * 10,
        [20.0] * 10
    ])

    assert np.min(detector.score(distant_samples)) > np.max(
        detector.score(known_samples)
    )


def test_score_shape_and_range(training_data):
    X, y = training_data

    detector = CentroidDetector().fit(X, y)

    scores = detector.score(X)

    assert scores.shape == (len(X),)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0)


def test_shared_pca_reconstruction(training_data):
    X, y = training_data

    centroid = CentroidDetector().fit(X, y)
    pca = PCADetector().fit(X, y)

    np.testing.assert_allclose(
        centroid.reconstruction_scores(X),
        pca.score(X)
    )


def test_centroid_reproducibility(training_data):
    X, y = training_data

    first = CentroidDetector().fit(X, y)
    second = CentroidDetector().fit(X, y)

    np.testing.assert_allclose(
        first.score(X), second.score(X)
    )