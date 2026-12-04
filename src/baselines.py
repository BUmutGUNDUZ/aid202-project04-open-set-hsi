"""Baseline methods for pixel-wise open-set HSI classification."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted
from .methods import PCADetector


def train_random_forest(X_train, y_train, seed=0):
    """Train a Random Forest using budgeted known-class pixels."""

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


def rf_confidence_scores(model, X):
    """Compute unknownness scores using maximum RF probability."""

    probabilities = model.predict_proba(X)

    max_confidence = np.max(probabilities, axis=1)

    anomaly_scores = 1.0 - max_confidence

    return anomaly_scores


class CentroidDetector(PCADetector):
    """Minimum Euclidean distance to known-class centroids in PCA space."""

    def fit(self, X_train, y_train):
        """Fit preprocessing and compute known-class centroids."""

        super().fit(X_train, y_train)

        y_train = np.asarray(y_train)

        Z_train = self.pca_.transform(
            self._transform(X_train)
        )

        self.centroids_ = np.array([
            Z_train[y_train == class_id].mean(axis=0)
            for class_id in self.classes_
        ])

        return self

    def score(self, X):
        """Return the distance to the nearest known-class centroid."""

        check_is_fitted(self, ["centroids_"])

        Z = self.pca_.transform(self._transform(X))

        distances = np.linalg.norm(
            Z[:, None, :] - self.centroids_[None, :, :],
            axis=2
        )

        return np.min(distances, axis=1)

    def reconstruction_scores(self, X):
        """Compute PCA reconstruction errors using the same fitted PCA."""

        return super().score(X)