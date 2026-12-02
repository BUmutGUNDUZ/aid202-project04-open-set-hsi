"""Baseline methods for pixel-wise open-set HSI classification."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier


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