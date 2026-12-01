"""Project 04 evaluation. Higher scores indicate greater unknownness.

Calibrate the threshold on known validation samples; never recalibrate on test data.
Exclude label 0. Inputs are one-dimensional arrays in the same pixel order.
"""

import math
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def _vector(values, name, integer=False):
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; shape: {array.shape}")
    if integer and array.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer labels.")
    return array if integer else array.astype(float)


def _class_ids(values, name):
    array = _vector(values, name, integer=True)
    if len(array) == 0 or np.any(array <= 0):
        raise ValueError(f"{name} must be nonempty and contain positive class IDs.")
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name} contains duplicate class IDs.")
    return array


def calibrate_threshold(validation_scores, y_validation, known_classes, target_frr=0.05):
    """Select a rejection threshold using known validation samples.

    Rejection rule: score > threshold.
    Allow at most floor(target_frr * n_validation) rejected samples.
    Tied scores can make the actual rejection rate lower than the target.
    Reject unknown validation labels and ignore label 0.
    """
    known = _class_ids(known_classes, "known_classes")
    y = _vector(y_validation, "y_validation", integer=True)
    scores = _vector(validation_scores, "validation_scores")
    if len(y) != len(scores):
        raise ValueError("Validation labels and scores must have equal lengths.")
    if not np.isfinite(target_frr) or not 0 <= target_frr < 1:
        raise ValueError("target_frr must be in the interval [0, 1).")

    valid = y != 0
    y, scores = y[valid], scores[valid]
    if len(y) == 0:
        raise ValueError("No labeled validation samples are available.")
    if not np.all(np.isin(y, known)):
        raise ValueError("Validation data contains an unknown or unexpected class.")
    if not np.all(np.isin(known, y)):
        raise ValueError("Some known classes are missing from the validation data.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Labeled validation scores contain NaN or infinite values.")

    allowed = math.floor(float(target_frr) * len(scores) + 1e-12)
    threshold = float(np.sort(scores)[len(scores) - allowed - 1])
    return {
        "threshold": threshold,
        "n_val_known": int(len(scores)),
        "target_val_false_rejection_rate": float(target_frr),
        "actual_val_false_rejection_rate": float(np.mean(scores > threshold)),
    }


def evaluate_open_set(y_true, known_predictions, anomaly_scores,
                      known_classes, unknown_classes, threshold):
    """Compute test metrics for one scenario.

    known_predictions: Classifier predictions among known classes before
    rejection, for example RandomForestClassifier.predict(X_test).
    anomaly_scores: Continuous unknownness scores for the same pixels.
    threshold: The fixed threshold previously selected by calibrate_threshold.

    The project protocol requires every declared known and unknown class
    to appear in the test set. Missing classes raise an error rather than
    silently producing metrics, exposing problems in the data split early.
    """
    known = _class_ids(known_classes, "known_classes")
    unknown = _class_ids(unknown_classes, "unknown_classes")
    if np.intersect1d(known, unknown).size:
        raise ValueError("Known and unknown classes must not overlap.")
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite.")

    y = _vector(y_true, "y_true", integer=True)
    predictions = _vector(known_predictions, "known_predictions", integer=True)
    scores = _vector(anomaly_scores, "anomaly_scores")
    if not len(y) == len(predictions) == len(scores):
        raise ValueError("Test labels, predictions, and scores must have the same length.")

    valid = y != 0
    n_ignored = int(np.sum(~valid))
    y, predictions, scores = y[valid], predictions[valid], scores[valid]
    declared = np.concatenate([known, unknown])
    if len(y) == 0 or not np.all(np.isin(y, declared)):
        raise ValueError("Test labels are empty or contain a class not declared in the scenario.")
    missing = declared[~np.isin(declared, y)]
    if missing.size:
        raise ValueError(f"Classes missing from the test set: {missing.tolist()}")
    if not np.all(np.isin(predictions, known)):
        raise ValueError("known_predictions must contain only known-class predictions.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Labeled test scores contain NaN or infinite values.")

    is_known = np.isin(y, known)
    is_unknown = np.isin(y, unknown)
    rejected = scores > threshold
    final_predictions = predictions.astype(np.int64, copy=True)
    final_predictions[rejected] = -1  # A single shared 'unknown' prediction label.

    # Keep rejected known samples here so they count as errors.
    known_f1 = f1_score(y[is_known], final_predictions[is_known],
                       labels=known.tolist(), average="macro", zero_division=0)
    closed_f1 = f1_score(y[is_known], predictions[is_known],
                        labels=known.tolist(), average="macro", zero_division=0)
    return {
        "threshold": threshold,
        "auroc": float(roc_auc_score(is_unknown, scores)),
        "known_macro_f1": float(known_f1),
        "closed_set_known_macro_f1": float(closed_f1),
        "unknown_precision": float(precision_score(is_unknown, rejected, zero_division=0)),
        "unknown_recall": float(recall_score(is_unknown, rejected, zero_division=0)),
        "known_false_rejection_rate": float(np.mean(rejected[is_known])),
        "n_test_known": int(np.sum(is_known)),
        "n_test_unknown": int(np.sum(is_unknown)),
        "n_test_unlabeled_ignored": n_ignored,
        "n_predicted_unknown": int(np.sum(rejected)),
        "n_known_rejected": int(np.sum(rejected & is_known)),
    }
