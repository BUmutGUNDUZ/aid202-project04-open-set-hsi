"""Run reproducible pixel-wise open-set HSI experiments."""

import argparse
import csv
import json
import math
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score, classification_report

from .data import load_dataset, get_labeled_pixels
from .splits import load_experiment_splits
from .baselines import (
    train_random_forest,
    rf_confidence_scores,
    CentroidDetector
)
from .evaluation import calibrate_threshold, evaluate_open_set
import subprocess
from .methods import (
    MahalanobisDetector,
    WeightedScoreCombiner
)

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "data" / "processed" / "shared_runner"
TARGET_FRR = 0.05
METHODS = (
    "rf_confidence",
    "centroid_distance",
    "pca_reconstruction",
    "rx_mahalanobis",
    "combined"
)

def get_code_version():
    """Return the Git commit identifier for the experiment code."""

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        text=True
    ).strip()


def prepare_experiment_data(scenario, budget, seed):
    """Load the fixed training, validation and test samples."""

    image, ground_truth = load_dataset()
    X, y, coordinates = get_labeled_pixels(image, ground_truth)

    config, splits = load_experiment_splits()

    selected_split = splits[scenario]

    train_indices = selected_split["training_indices"][seed][budget]
    val_indices = selected_split["validation_indices"]
    test_indices = selected_split["test_indices"]

    return {
        "split_id": config["split_id"],
        "scenario": scenario,
        "budget": budget,
        "seed": seed,
        "known_classes": selected_split["known_classes"],
        "unknown_classes": selected_split["unknown_classes"],
        "X_train": X[train_indices],
        "y_train": y[train_indices],
        "X_val": X[val_indices],
        "y_val": y[val_indices],
        "X_test": X[test_indices],
        "y_test": y[test_indices],
        "test_coordinates": coordinates[test_indices],
    }


def run_rf_baseline(data):
    """Train the shared Random Forest and predict test labels."""

    model = train_random_forest(
        X_train=data["X_train"],
        y_train=data["y_train"],
        seed=data["seed"]
    )

    known_predictions = model.predict(data["X_test"])

    return model, known_predictions


def evaluate_closed_set(data, known_predictions):
    """Evaluate RF classification on known test pixels only."""

    y_test = data["y_test"]
    known_classes = data["known_classes"]

    known_mask = np.isin(y_test, known_classes)

    y_known = y_test[known_mask]
    predictions_known = known_predictions[known_mask]

    accuracy = accuracy_score(
        y_known,
        predictions_known
    )

    macro_f1 = f1_score(
        y_known,
        predictions_known,
        labels=known_classes,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "closed_set_known_macro_f1": float(macro_f1),
        "n_test_known": int(np.sum(known_mask)),
        "n_test_unknown": int(np.sum(~known_mask)),
        "classification_report": classification_report(
            y_known,
            predictions_known,
            labels=known_classes,
            digits=4,
            zero_division=0
        )
    }


def save_experiment_results(results):
    """Save one experimental result under its spatial split directory."""

    split_dir = RESULTS_DIR / results["split_id"]
    split_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        f"{results['method']}_"
        f"{results['scenario']}_"
        f"{results['budget']}_"
        f"{results['seed']}.csv"
    )

    output_path = split_dir / filename

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results.keys())
        )

        writer.writeheader()
        writer.writerow(results)

    return output_path


def validate_scores(scores, labels, bounded=True):
    """Validate anomaly scores according to the method."""

    assert scores.shape == (len(labels),)
    assert np.all(np.isfinite(scores))

    if bounded:
        assert np.all((scores >= 0) & (scores <= 1))



def evaluate_rejection(data, known_predictions, val_scores, test_scores):
    """Calibrate on known validation data and evaluate fixed test scores."""
    calibration = calibrate_threshold(
        validation_scores=val_scores,
        y_validation=data["y_val"],
        known_classes=data["known_classes"],
        target_frr=TARGET_FRR,
    )
    threshold = calibration["threshold"]
    assert np.isfinite(threshold)
    assert np.sum(val_scores > threshold) <= math.floor(
        TARGET_FRR * calibration["n_val_known"] + 1e-12
    )
    metrics = evaluate_open_set(
        y_true=data["y_test"],
        known_predictions=known_predictions,
        anomaly_scores=test_scores,
        known_classes=data["known_classes"],
        unknown_classes=data["unknown_classes"],
        threshold=threshold,
    )
    rejected = test_scores > threshold
    is_unknown = np.isin(data["y_test"], data["unknown_classes"])
    is_known = np.isin(data["y_test"], data["known_classes"])
    counts = {
        "tp": int(np.sum(rejected & is_unknown)),
        "fp": int(np.sum(rejected & is_known)),
        "fn": int(np.sum(~rejected & is_unknown)),
        "tn": int(np.sum(~rejected & is_known)),
    }
    assert counts["tp"] + counts["fn"] == metrics["n_test_unknown"]
    assert counts["tn"] + counts["fp"] == metrics["n_test_known"]
    assert counts["tp"] + counts["fp"] == metrics["n_predicted_unknown"]
    return {**calibration, **metrics, **counts}


def compute_method_scores(data, model, methods):
    """Compute requested anomaly scores using shared fitted models."""

    scores = {}

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]

    if "rf_confidence" in methods:
        scores["rf_confidence"] = {
            "val": rf_confidence_scores(model, X_val),
            "test": rf_confidence_scores(model, X_test),
            "settings": {
                "score_definition": "1 - max_predict_proba",
                "preprocessing": "none"
            }
        }

    pca_methods = {
        "centroid_distance",
        "pca_reconstruction",
        "combined"
    }

    if pca_methods.intersection(methods):

        detector = CentroidDetector(
            n_components=0.95,
            standardize=True
        ).fit(X_train, y_train)

        assert np.array_equal(
            detector.classes_,
            np.array(data["known_classes"])
        )

        pca_settings = {
            "preprocessing": "StandardScaler + PCA",
            "pca_variance_target": 0.95,
            "pca_n_components": detector.n_components_,
            "pca_explained_variance": float(
                detector.pca_.explained_variance_ratio_.sum()
            )
        }

        if (
            "centroid_distance" in methods
            or "combined" in methods
        ):
            centroid_val = detector.score(X_val)
            centroid_test = detector.score(X_test)

            scores["centroid_distance"] = {
                "val": centroid_val,
                "test": centroid_test,
                "settings": {
                    **pca_settings,
                    "score_definition":
                        "minimum Euclidean distance to class centroids"
                }
            }

        if (
            "pca_reconstruction" in methods
            or "combined" in methods
        ):
            pca_val = detector.reconstruction_scores(X_val)
            pca_test = detector.reconstruction_scores(X_test)

            scores["pca_reconstruction"] = {
                "val": pca_val,
                "test": pca_test,
                "settings": {
                    **pca_settings,
                    "score_definition":
                        "mean squared reconstruction error in standardized space"
                }
            }

        if "combined" in methods:

            combiner = WeightedScoreCombiner(
                centroid_weight=0.5,
                normalization="zscore"
            ).fit(centroid_val, pca_val)

            scores["combined"] = {
                "val": combiner.score(
                    centroid_val, pca_val
                ),
                "test": combiner.score(
                    centroid_test, pca_test
                ),
                "settings": {
                    **pca_settings,
                    "score_definition":
                        "weighted sum of normalized centroid and PCA scores",
                    "normalization": "zscore",
                    "normalization_reference": "known validation",
                    "centroid_weight": 0.5,
                    "pca_weight": 0.5,
                    "normalization_means": json.dumps(
                        combiner.scaler_.mean_.tolist()
                    ),
                    "normalization_scales": json.dumps(
                        combiner.scaler_.scale_.tolist()
                    ),
                    "constant_components": json.dumps(
                        combiner.constant_components_.tolist()
                    )
                }
            }

    if "rx_mahalanobis" in methods:

        detector = MahalanobisDetector(
            mode="global",
            standardize=True,
            ridge=1e-6
        ).fit(X_train, y_train)

        scores["rx_mahalanobis"] = {
            "val": detector.score(X_val),
            "test": detector.score(X_test),
            "settings": {
                "score_definition":
                    "global squared Mahalanobis distance",
                "preprocessing": "StandardScaler",
                "covariance_estimator": "LedoitWolf",
                "mode": "global",
                "ridge": 1e-6
            }
        }

    return {
        method: scores[method]
        for method in methods
    }


def run_experiments(scenario, budget, seed, methods=METHODS):
    """Run multiple rejection methods with shared RF predictions."""

    methods = tuple(methods)

    if not methods or any(m not in METHODS for m in methods):
        raise ValueError("Invalid experiment methods.")

    data = prepare_experiment_data(scenario, budget, seed)

    model, known_predictions = run_rf_baseline(data)

    assert np.array_equal(
        model.classes_,
        np.array(data["known_classes"])
    )

    assert len(known_predictions) == len(data["y_test"])

    assert np.all(
        np.isin(known_predictions, data["known_classes"])
    )

    closed_results = evaluate_closed_set(
        data, known_predictions
    )

    method_scores = compute_method_scores(
        data, model, methods
    )

    common_results = {
        "split_id": data["split_id"],
        "scenario": data["scenario"],
        "withheld_classes": json.dumps(data["unknown_classes"]),
        "budget": data["budget"],
        "seed": data["seed"],
        "n_estimators": len(model.estimators_),
        "model_settings": json.dumps(
            model.get_params(), sort_keys=True
        ),
        "input_features": model.n_features_in_,
        "rejection_rule": "score > threshold",
        "known_classes": json.dumps(data["known_classes"]),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "code_commit": get_code_version(),
        "n_train": len(data["y_train"]),
        "n_val": len(data["y_val"]),
        "n_test": len(data["y_test"]),
        "closed_set_accuracy": closed_results["accuracy"]
    }

    all_results = []

    for method, score_data in method_scores.items():

        val_scores = score_data["val"]
        test_scores = score_data["test"]

        bounded = method == "rf_confidence"

        validate_scores(
            val_scores, data["y_val"], bounded=bounded
        )

        validate_scores(
            test_scores, data["y_test"], bounded=bounded
        )

        if method != "combined":
            assert np.all(val_scores >= 0)
            assert np.all(test_scores >= 0)

        rejection_results = evaluate_rejection(
            data,
            known_predictions,
            val_scores,
            test_scores
        )

        assert np.isclose(
            rejection_results["closed_set_known_macro_f1"],
            closed_results["closed_set_known_macro_f1"]
        )

        results = {
            "method": method,
            **common_results,
            **score_data["settings"],
            **rejection_results
        }

        all_results.append(results)

    return all_results, closed_results["classification_report"]


def run_rf_experiment(scenario, budget, seed):
    """Run RF confidence rejection only."""

    results, report = run_experiments(
        scenario, budget, seed,
        methods=("rf_confidence",)
    )

    return results[0], report


def run_centroid_experiment(scenario, budget, seed):
    """Run centroid distance rejection only."""

    results, report = run_experiments(
        scenario, budget, seed,
        methods=("centroid_distance",)
    )

    return results[0], report

def print_results(results, class_report):
    """Print the essential metrics and class-wise closed-set report."""
    print(f"{results['method']} | {results['split_id']}")
    print(f"Scenario: {results['scenario']} | Budget: {results['budget']} | Seed: {results['seed']}")
    for key in (
        "closed_set_accuracy", "closed_set_known_macro_f1", "threshold",
        "actual_val_false_rejection_rate", "auroc", "known_macro_f1",
        "unknown_precision", "unknown_recall", "known_false_rejection_rate",
    ):
        print(f"{key}: {results[key]:.4f}")
    for key in ("n_train", "n_val", "n_test", "tp", "fp", "fn", "tn"):
        print(f"{key}: {results[key]}")
    print("\nClosed-set classification report:")
    print(class_report)
    print("All experiment checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--method",
        choices=[*METHODS, "all"],
        default="rf_confidence"
    )

    parser.add_argument(
        "--scenario", choices=["A", "B"], default="A"
    )

    parser.add_argument(
        "--budget", type=int, choices=[10, 30, 100], default=30
    )

    parser.add_argument(
        "--seed", type=int, choices=[0, 1, 2], default=0
    )

    args = parser.parse_args()

    methods = (
        METHODS if args.method == "all"
        else (args.method,)
    )

    all_results, class_report = run_experiments(
        args.scenario,
        args.budget,
        args.seed,
        methods=methods
    )

    for results in all_results:

        print("\n" + "=" * 60)

        print_results(results, class_report)

        print(
            "\nResults saved to:",
            save_experiment_results(results)
        )

if __name__ == "__main__":
    main()
