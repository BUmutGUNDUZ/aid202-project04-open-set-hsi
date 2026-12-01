"""Small synthetic usage example; these are not actual Pavia experiment results."""

import csv
import json
from pathlib import Path
import numpy as np
from src.evaluation import calibrate_threshold, evaluate_open_set


def main():
    known_classes = [1, 2]
    unknown_classes = [3]

    # In real experiments, use method scores for known validation pixels here.
    validation_scores = np.arange(20, dtype=float) / 100
    y_validation = np.array([1, 2] * 10)
    calibration = calibrate_threshold(
        validation_scores, y_validation, known_classes, target_frr=0.05
    )

    # All three arrays must refer to the same test pixels in the same order.
    y_test = np.array([1, 1, 2, 2, 3, 3, 0])
    rf_predictions = np.array([1, 2, 2, 2, 1, 2, 1])
    test_scores = np.array([0.05, 0.08, 0.12, 0.25, 0.80, 0.15, np.nan])

    metrics = evaluate_open_set(
        y_true=y_test,
        known_predictions=rf_predictions,
        anomaly_scores=test_scores,
        known_classes=known_classes,
        unknown_classes=unknown_classes,
        threshold=calibration["threshold"],
    )
    print("Synthetic example; this is not a Pavia experiment.")
    print(json.dumps({"calibration": calibration, "metrics": metrics}, indent=2))

    row = {
        "method": "synthetic_demo",
        "scenario": "demo",
        "seed": 0,
        "withheld_classes": json.dumps(unknown_classes),
        **calibration,
        **metrics,
    }
    # Store synthetic output locally in a directory ignored by Git.
    destination = (Path(__file__).resolve().parents[1] / "data" / "processed"
                   / "evaluation_demo" / "demo_metrics.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
