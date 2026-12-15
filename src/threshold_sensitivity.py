"""Analyze rejection-threshold sensitivity without tuning on unknown data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .anomaly_experiments import ROOT, audit_split, provenance, digest
from .data import CLASS_NAMES, load_dataset, get_labeled_pixels
from .evaluation import calibrate_threshold, evaluate_open_set
from .experiments import METHODS, compute_method_scores, run_rf_baseline
from .splits import (
    load_experiment_splits,
    sample_nested_training_indices,
    sample_validation_indices,
    select_test_indices,
)


TARGET_FRRS = (0.01, 0.025, 0.05, 0.10, 0.20)
BUDGET = 30

METRICS = (
    "threshold",
    "auroc",
    "unknown_recall",
    "unknown_precision",
    "known_false_rejection_rate",
    "actual_val_false_rejection_rate",
    "known_macro_f1",
)

METHOD_NAMES = {
    "rf_confidence": "RF confidence",
    "centroid_distance": "Centroid",
    "pca_reconstruction": "PCA",
    "rx_mahalanobis": "RX",
    "combined": "Combined",
}


def prepare_splits():
    """Reconstruct the existing five-scenario evaluation protocol."""
    config, original = load_experiment_splits()

    image, truth = load_dataset()
    X, y, coordinates = get_labeled_pixels(image, truth)

    _, buffered = audit_split(
        config, original, y, coordinates, image.shape
    )

    classes = sorted(int(c) for c in np.unique(y))

    withheld = {
        c for split in original.values()
        for c in split["unknown_classes"]
    }

    additional = dict(zip(
        "CDE",
        [c for c in classes if c not in withheld][:3]
    ))

    assert additional == {"C": 1, "D": 2, "E": 3}

    pools = buffered[
        coordinates[:, 0], coordinates[:, 1]
    ]

    sampling = config["sampling"]
    budgets = sampling["training_budgets"]
    seeds = sampling["experiment_seeds"]

    splits = dict(original)

    for scenario, unknown in additional.items():
        known = [c for c in classes if c != unknown]

        splits[scenario] = {
            "known_classes": known,
            "unknown_classes": [unknown],
            "test_indices": select_test_indices(y, pools),
            "validation_indices": sample_validation_indices(
                y, pools, known,
                sampling["validation_samples_per_class"],
                sampling["validation_seed"]
            ),
            "training_indices": {
                seed: sample_nested_training_indices(
                    y, pools, known, budgets, seed
                )
                for seed in seeds
            },
        }

    audit, _ = audit_split(
        config, splits, y, coordinates, image.shape
    )

    return config, splits, X, y, audit


def evaluate_threshold_grid(data, predictions, val_scores, test_scores):
    """Evaluate fixed scores at predetermined validation FRR targets."""
    rows = []

    for target in TARGET_FRRS:
        calibration = calibrate_threshold(
            val_scores,
            data["y_val"],
            data["known_classes"],
            target_frr=target
        )

        metrics = evaluate_open_set(
            y_true=data["y_test"],
            known_predictions=predictions,
            anomaly_scores=test_scores,
            known_classes=data["known_classes"],
            unknown_classes=data["unknown_classes"],
            threshold=calibration["threshold"]
        )

        row = {**calibration, **metrics}

        assert row["actual_val_false_rejection_rate"] <= target + 1e-12

        rows.append(row)

    # Higher validation FRR permits a lower threshold.
    assert np.all(np.diff([
        r["threshold"] for r in rows
    ]) <= 0)

    # Lower thresholds cannot reduce the rejection rate.
    for metric in (
        "unknown_recall",
        "known_false_rejection_rate",
        "actual_val_false_rejection_rate"
    ):
        assert np.all(np.diff([
            r[metric] for r in rows
        ]) >= -1e-12)

    # AUROC depends on ranking, not the operating threshold.
    assert len({r["auroc"] for r in rows}) == 1

    return rows


def compare_reference(frame, reference_path):
    """Record differences from the archived Windows evaluation."""
    reference = pd.read_csv(reference_path)

    baseline = frame[
        np.isclose(frame["target_val_false_rejection_rate"], 0.05)
    ]

    reference = reference[reference["budget"] == BUDGET]

    keys = ["scenario", "method", "budget", "seed"]

    merged = baseline.merge(
        reference,
        on=keys,
        suffixes=("_local", "_reference"),
        validate="one_to_one"
    )

    assert len(merged) == len(baseline) == len(reference) == 75

    for metric in METRICS:
        merged[metric + "_absolute_difference"] = (
            merged[metric + "_local"]
            - merged[metric + "_reference"]
        ).abs()

    columns = keys + [
        metric + "_absolute_difference"
        for metric in METRICS
    ]

    return merged[columns]


def summarize(frame):
    keys = [
        "scenario", "withheld_class", "method",
        "budget", "target_val_false_rejection_rate"
    ]

    summary = frame.groupby(keys)[list(METRICS)].agg(
        ["mean", "std"]
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    return summary.reset_index()


def make_plots(summary, output):
    """Plot recall versus actual known-test rejection."""
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 7),
        sharex=True, sharey=True
    )

    for ax, (scenario, group) in zip(
        axes.flat, summary.groupby("scenario")
    ):
        for method in METHODS:
            rows = group[group["method"] == method].sort_values(
                "target_val_false_rejection_rate"
            )

            x = 100 * rows["known_false_rejection_rate_mean"]
            y = 100 * rows["unknown_recall_mean"]

            ax.plot(
                x, y, marker="o",
                label=METHOD_NAMES[method]
            )

            main = np.isclose(
                rows["target_val_false_rejection_rate"], 0.05
            )

            ax.scatter(
                x[main], y[main],
                s=100, facecolors="none",
                edgecolors="black", zorder=5
            )

        name = group["withheld_class"].iloc[0]
        ax.set_title(f"{scenario}: {name}")
        ax.grid(alpha=0.2)
        ax.set_xlim(-1, max(35, 100 * summary['known_false_rejection_rate_mean'].max() + 2))
        ax.set_ylim(-1, 101)

    axes.flat[-1].axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()

    axes.flat[-1].legend(
        handles, labels, loc="center",
        frameon=False
    )

    fig.supxlabel("Known test false rejection rate (%)")
    fig.supylabel("Unknown recall (%)")

    fig.suptitle(
        "Threshold sensitivity at 30 training labels per class\n"
        "Mean over three seeds; black rings mark the 5% validation target"
    )

    fig.tight_layout()

    for extension in ("png", "pdf"):
        fig.savefig(
            output / f"threshold_tradeoff.{extension}",
            dpi=200, bbox_inches="tight"
        )

    plt.close(fig)

    fig, axes = plt.subplots(
        2, 3, figsize=(12, 7),
        sharex=True, sharey=True
    )

    for ax, (scenario, group) in zip(
        axes.flat, summary.groupby("scenario")
    ):
        for method in METHODS:
            rows = group[group["method"] == method].sort_values(
                "target_val_false_rejection_rate"
            )

            ax.errorbar(
                100 * rows["target_val_false_rejection_rate"],
                100 * rows["unknown_recall_mean"],
                yerr=100 * rows["unknown_recall_std"],
                marker="o", capsize=2,
                label=METHOD_NAMES[method]
            )

        ax.axvline(5, linestyle="--", color="gray")
        ax.set_title(
            f"{scenario}: {group['withheld_class'].iloc[0]}"
        )
        ax.set_xticks([1, 2.5, 5, 10, 20])
        ax.grid(alpha=0.2)

    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)

    fig.supxlabel("Target validation false rejection rate (%)")
    fig.supylabel("Unknown recall (%)")
    fig.suptitle("Unknown recall sensitivity (mean ± sample SD)")
    fig.tight_layout()

    for extension in ("png", "pdf"):
        fig.savefig(
            output / f"recall_vs_target.{extension}",
            dpi=200, bbox_inches="tight"
        )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--output-dir", type=Path, required=True
    )

    args = parser.parse_args()
    output = args.output_dir.resolve()

    if output.exists():
        parser.error("Choose a new output directory.")

    source = provenance()
    config, splits, X, y, audit = prepare_splits()

    seeds = config["sampling"]["experiment_seeds"]
    rows = []

    for scenario, split in splits.items():
        unknown = split["unknown_classes"][0]

        for seed in seeds:
            train = split["training_indices"][seed][BUDGET]
            val = split["validation_indices"]
            test = split["test_indices"]

            data = {
                "seed": seed,
                "known_classes": split["known_classes"],
                "unknown_classes": split["unknown_classes"],
                "X_train": X[train],
                "y_train": y[train],
                "X_val": X[val],
                "y_val": y[val],
                "X_test": X[test],
                "y_test": y[test],
            }

            assert len(train) == 240
            assert len(val) == 800
            assert not np.any(y[train] == unknown)
            assert not np.any(y[val] == unknown)

            model, predictions = run_rf_baseline(data)
            scores = compute_method_scores(data, model, METHODS)

            for method, values in scores.items():
                evaluations = evaluate_threshold_grid(
                    data, predictions,
                    values["val"], values["test"]
                )

                for metrics in evaluations:
                    rows.append({
                        "scenario": scenario,
                        "withheld_class": CLASS_NAMES[unknown],
                        "method": method,
                        "budget": BUDGET,
                        "seed": seed,
                        **metrics
                    })

            print(
                f"Finished {scenario}: "
                f"{CLASS_NAMES[unknown]}, seed={seed}",
                flush=True
            )

    frame = pd.DataFrame(rows)

    assert len(frame) == 375
    assert not frame.duplicated([
        "scenario", "method", "budget", "seed",
        "target_val_false_rejection_rate"
    ]).any()

    summary = summarize(frame)
    assert len(summary) == 125

    reference_path = (
        ROOT / "results" / config["split_id"]
        / "class_extension" / "extension_all_runs.csv"
    )

    comparison = compare_reference(frame, reference_path)

    output.mkdir(parents=True, exist_ok=False)

    frame.to_csv(output / "all_runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)

    comparison.to_csv(
        output / "reference_comparison.csv", index=False
    )

    manifest = {
        "source": source,
        "analysis_source_sha256": digest(Path(__file__)),
        "split_id": config["split_id"],
        "budget": BUDGET,
        "seeds": seeds,
        "target_frrs": list(TARGET_FRRS),
        "primary_target_frr": 0.05,
        "method_rows": len(frame),
        "reference_sha256": digest(reference_path),
        "purpose": "Post-hoc threshold sensitivity; not threshold selection",
        "threshold_selection": "Known validation scores only",
        "data_sha256": {
            name: digest(ROOT / "data" / "raw" / name)
            for name in ("PaviaU.mat", "PaviaU_gt.mat")
        },
        "split_audit": audit,
    }

    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    make_plots(summary, output)

    print("\nSensitivity analysis completed.")
    print(f"Method rows: {len(frame)}")
    print(f"Summary rows: {len(summary)}")
    print("\nMaximum differences from archived 5% results:")
    print(comparison.groupby("method").max(numeric_only=True).to_string())
    print(f"\nOutputs: {output}")


if __name__ == "__main__":
    main()
