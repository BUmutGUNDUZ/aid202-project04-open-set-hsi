
"""Analyze open-set detector behavior without tuning the models."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import roc_curve, roc_auc_score

from .data import CLASS_NAMES
from .experiments import (
    ROOT_DIR,
    METHODS,
    prepare_experiment_data,
    run_rf_baseline,
    compute_method_scores,
    evaluate_rejection,
    validate_scores
)


FIGURES_DIR = ROOT_DIR / "figures" / "diagnostics"

METHOD_NAMES = {
    "rf_confidence": "RF Confidence",
    "centroid_distance": "Centroid Distance",
    "pca_reconstruction": "PCA Reconstruction",
    "rx_mahalanobis": "RX / Mahalanobis",
    "combined": "Combined"
}


def save_figure(fig, filename):
    """Save a diagnostic figure."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    path = FIGURES_DIR / filename

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path}")


def analyze_scenario(scenario, budget, seed):
    """Run diagnostics for one fixed experimental condition."""

    data = prepare_experiment_data(scenario, budget, seed)

    model, predictions = run_rf_baseline(data)

    scores = compute_method_scores(data, model, METHODS)

    y_test = data["y_test"]

    known_mask = np.isin(y_test, data["known_classes"])
    unknown_mask = np.isin(y_test, data["unknown_classes"])

    prefix = f"{scenario}_{budget}_{seed}"

    print("\n" + "=" * 60)
    print(f"Scenario {scenario} | Budget {budget} | Seed {seed}")
    print("=" * 60)

    # Check sample counts and withheld classes.

    assert len(data["X_train"]) == budget * len(data["known_classes"])

    assert not np.any(
        np.isin(data["y_train"], data["unknown_classes"])
    )

    assert not np.any(
        np.isin(data["y_val"], data["unknown_classes"])
    )

    assert np.array_equal(
        model.classes_,
        np.array(data["known_classes"])
    )

    print("\nUnknown RF predictions:")

    classes, counts = np.unique(
        predictions[unknown_mask],
        return_counts=True
    )

    for class_id, count in sorted(
        zip(classes, counts),
        key=lambda item: item[1],
        reverse=True
    ):
        percentage = 100 * count / unknown_mask.sum()

        print(
            f"{CLASS_NAMES[class_id]}: "
            f"{count} ({percentage:.2f}%)"
        )

    # Plot unknown RF prediction distribution.

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        [CLASS_NAMES[c] for c in classes],
        counts
    )

    ax.set_ylabel("Number of unknown pixels")
    ax.set_xlabel("RF predicted class")

    ax.tick_params(axis="x", rotation=35)

    save_figure(fig, f"unknown_predictions_{prefix}.png")

    # Plot anomaly score distributions.

    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    axes = axes.ravel()

    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))

    rejection_rates = []

    for index, method in enumerate(METHODS):

        val_scores = scores[method]["val"]
        test_scores = scores[method]["test"]

        validate_scores(
            val_scores,
            data["y_val"],
            bounded=(method == "rf_confidence")
        )

        validate_scores(
            test_scores,
            y_test,
            bounded=(method == "rf_confidence")
        )

        metrics = evaluate_rejection(
            data,
            predictions,
            val_scores,
            test_scores
        )

        threshold = metrics["threshold"]

        known_scores = test_scores[known_mask]
        unknown_scores = test_scores[unknown_mask]

        # Independently verify AUROC and rejection counts.

        independent_auc = roc_auc_score(
            unknown_mask.astype(int),
            test_scores
        )

        assert np.isclose(independent_auc, metrics["auroc"])

        rejected = test_scores > threshold

        assert np.sum(rejected & unknown_mask) == metrics["tp"]
        assert np.sum(rejected & known_mask) == metrics["fp"]
        assert np.sum(~rejected & unknown_mask) == metrics["fn"]
        assert np.sum(~rejected & known_mask) == metrics["tn"]

        print(f"\n{METHOD_NAMES[method]}")

        print(f"AUROC: {independent_auc:.6f}")
        print(f"Threshold: {threshold:.6f}")

        print(
            f"Known score median: "
            f"{np.median(known_scores):.6f}"
        )

        print(
            f"Unknown score median: "
            f"{np.median(unknown_scores):.6f}"
        )

        # Use shared histogram bins for both groups.

        bins = np.histogram_bin_edges(
            test_scores,
            bins=50
        )

        ax = axes[index]

        ax.hist(
            known_scores,
            bins=bins,
            density=True,
            alpha=0.5,
            label="Known"
        )

        ax.hist(
            unknown_scores,
            bins=bins,
            density=True,
            alpha=0.5,
            label="Unknown"
        )

        ax.axvline(
            threshold,
            linestyle="--",
            color="black",
            label="Threshold"
        )

        ax.set_xlabel("Anomaly score")
        ax.set_ylabel("Density")
        ax.set_title(METHOD_NAMES[method])
        ax.legend(fontsize=8)

        # ROC curve.

        fpr, tpr, _ = roc_curve(
            unknown_mask.astype(int),
            test_scores
        )

        ax_roc.plot(
            fpr,
            tpr,
            label=(
                f"{METHOD_NAMES[method]} "
                f"({independent_auc:.3f})"
            )
        )

        # Class-wise false rejection rates.

        class_rates = []

        for class_id in data["known_classes"]:

            class_mask = y_test == class_id

            rate = np.mean(rejected[class_mask])

            class_rates.append(rate)

            print(
                f"  {CLASS_NAMES[class_id]} FRR: "
                f"{100 * rate:.2f}%"
            )

        rejection_rates.append(class_rates)

    axes[-1].axis("off")

    fig.tight_layout()

    save_figure(fig, f"score_distributions_{prefix}.png")

    ax_roc.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random ranking"
    )

    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.legend(fontsize=8)

    save_figure(fig_roc, f"roc_curves_{prefix}.png")

    # Class-wise rejection heatmap.

    rejection_rates = np.asarray(rejection_rates)

    fig, ax = plt.subplots(figsize=(11, 4))

    heatmap = ax.imshow(
        rejection_rates * 100,
        aspect="auto",
        cmap="YlOrRd",
        vmin=0,
        vmax=100
    )

    ax.set_xticks(
        range(len(data["known_classes"]))
    )

    ax.set_xticklabels(
        [CLASS_NAMES[c] for c in data["known_classes"]],
        rotation=35,
        ha="right"
    )

    ax.set_yticks(range(len(METHODS)))

    ax.set_yticklabels(
        [METHOD_NAMES[m] for m in METHODS]
    )

    for i in range(len(METHODS)):
        for j in range(len(data["known_classes"])):

            rate = rejection_rates[i, j] * 100

            ax.text(
                j,
                i,
                f"{rate:.1f}",
                ha="center",
                va="center",
                color="white" if rate > 60 else "black",
                fontsize=8
            )

    fig.colorbar(
        heatmap,
        ax=ax,
        label="False rejection rate (%)"
    )

    save_figure(fig, f"classwise_frr_{prefix}.png")

    # Inspect PCA configuration and score correlation.

    pca_settings = scores["pca_reconstruction"]["settings"]

    print("\nPCA configuration:")

    print(
        "Retained components:",
        pca_settings["pca_n_components"]
    )

    print(
        "Explained variance:",
        pca_settings["pca_explained_variance"]
    )

    centroid = scores["centroid_distance"]["test"]
    reconstruction = scores["pca_reconstruction"]["test"]

    print("\nCentroid-PCA Pearson correlation:")

    for name, mask in [
        ("Known", known_mask),
        ("Unknown", unknown_mask)
    ]:

        correlation = np.corrcoef(
            centroid[mask],
            reconstruction[mask]
        )[0, 1]

        print(f"{name}: {correlation:.4f}")

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        centroid[known_mask],
        reconstruction[known_mask],
        s=8,
        alpha=0.25,
        label="Known"
    )

    ax.scatter(
        centroid[unknown_mask],
        reconstruction[unknown_mask],
        s=8,
        alpha=0.5,
        label="Unknown"
    )

    ax.set_xlabel("Centroid distance")
    ax.set_ylabel("PCA reconstruction error")
    ax.legend()

    save_figure(fig, f"score_correlation_{prefix}.png")

    print("\nAll diagnostic consistency checks passed.")


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--scenario",
        choices=["A", "B", "all"],
        default="all"
    )

    parser.add_argument(
        "--budget",
        type=int,
        choices=[10, 30, 100],
        default=30
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=[0, 1, 2],
        default=0
    )

    args = parser.parse_args()

    scenarios = (
        ["A", "B"]
        if args.scenario == "all"
        else [args.scenario]
    )

    for scenario in scenarios:

        analyze_scenario(
            scenario,
            args.budget,
            args.seed
        )


if __name__ == "__main__":
    main()
