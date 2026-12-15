"""Post-hoc class-level analysis of fixed open-set detection scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

from .data import CLASS_NAMES
from .anomaly_experiments import ROOT, provenance, digest
from .evaluation import calibrate_threshold
from .experiments import (
    METHODS,
    compute_method_scores,
    run_rf_baseline,
)
from .threshold_sensitivity import (
    prepare_splits,
    METHOD_NAMES,
    BUDGET,
)


TARGET_FRR = 0.05


def pairwise_auc_rows(y, scores, known, unknown):
    """Decompose pooled AUROC into class-pair AUROCs."""
    y = np.asarray(y)
    scores = np.asarray(scores)

    unknown_mask = y == unknown
    known_mask = np.isin(y, known)

    assert np.all(unknown_mask | known_mask)

    pooled_auc = roc_auc_score(unknown_mask, scores)
    n_known = int(known_mask.sum())

    rows = []

    for cls in known:
        mask = unknown_mask | (y == cls)

        auc = roc_auc_score(
            unknown_mask[mask], scores[mask]
        )

        n_class = int(np.sum(y == cls))
        weight = n_class / n_known

        rows.append({
            "known_class_id": int(cls),
            "known_class": CLASS_NAMES[cls],
            "n_known_class": n_class,
            "n_unknown": int(unknown_mask.sum()),
            "pairwise_auroc": float(auc),
            "known_class_weight": weight,
            "weighted_auroc": float(weight * auc),
            "pooled_auroc": float(pooled_auc),
        })

    np.testing.assert_allclose(
        sum(row["weighted_auroc"] for row in rows),
        pooled_auc,
        atol=1e-12,
        rtol=0,
    )

    return rows


def prediction_rows(y, predictions, known, unknown, rejected=None):
    """Describe RF assignments of all or missed unknown pixels."""
    y = np.asarray(y)
    predictions = np.asarray(predictions)

    unknown_mask = y == unknown

    assert np.all(np.isin(predictions, known))

    n_unknown = int(unknown_mask.sum())

    selected = unknown_mask.copy()

    if rejected is not None:
        selected &= ~np.asarray(rejected, dtype=bool)

    n_selected = int(selected.sum())

    rows = []

    for cls in known:
        count = int(np.sum(
            selected & (predictions == cls)
        ))

        rows.append({
            "predicted_class_id": int(cls),
            "predicted_class": CLASS_NAMES[cls],
            "count": count,
            "n_unknown": n_unknown,
            "n_selected_unknown": n_selected,
            "fraction_of_all_unknown": count / n_unknown,
            "fraction_of_selected_unknown": (
                count / n_selected
                if n_selected else np.nan
            ),
        })

    assert sum(r["count"] for r in rows) == n_selected

    return rows


def summarize(frame, keys, metrics):
    result = frame.groupby(keys)[metrics].agg(
        ["mean", "std"]
    )

    result.columns = [
        f"{metric}_{stat}"
        for metric, stat in result.columns
    ]

    return result.reset_index()


def plot_pairwise_auc(summary, splits, output):
    classes = sorted(CLASS_NAMES.keys())
    classes = [cls for cls in classes if cls != 0]

    fig, axes = plt.subplots(
        2, 3, figsize=(18, 8),
        constrained_layout=True
    )

    for ax, (scenario, split) in zip(
        axes.flat, splits.items()
    ):
        unknown = split["unknown_classes"][0]

        group = summary[
            summary["scenario"] == scenario
        ]

        matrix = group.pivot(
            index="method",
            columns="known_class_id",
            values="pairwise_auroc_mean"
        ).reindex(
            index=METHODS,
            columns=classes
        ).to_numpy()

        image = ax.imshow(
            np.ma.masked_invalid(matrix),
            vmin=0,
            vmax=1,
            cmap="RdYlGn",
            aspect="auto"
        )

        for i in range(len(METHODS)):
            for j in range(len(classes)):
                value = matrix[i, j]

                if np.isfinite(value):
                    ax.text(
                        j, i, f"{value:.2f}",
                        ha="center", va="center",
                        fontsize=8
                    )
                else:
                    ax.text(
                        j, i, "-",
                        ha="center", va="center"
                    )

        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels(
            [METHOD_NAMES[m] for m in METHODS],
            fontsize=9
        )

        ax.set_title(
            f"{scenario}: {CLASS_NAMES[unknown]}"
        )
        ax.set_xlabel("Known class ID")

    axes.flat[-1].axis("off")

    legend = "\n".join(
        f"{cls}: {CLASS_NAMES[cls]}"
        for cls in classes
    )

    axes.flat[-1].text(
        0.05, 0.95, legend,
        va="top", fontsize=11
    )

    fig.colorbar(
        image, ax=axes.ravel().tolist(),
        label="Pairwise AUROC",
        shrink=0.7
    )

    fig.suptitle(
        "Unknown-versus-known class AUROC "
        "(30 labels/class, mean of three seeds)"
    )

    for ext in ("png", "pdf"):
        fig.savefig(
            output / f"pairwise_auroc.{ext}",
            dpi=200, bbox_inches="tight"
        )

    plt.close(fig)


def plot_rf_assignments(summary, splits, output):
    fig, axes = plt.subplots(
        2, 3, figsize=(13, 7),
        sharex=True,
        constrained_layout=True
    )

    for ax, (scenario, split) in zip(
        axes.flat, splits.items()
    ):
        group = summary[
            summary["scenario"] == scenario
        ].sort_values("fraction_of_all_unknown_mean")

        ax.barh(
            group["predicted_class"],
            100 * group["fraction_of_all_unknown_mean"],
            xerr=100 * group["fraction_of_all_unknown_std"],
            capsize=2
        )

        ax.set_xlim(0, 100)

        ax.set_title(
            f"{scenario}: "
            f"{CLASS_NAMES[split['unknown_classes'][0]]}"
        )

        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.2)

    axes.flat[-1].axis("off")

    fig.supxlabel("Fraction of unknown pixels (%)")

    fig.suptitle(
        "RF assignments before rejection "
        "(mean ± sample SD)"
    )

    for ext in ("png", "pdf"):
        fig.savefig(
            output / f"unknown_rf_assignments.{ext}",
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

    config, splits, X, y, audit = prepare_splits()

    seeds = config["sampling"]["experiment_seeds"]

    pairwise, assignments, missed = [], [], []

    for scenario, split in splits.items():
        known = split["known_classes"]
        unknown = split["unknown_classes"][0]

        for seed in seeds:
            train = split["training_indices"][seed][BUDGET]
            val = split["validation_indices"]
            test = split["test_indices"]

            data = {
                "seed": seed,
                "known_classes": known,
                "unknown_classes": [unknown],
                "X_train": X[train],
                "y_train": y[train],
                "X_val": X[val],
                "y_val": y[val],
                "X_test": X[test],
                "y_test": y[test],
            }

            assert not np.any(y[train] == unknown)
            assert not np.any(y[val] == unknown)

            model, predictions = run_rf_baseline(data)

            scores = compute_method_scores(
                data, model, METHODS
            )

            common = {
                "scenario": scenario,
                "withheld_class": CLASS_NAMES[unknown],
                "budget": BUDGET,
                "seed": seed,
            }

            for row in prediction_rows(
                y[test], predictions, known, unknown
            ):
                assignments.append({**common, **row})

            for method, values in scores.items():
                metadata = {**common, "method": method}

                for row in pairwise_auc_rows(
                    y[test], values["test"],
                    known, unknown
                ):
                    pairwise.append({**metadata, **row})

                calibration = calibrate_threshold(
                    values["val"], y[val], known,
                    target_frr=TARGET_FRR
                )

                threshold = calibration["threshold"]
                rejected = values["test"] > threshold

                for row in prediction_rows(
                    y[test], predictions, known,
                    unknown, rejected
                ):
                    missed.append({
                        **metadata,
                        "threshold": threshold,
                        **row
                    })

            print(
                f"Finished {scenario}, seed={seed}",
                flush=True
            )

    pairwise = pd.DataFrame(pairwise)
    assignments = pd.DataFrame(assignments)
    missed = pd.DataFrame(missed)

    assert len(pairwise) == 600
    assert len(assignments) == 120
    assert len(missed) == 600

    common_keys = [
        "scenario", "withheld_class", "budget"
    ]

    pairwise_summary = summarize(
        pairwise,
        common_keys + [
            "method", "known_class_id", "known_class"
        ],
        ["pairwise_auroc", "pooled_auroc"]
    )

    assignment_summary = summarize(
        assignments,
        common_keys + [
            "predicted_class_id", "predicted_class"
        ],
        ["count", "fraction_of_all_unknown"]
    )

    missed_summary = summarize(
        missed,
        common_keys + [
            "method", "predicted_class_id",
            "predicted_class"
        ],
        ["count", "fraction_of_all_unknown"]
    )

    assert len(pairwise_summary) == 200
    assert len(assignment_summary) == 40
    assert len(missed_summary) == 200

    output.mkdir(parents=True, exist_ok=False)

    for name, frame in {
        "pairwise_auroc_all_runs": pairwise,
        "pairwise_auroc_summary": pairwise_summary,
        "rf_assignments_all_runs": assignments,
        "rf_assignments_summary": assignment_summary,
        "missed_unknown_all_runs": missed,
        "missed_unknown_summary": missed_summary,
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)

    manifest = {
        "source": provenance(),
        "analysis_source_sha256": digest(Path(__file__)),
        "split_id": config["split_id"],
        "budget": BUDGET,
        "seeds": seeds,
        "target_frr": TARGET_FRR,
        "purpose": "Post-hoc failure analysis, not tuning",
        "pairwise_auc_decomposition_verified": True,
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

    plot_pairwise_auc(
        pairwise_summary, splits, output
    )

    plot_rf_assignments(
        assignment_summary, splits, output
    )

    print("\nExtended failure analysis completed.")
    print("Pairwise AUROC rows:", len(pairwise))
    print("RF assignment rows:", len(assignments))
    print("Missed unknown rows:", len(missed))
    print("All AUROC decomposition checks passed.")


if __name__ == "__main__":
    main()
