"""Evaluate predetermined additional Pavia classes with the existing pipeline."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import rankdata

from .anomaly_experiments import ROOT, audit_split, digest, provenance, require, write_csv, write_json
from .data import CLASS_NAMES, get_labeled_pixels, load_dataset
from .experiments import METHODS, compute_method_scores, evaluate_rejection, run_rf_baseline
from .splits import load_experiment_splits, sample_nested_training_indices, sample_validation_indices, select_test_indices

METRICS = ("auroc", "unknown_recall", "unknown_precision", "known_false_rejection_rate",
           "actual_val_false_rejection_rate", "known_macro_f1")


def prototype_angle_diagnostics(x_train, y_train, x_unknown, known):
    """Summarize the angularly closest known training prototype for each withheld pixel."""
    prototypes = np.array([x_train[y_train == cls].mean(axis=0) for cls in known], dtype=float)
    x = np.asarray(x_unknown, dtype=float)
    similarity = (x @ prototypes.T) / (
        np.linalg.norm(x, axis=1)[:, None] * np.linalg.norm(prototypes, axis=1)[None, :]
    )
    nearest = np.argmax(similarity, axis=1)
    mode, count = Counter(nearest.tolist()).most_common(1)[0]
    angle = np.degrees(np.arccos(np.clip(similarity, -1, 1)))
    return known[mode], count, float(np.median(np.min(angle, axis=1)))


def describe_scores(scenario, method, seed, y_test, unknown, scores, validation, threshold):
    iqr = float(np.diff(np.quantile(validation, [.25, .75]))[0])
    if iqr <= 0:
        raise ValueError("Validation score IQR must be positive for the diagnostic")
    groups = [("known pooled", scores[y_test != unknown])]
    groups.extend((str(cls), scores[y_test == cls]) for cls in sorted(set(y_test)))
    for cls, values in groups:
        q25, median, q75 = np.quantile(values, [.25, .5, .75])
        a25, a50, a75 = np.arcsinh((np.array([q25, median, q75]) - threshold) / iqr)
        yield {
            "scenario": scenario, "method": method, "seed": seed, "true_class_id": cls,
            "n": len(values), "threshold": threshold, "validation_iqr": iqr,
            "q25": q25, "median": median, "q75": q75,
            "margin_q25": a25, "margin_median": a50, "margin_q75": a75,
            "rejected_fraction": float(np.mean(values > threshold)),
        }


def make_plot(rows, scenarios, names, output_file):
    """Plot seed-averaged distribution summaries for the baseline and PCA residual."""
    methods = (("rf_confidence", "A. RF confidence"),
               ("pca_reconstruction", "B. PCA reconstruction error"))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.65), sharey=True)
    fig.subplots_adjust(left=.21, right=.99, top=.87, bottom=.23, wspace=.18)
    marks = ("margin_q25", "margin_median", "margin_q75")
    colors = {"known": "#25577c", "withheld": "#a8462b"}
    for ax, (method, title) in zip(axes, methods):
        ax.axvline(0, color="#242c34", linestyle="--", linewidth=.9, zorder=0)
        for position, (scenario, cls) in enumerate(scenarios.items()):
            for group, class_id, shift, marker in (
                ("known", "known pooled", -.16, "o"), ("withheld", str(cls), .16, "s")
            ):
                values = [[r[key] for key in marks] for r in rows
                          if r["method"] == method and r["scenario"] == scenario
                          and r["true_class_id"] == class_id]
                if len(values) != 3:
                    raise ValueError("Expected one score distribution per seed")
                q25, median, q75 = np.mean(values, axis=0)
                color = colors[group]
                ax.hlines(position + shift, q25, q75, color=color, linewidth=2)
                ax.plot(median, position + shift, marker=marker, color=color, markersize=4)
        ax.set_title(title, fontsize=10, loc="left", pad=5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlim(-5.05, 8.4)
        ax.set_xticks([-5, -2.5, 0, 2.5, 5, 7.5])
        ax.set_ylim(len(scenarios) - .5, -.5)
    axes[0].set_yticks(range(len(scenarios)), [names[k] for k in scenarios.values()])
    fig.supxlabel("Threshold-relative score (transformed validation-IQR units)", x=.60,
                  y=.11, fontsize=8.5)
    fig.legend(handles=[
        Line2D([0], [0], color=colors["known"], marker="o", label="Known test pixels"),
        Line2D([0], [0], color=colors["withheld"], marker="s", label="Withheld test class"),
        Line2D([0], [0], color="#242c34", linestyle="--", label="Rejection threshold"),
    ], loc="lower center", bbox_to_anchor=(.60, -.02), ncol=3, frameon=False,
        fontsize=8, handlelength=1.4, columnspacing=1.0)
    fig.savefig(output_file, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "class-extension",
                        help="Write evidence to a new or empty directory (default: data/processed/class-extension).")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Output must be a new or empty directory: {output}")

    config, original = load_experiment_splits()
    image, truth = load_dataset()
    x, y, coordinates = get_labeled_pixels(image, truth)
    _, buffered = audit_split(config, original, y, coordinates, image.shape)
    all_classes = sorted(int(cls) for cls in np.unique(y))
    previously_withheld = {c for split in original.values() for c in split["unknown_classes"]}
    extra_ids = [cls for cls in all_classes if cls not in previously_withheld][:3]
    assert len(extra_ids) == 3
    additional = dict(zip("CDE", extra_ids))
    scenarios = {key: split["unknown_classes"][0] for key, split in original.items()} | additional
    pixel_pools = buffered[coordinates[:, 0], coordinates[:, 1]]
    test_indices = select_test_indices(y, pixel_pools)
    sampling = config["sampling"]
    budgets = sampling["training_budgets"]
    seeds = sampling["experiment_seeds"]
    all_splits = dict(original)
    for scenario, unknown in additional.items():
        known = [cls for cls in all_classes if cls != unknown]
        all_splits[scenario] = {
            "known_classes": known, "unknown_classes": [unknown], "test_indices": test_indices,
            "validation_indices": sample_validation_indices(
                y, pixel_pools, known, sampling["validation_samples_per_class"], sampling["validation_seed"]
            ),
            "training_indices": {seed: sample_nested_training_indices(y, pixel_pools, known, budgets, seed)
                                 for seed in seeds},
        }
    audit, _ = audit_split(config, all_splits, y, coordinates, image.shape)
    source = provenance()
    audit_record = {
        **audit, "source": source, "selection_rule": "three lowest previously unused class IDs",
        "original_scenarios": dict((s, scenarios[s]) for s in original), "additional_scenarios": additional,
        "data_sha256": {raw: digest(ROOT / "data" / "raw" / raw)
                        for raw in ("PaviaU.mat", "PaviaU_gt.mat")},
    }
    archived_csv = ROOT / "results" / config["split_id"] / "anomaly" / "all_metrics.csv"
    with archived_csv.open(encoding="utf-8-sig", newline="") as stream:
        archive = {(row["scenario"], int(row["budget"]), int(row["seed"]), row["method"]): row
                   for row in csv.DictReader(stream)}
    rows, distances, score_rows = [], [], []
    for scenario, unknown in scenarios.items():
        split = all_splits[scenario]
        known = split["known_classes"]
        val, test = split["validation_indices"], split["test_indices"]
        mask = y[test] == unknown
        n_unknown = int(mask.sum())
        for budget in budgets:
            for seed in seeds:
                train = split["training_indices"][seed][budget]
                data = {
                    "seed": seed, "X_train": x[train], "y_train": y[train],
                    "X_val": x[val], "y_val": y[val], "X_test": x[test], "y_test": y[test],
                    "known_classes": known, "unknown_classes": [unknown],
                }
                model, prediction = run_rf_baseline(data)
                if budget == 30:
                    closest, count, angle = prototype_angle_diagnostics(x[train], y[train], x[test][mask], known)
                    distances.append({
                        "scenario": scenario, "seed": seed, "closest_known_class": CLASS_NAMES[closest],
                        "n_withheld": n_unknown, "closest_count": count,
                        "fraction_closest": count / n_unknown, "median_min_angle_degrees": angle,
                    })
                scored = compute_method_scores(data, model, METHODS)
                for method, scores in scored.items():
                    validation, test_scores = scores["val"], scores["test"]
                    metrics = evaluate_rejection(data, prediction, validation, test_scores)
                    threshold = metrics["threshold"]
                    ordered = np.sort(validation)
                    ranks = rankdata(test_scores)
                    pair_auc = (ranks[mask].sum() - n_unknown * (n_unknown + 1) / 2) / (
                        n_unknown * (len(test_scores) - n_unknown)
                    )
                    run = scenario, budget, seed, method
                    require(len(validation) == 800 and threshold == ordered[-41], f"Wrong calibration threshold: {run}")
                    require(np.count_nonzero(validation > threshold) <= 40, f"Validation cap exceeded: {run}")
                    require(np.isclose(pair_auc, metrics["auroc"], rtol=0, atol=1e-12), f"AUROC mismatch: {run}")
                    if scenario in original:
                        old = archive[run]
                        for field in (*METRICS, "threshold", "tp", "fp", "fn", "tn"):
                            require(np.isclose(float(old[field]), metrics[field], rtol=0, atol=1e-12),
                                    f"Windows reference mismatch for {run}, field {field}. See ANOMALY_RUNS.md.")
                    rows.append({
                        "scenario": scenario, "withheld_class": CLASS_NAMES[unknown],
                        "withheld_class_id": unknown, "method": method, "budget": budget,
                        "seed": seed, **metrics,
                    })
                    if budget == 30:
                        score_rows.extend(describe_scores(
                            scenario, method, seed, y[test], unknown, test_scores, validation, threshold
                        ))
        print(f"Finished {scenario}: {CLASS_NAMES[unknown]} ({n_unknown} withheld test pixels)", flush=True)

    assert len(rows) == 225 and len(score_rows) == 750 and len(distances) == 15
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scenario"], row["withheld_class"], row["method"], row["budget"]].append(row)
    summary = []
    for (scenario, name, method, budget), group in grouped.items():
        summary.append({
            "scenario": scenario, "withheld_class": name, "method": method, "budget": budget,
            "n_test_unknown": group[0]["n_test_unknown"], "n_test_known": group[0]["n_test_known"],
            **{field + "_mean": float(np.mean([entry[field] for entry in group])) for field in METRICS},
        })
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "extension_split_audit.json", audit_record)
    write_csv(output / "extension_all_runs.csv", rows)
    write_csv(output / "extension_summary.csv", summary)
    write_csv(output / "extension_score_distributions_budget30.csv", score_rows)
    write_csv(output / "extension_spectral_proximity_budget30.csv", distances)
    make_plot(score_rows, scenarios, CLASS_NAMES, output / "extension_score_distributions.pdf")
    print("Verified 90 archived and 135 additional method rows.")


if __name__ == "__main__":
    main()
