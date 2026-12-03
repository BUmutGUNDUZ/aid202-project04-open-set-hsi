"""Check aggregation against explicit seed values and reject incomplete runs."""

import numpy as np
import pandas as pd
import pytest

from src.anomaly_analysis import summarize, METRICS, read_metrics


def test_sample_standard_deviation_is_used():
    rows = [{'scenario': 'A', 'budget': 10, 'method': 'pca', 'seed': seed,
             **{metric: value for metric in METRICS}}
            for seed, value in enumerate([0.2, 0.4, 0.6])]
    result = summarize(pd.DataFrame(rows)).iloc[0]
    assert result.auroc_mean == pytest.approx(0.4)
    assert result.auroc_std == pytest.approx(0.2)
    assert result.n_seeds == 3


def test_missing_and_duplicate_seeds_are_not_summarized():
    rows = [{'scenario': 'A', 'budget': 10, 'method': 'pca', 'seed': seed,
             **{metric: 0.5 for metric in METRICS}} for seed in [0, 1, 2]]
    with pytest.raises(ValueError):
        summarize(pd.DataFrame(rows[:2]))
    with pytest.raises(ValueError, match='Duplicate'):
        summarize(pd.DataFrame(rows + [rows[0]]))


def test_saved_threshold_retains_strict_rejection_boundary(tmp_path):
    import csv
    threshold = np.nextafter(0.46, -np.inf)
    path = tmp_path / "threshold.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["threshold"])
        writer.writerow([threshold])
    loaded = read_metrics(path).iloc[0].threshold
    assert loaded == threshold
    scores = np.array([threshold, np.nextafter(threshold, np.inf)])
    assert (scores > loaded).tolist() == [False, True]
