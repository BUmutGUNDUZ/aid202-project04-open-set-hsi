"""Check aggregation against explicit seed values and reject incomplete runs."""

import numpy as np
import pandas as pd
import pytest

from src.anomaly_analysis import summarize, METRICS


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
