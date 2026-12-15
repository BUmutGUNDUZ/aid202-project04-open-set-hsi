"""Verify class-level failure analysis calculations."""

import numpy as np

from src.extended_failure_analysis import (
    pairwise_auc_rows,
    prediction_rows
)


def test_pairwise_auc_decomposition():
    y = np.array([1, 1, 2, 2, 2, 3, 3])
    scores = np.array([0, 1, 4, 5, 6, 2, 3])

    rows = pairwise_auc_rows(
        y, scores, [1, 2], 3
    )

    assert rows[0]["pairwise_auroc"] == 1.0
    assert rows[1]["pairwise_auroc"] == 0.0

    np.testing.assert_allclose(
        sum(r["weighted_auroc"] for r in rows),
        0.4
    )


def test_pairwise_auc_ties():
    rows = pairwise_auc_rows(
        np.array([1, 2, 3]),
        np.ones(3),
        [1, 2], 3
    )

    assert all(
        r["pairwise_auroc"] == 0.5
        for r in rows
    )


def test_unknown_prediction_counts():
    y = np.array([1, 2, 3, 3, 3])
    predictions = np.array([1, 2, 1, 1, 2])

    rows = prediction_rows(
        y, predictions, [1, 2], 3
    )

    assert [r["count"] for r in rows] == [2, 1]

    np.testing.assert_allclose(
        sum(r["fraction_of_all_unknown"] for r in rows),
        1.0
    )


def test_missed_unknown_counts():
    y = np.array([1, 2, 3, 3, 3])
    predictions = np.array([1, 2, 1, 1, 2])
    rejected = np.array([False, False, True, False, False])

    rows = prediction_rows(
        y, predictions, [1, 2], 3, rejected
    )

    assert [r["count"] for r in rows] == [1, 1]

    np.testing.assert_allclose(
        sum(r["fraction_of_all_unknown"] for r in rows),
        2 / 3
    )


def test_no_missed_unknowns():
    rows = prediction_rows(
        np.array([1, 2, 3]),
        np.array([1, 2, 1]),
        [1, 2], 3,
        np.array([False, False, True])
    )

    assert all(r["count"] == 0 for r in rows)

    assert all(
        np.isnan(r["fraction_of_selected_unknown"])
        for r in rows
    )
