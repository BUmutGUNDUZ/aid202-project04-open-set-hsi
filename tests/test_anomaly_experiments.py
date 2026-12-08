"""Integration checks for real-data sampling and score generation."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.data import load_dataset, get_labeled_pixels
from src.splits import load_experiment_splits
from src.baselines import CentroidDetector
from src.anomaly_experiments import audit_split, run_condition, provenance


@pytest.fixture(scope='module')
def real_data():
    image, gt = load_dataset()
    X, y, coordinates = get_labeled_pixels(image, gt)
    config, splits = load_experiment_splits()
    return image.shape, X, y, coordinates, config, splits


def test_shared_split_audit(real_data):
    shape, X, y, coordinates, config, splits = real_data
    report, buffered = audit_split(config, splits, y, coordinates, shape)
    assert report['conditions_checked'] == 18
    assert report['validation_seed'] == 123
    assert report['scenarios']['A']['n_test_unknown'] == 381
    assert report['scenarios']['B']['n_test_unknown'] > 0
    assert buffered.shape == shape[:2]


def test_corrupt_training_indices_fail_audit(real_data):
    shape, X, y, coordinates, config, splits = real_data
    import copy
    corrupted = copy.deepcopy(splits)
    corrupted['A']['training_indices'][0][10][0] = corrupted['A']['test_indices'][0]
    with pytest.raises(ValueError, match='training membership'):
        audit_split(config, corrupted, y, coordinates, shape)


def test_shared_centroid_ignores_discarded_direction():
    X = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]])
    y = np.array([1, 1, 2, 2])
    reference = CentroidDetector(1, standardize=False).fit(X, y)
    np.testing.assert_allclose(reference.score([[0, 0], [0, 100]]), [1.5, 1.5])
    np.testing.assert_allclose(reference.reconstruction_scores([[0, 0], [0, 100]]), [0, 5000])


def test_experiment_cli_preserves_existing_output(tmp_path, monkeypatch, capsys):
    from src.anomaly_experiments import main

    archive = tmp_path / 'run'
    results = archive / 'results'
    results.mkdir(parents=True)
    saved = results / 'run_manifest.json'
    saved.write_text('{"saved": true}', encoding='utf-8')
    monkeypatch.setattr('sys.argv', ['anomaly_experiments', '--all', '--output-dir', str(archive)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'Output already exists' in capsys.readouterr().err
    assert saved.read_text(encoding='utf-8') == '{"saved": true}'


def test_real_condition_writes_aligned_reproducible_results(real_data, tmp_path):
    shape, X, y, coordinates, config, splits = real_data
    source = provenance()
    rows = run_condition(X, y, coordinates, config, splits, 'A', 30, 0,
                         tmp_path / 'results', tmp_path / 'cache', source)
    assert len(rows) == 5
    assert len({r['closed_set_known_macro_f1'] for r in rows}) == 1
    assert all(r['n_train'] == 240 and r['n_val_known'] == 800 for r in rows)
    assert all(r['actual_val_false_rejection_rate'] <= 0.05 for r in rows)
    assert all(r['n_test_unknown'] == 381 for r in rows)
    # Match the teammate's current runner on this environment and the same split.
    from src.experiments import run_experiments
    baselines, _ = run_experiments('A', 30, 0)
    assert {r['method'] for r in rows} == {r['method'] for r in baselines}
    for row in rows:
        baseline = next(r for r in baselines if r['method'] == row['method'])
        for metric in ['auroc', 'threshold', 'known_macro_f1', 'unknown_recall']:
            assert row[metric] == pytest.approx(baseline[metric], abs=1e-12)
    with np.load(tmp_path / 'cache' / 'A_30_0.npz', allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['test_indices'], splits['A']['test_indices'])
        for r in rows:
            scores = cache[r['method'] + '_test_scores']
            assert scores.shape == cache['y_test'].shape
            assert np.isfinite(scores).all()
