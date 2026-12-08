"""Audit the shared split and run the fixed open-set experiment grid.

Use a fresh output directory for each run. The saved scenario and split are
fixed before scoring; calibration uses only known validation pixels.
"""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import sklearn
from scipy.ndimage import binary_dilation
from sklearn.metrics import accuracy_score

from .baselines import train_random_forest
from .data import load_dataset, get_labeled_pixels
from .experiments import evaluate_rejection, compute_method_scores, METHODS as SHARED_METHODS
from .splits import (load_experiment_splits, create_spatial_blocks,
                     create_partition_map, apply_spatial_buffer,
                     sample_nested_training_indices, sample_validation_indices)

ROOT = Path(__file__).resolve().parents[1]
METHODS = list(SHARED_METHODS)


def default_run_directory(split_id):
    return ROOT / 'data' / 'processed' / 'reproduction' / split_id


def saved_results_directory(split_id):
    return ROOT / 'results' / split_id / 'anomaly'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def provenance():
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    paths = sorted((ROOT / 'src').glob('*.py')) + [ROOT / 'configs' / 'splits.json',
                                               ROOT / 'requirements-lock.txt']
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    dirty = bool(subprocess.check_output(
        ['git', 'diff', 'HEAD', '--', 'src', 'configs', 'requirements-lock.txt'], cwd=ROOT))
    return {'code_commit': commit, 'source_dirty': dirty, 'source_sha256': hashes,
            'python_version': platform.python_version(), 'numpy_version': np.__version__,
            'sklearn_version': sklearn.__version__, 'platform': platform.platform(),
            'machine': platform.machine()}


def _indices(values, n, name):
    a = np.asarray(values)
    require(a.ndim == 1 and a.dtype.kind in 'iu' and len(a) > 0, name + ': invalid index array')
    require(np.all((a >= 0) & (a < n)), name + ': index out of range')
    require(len(np.unique(a)) == len(a), name + ': duplicate indices')
    return a


def audit_split(config, splits, y, coordinates, image_shape):
    """Rebuild spatial membership and verify every saved sampling condition."""
    require(config['image_shape'] == list(image_shape), 'Image shape differs from split metadata')
    require(config['n_labeled_pixels'] == len(y), 'Labeled sample count differs')
    require(np.all(y > 0), 'Unlabeled pixels reached labeled arrays')
    require(coordinates.shape == (len(y), 2), 'Invalid coordinate shape')
    spatial, sampling = config['spatial_split'], config['sampling']
    block_map, _, _ = create_spatial_blocks(image_shape, spatial['block_size'])
    blocks = [np.asarray(spatial[key]) for key in ['train_blocks', 'validation_blocks', 'test_blocks']]
    all_blocks = np.concatenate(blocks)
    require(np.array_equal(np.sort(all_blocks), np.unique(block_map)), 'Block assignment is not a partition')
    partition = create_partition_map(block_map, *blocks)
    buffered = apply_spatial_buffer(partition, spatial['buffer_size'])
    if spatial['buffer_size']:
        for part in range(3):
            others = (buffered >= 0) & (buffered != part)
            near = binary_dilation(others, structure=np.ones((3, 3)),
                                   iterations=2 * spatial['buffer_size'])
            require(not np.any((buffered == part) & near), 'Insufficient spatial separation')
    pixel_parts = buffered[coordinates[:, 0], coordinates[:, 1]]
    expected_test = np.flatnonzero(pixel_parts == 2)
    counts = {str(c): {name: int(np.sum((y == c) & (pixel_parts == part)))
                      for name, part in [('train', 0), ('validation', 1), ('test', 2), ('excluded', -1)]}
              for c in np.unique(y)}
    checked = 0
    scenarios = {}
    for name, split in splits.items():
        known, unknown = split['known_classes'], split['unknown_classes']
        require(set(known).isdisjoint(unknown), 'Known and unknown classes overlap')
        require(set(known + unknown) == set(np.unique(y)), 'Invalid scenario classes')
        val = _indices(split['validation_indices'], len(y), name + ' validation')
        test = _indices(split['test_indices'], len(y), name + ' test')
        require(np.array_equal(test, expected_test), 'Test subset differs from spatial partition')
        require(np.all(pixel_parts[val] == 1) and np.all(np.isin(y[val], known)), 'Invalid validation membership')
        require(not np.intersect1d(val, test).size, 'Validation/test overlap')
        repeated_val = sample_validation_indices(y, pixel_parts, known,
            sampling['validation_samples_per_class'], sampling['validation_seed'])
        require(np.array_equal(val, repeated_val), 'Validation sampling is not reproducible')
        require(set(split['training_indices']) == set(sampling['experiment_seeds']), 'Unexpected experiment seeds')
        for seed, budgets in split['training_indices'].items():
            require(set(budgets) == set(sampling['training_budgets']), 'Unexpected training budgets')
            repeated = sample_nested_training_indices(y, pixel_parts, known, sorted(budgets), seed)
            previous = np.array([], dtype=int)
            for budget in sorted(budgets):
                train = _indices(budgets[budget], len(y), name + ' training')
                require(np.all(pixel_parts[train] == 0) and np.all(np.isin(y[train], known)), 'Invalid training membership')
                require(not np.intersect1d(train, val).size and not np.intersect1d(train, test).size, 'Training overlap')
                require(all(np.sum(y[train] == c) == budget for c in known), 'Incorrect per-class training budget')
                require(all(np.sum(y[val] == c) == sampling['validation_samples_per_class'] for c in known), 'Incorrect validation budget')
                require(np.all(np.isin(previous, train)), 'Training subsets are not nested')
                require(np.array_equal(train, repeated[budget]), 'Training sampling is not reproducible')
                previous = train
                checked += 1
        scenarios[name] = {'known_classes': known, 'unknown_classes': unknown,
                           'n_validation': len(val), 'n_test': len(test),
                           'n_test_unknown': int(np.isin(y[test], unknown).sum())}
    return {'split_id': config['split_id'], 'conditions_checked': checked,
            'spatial_and_sampling_checks': 'passed', 'class_partition_counts': counts,
            'labeled_pixels': len(y), 'excluded_labeled_pixels': int((pixel_parts == -1).sum()),
            'excluded_labeled_percent': float(100 * np.mean(pixel_parts == -1)),
            'validation_seed': sampling['validation_seed'], 'scenarios': scenarios}, buffered


def run_condition(X, y, coordinates, config, splits, scenario, budget, seed, output, cache, source):
    split = splits[scenario]
    train, val, test = (split['training_indices'][seed][budget],
                        split['validation_indices'], split['test_indices'])
    data = {'X_train': X[train], 'y_train': y[train], 'X_val': X[val], 'y_val': y[val],
            'X_test': X[test], 'y_test': y[test], 'known_classes': split['known_classes'],
            'unknown_classes': split['unknown_classes']}
    rf = train_random_forest(data['X_train'], data['y_train'], seed=seed)
    predictions = rf.predict(data['X_test'])
    computed = compute_method_scores(data, rf, METHODS)
    require(not any(json.loads(computed['combined']['settings']['constant_components'])),
            'Constant validation score component')
    scores = {method: (entry['val'], entry['test']) for method, entry in computed.items()}
    pca_n_components = computed['pca_reconstruction']['settings']['pca_n_components']
    settings = {'rf': rf.get_params(),
                'methods': {method: entry['settings'] for method, entry in computed.items()},
                'centroid_implementation': 'src.baselines.CentroidDetector'}
    known = np.isin(y[test], split['known_classes'])
    rows = []
    cached = {'train_indices': train, 'validation_indices': val, 'test_indices': test,
              'test_coordinates': coordinates[test], 'y_validation': y[val], 'y_test': y[test],
              'rf_predictions': predictions}
    for method, (val_scores, test_scores) in scores.items():
        metrics = evaluate_rejection(data, predictions, val_scores, test_scores)
        row = {'method': method, 'split_id': config['split_id'], 'scenario': scenario,
               'withheld_classes': json.dumps(split['unknown_classes']), 'budget': budget, 'seed': seed,
               'known_classes': json.dumps(split['known_classes']), 'n_train': len(train),
               'n_val': len(val), 'n_test': len(test), 'n_features': X.shape[1],
               'pca_n_components': pca_n_components, 'closed_set_accuracy': float(accuracy_score(y[test][known], predictions[known])),
               'model_settings': json.dumps(settings, sort_keys=True),
               'score_definition': computed[method]['settings']['score_definition'],
               'code_commit': source['code_commit'], 'source_dirty': source['source_dirty'],
               'split_sha256': source['source_sha256']['configs/splits.json'],
               'python_version': source['python_version'], 'sklearn_version': source['sklearn_version'],
               **metrics}
        write_csv(Path(output) / f'{method}_{scenario}_{budget}_{seed}.csv', [row])
        cached[method + '_validation_scores'] = val_scores
        cached[method + '_test_scores'] = test_scores
        cached[method + '_threshold'] = np.array(metrics['threshold'])
        rows.append(row)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / f'{scenario}_{budget}_{seed}.npz', **cached)
    write_json(cache / f'{scenario}_{budget}_{seed}.json', {'scenario': scenario, 'budget': budget,
               'seed': seed, 'split_id': config['split_id'], 'settings': settings, **source})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='Run both scenarios, all budgets, and all seeds.')
    parser.add_argument('--scenario', choices=['A', 'B'], default='A')
    parser.add_argument('--budget', type=int, choices=[10, 30, 100], default=10)
    parser.add_argument('--seed', type=int, choices=[0, 1, 2], default=0)
    parser.add_argument('--output-dir', type=Path, help='New directory for results and local score caches.')
    args = parser.parse_args()
    config, splits = load_experiment_splits()
    run = (args.output_dir or default_run_directory(config['split_id'])).resolve()
    if run.exists():
        parser.error(f'Output already exists: {run}. Choose a new --output-dir.')
    output = run / 'results'
    cache = run / 'scores'
    source = provenance()
    raw_manifest = json.loads((ROOT / 'data' / 'raw_manifest.json').read_text(encoding='utf-8'))
    for name, info in raw_manifest['files'].items():
        require(digest(ROOT / 'data' / 'raw' / name) == info['sha256'], 'Raw checksum mismatch: ' + name)
    image, ground_truth = load_dataset()
    X, y, coordinates = get_labeled_pixels(image, ground_truth)
    audit, _ = audit_split(config, splits, y, coordinates, image.shape)
    run.mkdir(parents=True, exist_ok=False)
    write_json(output / 'split_audit.json', audit)
    conditions = [(s, b, seed) for s in splits for b in config['sampling']['training_budgets']
                  for seed in config['sampling']['experiment_seeds']] if args.all else [(args.scenario, args.budget, args.seed)]
    print(f"Split audit passed for {audit['conditions_checked']} conditions.", flush=True)
    for scenario, budget, seed in conditions:
        rows = run_condition(X, y, coordinates, config, splits, scenario, budget, seed, output, cache, source)
        print(f'{scenario} budget={budget} seed={seed}: ' + ', '.join(
            f"{r['method']} AUROC={r['auroc']:.3f}" for r in rows), flush=True)
    write_json(output / 'run_manifest.json', {**source, 'split_id': config['split_id'],
               'raw_data': raw_manifest, 'methods': METHODS,
               'scope': 'full_grid' if args.all else 'single_condition',
               'centroid_note': 'Shared CentroidDetector and compute_method_scores pipeline.'})
    print(f'Results: {output}')
    print(f'Local score cache: {cache}')


if __name__ == '__main__':
    main()
