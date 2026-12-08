"""Verify the saved results and export diagnostics for the final report."""

import argparse
import hashlib
import json
import subprocess
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .anomaly_analysis import NAMES, read_metrics, save_figure, summarize
from .anomaly_experiments import ROOT, METHODS, audit_split, digest, require, saved_results_directory, write_json
from .data import CLASS_NAMES, get_labeled_pixels, load_dataset
from .splits import load_experiment_splits

KEY = ['scenario', 'budget', 'seed', 'method']
METRICS = ['threshold', 'auroc', 'known_macro_f1', 'closed_set_known_macro_f1',
           'unknown_precision', 'unknown_recall', 'known_false_rejection_rate',
           'actual_val_false_rejection_rate']
COUNTS = ['tp', 'fp', 'fn', 'tn']
REPRESENTATIVE_BUDGET = 30


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_source(manifest):
    for name, expected in manifest['source_sha256'].items():
        blob = subprocess.check_output(['git', 'show', f"{manifest['code_commit']}:{name}"], cwd=ROOT)
        # The original runner hashed working files before Git normalized their line endings.
        normalized = blob.replace(b'\r\n', b'\n')
        candidates = (blob, normalized, normalized.replace(b'\n', b'\r\n'))
        require(any(hashlib.sha256(data).hexdigest() == expected for data in candidates),
                f'Historical source hash mismatch: {name}')


def verify_grid(directory, config, splits, audit):
    manifest = read_json(directory / 'run_manifest.json')
    frozen = read_metrics(directory / 'all_metrics.csv').set_index(KEY, verify_integrity=True).sort_index()
    expected = set(product(splits, config['sampling']['training_budgets'],
                           config['sampling']['experiment_seeds'], METHODS))
    require(manifest['scope'] == 'full_grid' and not manifest['source_dirty'], 'Expected a committed full grid')
    require(set(frozen.index) == expected, 'Saved experiment grid is incomplete or contains unexpected rows')
    require(set(frozen.code_commit) == {manifest['code_commit']}, 'Saved rows have mixed source commits')
    require(set(frozen.split_id) == {config['split_id']} and manifest['split_id'] == config['split_id'],
            'Saved rows use a different split')
    require(set(frozen.split_sha256) == {digest(ROOT / 'configs' / 'splits.json')}, 'Split hash differs')
    require(read_json(directory / 'split_audit.json') == audit, 'Saved spatial audit differs from the current split')
    verify_source(manifest)

    per_class = read_metrics(directory / 'per_class_metrics.csv')
    classes = per_class.set_index(KEY + ['class_id'], verify_integrity=True).sort_index()
    ids = set(map(int, audit['class_partition_counts']))
    require(set(classes.index) == {(*key, cls) for key in expected for cls in ids}, 'Class grid is incomplete')
    for key, row in frozen.iterrows():
        scenario, budget, seed, method = key
        slug = f'{method}_{scenario}_{budget}_{seed}.csv'
        single = read_metrics(directory / slug).set_index(KEY, verify_integrity=True)
        pd.testing.assert_frame_equal(single, frozen.loc[[key]], check_exact=False, rtol=0, atol=1e-13)
        group = classes.loc[key]
        split = splits[scenario]
        require(set(group.index[group.role == 'unknown']) == set(split['unknown_classes']), f'Unknown classes differ: {key}')
        require(set(group.index[group.role == 'known']) == set(split['known_classes']), f'Known classes differ: {key}')
        require(set(json.loads(row.withheld_classes)) == set(split['unknown_classes']) and
                set(json.loads(row.known_classes)) == set(split['known_classes']), f'Row class definitions differ: {key}')
        require(row.n_train == len(split['training_indices'][seed][budget]) and
                row.n_val == row.n_val_known == len(split['validation_indices']), f'Label budget differs: {key}')
        require(row.n_test == len(split['test_indices']) and row.n_test_unlabeled_ignored == 0 and
                row.n_test_known + row.n_test_unknown == row.n_test, f'Test counts differ: {key}')
        counts = [audit['class_partition_counts'][str(cls)]['test'] for cls in group.index]
        np.testing.assert_array_equal(group.n_test, counts, err_msg=slug)
        rates = group[['rejection_rate', 'correct_final_decision_rate']].to_numpy()
        require(np.all((rates >= 0) & (rates <= 1)), f'Invalid class rates: {key}')
        rejected = group.rejection_rate * group.n_test
        np.testing.assert_allclose(rejected, rejected.round(), rtol=0, atol=1e-10, err_msg=slug)
        tp = int(rejected[group.role == 'unknown'].round().sum())
        fp = int(rejected[group.role == 'known'].round().sum())
        require(row.n_test_unknown == group.n_test[group.role == 'unknown'].sum(), f'Unknown count differs: {key}')
        require((row.tp, row.fp, row.fn, row.tn) == (tp, fp, row.n_test_unknown - tp, row.n_test_known - fp),
                f'Decision counts differ: {key}')
        require(row.n_predicted_unknown == tp + fp and row.n_known_rejected == fp, f'Rejection counts differ: {key}')
        np.testing.assert_allclose([row.unknown_recall, row.unknown_precision, row.known_false_rejection_rate],
                                   [tp / row.n_test_unknown, tp / (tp + fp) if tp + fp else 0, fp / row.n_test_known],
                                   rtol=0, atol=1e-13, err_msg=slug)
        require(0 <= row.actual_val_false_rejection_rate <= row.target_val_false_rejection_rate == .05,
                f'Validation target exceeded: {key}')
        require(np.isfinite(row[METRICS].to_numpy(dtype=float)).all(), f'Non-finite metric: {key}')
    generated_summary = summarize(frozen.reset_index())
    saved_summary = read_metrics(directory / 'summary.csv')
    pd.testing.assert_frame_equal(generated_summary, saved_summary, check_exact=False, rtol=0, atol=1e-13)
    return manifest, frozen, per_class


def class_diagnostics(per_class, output):
    chosen = per_class[per_class.budget == REPRESENTATIVE_BUDGET].copy()
    chosen['class_name'] = chosen.class_id.map(CLASS_NAMES)
    result = chosen.groupby(['scenario', 'method', 'role', 'class_id', 'class_name'], as_index=False).agg(
        n_test_pixels=('n_test', 'first'), seeds=('seed', 'nunique'),
        rejection_mean=('rejection_rate', 'mean'), rejection_sd=('rejection_rate', 'std'),
        correct_decision_mean=('correct_final_decision_rate', 'mean'),
        correct_decision_sd=('correct_final_decision_rate', 'std'))
    result.to_csv(output / 'class_diagnostics_budget30.csv', index=False, float_format='%.12g')

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    known = result[result.role == 'known']
    largest = known.rejection_mean.max()
    for scenario, ax in zip(['A', 'B'], axes):
        table = (known[known.scenario == scenario].pivot(index='class_name', columns='method', values='rejection_mean')
                 .reindex(columns=METHODS))
        image = ax.imshow(table, cmap='Blues', vmin=0, vmax=largest, aspect='auto')
        for (row, column), value in np.ndenumerate(table.to_numpy()):
            ax.text(column, row, f'{value:.1%}', va='center', ha='center', fontsize=8,
                    color='white' if value > largest * .55 else 'black')
        ax.set_xticks(range(len(METHODS)), [NAMES[m] for m in METHODS], rotation=35, ha='right')
        ax.set_yticks(range(len(table)), table.index)
        ax.set_title(f'Scenario {scenario}')
    fig.colorbar(image, ax=axes, format='%.2f', label='Mean fraction rejected')
    fig.suptitle('Known-class false rejection at 30 training labels per class\nMean over three seeds; fixed validation thresholds')
    save_figure(fig, output, 'known_class_false_rejection_budget30')


def spectral_diagnostics(X, y, config, splits, output):
    """Describe raw test spectral angles to the known training means after evaluation."""
    rows = []
    for scenario, split in splits.items():
        labels = np.asarray(split['known_classes'])
        test = np.asarray(split['test_indices'])
        for unknown in split['unknown_classes']:
            spectra = X[test[y[test] == unknown]].astype(float)
            for seed in config['sampling']['experiment_seeds']:
                train = np.asarray(split['training_indices'][seed][REPRESENTATIVE_BUDGET])
                means = np.stack([X[train[y[train] == cls]].mean(axis=0, dtype=float) for cls in labels])
                lengths = np.linalg.norm(spectra, axis=1)[:, None] * np.linalg.norm(means, axis=1)[None, :]
                require(np.all(lengths > 0), 'Spectral angle is undefined for zero-norm spectra')
                angles = np.degrees(np.arccos(np.clip((spectra @ means.T) / lengths, -1, 1)))
                nearest = angles.argmin(axis=1)
                for column, known in enumerate(labels):
                    q25, median, q75 = np.quantile(angles[:, column], [.25, .5, .75])
                    rows.append({'scenario': scenario, 'seed': seed, 'unknown_class': CLASS_NAMES[unknown],
                                 'known_class': CLASS_NAMES[known], 'n_test_pixels': len(spectra),
                                 'nearest_count': int((nearest == column).sum()),
                                 'angle_q25_degrees': q25, 'angle_median_degrees': median, 'angle_q75_degrees': q75})
    pd.DataFrame(rows).to_csv(output / 'unknown_spectral_angles_budget30.csv', index=False, float_format='%.12g')


def compare_rerun(reference, directory, manifest, output):
    rerun = read_metrics(directory / 'all_metrics.csv').set_index(KEY, verify_integrity=True).sort_index()
    rerun_manifest = read_json(directory / 'run_manifest.json')
    require(rerun_manifest['scope'] == 'full_grid' and not rerun_manifest['source_dirty'],
            'Rerun comparison requires a committed full grid')
    require(set(rerun.code_commit) == {rerun_manifest['code_commit']}, 'Rerun rows have mixed source commits')
    require(rerun.index.equals(reference.index), 'Rerun grid differs from the saved grid')
    for column in ['split_id', 'split_sha256', 'known_classes', 'withheld_classes', 'n_train', 'n_val', 'n_test',
                   'n_test_unknown', 'n_test_known']:
        require(rerun[column].equals(reference[column]), f'Reproduction changed {column}')
    require(rerun_manifest['raw_data']['files'] == manifest['raw_data']['files'], 'Reproduction changed raw data')
    np.testing.assert_allclose(rerun.target_val_false_rejection_rate, reference.target_val_false_rejection_rate)
    require(rerun.actual_val_false_rejection_rate.between(0, .05).all(), 'Rerun exceeded the calibration limit')
    delta = (rerun[METRICS] - reference[METRICS]).abs()
    require(np.isfinite(delta).to_numpy().all(), 'Non-finite metric delta')
    decision_changes = rerun[COUNTS].ne(reference[COUNTS]).any(axis=1)
    report = {'frozen_commit': manifest['code_commit'], 'reproduction_commit': rerun_manifest['code_commit'],
              'reproduction_environment': {k: rerun_manifest[k] for k in
                                           ['platform', 'machine', 'python_version', 'numpy_version', 'sklearn_version']},
              'rows_compared': len(delta), 'rows_with_different_decision_counts': int(decision_changes.sum()),
              'max_absolute_metric_difference_by_method': delta.groupby('method').max().to_dict(orient='index')}
    write_json(output / 'reproduction_comparison.json', report)
    print(f'Compared {len(delta)} rerun rows; {decision_changes.sum()} have different decision counts.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data' / 'processed' / 'final_review')
    parser.add_argument('--rerun', type=Path, help='Optional directory with a completed and summarized reproduction.')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f'Output already exists: {output}. Choose a new --output-dir.')
    config, splits = load_experiment_splits()
    directory = saved_results_directory(config['split_id'])
    raw_manifest = read_json(ROOT / 'data' / 'raw_manifest.json')
    require(read_json(directory / 'run_manifest.json')['raw_data'] == raw_manifest, 'Raw manifests differ')
    for name, info in raw_manifest['files'].items():
        require(digest(ROOT / 'data' / 'raw' / name) == info['sha256'], f'Raw checksum mismatch: {name}')
    image, ground_truth = load_dataset()
    X, y, coordinates = get_labeled_pixels(image, ground_truth)
    audit, _ = audit_split(config, splits, y, coordinates, image.shape)
    manifest, frozen, per_class = verify_grid(directory, config, splits, audit)
    output.mkdir(parents=True, exist_ok=False)
    if args.rerun:
        compare_rerun(frozen, args.rerun.resolve() / 'results', manifest, output)
    class_diagnostics(per_class, output)
    spectral_diagnostics(X, y, config, splits, output)
    write_json(output / 'verified_reference.json', {
        'split_id': config['split_id'], 'code_commit': manifest['code_commit'],
        'source': directory.relative_to(ROOT).as_posix(), 'method_rows': len(frozen),
        'class_rows': len(per_class), 'representative_budget': REPRESENTATIVE_BUDGET,
        'sha256': {name: digest(directory / name) for name in
                   ['all_metrics.csv', 'per_class_metrics.csv', 'summary.csv', 'run_manifest.json',
                    'split_audit.json', 'shared_grid_comparison.json']}})
    print(f'Verified {len(frozen)} saved method rows and {len(per_class)} class rows. Outputs: {output}')


if __name__ == '__main__':
    main()
