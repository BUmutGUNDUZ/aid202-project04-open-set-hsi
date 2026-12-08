"""Summarize saved experiments and plot fixed, predeclared diagnostic cases.

Run after the full experiment grid: python -m src.anomaly_analysis
Figures show seed means/sample standard deviations, not confidence intervals.
Representative maps always use budget 30 and seed 0 in both scenarios; cases
are not selected by test performance. Gray map pixels are outside evaluation.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .anomaly_experiments import ROOT, METHODS, default_run_directory, require
from .splits import load_experiment_splits

NAMES = {'rf_confidence': 'RF confidence', 'centroid_distance': 'Centroid distance',
         'pca_reconstruction': 'PCA residual', 'rx_mahalanobis': 'Global RX', 'combined': 'Combined'}
COLORS = ['#777777', '#D55E00', '#0072B2', '#009E73', '#CC79A7']
METRICS = ['auroc', 'known_macro_f1', 'unknown_precision', 'unknown_recall',
           'known_false_rejection_rate', 'actual_val_false_rejection_rate',
           'closed_set_known_macro_f1', 'pca_n_components']


def read_metrics(path):
    # Preserve exact thresholds: rejection is strict and floating-point ties matter.
    return pd.read_csv(path, float_precision='round_trip')


def summarize(frame):
    grouped = frame.groupby(['scenario', 'budget', 'method'])
    counts = grouped['seed'].nunique()
    require((counts == 3).all(), 'Every summary requires three distinct seeds')
    require(not frame.duplicated(['scenario', 'budget', 'seed', 'method']).any(), 'Duplicate experiment rows')
    result = grouped[METRICS].agg(['mean', 'std'])
    result.columns = [f'{metric}_{stat}' for metric, stat in result.columns]
    result['n_seeds'] = counts
    return result.reset_index()


def save_figure(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / (name + '.png'), dpi=180, bbox_inches='tight')
    fig.savefig(directory / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def budget_figures(summary, directory):
    for metric, title in [('auroc', 'Unknown-detection AUROC'),
                          ('known_macro_f1', 'Known-class macro-F1 (rejections count as errors)'),
                          ('unknown_recall', 'Unknown recall at the calibrated threshold'),
                          ('known_false_rejection_rate', 'Known test false-rejection rate')]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout='constrained')
        for ax, scenario, unknown in zip(axes, ['A', 'B'], ['Bitumen', 'Painted metal sheets']):
            for method, color in zip(METHODS, COLORS):
                selected = summary[(summary.scenario == scenario) & (summary.method == method)].sort_values('budget')
                ax.errorbar(selected.budget, selected[metric + '_mean'],
                            yerr=selected[metric + '_std'], marker='o', capsize=3,
                            label=NAMES[method], color=color, linewidth=1.5)
            if metric == 'auroc':
                ax.axhline(0.5, color='#BBBBBB', linestyle=':', linewidth=1)
            if metric == 'known_false_rejection_rate':
                ax.axhline(0.05, color='#BBBBBB', linestyle=':', linewidth=1)
            ax.set(title=f'{scenario}: withheld {unknown}', xlabel='Training labels per known class',
                   xticks=[10, 30, 100], ylim=(0, 1.03))
            ax.grid(alpha=0.2)
        axes[0].set_ylabel(title)
        axes[1].legend(fontsize=8, loc='best')
        fig.suptitle('Mean +/- sample SD across seeds 0, 1, 2; one fixed spatial split', fontsize=10)
        save_figure(fig, directory, metric + '_vs_budget')


def representative_figures(config, cache_directory, figure_directory):
    fig_roc, axes_roc = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for scenario, roc_ax in zip(['A', 'B'], axes_roc):
        with np.load(cache_directory / f'{scenario}_30_0.npz', allow_pickle=False) as cache:
            known_classes = config['scenarios'][scenario]['known_classes']
            unknown = np.isin(cache['y_test'], config['scenarios'][scenario]['unknown_classes'])
            coords, truth, predictions = cache['test_coordinates'], cache['y_test'], cache['rf_predictions']
            fig, axes = plt.subplots(2, 5, figsize=(14, 10), layout='constrained')
            status_colors = ['#D9D9D9', '#0072B2', '#E69F00', '#CC79A7', '#009E73', '#D55E00']
            status_cmap = ListedColormap(status_colors)
            for column, method in enumerate(METHODS):
                test_scores = cache[method + '_test_scores']
                validation_scores = cache[method + '_validation_scores']
                threshold = float(cache[method + '_threshold'])
                fpr, tpr, _ = roc_curve(unknown, test_scores)
                roc_ax.plot(fpr, tpr, label=NAMES[method], color=COLORS[column])
                rejected = test_scores > threshold
                roc_ax.plot(np.mean(rejected[~unknown]), np.mean(rejected[unknown]),
                            marker='o', color=COLORS[column], markersize=4)
                # Limits are fixed from known validation scores, never test labels.
                low, high = np.quantile(validation_scores, [0.01, 0.99])
                if high <= low:
                    high = low + 1
                heatmap = np.full(tuple(config['image_shape'][:2]), np.nan)
                heatmap[coords[:, 0], coords[:, 1]] = np.clip((test_scores - low) / (high - low), 0, 1)
                cmap = plt.get_cmap('viridis').copy()
                cmap.set_bad('#D9D9D9')
                heat_image = axes[0, column].imshow(heatmap, vmin=0, vmax=1, cmap=cmap, interpolation='nearest')
                axes[0, column].set_title(NAMES[method], fontsize=10)
                status = np.zeros(tuple(config['image_shape'][:2]), dtype=int)
                values = np.where(unknown, np.where(rejected, 4, 5),
                                  np.where(rejected, 3, np.where(predictions == truth, 1, 2)))
                status[coords[:, 0], coords[:, 1]] = values
                axes[1, column].imshow(status, vmin=0, vmax=5, cmap=status_cmap, interpolation='nearest')
                for row in range(2):
                    axes[row, column].set_xticks([])
                    axes[row, column].set_yticks([])
            fig.colorbar(heat_image, ax=axes[0, :].tolist(), shrink=0.5,
                         label='Score position in known-validation 1%-99% range')
            handles = [Patch(color=c, label=t) for c, t in zip(status_colors,
                ['Outside test labels', 'Known: correct', 'Known: wrong label',
                 'Known: rejected', 'Unknown: rejected', 'Unknown: accepted'])]
            fig.legend(handles=handles, loc='outside lower center', ncol=3, fontsize=9)
            fig.suptitle(f'Scenario {scenario}, budget 30, seed 0 - fixed diagnostic case\n'
                         'Top: score relative to known-validation 1st-99th percentiles (display clipping only). '
                         'Bottom: fixed-threshold outcomes.', fontsize=10)
            save_figure(fig, figure_directory, f'test_maps_{scenario}_30_0')
        roc_ax.plot([0, 1], [0, 1], color='#BBBBBB', linestyle=':')
        roc_ax.set(title=f'Scenario {scenario}, budget 30, seed 0', xlabel='Known false-positive rate',
                   ylabel='Unknown true-positive rate', xlim=(0, 1), ylim=(0, 1))
        roc_ax.grid(alpha=0.2)
    axes_roc[1].legend(fontsize=8)
    fig_roc.suptitle('ROC curves; dots use thresholds calibrated on known validation data', fontsize=10)
    save_figure(fig_roc, figure_directory, 'representative_roc')


def per_class_results(frame, config, cache_directory):
    rows = []
    for (scenario, budget, seed), group in frame.groupby(['scenario', 'budget', 'seed']):
        with np.load(cache_directory / f'{scenario}_{budget}_{seed}.npz', allow_pickle=False) as cache:
            truth = cache['y_test']
            predictions = cache['rf_predictions']
            for method in METHODS:
                rejected = cache[method + '_test_scores'] > float(cache[method + '_threshold'])
                for class_id in np.unique(truth):
                    mask = truth == class_id
                    known = class_id in config['scenarios'][scenario]['known_classes']
                    rows.append({'scenario': scenario, 'budget': int(budget), 'seed': int(seed),
                                 'method': method, 'class_id': int(class_id), 'role': 'known' if known else 'unknown',
                                 'n_test': int(mask.sum()), 'rejection_rate': float(rejected[mask].mean()),
                                 'correct_final_decision_rate': float(
                                     ((~rejected[mask]) & (predictions[mask] == class_id)).mean()
                                     if known else rejected[mask].mean())})
    return pd.DataFrame(rows)



def compare_shared_grid(frame, directory, reference_directory):
    """Compare saved teammate results without changing either run or settings."""
    metrics = ['threshold', 'auroc', 'known_macro_f1', 'unknown_precision',
               'unknown_recall', 'known_false_rejection_rate',
               'actual_val_false_rejection_rate']
    comparisons = []
    reference_commits = set()
    for row in frame.to_dict('records'):
        name = f"{row['method']}_{row['scenario']}_{row['budget']}_{row['seed']}.csv"
        path = reference_directory / name
        require(path.is_file(), 'Missing shared grid result: ' + name)
        reference = read_metrics(path)
        require(len(reference) == 1, 'Expected one shared result: ' + name)
        reference = reference.iloc[0]
        for key in ['method', 'scenario', 'budget', 'seed', 'split_id']:
            require(reference[key] == row[key], 'Shared result identity mismatch: ' + name)
        reference_commits.add(str(reference['code_commit']))
        comparisons.append({'file': path.relative_to(ROOT).as_posix(),
            'method': row['method'], 'scenario': row['scenario'],
            'budget': int(row['budget']), 'seed': int(row['seed']),
            'differences': {metric: float(row[metric] - reference[metric]) for metric in metrics}})
    result = {'conditions_compared': len(comparisons),
              'current_code_commits': sorted(frame.code_commit.unique().tolist()),
              'reference_code_commits': sorted(reference_commits),
              'absolute_tolerance': 1e-12,
              'all_metrics_match_at_tolerance': all(
                  abs(value) <= 1e-12 for item in comparisons for value in item['differences'].values()),
              'max_absolute_difference': {metric: max(abs(item['differences'][metric])
                                                      for item in comparisons) for metric in metrics},
              'note': 'Differences are current minus saved shared results. Neither scores nor settings were tuned to force agreement.',
              'comparisons': comparisons}
    (directory / 'shared_grid_comparison.json').write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('Shared grid comparison:', result['max_absolute_difference'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, help='Directory created by the full experiment run.')
    args = parser.parse_args()
    config, splits = load_experiment_splits()
    run = (args.output_dir or default_run_directory(config['split_id'])).resolve()
    directory = run / 'results'
    cache_directory = run / 'scores'
    figure_directory = run / 'figures'
    require(run != ROOT / 'results' and ROOT / 'results' not in run.parents,
            'Use a reproduction directory outside the tracked results folder')
    reference_directory = ROOT / 'results' / config['split_id']
    require((directory / 'run_manifest.json').is_file(), 'No completed run manifest; run the full grid first')
    manifest = json.loads((directory / 'run_manifest.json').read_text())
    require(manifest['scope'] == 'full_grid', 'Only a complete experiment grid can be summarized')
    conditions = [(scenario, budget, seed) for scenario in splits
                  for budget in config['sampling']['training_budgets']
                  for seed in config['sampling']['experiment_seeds']]
    frames = []
    for scenario, budget, seed in conditions:
        for method in METHODS:
            name = f'{method}_{scenario}_{budget}_{seed}.csv'
            row = read_metrics(directory / name)
            identity = list(row[['scenario', 'budget', 'seed', 'method']].itertuples(index=False, name=None))
            require(identity == [(scenario, budget, seed, method)], f'Unexpected experiment identity: {name}')
            frames.append(row)
    frame = pd.concat(frames, ignore_index=True)
    require(set(frame.code_commit) == {manifest['code_commit']}, 'Mixed source versions in results')
    require(set(frame.split_id) == {config['split_id']}, 'Mixed spatial splits in results')
    for scenario in splits:
        for budget in config['sampling']['training_budgets']:
            for seed in config['sampling']['experiment_seeds']:
                meta = json.loads((cache_directory / f'{scenario}_{budget}_{seed}.json').read_text())
                require(meta['code_commit'] == manifest['code_commit'], 'Cache source version mismatch')
                require(meta['source_sha256'] == manifest['source_sha256'], 'Cache source fingerprint mismatch')
    frame.sort_values(['scenario', 'budget', 'seed', 'method']).to_csv(directory / 'all_metrics.csv', index=False)
    summary = summarize(frame)
    summary.to_csv(directory / 'summary.csv', index=False)
    classes = per_class_results(frame, config, cache_directory)
    classes.to_csv(directory / 'per_class_metrics.csv', index=False)
    classes.groupby(['scenario', 'budget', 'method', 'class_id', 'role'])[
        ['rejection_rate', 'correct_final_decision_rate']].agg(['mean', 'std']).to_csv(directory / 'per_class_summary.csv')
    pilot_path = reference_directory / 'rf_confidence_A_30_0.csv'
    if pilot_path.exists():
        pilot = read_metrics(pilot_path).iloc[0]
        current = frame[(frame.method == 'rf_confidence') & (frame.scenario == 'A')
                        & (frame.budget == 30) & (frame.seed == 0)].iloc[0]
        comparison = {'reference_file': pilot_path.relative_to(ROOT).as_posix(),
                      'reference_code_commit': str(pilot['code_commit']),
                      'current_code_commit': str(current['code_commit']),
                      'note': 'Current RF results match the shared runner locally. The previously saved pilot is retained unchanged; cross-run differences are reported, not used for tuning.',
                      'differences': {metric: float(current[metric] - pilot[metric])
                                      for metric in ['auroc', 'known_macro_f1', 'unknown_recall', 'known_false_rejection_rate']}}
        (directory / 'pilot_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    compare_shared_grid(frame, directory, reference_directory)
    budget_figures(summary, figure_directory)
    representative_figures(config, cache_directory, figure_directory)
    print(summary[['scenario', 'budget', 'method', 'auroc_mean', 'unknown_recall_mean',
                   'known_false_rejection_rate_mean']].to_string(index=False))
    print('Figures:', figure_directory)


if __name__ == '__main__':
    main()
