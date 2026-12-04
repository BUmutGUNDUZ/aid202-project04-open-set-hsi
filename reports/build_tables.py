"""Build the progress-report result table from committed experiment summaries.

Run from the repository root: python reports/build_tables.py
The table uses the predeclared representative budget of 30 labels per class.
"""

from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_ID = 'spatial_b30_buf3_seed81'
RESULTS = ROOT / 'results' / SPLIT_ID / 'anomaly'
METHODS = ['rf_confidence', 'centroid_distance', 'pca_reconstruction', 'rx_mahalanobis', 'combined']
NAMES = ['RF confidence', 'Centroid distance', 'PCA residual', 'Global RX', 'Combined']


def main():
    summary = pd.read_csv(RESULTS / 'summary.csv', float_precision='round_trip')
    manifest = json.loads((RESULTS / 'run_manifest.json').read_text())
    audit = json.loads((RESULTS / 'split_audit.json').read_text())
    comparison = json.loads((RESULTS / 'shared_grid_comparison.json').read_text())
    rf_differences = [item['differences'] for item in comparison['comparisons']
                      if item['method'] == 'rf_confidence']
    max_rf_auc = max(abs(item['auroc']) for item in rf_differences)
    max_rf_recall = max(abs(item['unknown_recall']) for item in rf_differences)
    assert len(summary) == 30 and set(summary.n_seeds) == {3}
    lines = [r'\begin{table*}[t]', r'\centering', r'\small',
             r'\caption{Fixed spatial split, 30 training labels per known class. AUROC is mean $\pm$ sample SD over three seeds; other metrics are means. Values are rounded. All methods use the shared baseline implementation.}',
             r'\label{tab:preliminary}', r'\begin{tabular}{llrrrrr}', r'\hline',
             r'Scenario & Method & AUROC & Known F1 & Unknown P & Unknown R & Known FRR \\', r'\hline']
    markdown = ['# Preliminary real-data findings', '',
                f"Source commit: `{manifest['code_commit']}`. Split: `{SPLIT_ID}`.", '',
                'All 18 conditions and five methods were evaluated (90 method-condition rows). '
                'All models used budgeted known training samples; calibration used known validation samples only.', '',
                '## Fixed representative budget: 30 labels per known class', '',
                '| Scenario | Method | AUROC mean +/- SD | Known F1 | Unknown precision | Unknown recall | Known test FRR |',
                '| --- | --- | --- | --- | --- | --- | --- |']
    for scenario in ['A', 'B']:
        for method, name in zip(METHODS, NAMES):
            row = summary[(summary.scenario == scenario) & (summary.budget == 30) & (summary.method == method)].iloc[0]
            numbers = [row[metric + '_mean'] for metric in
                       ['known_macro_f1', 'unknown_precision', 'unknown_recall', 'known_false_rejection_rate']]
            tex_values = ' & '.join(f'{value:.4f}' for value in numbers)
            lines.append(f"{scenario} & {name} & ${row.auroc_mean:.4f} \\pm {row.auroc_std:.4f}$ & {tex_values} " + r'\\')
            markdown.append('| ' + ' | '.join([scenario, name,
                f'{row.auroc_mean:.6f} +/- {row.auroc_std:.3g}'] + [f'{v:.4f}' for v in numbers]) + ' |')
        lines.append(r'\hline')
    lines += [r'\end{tabular}', r'\end{table*}', '']
    (ROOT / 'reports' / 'generated_results_table.tex').write_text('\n'.join(lines), encoding='utf-8')
    markdown += ['', '## Interpretation', '',
        '- **Withheld-class identity dominates.** In scenario A, PCA/RX/centroid '
        'scores largely fail to reject Bitumen; AUROC can be below 0.5. This '
        'means the prespecified scores often rank unknown pixels as more familiar '
        'than known pixels. Score directions were not reversed after inspection.',
        '- **Scenario B is substantially easier.** PCA and RX nearly separate '
        'Painted metal sheets from known test pixels in this split. This does '
        'not imply equally strong known-class classification or generalization.',
        '- **Equal-weight fusion is not consistently beneficial.** It performs '
        'poorly on Bitumen and does not improve PCA AUROC at the representative '
        'budget for Painted metal sheets. Negative results are retained.',
        '- **Label budget effects are method-dependent.** More labels do not '
        'monotonically improve every detector. RF confidence improves overall '
        'at the largest budget but can still miss many unknowns at the calibrated threshold.',
        '- **Calibration and testing differ.** Known validation rejection is '
        'at most 5%; test rejection may be higher or lower. Unknown precision '
        'also depends on the different unknown prevalences.',
        '- **Macro-F1 nuance.** Rejected known pixels are always errors. Macro-F1 '
        'can nevertheless increase when rejection changes class precision; '
        'metrics are never computed only on accepted known pixels.', '',
        '## Split and supervision accounting', '',
        f"- Audited conditions: {audit['conditions_checked']}; validation seed: {audit['validation_seed']}.",
        f"- Excluded labeled pixels: {audit['excluded_labeled_pixels']} / {audit['labeled_pixels']} "
        f"({audit['excluded_labeled_percent']:.2f}%).",
        '- Training labels per scenario: 80 / 240 / 800. Additional known validation labels: 800.',
        f"- Test pixels: {audit['scenarios']['A']['n_test']}; unknowns A: {audit['scenarios']['A']['n_test_unknown']}, "
        f"unknowns B: {audit['scenarios']['B']['n_test_unknown']}.", '',
        '## Reproducibility and remaining team work', '',
        f"All {comparison['conditions_compared']} method-condition rows were compared "
        'against the saved shared grid. Centroid/PCA/RX/combined unknown-detection '
        'AUROC, unknown precision/recall and known rejection rates agree within '
        '1e-12. Small known-F1 differences also occur because all methods use RF '
        'class predictions. RF results differ across the saved runs: maximum '
        f'absolute AUROC difference {max_rf_auc:.6f}, and unknown-recall difference '
        f'{max_rf_recall:.6f}. The current audited runner matches the shared '
        'runner locally in A/30/0 and B/30/1, including the largest cross-run '
        'RF discrepancy. Its cause is not established; check source, data and '
        'environment records on both laptops before claiming cross-machine '
        'reproducibility. Use one identified result set for group tables; do '
        'not mix runs or tune scores to force agreement. See '
        '`shared_grid_comparison.json` for every difference.', '',
        'Centroid and reconstruction scores use the shared CentroidDetector and '
        'the same fitted PCA model. Assemble these sections with the group data/setup '
        'and result narrative in the instructor template. This is not the complete '
        'five-page group submission.', '',
        'Only one scene and one fixed spatial partition were studied. Three '
        'seeds describe conditional training/RF variability, not independent '
        'geographic replications. Spatial correlation, validation-label cost, '
        'and two selected unknown categories limit claims.', '']
    (ROOT / 'reports' / 'preliminary_findings.md').write_text('\n'.join(markdown), encoding='utf-8')
    print('Report table and findings updated from summary.csv.')


if __name__ == '__main__':
    main()
