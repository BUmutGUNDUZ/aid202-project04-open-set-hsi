# Reports, evidence guides, and archived working material

This folder contains the final evidence guides for the submitted report and presentation alongside archived progress-report working material:

## Final validation and evidence guides

- `final_evidence/README.md`: verified primary two-class reference numbers, class-level diagnostics, and spectral-angle evidence.
- `final_additional_analysis.md`: post-hoc threshold sensitivity (1%–20% validation FRR targets), extended failure analysis (RF assignments and pairwise AUROCs), cross-platform reproducibility notes, and the 83-test verification summary.

## Archived progress-report working material

The files below document the earlier two-class progress-report contribution and table-generation script, preserved for provenance:

- `preliminary_findings.md`: archived two-class progress-report summary (see the final guides above for the complete five-class and post-hoc results).
- `umut_sections.tex`: archived related-work/methods/discussion draft sections.
- `generated_results_table.tex`: generated budget-30 primary result table.
- `references.bib`: bibliographic records supporting the report.
- `related_work.md`: source links and distinctions from prior work.
- `build_tables.py`: rebuilds the primary table/findings from result summaries.

Run `python reports/build_tables.py` from the project root using the shared
environment. Insert `umut_sections.tex` into the group template and merge
`references.bib` into its bibliography. Use the same citation keys. Compilation
must occur from the repository root or input paths must be adjusted.

The source material is in English. Check the paper links and interpretation
together before submission. No claim of novelty is made for combining
reconstruction and prototype evidence. Do not compare published benchmark
scores directly to this different split and supervision protocol.

The directly relevant diagnostic is `auroc_vs_budget.png`. Additional plots
show known F1, unknown recall, known false rejection, representative ROC curves
and score/rejection maps under `figures/spatial_b30_buf3_seed81/anomaly/`.
Maps are fixed to budget 30, seed 0; gray regions are outside the labeled test
set. Source data and the thresholds were not selected to favor these pictures.
