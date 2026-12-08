# Progress-report working material

For final results, debugging evidence and figures, see the [final evidence guide](final_evidence/README.md).

This folder contains the methods, related-work and discussion contribution.
It is not a finished group submission. The team's data/setup sections,
overall narrative, formatting and review must be assembled in the instructor's
LaTeX template before submission.

- `preliminary_findings.md`: actual results and their limitations.
- `umut_sections.tex`: editable related-work/methods/discussion sections.
- `generated_results_table.tex`: representative budget-30 result table.
- `references.bib`: bibliographic records supporting these sections.
- `related_work.md`: source links and distinctions from prior work.
- `build_tables.py`: rebuilds the table/findings from result summaries.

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
