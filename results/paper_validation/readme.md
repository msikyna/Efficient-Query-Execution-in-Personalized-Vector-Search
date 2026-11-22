# Paper results

The tables and figures for the paper are calculated directly in [`paper_results.ipynb`](../../implementation/code/paper_validation/paper_results.ipynb). The notebook reads the saved per-search experiment rows and primary matrix, feedback, and ranking records. It does not read previously exported statistical summaries.

- `query_adjustment/G_retention_grouped_dots.{svg,pdf,png}`: adjusted-center candidate-ID retention, recalculated and exported by the notebook. Generated figures are omitted from this branch.
- `sources/`: index metadata and the source points for a historical figure. These files are not notebook inputs.

The notebook also exports the two eigenvalue-clipping figures to `output/pdf/`. Large-corpus searches and their timings are not rerun when the notebook executes.
