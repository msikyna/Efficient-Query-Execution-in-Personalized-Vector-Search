# Paper results notebook

[`paper_results.ipynb`](paper_results.ipynb) contains the calculations behind the paper's nine numerical tables and three figures. Run its cells in order from the repository root. It builds the large merged eigenvalue-clipping CSV from the 16 tracked experiment CSVs if needed, then reads the merged **per-search experiment rows**, selected matrix files and metadata, feedback records, query embeddings, and saved unpersonalized inner-product rankings. It computes the aggregates and plotted coordinates in its own code cells. The generated merged CSV remains local and is excluded from Git.

The notebook does not rerun the large-corpus searches. It saves the recalculated tables and figures in its cell outputs and exports these figure files:

- `results/paper_validation/query_adjustment/G_retention_grouped_dots.{svg,pdf,png}`
- `output/pdf/eigenvalue_clipping_effectiveness.{svg,pdf,png}`
- `output/pdf/eigenvalue_clipping_quality_work_k100_refinement_time.{svg,pdf,png}`

Index metadata and historical figure points remain in `results/paper_validation/sources/`. Manuscript drafts and standalone validators are omitted from this branch. The notebook calculates the experimental statistics and figures.
