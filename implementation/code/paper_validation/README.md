# Paper results notebook

[`paper_results.ipynb`](paper_results.ipynb) contains the calculations behind the paper's nine numerical tables and three figures. Run its cells in order from the repository root. It builds the large merged eigenvalue-clipping CSV from the 16 tracked experiment CSVs if needed, then reads the merged **per-search experiment rows**, selected matrix files and metadata, feedback records, query embeddings, and saved unpersonalized inner-product rankings. It computes the aggregates and plotted coordinates in its own code cells. The generated merged CSV remains local and is excluded from Git.

The notebook does not rerun the large-corpus searches. It saves the recalculated tables and figures in its cell outputs and exports these figure files:

- `results/paper_validation/query_adjustment/G_retention_grouped_dots.{svg,pdf,png}`
- `output/pdf/eigenvalue_clipping_effectiveness.{svg,pdf,png}`
- `output/pdf/eigenvalue_clipping_quality_work_k100_refinement_time.{svg,pdf,png}`

The **Query distances and exact candidate counts** subsection follows the FlatIP comparison. It reconstructs the 90th, 95th, and 99th Euclidean distance percentile estimates from the exhaustive Profimedia histograms, averages them across queries, and calculates their percentage increases over each search's recorded `rM`. It also displays the mean and median `rM` and generates the corresponding LaTeX paragraph. The notebook checks the query cohort, histogram totals, and reconstructed percentiles against the original distribution measurements. These percentiles are histogram estimates, not exact order statistics or a single radius shared by all queries.

Index metadata and historical figure points remain in `results/paper_validation/sources/`. Manuscript drafts and standalone validators are omitted from this branch. The notebook calculates the experimental statistics and figures.
