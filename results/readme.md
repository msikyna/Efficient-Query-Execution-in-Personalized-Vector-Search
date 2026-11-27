# Results

This directory contains saved experiment outputs and analysis artifacts. Matching notebooks, Python runners, and batch scripts are under `implementation/code/`.

- `matrix_analysis/`: selected-matrix audit, retrieval-quality measurements, and HTML report.
- `query_adjusted_top_k/`: Mock and HPC runs, including separate approximate-index and exact FlatIP Profimedia results, plus merged analysis.
- `eigenvalue_clipping/`: Mock and HPC comparisons, validation audits, and analysis.
- `spectral_interval_filtering/`: Mock and HPC comparisons, validation audits, and analysis.
- `query_distance_distribution/`: exhaustive Profimedia distance distributions and the query/matrix explorer. See the [results guide](query_distance_distribution/readme.md).
- `paper_validation/`: source metadata and paper-figure output locations.

Within an experiment, `Mock/` holds local synthetic-data runs, `HPC_*` holds saved cluster runs, `audit/` holds retrieval checks, and `analysis/` holds merged data and reports. Each folder's README describes its files. Individual `run_*` directories identify one saved job and may include CSVs, logs, and a run-specific note.
