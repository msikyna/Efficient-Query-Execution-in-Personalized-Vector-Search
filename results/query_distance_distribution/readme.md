# Query distance distribution results

This directory contains independent measurements of query-to-vector inner products and Euclidean distances. It is separate from the query-adjustment, clipping, and spectral-filtering experiment results.

`HPC_Profimedia_Flat/` contains full Profimedia runs over the existing 19,569,280-vector FlatIP index. Each run analyzes the 80 distinct selected text queries once, plus the distribution of stored-vector norms. Computations use the float32 coordinates stored in the index with float64 streaming arithmetic. Percentile estimates derived from histograms are approximate.

The runner and submission instructions are in [the experiment README](../../implementation/code/query_distance_distribution/HPC_Profimedia_Flat/README.md). Each job writes a separate timestamped directory containing CSV measurements, an interactive HTML report, metadata, and logs. The presence of files alone does not establish that a run completed; inspect its `output_log.txt` and `run_metadata.json`.

The completed run `run_034_full_8cpu` contains the exhaustive measurements. Its numerical CSV files are preserved unchanged, and its metadata records `status: complete` for 19,569,280 images × 80 queries.

`analysis/` contains [the query and matrix explorer](analysis/query_matrix_distribution.html). It joins those distributions with the previously recorded Profimedia FlatIP query-adjustment searches, showing matrix scaling factors, radii, IP cutoffs, candidate predictions and observed results. Its [readme](analysis/readme.md) documents every generated file, the source runs, and regeneration.

Saved paths, job labels, and calendar timestamps use anonymous placeholders. Numerical CSV data, measured durations, and source content hashes are unchanged.
