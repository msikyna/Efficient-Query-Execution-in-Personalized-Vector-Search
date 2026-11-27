# Profimedia FlatIP distribution runs

Run directories use `<UTC timestamp>_<PBS job ID>_full_8cpu`. The independent runner reads the existing Profimedia `IndexFlatIP`, its ID map, the cached CLIP text embeddings, and the 400-entry manifest identifying the 80 distinct selected queries. It does not train an index or require the original vector text files.

Each completed run contains `query_distribution_summary.csv`, `query_distribution_histograms.csv`, `nearest_farthest_images.csv`, `vector_norm_summary.csv`, `vector_norm_histogram.csv`, `query_distance_distribution.html`, `run_metadata.json`, `readme.md`, and `output_log.txt`. The histogram output includes counts, fractions, and cumulative fractions; percentile estimates are approximate. Scores and norm statistics are computed from the index's float32 coordinates using float64 arithmetic.

The PBS wrapper captures stdout and stderr from environment setup onward. Its final success marker is `Profimedia FlatIP distribution process completed`. Check the complete log and metadata before using partial output from a timed-out or failed job.

See [the experiment README](../../../implementation/code/query_distance_distribution/HPC_Profimedia_Flat/README.md) for required inputs, resource requests, optional settings, and the submission command. These files document the experiment; they do not indicate that the full collection has already been processed.
