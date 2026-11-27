# Profimedia query distance distributions

This independent experiment measures the distribution of inner products and Euclidean distances from each of the 80 selected text queries to every vector in the existing Profimedia `IndexFlatIP`. It also summarizes stored-vector norms and records the nearest and farthest image IDs and names. It does not train an index, load raw vector text files, build matrix caches, or execute personalized retrieval. The matrix manifest supplies the selected query names; the experiment does not decompose or score learned matrices.

The calculation uses all 19,569,280 vectors actually stored in the Flat index. These are float32 index coordinates, converted to float64 for streaming arithmetic. They are not the original float64 values parsed from the source text files. Inner products and Euclidean distances are computed directly from those coordinates, including their actual norms. The statistics are subject to ordinary floating-point rounding. Histogram counts cover the whole collection, while reported percentile estimates are approximations based on the histogram bins.

## Inputs

The default existing index is:

```text
/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss
```

The default ID map is `implementation/code/shared/index/21000000_ids.npy` in the submitted checkout. If that file is absent, the launcher uses:

```text
/path/to/anonymous_vector_search/implementation/code/shared/index/21000000_ids.npy
```

The checkout must contain the cached CLIP queries at `implementation/code/shared/query_embeddings/clip_query_vectors_vit_l14_single.npz` and the selected-query manifest at `implementation/code/shared/matrices/matrix_manifest.json`. The manifest contains 400 query–C entries representing 80 distinct queries; each query is analyzed once. The Python runner validates the manifest and cache rather than generating new embeddings.

Input paths can be overridden with `ANON_PROFIMEDIA_FLAT_INDEX`, `ANON_PROFIMEDIA_IDS`, `ANON_CLIP_CACHE`, and `ANON_MATRIX_MANIFEST`. Before calling `qsub`, the wrapper runs a lightweight Python preflight using the same interpreter as the job. It checks the FlatIP header and complete file size, nine sampled vectors, ID-map NPY header, all query embeddings and the manifest, code/templates, output writability and free filesystem space, and a tiny real FAISS scan with CSV/HTML generation. An error prevents submission. It does not load the 60 GB index on the login node or scan the whole ID-map pickle. The compute job repeats these checks and loads/validates the full inputs.

## Submit on HPC

From the repository checkout on the login node:

```bash
cd implementation/code/query_distance_distribution/HPC_Profimedia_Flat
bash submit_experiment.sh
```

The PBS job uses `default`, one node with 8 CPUs and 128 GB RAM, and a 72-hour limit. No scratch storage is requested. The main allocation is the approximately 60.1 GB Flat index vector payload, together with the ID map, a 157 MB squared-norm array, bounded working blocks, and analysis state. Both preflight and runtime directly use `/path/to/experiment_data/faiss312/bin/python`; they do not depend on interactive `.bashrc` or module activation. Override `ANON_PYTHON` with another absolute environment-interpreter path if necessary; the preflight verifies it before submission. Preflight is restricted to one thread; the compute run uses eight.

The default block size is 4,096 vectors, with 1,000 histogram bins and 10 images retained at each extreme. To change them for a submission:

```bash
ANON_DISTRIBUTION_BLOCK_SIZE=4096 \
ANON_DISTRIBUTION_BINS=1000 \
ANON_DISTRIBUTION_EXTREMES=10 \
bash submit_experiment.sh
```

Allowed ranges are block size 1–65,536, bins 2–10,000, and extremes 1–1,000; these limits prevent accidental oversized allocations or outputs. Increasing the block size increases temporary memory use; increasing the bin count makes histogram-based percentile estimates more detailed. The default needs at least 512 MiB of free output filesystem space (the check cannot detect every per-user quota policy). This experiment does not add personalized radius cutoffs, filter earlier experiment CSVs, or overlay candidate-count thresholds.

The scan first computes all vector norms, then scores each image against all queries once. Finite norm outliers are counted and retained, without renormalization. Histogram ranges expand to cover them. Nonfinite coordinates fail during the initial norm pass, before query scoring.

## Results

Each submission creates its own directory:

```text
results/query_distance_distribution/HPC_Profimedia_Flat/<UTC timestamp>_<PBS job ID>_full_8cpu/
```

The job appends stdout and stderr to `output_log.txt` before Python starts, so setup failures are captured there as well as analysis progress. A successful process ends with `Profimedia FlatIP distribution process completed`; inspect the log and `run_metadata.json` before treating files from an interrupted run as complete.

The completed output includes:

- `query_distribution_summary.csv`: full-collection count and statistics for each query and metric, including histogram-based percentile estimates.
- `query_distribution_histograms.csv`: bin counts, fractions, and cumulative fractions for the query distributions.
- `nearest_farthest_images.csv`: image IDs, names, and scores at the requested extremes.
- `vector_norm_summary.csv` and `vector_norm_histogram.csv`: the indexed vectors' norm distribution.
- `query_distance_distribution.html`: a standalone report with selectable queries and histogram/CDF views.
- `run_metadata.json`: run settings and provenance.
- `readme.md`: notes for that run.
- `output_log.txt`: setup, progress, and errors.

The source scripts and production entry function are checked locally with synthetic FlatIP files and the real 80 query embeddings. The full analysis requires the persistent approximately 60 GB Flat index and the HPC environment. Preflight does not guarantee compute-node filesystem availability, full-file integrity, or scheduler uptime; local tests do not substitute for completing the full run. Creating these scripts does not submit a PBS job.
