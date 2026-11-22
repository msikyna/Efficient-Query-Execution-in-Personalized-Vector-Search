# Profimedia query-adjustment full_1cpu run

Started: 2000-01-01T00:40:34Z UTC. PBS job: ANON_JOB_ID.
Code revision: ANON_REVISION.
Scope: All Profimedia source files and the existing FAISS index settings.

- output_log.txt records PBS setup, source loading, cache preparation, and matrix progress; it also records errors for the test and 8-CPU jobs.
- error.txt records PBS and runtime stderr for the full_1cpu job; it is delivered by PBS even if the script cannot start.
- Profimedia_<dataset_size>_k{k}_query_adjusted.csv contains two cache-dtype rows per query–C matrix for each k = 10, 20, 50, 100. A completed run has 800 selected data rows in each of four CSVs.
- Profimedia_<dataset_size>_cache_block_size_benchmark.csv is written only if ANON_BENCHMARK_CACHE_BLOCKS=1; test mode enables it by default.

The runner is implementation/code/query_adjusted_top_k/HPC_Profimedia/query_adjusted_top_k.py. It reads the existing IP index and raw stored vectors aligned to FAISS IDs. Each query–C–k comparison shares one initial kNN result. Test mode uses compact local row IDs for the selected source files; its dataset_size is the selected row count, while full mode keeps the nominal 20M label. CSV rows are flushed after each query–C pair. A partial CSV is not a completed experiment; check the final completion line in output_log.txt.
