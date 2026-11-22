# Query-adjusted top-k on HPC: Profimedia

This runner ports Section 6 of `../query_adjusted_top_k.ipynb`. It compares direct Mahalanobis refinement, cached scoring on the same original-center search, and cached scoring after adjusted-center search. One initial kNN result and radius are shared by all three methods for each query–C–k case. Both float64 and float32 scalar caches are built from the **stored source vectors**, one matrix at a time. They are not written to disk. The existing Profimedia FAISS index is read, never rebuilt.

## Inputs

Use the repository at `/path/to/anonymous_vector_search`. The checkout must include `implementation/code/query_adjusted_top_k/hpc_common.py`, `shared/matrices/matrix_links.md`, its 400 matrix folders, and `shared/query_embeddings/clip_query_vectors_vit_l14_single.npz`. The FAISS index and ID mapping must already be under `implementation/code/shared/index/`:

- `Profimedia_AutofaissIP_21000000_current_memory_available-128G_max_index_memory_usage-8G_max_index_query_time_ms-0.1_min_nearest_neighbors_to_retrieve-10.faiss`
- `21000000_ids.npy`

The original vectors are in `/path/to/experiment_data/dataset/vectors/*.txt`. The runner maps their `file-stem/image-name` keys through `21000000_ids.npy` and checks that every indexed row has one vector. The nominal dataset label is 20M; the index contains 19,569,280 rows. `ANON_PROFIMEDIA_INDEX`, `ANON_PROFIMEDIA_IDS`, and `ANON_PROFIMEDIA_VECTORS` can override the paths.

## Submit

From `implementation/code/query_adjusted_top_k/HPC_Profimedia/`:

```bash
bash submit_test_experiment.sh
bash submit_experiment.sh
bash submit_experiment_1cpu.sh
```

Submit the full jobs separately when needed. The test job uses the first ten source files, an ID-restricted search with `nprobe=256`, one CPU, 32 GB RAM, 50 GB SSD scratch, and four hours. Its dataset-size label is the actual selected count and its reported row IDs are compact local test IDs. Set `ANON_TEST_FILE_COUNT` or `ANON_TEST_NPROBE` before submission to change the restricted test.

The standard full job requests the `default` queue, 8 CPUs, 1000 GB RAM, 400 GB local scratch, and 24 hours. The separate one-CPU full job keeps the same queue, memory, scratch, and walltime while requesting **1 CPU**. FAISS, OpenMP, OpenBLAS, and MKL thread counts follow the allocated CPU count. These full jobs load the same existing index and raw vectors. Running both makes the CPU comparison possible; their output directories are distinct. Full cache construction for 400 matrices is substantial, particularly on one CPU, so a walltime expiry leaves partial CSVs rather than a completed experiment.

The 1-CPU submission creates its result directory before `qsub`, named `<UTC-start>_full_1cpu_<unique-id>/`, and directs PBS stderr to `error.txt` there. This captures PBS startup errors even if the Python script never begins. Runtime stderr also goes to that file; `output_log.txt` retains progress and printed output. PBS delivers `error.txt` when the job ends. The 8-CPU and test jobs retain their `<UTC-start>_<PBS-job-id>_<mode>/` naming and combined `output_log.txt` logging.

The 8-CPU full run evaluates **all seven cache block sizes** (512, 1024, 2048, 4096, 8192, 16384, 32768) for each of the 400 query–C matrices. A completed run has **5,600 rows in each k CSV**: 400 matrices × seven sizes × two cache dtypes. The 1-CPU full run and restricted test use one size, `ANON_CACHE_BLOCK_SIZE` (default 4096), and have **800 rows per k CSV**. Each row records its block size and cache-build time. One cache build produces both dtypes and serves all four k values, so its time is repeated across those rows; deduplicate by query–C–block size when analyzing build cost. The block-size order rotates between matrices to distribute order effects. CSVs flush after each block size, so an interrupted job retains completed matrix–size results. Confirm the final completion line in `output_log.txt` and all four row counts. The 8-CPU sweep performs seven complete vector scans per matrix; the 24-hour walltime may not suffice for all 400 matrices.

The FAISS search remains approximate. The adjusted-center cutoff is sent with **unnormalized** `A @ q`, as required by its inner-product derivation. The results compare the observed indexed pipelines; they do not certify whole-corpus top-k recall.
