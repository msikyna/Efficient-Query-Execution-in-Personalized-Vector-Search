# Profimedia eigenvalue-clipping experiment on HPC

This runner executes Section 6 of `eigenvalue_clipping.ipynb` for the 400 linked query–C matrices. It compares each original matrix A with 105 separately modified matrices B at `k = 10, 20, 50, 100`. It reads the existing Profimedia inner-product FAISS index and the **stored source vectors** aligned to FAISS IDs. It does not create an index or use FAISS vector reconstruction.

## Required files and paths

Use the checkout at `/path/to/anonymous_vector_search`. If it is absent, on the HPC login node run:

```bash
cd /path/to
git clone --depth 1 https://example.org/anonymous-vector-search.git
```

If it already exists, update it with `git -C /path/to/anonymous_vector_search pull --ff-only`. The checkout supplies `matrix_links.md`, the 400 selected matrices and their feedback logs, the cached `clip_query_vectors_vit_l14_single.npz`, and `results/matrix_analysis/matrix_retrieval_quality.csv` used to validate historical feedback-quality metrics.

The index and ID mapping are not in Git. They must be present at:

```text
/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_AutofaissIP_21000000_current_memory_available-128G_max_index_memory_usage-8G_max_index_query_time_ms-0.1_min_nearest_neighbors_to_retrieve-10.faiss
/path/to/anonymous_vector_search/implementation/code/shared/index/21000000_ids.npy
```

To transfer the local copies from the Mac, run:

```bash
LOCAL_INDEX=/path/to/anonymous_vector_search/implementation/code/shared/index
REMOTE_INDEX=ANON_USER@LOGIN_HOST:/path/to/anonymous_vector_search/implementation/code/shared/index/
rsync -avP \
  "$LOCAL_INDEX/Profimedia_AutofaissIP_21000000_current_memory_available-128G_max_index_memory_usage-8G_max_index_query_time_ms-0.1_min_nearest_neighbors_to_retrieve-10.faiss" \
  "$LOCAL_INDEX/21000000_ids.npy" \
  "$REMOTE_INDEX"
```

Use the destination path appropriate for your cluster storage. The source vectors stay in `/path/to/experiment_data/dataset/vectors/*.txt`; test mode requires `001.txt`–`010.txt`, and full mode requires all `.txt` files corresponding to the index. The PBS script activates `/path/to/experiment_data/faiss312`.

## Submit

```bash
cd /path/to/anonymous_vector_search/implementation/code/eigenvalue_clipping/HPC_Profimedia
bash submit_test_experiment.sh
```

The test script has a fixed PBS header of one CPU, 32 GB RAM, 50 GB scratch, and four hours. It searches the **existing** index restricted to IDs from the first ten source files, with `nprobe=256`, then loads just those files into memory. `ANON_TEST_FILE_COUNT` and `ANON_TEST_NPROBE` may be set before submission. This remains the full 400 × 105 × 4 scientific grid, so the four-hour test allocation may be insufficient; partial CSVs are not a completed run.

After the test succeeds, submit the full run:

```bash
bash submit_experiment.sh
```

The full script uses the `large_mem` queue and requests eight CPUs, 1000 GB RAM, 400 GB local scratch, and 24 hours, without a `spec` constraint. The launcher sets FAISS, OpenMP, OpenBLAS, and MKL threads from the allocated CPU count and logs the settings; the separate one-CPU test job uses one thread. The full run uses the existing index's original search settings and loads all matching source vectors into memory in FAISS ID order. Its `dataset_size` column keeps the notebook's nominal 20,000,000 label; the supplied index actually contains 19,569,280 vectors. The test CSV records its actual selected ID count.

Each submission creates a separate `<UTC-start>_<PBS-job-id>_<test-or-full>/` directory under `results/eigenvalue_clipping/HPC_Profimedia/`. It contains `output_log.txt`, a run-specific `readme.md`, and four `Profimedia_<dataset_size>_k{k}_eigenvalue_clipping.csv` files. A completed run has **42,000 data rows per CSV**: 400 query–C pairs × 105 settings. Check the final completion line in `output_log.txt` and all four row counts before analysis.

The CSV schema matches the notebook's Section 6 schema. The field guide is `results/eigenvalue_clipping/Mock/readme.md`. In this HPC runner, `original_faiss_reconstruct_vectors_time` and `clipped_faiss_reconstruct_vectors_time` time **lookup of raw stored vectors**; no FAISS reconstruction occurs. Feedback-quality columns compare the new output rankings with known positives from the logs. `original_quality_matches_previous` tests agreement with the prior logged-ranking metrics and may be false because the current search uses stored source vectors and an approximate index. Test-mode timings describe the restricted search, not full-index performance.
