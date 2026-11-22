# Query-adjusted top-k on HPC: Profimedia FlatIP

This is the 8-CPU Profimedia query-adjustment experiment with a persistent FAISS `IndexFlatIP` in place of the approximate AutoFaiss IP index. It uses the same 400 linked query–C matrices, CLIP query vectors, source-vector loader, cache dtypes, and result flushing as `../HPC_Profimedia/`. It compares cached original-center refinement with cached adjusted-center refinement. Dense direct refinement is skipped because the original-center range can contain almost the entire corpus. The cache block size is fixed at 4,096. When the FlatIP file is absent, the runner builds and saves it. Later runs load the saved file.

## Persistent index

By default, the index is read from `/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss` in the original checkout. Set `ANON_PROFIMEDIA_FLAT_INDEX` before submission only to use another persistent path. FAISS FlatIP does not require a training phase: if the file is absent, the runner creates `IndexFlatIP(768)` and adds the 19,569,280 source vectors in ID-map order, converting them to contiguous float32 blocks of 4,096 vectors. The float64 source-vector array is retained for refinement and cache construction. The index is written to a temporary file in the destination directory and renamed to its final path only after writing succeeds. Its vector payload is about 60 GB; keep it on persistent storage rather than scratch.

On build and reuse, the runner checks that all stored vectors are unit length to within 0.001, as required by the filter radius. It also checks that the index is a 768-dimensional inner-product `IndexFlatIP` with 19,569,280 rows. Nine reconstructed rows are compared with the stored vectors before experiments begin; a mismatch stops the run. Building, loading, validating, and saving the index happen before query timing.

The ID mapping is `21000000_ids.npy`. The submit script uses it from the current checkout's `implementation/code/shared/index/` if present; otherwise, it uses `/path/to/anonymous_vector_search/implementation/code/shared/index/21000000_ids.npy` from the earlier checkout. Source vectors default to `/path/to/experiment_data/dataset/vectors/*.txt`. The checkout must also contain `implementation/code/shared/matrices/matrix_links.md`, its matrix folders, and `implementation/code/shared/query_embeddings/clip_query_vectors_vit_l14_single.npz`.

## Submit

From `implementation/code/query_adjusted_top_k/HPC_Profimedia_Flat/`:

```bash
bash submit_experiment.sh
```

To choose a different persistent destination, set `ANON_PROFIMEDIA_FLAT_INDEX=/absolute/path/to/Profimedia_FlatIP.faiss` before that command. Set `ANON_PROFIMEDIA_IDS` or `ANON_PROFIMEDIA_VECTORS` to override either source path. Before submission, the wrapper verifies that the ID map and vector directory exist, then passes their paths and the index destination to PBS. The job requests `default`, 8 CPUs, 1000 GB RAM, 400 GB local scratch, and 72 hours. FAISS, OpenMP, OpenBLAS, and MKL use the allocated CPU count. There is no 1-CPU or restricted test job in this folder.

The current 8-CPU configuration uses one cache block size, 4,096, for every matrix. Both float64 and float32 caches are tested. A complete run writes four CSVs with 800 data rows each under a unique `results/query_adjusted_top_k/HPC_Profimedia_Flat/` job folder. Each row uses a newly measured FlatIP initial kNN result and the resulting radius; no approximate-index radius is reused. The four CSVs flush after each query–C pair. Check the completion line in `output_log.txt` before treating a run as complete.

The FlatIP CSV retains the shared schema. All `original_*` measurements and comparisons that require direct refinement are blank. The `cached_*` and `adjusted_*` measurements remain populated. New `cached_adjusted_*` and `same_cached_adjusted_*` fields report candidate overlap, complete refined-set and ordered top-k agreement, missing accepted IDs, mismatch stages, and total-query-time saving. A zero `cached_refined_ids_missing_from_adjusted_candidates` is the direct candidate-coverage check against the cached baseline. Existing direct-versus-cached results from smaller runs are separate evidence for the cached score identity; this FlatIP run does not recompute them.

The previously saved 8-CPU approximate-index Profimedia results also used block size 4,096, so the block-size setting matches directly.

FlatIP scans the whole index for each kNN or range call. A timed-out job leaves partial, flushed CSVs in its job folder.
