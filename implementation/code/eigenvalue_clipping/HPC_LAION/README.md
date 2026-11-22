# HPC LAION eigenvalue clipping experiment

This standalone runner applies the eigenvalue clipping settings from Section 6 of `../eigenvalue_clipping.ipynb` to the same 400 selected query–C matrices. For each setting it compares the original matrix A with the clipped matrix B using inner-product kNN, range search, and Mahalanobis refinement. LAION has no matching Profimedia feedback image names, so the CSV retains the notebook's quality columns but leaves their values blank and reports `not_applicable_laion` as the quality status.

## Inputs and persistent index

- Matrix catalog: `../../shared/matrices/matrix_links.md` and its selected 400 matrix folders.
- Query vectors: `../../shared/query_embeddings/clip_query_vectors_vit_l14_single.npz` (CLIP ViT-L/14, single-query text embeddings).
- LAION source: `/path/to/laion_source/img_emb_*.npy` paired with `metadata_*.parquet`. Shards are ordered by numeric token, and each requested size uses the first 100M, 200M, or 400M rows.
- Persistent work: `/path/to/laion_work/`. As in the spectral runner, `prepared_shards/` contains normalized copies when needed, `subset_views/` contains ordered input views, and `indices/` contains the AutoFaiss index for each size and its metadata. These files are reused across experiments. **This runner does not delete any index, prepared shard, or subset view.**

The dataset and index loader is copied from the LAION spectral runner. It checks 768-dimensional finite vectors and unit norms, preserves shard dtype and FAISS ID order, and retrieves candidate vectors from the prepared stored shards. Both A and B use the same index and stored rows. The index is an inner-product AutoFaiss index built or reused for each size with:

```python
AUTOFAISS_PARAM_GRID = {
    "max_index_memory_usage": ["64G"],
    "current_memory_available": ["512G"],
    "max_index_query_time_ms": [10.0],
    "min_nearest_neighbors_to_retrieve": [100],
}
```

The index setup is approximate. The paired results compare the observed pipelines and do not establish whole-corpus exact top-k. The CSV field name `faiss_reconstruct_vectors_time` is retained for compatibility with the notebook; for this LAION runner it times **stored-shard lookup** of candidate vectors, not `index.reconstruct_batch`.
The set-overlap columns compare A and B outputs within the same LAION index only. Their `baseline_relative_recall` and `baseline_relative_precision` names describe overlap with A, not relevance recall or precision. No Profimedia feedback-quality metric is calculated for LAION.

## Submit

On HPC, update the repository and verify the data and environment:

```bash
REPO=/path/to/anonymous_vector_search
git -C "$REPO" pull --ff-only
test -f "$REPO/implementation/code/shared/matrices/matrix_links.md"
test -f "$REPO/implementation/code/shared/query_embeddings/clip_query_vectors_vit_l14_single.npz"
test -d /path/to/laion_source
/path/to/experiment_data/faiss312/bin/python -c 'import autofaiss, faiss, numpy'
cd "$REPO/implementation/code/eigenvalue_clipping/HPC_LAION"
bash submit_experiment.sh
```

`submit_experiment.sh` submits the 100M, 200M, and 400M jobs independently. Each PBS job requests 8 CPUs, 1000 GB RAM, 400 GB local scratch, and 72 hours. The shell script sets FAISS, OpenMP, MKL, and OpenBLAS thread counts to the allocated CPU count. Source and persistent-work paths can be overridden through `ANON_LAION_SOURCE` and `ANON_LAION_WORK`.

Each size job writes to `results/eigenvalue_clipping/HPC_LAION/<UTC-start>_<PBS-job-id>_<size>/`: an `output_log.txt`, a per-run `readme.md`, and four `LAION_<size>_k<k>_eigenvalue_clipping.csv` files for k = 10, 20, 50, 100. A complete CSV has 400 query–C pairs × 105 clipping settings = **42,000 data rows**. The four files share the Section 6 notebook schema, including original and clipped timings, set and top-k comparisons, spectrum summaries, and blank relevance metrics. See the [CSV field guide](../../../../results/eigenvalue_clipping/Mock/readme.md) for column definitions.

The runner flushes all four CSVs after each query–C pair, then logs that pair's completion. An interrupted run may leave partial CSVs; use the final `Eigenvalue clipping run completed` log line to identify a complete job. The script leaves all persistent LAION indices and prepared data in place after completion or failure.
