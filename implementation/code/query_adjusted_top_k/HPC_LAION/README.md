# Query-adjusted top-k on HPC: LAION

This runner ports Section 6 of `../query_adjusted_top_k.ipynb` to the same prepared LAION shards and persistent AutoFaiss IP indexes used by the spectral and eigenvalue-clipping experiments. It compares direct, cached original-center, and cached adjusted-center refinement for the 400 selected query–C matrices, `k = 10, 20, 50, 100`, and float64/float32 scalar caches. One initial kNN result is shared by the three methods. The cache and global correction minimum are rebuilt for each matrix from **every indexed source row**, then released after its four k values.

## Inputs and index

- Matrices and CLIP embeddings: `implementation/code/shared/matrices/matrix_links.md` and `shared/query_embeddings/clip_query_vectors_vit_l14_single.npz` in the checkout at `/path/to/anonymous_vector_search`.
- LAION source: `/path/to/laion_source/img_emb_*.npy`, paired with `metadata_*.parquet`.
- Persistent prepared shards, prefix subset views, and indexes: `/path/to/laion_work/`.

The loader uses the same numeric shard order, unit-normalization checks, persistent preparation locks, subset manifests, and source-row lookup as `spectral_interval_filtering/HPC_LAION`. It reuses a matching index, or builds a missing one with:

```python
AUTOFAISS_PARAM_GRID = {
    "max_index_memory_usage": ["64G"],
    "current_memory_available": ["512G"],
    "max_index_query_time_ms": [10.0],
    "min_nearest_neighbors_to_retrieve": [100],
}
```

Index training uses all eight allocated CPUs. The job **never deletes** an index, prepared shard, or subset view. `ANON_LAION_SOURCE` and `ANON_LAION_WORK` can override the storage locations. The adjusted-center range search sends unnormalized `A @ q`; source vectors for scoring come from the prepared shards, not FAISS reconstruction.

## Submit and results

From `implementation/code/query_adjusted_top_k/HPC_LAION/`:

```bash
bash submit_experiment.sh
```

This submits independent 100M, 200M, and 400M PBS jobs without dependencies. Each requests `default`, 8 CPUs, 1000 GB RAM, 400 GB local scratch, and 72 hours. The jobs write separate directories under `results/query_adjusted_top_k/HPC_LAION/`, each with a run log, run readme, and four `LAION_<size>_k{k}_query_adjusted.csv` files. Each job evaluates all seven cache block sizes (512, 1024, 2048, 4096, 8192, 16384, 32768) for each of the 400 matrices. A completed size has **5,600 data rows per k CSV**: 400 matrices × seven sizes × two cache dtypes. Each row records its block size and cache-build time; rows flush after each matrix–size combination. Check the final completion line in `output_log.txt` and all four row counts.

Each block size rebuilds the cache by scanning the entire selected LAION prefix. One build produces both dtypes and serves all four k values, so its time repeats across those rows; deduplicate by query–C–block size when analyzing build cost. The block-size order rotates between matrices to distribute order effects. Seven builds for each of 400 matrices are a major cost; the 72-hour allocation is a limit, not a completion guarantee. Partial CSVs are retained if a job ends early. The FAISS index is approximate, so equality with the observed original pipeline is distinct from global corpus recall.
