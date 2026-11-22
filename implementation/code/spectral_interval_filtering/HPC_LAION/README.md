# HPC LAION spectral experiment

This is the Profimedia standalone comparison adapted to the [LAION AutoFaissIP HPC script](https://github.com/msikyna/Personalized-Search-for-Vector-Databases/blob/main/Implementation/Metacentrum_laion_large/AutofaissIP/Metacentrum.py). It uses the same 400 selected query–C matrices and cached 768D CLIP text vectors. Each run compares original and spectral refinement on **the same LAION candidate IDs and source embedding rows**. The CSV columns and Ritz pairs match the Profimedia standalone run.

## Inputs and persistent files

- LAION shards: `/path/to/laion_source/img_emb_*.npy` paired with `metadata_*.parquet`. The first 100M, 200M, and 400M rows follow numeric shard-token order, as in the source experiment. Metadata files establish which embedding shards belong to this collection; image metadata is not read during refinement.
- Matrices: `../../shared/matrices/matrix_links.md` and its 400 selected matrix folders.
- Query embeddings: `../../shared/query_embeddings/clip_query_vectors_vit_l14_single.npz`.
- Persistent work: `/path/to/laion_work/`. `subset_views/` contains ordered shard links and a trimmed final shard, `prepared_shards/` holds normalized copies if source norms require them, and `indices/` holds the `.faiss` indexes and JSON metadata. **No job deletes an index or these supporting files.** Override source/work locations with `ANON_LAION_SOURCE` and `ANON_LAION_WORK` if needed.
- Results: `<repository>/results/spectral_interval_filtering/HPC_LAION/<UTC-start>_<PBS-job-id>_<size>/`.

The loader scans each source shard for finite 768D vectors and unit norms. A shard with maximum norm error above `1e-5` for float32 or `5e-4` for float16 is normalized into a persistent `.npy` copy of the **same dtype**. This keeps AutoFaiss's single-dtype shard reader aligned with the candidate-vector lookup; mixed source dtypes are rejected. AutoFaiss and both refiners read the **same prepared rows**. The prepared-file and index manifests reject a changed source shard or a mismatched index on a later run. Normalized copies can require substantial persistent disk space for 400M vectors.

## Index setup and runs

The script creates one inner-product AutoFaiss index per size, then reuses it on later runs. All three indexes use:

```python
AUTOFAISS_PARAM_GRID = {
    "max_index_memory_usage": ["64G"],
    "current_memory_available": ["512G"],
    "max_index_query_time_ms": [10.0],
    "min_nearest_neighbors_to_retrieve": [100],
}
```

On HPC, update the repository and check the inputs/environment:

```bash
REPO=/path/to/anonymous_vector_search
git -C "$REPO" pull --ff-only
test -f "$REPO/implementation/code/shared/matrices/matrix_links.md"
test -f "$REPO/implementation/code/shared/query_embeddings/clip_query_vectors_vit_l14_single.npz"
test -d /path/to/laion_source
ls /path/to/laion_source/img_emb_*.npy | head
ls /path/to/laion_source/metadata_*.parquet | head
/path/to/experiment_data/faiss312/bin/python -c 'import autofaiss, faiss, numpy'
```

Submit three independent size jobs:

```bash
cd "$REPO/implementation/code/spectral_interval_filtering/HPC_LAION"
bash submit_experiment.sh
```

The submit script submits 100M, 200M, and 400M without dependencies; PBS may run them at the same time as resources become available. A lock per shared prepared shard prevents concurrent jobs from writing the same normalized file. Each fixed PBS header requests 8 CPUs, 1000 GB RAM, 400 GB local scratch, and 72 hours. OpenMP, MKL, and OpenBLAS are configured for the 8 allocated CPUs; the job logs the configured counts and FAISS's effective OpenMP maximum. Some shard preparation and index build steps remain serial or I/O bound. Each job builds its own missing index and runs all 400 matrices, four `k` values, and ten Ritz pairs. A completed size writes four CSVs with 4,000 rows each and finishes `output_log.txt` with `Spectral run completed`. Check progress with `qstat -u ANON_USER` and each results folder's `output_log.txt`.

AutoFaiss may need considerable time and persistent storage to prepare/index 400M vectors. The job leaves generated indexes, source views, and normalization files in place after either success or failure. If an interrupted index build leaves an incomplete `.faiss` file, the next run reports it instead of overwriting or deleting it.
