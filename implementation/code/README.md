# Implementation layout

- `shared/matrices/` contains the raw `user_matrices/` collection and the selected 400-matrix `matrix_links.md` and `matrix_manifest.json`. Links and manifest paths are relative to this folder.
- `shared/index/` is reserved for the Profimedia FAISS index and its aligned image-ID mapping. These large local inputs are not included in Git.
- `shared/models/` is the optional local location for CLIP weights; `shared/query_embeddings/` contains cached embeddings of the 80 selected query texts.
- `matrix_analysis/` contains the exploratory notebook, matching Python script, and cleanup audit script.
- `query_distance_distribution/` contains the exhaustive Profimedia distance scan and the query/matrix explorer. See the [experiment guide](query_distance_distribution/README.md).
- `paper_validation/` contains the notebook that recalculates the paper's tables and figures from saved experiment results.
- `spectral_interval_filtering/` contains the notebook and separate `HPC_Profimedia/` and `HPC_LAION/` batch implementations. The LAION implementation builds persistent AutoFaissIP indexes for 100M, 200M, and 400M vectors; see its [run guide](spectral_interval_filtering/HPC_LAION/README.md).
- `eigenvalue_clipping/` contains the notebook and separate Profimedia and LAION HPC implementations. See the [experiment guide](eigenvalue_clipping/README.md), [Profimedia run guide](eigenvalue_clipping/HPC_Profimedia/README.md), and [LAION run guide](eigenvalue_clipping/HPC_LAION/README.md).
- `query_adjusted_top_k/` contains the notebook and shared Section 6 comparison code for separate [Profimedia](query_adjusted_top_k/HPC_Profimedia/README.md), [Profimedia FlatIP](query_adjusted_top_k/HPC_Profimedia_Flat/README.md), and [LAION](query_adjusted_top_k/HPC_LAION/README.md) HPC runners. Profimedia has both 8-CPU and 1-CPU full jobs.

Each experiment has a matching folder in the repository's `results/` directory. Reuse `shared/` inputs rather than copying them into each experiment.

## HPC: run the Profimedia spectral experiment

These steps use the HPC account `ANON_USER`, a cluster login node, and this exact repository location:

```text
/path/to/anonymous_vector_search/
├── implementation/code/spectral_interval_filtering/
│   ├── HPC_Profimedia/                         # experiment and PBS scripts
│   └── HPC_LAION/                              # LAION index builder and PBS experiment
├── implementation/code/shared/matrices/                  # matrix_links.md and user_matrices/
├── implementation/code/shared/query_embeddings/         # cached CLIP query vectors
├── implementation/code/shared/index/                    # copy the two files below here
└── results/spectral_interval_filtering/
    ├── HPC_Profimedia/                         # Profimedia logs and CSVs
    └── HPC_LAION/                              # LAION logs and CSVs by run
```

### 1. Put the repository on HPC

On the **HPC login node**, run:

```bash
ssh ANON_USER@LOGIN_HOST
cd /path/to
git clone --depth 1 https://example.org/anonymous-vector-search.git
```

If `/path/to/anonymous_vector_search` already exists as a Git checkout, run `git -C /path/to/anonymous_vector_search pull --ff-only` instead of cloning. The checkout supplies `spectral_interval_filtering.py`, the separate test and full PBS scripts and submit scripts, `matrix_links.md`, all selected matrices with their metadata and feedback logs, and `clip_query_vectors_vit_l14_single.npz`. Keep this directory structure: the scripts resolve inputs and outputs relative to the repository root.

If the login node cannot reach the source host, use this **alternative on your local machine** to transfer those tracked inputs instead of cloning. It also copies the other matrix snapshots in `user_matrices/`; the experiment selects only the 400 listed in `matrix_links.md`. Use a destination path accepted by your cluster storage configuration.

```bash
LOCAL_REPO=/path/to/anonymous_vector_search
REMOTE_REPO=/path/to/anonymous_vector_search
REMOTE_HOST=ANON_USER@LOGIN_HOST

ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_REPO/implementation/code/shared/query_embeddings' '$REMOTE_REPO/implementation/code/shared/index' '$REMOTE_REPO/results/spectral_interval_filtering/HPC_Profimedia'"
rsync -avP "$LOCAL_REPO/implementation/code/spectral_interval_filtering" "$REMOTE_HOST:$REMOTE_REPO/implementation/code/"
rsync -avP "$LOCAL_REPO/implementation/code/shared/matrices" "$REMOTE_HOST:$REMOTE_REPO/implementation/code/shared/"
rsync -avP "$LOCAL_REPO/implementation/code/shared/query_embeddings/clip_query_vectors_vit_l14_single.npz" "$REMOTE_HOST:$REMOTE_REPO/implementation/code/shared/query_embeddings/"
```

### 2. Copy the index and aligned ID mapping from the Mac

The `.faiss` and `_ids.npy` files are intentionally absent from Git. To request the Profimedia index and aligned ID file, email [xsikyna@fi.muni.cz](mailto:xsikyna@fi.muni.cz). On your **local machine**, run these commands after the repository exists on HPC. Set the destination path to the location used by your cluster storage.

```bash
LOCAL_INDEX=/path/to/anonymous_vector_search/implementation/code/shared/index
REMOTE_INDEX=ANON_USER@LOGIN_HOST:/path/to/anonymous_vector_search/implementation/code/shared/index/

rsync -avP \
  "$LOCAL_INDEX/Profimedia_AutofaissIP_21000000_current_memory_available-128G_max_index_memory_usage-8G_max_index_query_time_ms-0.1_min_nearest_neighbors_to_retrieve-10.faiss" \
  "$LOCAL_INDEX/21000000_ids.npy" \
  "$REMOTE_INDEX"
```

Inside the experiment, the same files are available through these logical HPC paths:

```text
/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_AutofaissIP_21000000_current_memory_available-128G_max_index_memory_usage-8G_max_index_query_time_ms-0.1_min_nearest_neighbors_to_retrieve-10.faiss
/path/to/anonymous_vector_search/implementation/code/shared/index/21000000_ids.npy
```

### 3. Check the existing vector files and Python environment

On **HPC**, run:

```bash
set -e
REPO=/path/to/anonymous_vector_search
VECTORS=/path/to/experiment_data/dataset/vectors

test -f "$REPO/implementation/code/shared/matrices/matrix_links.md"
test -f "$REPO/implementation/code/shared/query_embeddings/clip_query_vectors_vit_l14_single.npz"
test -f "$REPO/implementation/code/shared/index/21000000_ids.npy"
test -f "$REPO/implementation/code/shared/index/Profimedia_AutofaissIP_21000000_current_memory_available-128G_max_index_memory_usage-8G_max_index_query_time_ms-0.1_min_nearest_neighbors_to_retrieve-10.faiss"
test -f "$REPO/implementation/code/spectral_interval_filtering/HPC_Profimedia/spectral_interval_filtering.py"
test -f "$REPO/implementation/code/spectral_interval_filtering/HPC_Profimedia/submit_test_experiment.sh"
test -d /path/to/experiment_data/faiss312
for number in {1..10}; do
  printf -v filename '%03d.txt' "$number"
  test -f "$VECTORS/$filename" || { echo "Missing $VECTORS/$filename"; exit 1; }
done
echo 'Test-run inputs are present'
```

The experiment reads refinement vectors from `/path/to/experiment_data/dataset/vectors/` and aligns their image names with `21000000_ids.npy`. For the first test, that directory must contain `001.txt` through `010.txt`; for the full run, it must contain all source `.txt` files corresponding to the index. If the files are stored elsewhere, place them at this path before submitting. The batch script activates the existing `faiss312` environment. The cached CLIP query vectors are already in Git, so the run does not need local CLIP weights.

### 4. Submit the small test, then the full run

On **HPC**, submit from the experiment directory:

```bash
cd /path/to/anonymous_vector_search/implementation/code/spectral_interval_filtering/HPC_Profimedia
bash submit_test_experiment.sh
```

This test uses `001.txt`–`010.txt`, the existing FAISS index restricted to their matching IDs, and all 400 query–C matrices. `run_test_experiment.sh` declares one CPU, 32 GB memory, 50 GB SSD scratch, and four hours in its PBS header. The ID mapping has 80,235 entries with those file prefixes; the loader checks that their actual source vectors exist. To see the job and its outputs:

```bash
qstat -u ANON_USER
ls -lt /path/to/anonymous_vector_search/results/spectral_interval_filtering/HPC_Profimedia/
RUN_DIR=$(ls -dt /path/to/anonymous_vector_search/results/spectral_interval_filtering/HPC_Profimedia/*_test/ | head -n 1)
tail -f "${RUN_DIR}output_log.txt"
```

The test directory appears after the PBS job starts and has the form `<UTC-start>_<PBS-job-id>_test`. A completed run ends its log with `Spectral run completed` and writes four `Profimedia_<dataset_size>_k*_spectral.csv` files, one for each `k = 10, 20, 50, 100`. Each CSV has 4,000 data rows: 400 query–C matrices × 10 Ritz pairs. Review the test log and CSVs before submitting the full Profimedia run:

```bash
bash submit_experiment.sh
```

`run_experiment.sh` declares one CPU, 1200 GB memory, 400 GB SSD scratch, and 24 hours in its PBS header. It uses all source vectors and the index's original search settings, writing to a separate `<UTC-start>_<PBS-job-id>_full` results directory. Both PBS scripts call `run_experiment_common.sh` for the shared environment and Python steps; neither mode rebuilds the index. The submit scripts do not override resources with `qsub -l`.
