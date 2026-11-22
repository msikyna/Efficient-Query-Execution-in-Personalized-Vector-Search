#!/bin/bash
set -eo pipefail

EXPERIMENT_DIR="${ANON_EXPERIMENT_DIR:-${PBS_O_WORKDIR:?Submit from HPC_Profimedia}}"
cd "$EXPERIMENT_DIR"
REPO_ROOT="$(cd "$EXPERIMENT_DIR/../../../.." && pwd)"
: "${ANON_TEST_RUN:?Run through a PBS experiment script}"
: "${ANON_RUN_KIND:?Run through a PBS experiment script}"
export ANON_TEST_FILE_COUNT="${ANON_TEST_FILE_COUNT:-10}"
export ANON_TEST_NPROBE="${ANON_TEST_NPROBE:-256}"
case "$ANON_TEST_RUN" in
  1) RUN_SCOPE="First $ANON_TEST_FILE_COUNT source files, selected FAISS IDs, nprobe=$ANON_TEST_NPROBE" ;;
  0) RUN_SCOPE="All Profimedia source files and the existing FAISS index settings" ;;
  *) echo "ANON_TEST_RUN must be 0 or 1" >&2; exit 2 ;;
esac
if [[ "$ANON_RUN_KIND" == "full_8cpu" ]]; then
  CACHE_BLOCK_SCOPE="All seven block sizes (512, 1024, 2048, 4096, 8192, 16384, 32768) for every matrix"
  EXPECTED_ROWS_PER_K=7000
else
  CACHE_BLOCK_SCOPE="One block size (ANON_CACHE_BLOCK_SIZE, default 4096) for every matrix"
  EXPECTED_ROWS_PER_K=1000
fi
RESULTS_BASE="$REPO_ROOT/results/query_adjusted_top_k/HPC_Profimedia"
export ANON_RESULTS_DIR="${ANON_RESULTS_DIR:-$RESULTS_BASE}"
if [[ "$ANON_RESULTS_DIR" == "$RESULTS_BASE" ]]; then
  ANON_RESULTS_DIR="$RESULTS_BASE/$(date -u +%Y%m%dT%H%M%SZ)_${PBS_JOBID:-manual}_$ANON_RUN_KIND"
  export ANON_RESULTS_DIR
fi
mkdir -p "$ANON_RESULTS_DIR"
cat > "$ANON_RESULTS_DIR/readme.md" <<EOF
# Profimedia query-adjustment $ANON_RUN_KIND run

Started: $(date -u +%Y-%m-%dT%H:%M:%SZ) UTC. PBS job: ${PBS_JOBID:-manual}.
Code revision: $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unavailable).
Scope: $RUN_SCOPE.

- output_log.txt records PBS setup, source loading, cache preparation, and matrix progress; it also records errors for the test and 8-CPU jobs.
- error.txt records PBS and runtime stderr for the full_1cpu job; it is delivered by PBS even if the script cannot start.
- Profimedia_<dataset_size>_k{k}_query_adjusted.csv contains two cache-dtype rows per query–C matrix and block size for each k = 10, 20, 50, 100. A completed run has $EXPECTED_ROWS_PER_K data rows in each of four CSVs.
Block sizes: $CACHE_BLOCK_SCOPE.

The runner is implementation/code/query_adjusted_top_k/HPC_Profimedia/query_adjusted_top_k.py. It reads the existing IP index and raw stored vectors aligned to FAISS IDs. Each query–C–k–block-size comparison shares one initial kNN result across its three methods. Test mode uses compact local row IDs for the selected source files; its dataset_size is the selected row count, while full mode keeps the nominal 20M label. CSV rows are flushed after each block size. A partial CSV is not a completed experiment; check the final completion line in output_log.txt.
EOF
if [[ "$ANON_RUN_KIND" == "full_1cpu" ]]; then
  exec >> "$ANON_RESULTS_DIR/output_log.txt"
else
  exec >> "$ANON_RESULTS_DIR/output_log.txt" 2>&1
fi

module add mambaforge
mamba init
source "${ANON_SHELL_INIT:-$HOME/.bashrc}"
mamba activate "${ANON_CONDA_ENV:-/path/to/experiment_data/faiss312}"
set -u

export ANON_MATRIX_LINKS="${ANON_MATRIX_LINKS:-$EXPERIMENT_DIR/../../shared/matrices/matrix_links.md}"
export ANON_CLIP_CACHE="${ANON_CLIP_CACHE:-$EXPERIMENT_DIR/../../shared/query_embeddings/clip_query_vectors_vit_l14_single.npz}"
export ANON_PROFIMEDIA_INDEX="${ANON_PROFIMEDIA_INDEX:-$EXPERIMENT_DIR/../../shared/index/Profimedia_AutofaissIP_21000000_current_memory_available-128G_max_index_memory_usage-8G_max_index_query_time_ms-0.1_min_nearest_neighbors_to_retrieve-10.faiss}"
export ANON_PROFIMEDIA_IDS="${ANON_PROFIMEDIA_IDS:-$EXPERIMENT_DIR/../../shared/index/21000000_ids.npy}"
export ANON_PROFIMEDIA_VECTORS="${ANON_PROFIMEDIA_VECTORS:-/path/to/experiment_data/dataset/vectors}"
export TMPDIR="${SCRATCHDIR:-${TMPDIR:-/tmp}}"
export FAISS_THREADS="${PBS_NCPUS:-1}"
export OMP_NUM_THREADS="$FAISS_THREADS"
export OPENBLAS_NUM_THREADS="$FAISS_THREADS"
export MKL_NUM_THREADS="$FAISS_THREADS"
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export OMP_WAIT_POLICY=PASSIVE

echo "Query-adjustment threads: FAISS=$FAISS_THREADS OMP=$OMP_NUM_THREADS OPENBLAS=$OPENBLAS_NUM_THREADS MKL=$MKL_NUM_THREADS"
python -u "$EXPERIMENT_DIR/query_adjusted_top_k.py"
