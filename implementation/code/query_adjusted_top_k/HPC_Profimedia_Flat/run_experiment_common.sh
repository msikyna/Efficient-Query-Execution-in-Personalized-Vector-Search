#!/bin/bash
set -eo pipefail

EXPERIMENT_DIR="${ANON_EXPERIMENT_DIR:-${PBS_O_WORKDIR:?Submit from HPC_Profimedia_Flat}}"
cd "$EXPERIMENT_DIR"
REPO_ROOT="$(cd "$EXPERIMENT_DIR/../../../.." && pwd)"
: "${ANON_RUN_KIND:?Run through run_experiment.sh}"
: "${ANON_TEST_RUN:?Run through run_experiment.sh}"
if [[ "$ANON_RUN_KIND" != "full_8cpu" || "$ANON_TEST_RUN" != "0" ]]; then
  echo "This FlatIP runner supports only the full 8-CPU experiment" >&2
  exit 2
fi
export ANON_PROFIMEDIA_FLAT_INDEX="${ANON_PROFIMEDIA_FLAT_INDEX:-/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss}"

RESULTS_BASE="$REPO_ROOT/results/query_adjusted_top_k/HPC_Profimedia_Flat"
export ANON_RESULTS_DIR="${ANON_RESULTS_DIR:-$RESULTS_BASE}"
if [[ "$ANON_RESULTS_DIR" == "$RESULTS_BASE" ]]; then
  ANON_RESULTS_DIR="$RESULTS_BASE/$(date -u +%Y%m%dT%H%M%SZ)_${PBS_JOBID:-manual}_full_8cpu"
  export ANON_RESULTS_DIR
fi
mkdir -p "$ANON_RESULTS_DIR"
cat > "$ANON_RESULTS_DIR/readme.md" <<EOF
# Profimedia FlatIP query-adjustment full 8-CPU run

Started: $(date -u +%Y-%m-%dT%H:%M:%SZ) UTC. PBS job: ${PBS_JOBID:-manual}.
Code revision: $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unavailable).
Persistent index: $ANON_PROFIMEDIA_FLAT_INDEX.

- output_log.txt records PBS setup, index and vector loading, cache preparation, matrix progress, and errors.
- Profimedia_20000000_k{k}_query_adjusted.csv contains one row per query–C matrix and cache dtype, for each k = 10, 20, 50, 100. A completed run has 800 data rows in each of four CSVs (400 matrices × one block size × two cache dtypes).

The runner is implementation/code/query_adjusted_top_k/HPC_Profimedia_Flat/query_adjusted_top_k.py. If the persistent FAISS IndexFlatIP file is absent, it builds and saves it from raw stored Profimedia vectors aligned to FAISS IDs; later runs reuse it. Index construction and saving occur before query measurements. Each query–C–k comparison shares one initial kNN result between cached original-center and cached adjusted-center refinement. Dense direct refinement is skipped; its CSV fields are blank. Both index construction and cache construction use 4,096-vector blocks only. CSV rows are flushed after each query–C pair. A partial CSV is not a completed experiment; check the final completion line in output_log.txt.
EOF
exec >> "$ANON_RESULTS_DIR/output_log.txt" 2>&1

module add mambaforge
mamba init
source "${ANON_SHELL_INIT:-$HOME/.bashrc}"
mamba activate "${ANON_CONDA_ENV:-/path/to/experiment_data/faiss312}"
set -u

export ANON_MATRIX_LINKS="${ANON_MATRIX_LINKS:-$EXPERIMENT_DIR/../../shared/matrices/matrix_links.md}"
export ANON_CLIP_CACHE="${ANON_CLIP_CACHE:-$EXPERIMENT_DIR/../../shared/query_embeddings/clip_query_vectors_vit_l14_single.npz}"
export ANON_PROFIMEDIA_IDS="${ANON_PROFIMEDIA_IDS:-$EXPERIMENT_DIR/../../shared/index/21000000_ids.npy}"
export ANON_PROFIMEDIA_VECTORS="${ANON_PROFIMEDIA_VECTORS:-/path/to/experiment_data/dataset/vectors}"
export TMPDIR="${SCRATCHDIR:-${TMPDIR:-/tmp}}"
export FAISS_THREADS="${PBS_NCPUS:-8}"
export OMP_NUM_THREADS="$FAISS_THREADS"
export OPENBLAS_NUM_THREADS="$FAISS_THREADS"
export MKL_NUM_THREADS="$FAISS_THREADS"
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export OMP_WAIT_POLICY=PASSIVE

echo "Profimedia FlatIP index: $ANON_PROFIMEDIA_FLAT_INDEX"
echo "Query-adjustment threads: FAISS=$FAISS_THREADS OMP=$OMP_NUM_THREADS OPENBLAS=$OPENBLAS_NUM_THREADS MKL=$MKL_NUM_THREADS"
python -u "$EXPERIMENT_DIR/query_adjusted_top_k.py"
