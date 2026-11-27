#!/bin/bash
set -Eeuo pipefail

EXPERIMENT_DIR="${ANON_EXPERIMENT_DIR:-${PBS_O_WORKDIR:-$(cd "$(dirname "$0")" && pwd)}}"
cd "$EXPERIMENT_DIR"
EXPERIMENT_DIR="$PWD"
REPO_ROOT="$(cd "$EXPERIMENT_DIR/../../../.." && pwd)"
RESULTS_BASE="$REPO_ROOT/results/query_distance_distribution/HPC_Profimedia_Flat"
export ANON_RESULTS_DIR="${ANON_RESULTS_DIR:-$RESULTS_BASE/$(date -u +%Y%m%dT%H%M%SZ)_${PBS_JOBID:-manual}_full_8cpu}"
mkdir -p "$ANON_RESULTS_DIR"
exec >> "$ANON_RESULTS_DIR/output_log.txt" 2>&1
export ANON_LOG_REDIRECTED=1
trap 'status=$?; echo "Distribution setup or execution failed at line $LINENO (exit $status)." >&2' ERR

echo "=== Profimedia FlatIP distribution setup: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "PBS job: ${PBS_JOBID:-manual}"
echo "Experiment directory: $EXPERIMENT_DIR"
echo "Results directory: $ANON_RESULTS_DIR"
echo "Code revision: $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unavailable)"

export ANON_PROFIMEDIA_FLAT_INDEX="${ANON_PROFIMEDIA_FLAT_INDEX:-/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss}"
DEFAULT_IDS="$EXPERIMENT_DIR/../../shared/index/21000000_ids.npy"
if [[ ! -f "$DEFAULT_IDS" ]]; then
  DEFAULT_IDS="/path/to/anonymous_vector_search/implementation/code/shared/index/21000000_ids.npy"
fi
export ANON_PROFIMEDIA_IDS="${ANON_PROFIMEDIA_IDS:-$DEFAULT_IDS}"
export ANON_CLIP_CACHE="${ANON_CLIP_CACHE:-$EXPERIMENT_DIR/../../shared/query_embeddings/clip_query_vectors_vit_l14_single.npz}"
export ANON_MATRIX_MANIFEST="${ANON_MATRIX_MANIFEST:-$EXPERIMENT_DIR/../../shared/matrices/matrix_manifest.json}"
export ANON_DISTRIBUTION_BLOCK_SIZE="${ANON_DISTRIBUTION_BLOCK_SIZE:-4096}"
export ANON_DISTRIBUTION_BINS="${ANON_DISTRIBUTION_BINS:-1000}"
export ANON_DISTRIBUTION_EXTREMES="${ANON_DISTRIBUTION_EXTREMES:-10}"

for variable in ANON_PROFIMEDIA_FLAT_INDEX ANON_PROFIMEDIA_IDS ANON_CLIP_CACHE ANON_MATRIX_MANIFEST; do
  value="${!variable}"
  if [[ ! -f "$value" || ! -r "$value" ]]; then
    echo "Required input is not a readable file: $variable=$value" >&2
    exit 1
  fi
  echo "$variable=$value"
done
for variable in ANON_DISTRIBUTION_BLOCK_SIZE ANON_DISTRIBUTION_BINS ANON_DISTRIBUTION_EXTREMES; do
  value="${!variable}"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$variable must be a positive integer; got '$value'" >&2
    exit 1
  fi
  echo "$variable=$value"
done
if (( ANON_DISTRIBUTION_BINS < 2 )); then
  echo "ANON_DISTRIBUTION_BINS must be at least 2" >&2
  exit 1
fi

# Use the exact interpreter checked before submission; no interactive shell startup.
export ANON_PYTHON="${ANON_PYTHON:-/path/to/experiment_data/faiss312/bin/python}"
[[ -x "$ANON_PYTHON" ]] || { echo "Python is not executable: $ANON_PYTHON" >&2; exit 1; }

export FAISS_THREADS="${PBS_NCPUS:-8}"
export OMP_NUM_THREADS="$FAISS_THREADS"
export OPENBLAS_NUM_THREADS="$FAISS_THREADS"
export MKL_NUM_THREADS="$FAISS_THREADS"
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export OMP_WAIT_POLICY=PASSIVE
echo "Distribution threads: FAISS=$FAISS_THREADS OMP=$OMP_NUM_THREADS OPENBLAS=$OPENBLAS_NUM_THREADS MKL=$MKL_NUM_THREADS"
"$ANON_PYTHON" -u "$EXPERIMENT_DIR/query_distance_distribution.py"
echo "=== Profimedia FlatIP distribution process completed: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
