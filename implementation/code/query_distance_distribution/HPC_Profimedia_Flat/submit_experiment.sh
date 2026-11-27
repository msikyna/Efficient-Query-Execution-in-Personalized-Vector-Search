#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

absolute_input_file() {
  local value="$1"
  if [[ ! -f "$value" || ! -r "$value" ]]; then
    echo "Required input is not a readable file: $value" >&2
    return 1
  fi
  local directory
  directory="$(cd "$(dirname "$value")" && pwd -P)"
  printf '%s/%s\n' "$directory" "$(basename "$value")"
}

FLAT_INDEX="$(absolute_input_file "${ANON_PROFIMEDIA_FLAT_INDEX:-/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss}")"
DEFAULT_IDS="$PWD/../../shared/index/21000000_ids.npy"
if [[ ! -f "$DEFAULT_IDS" ]]; then
  DEFAULT_IDS="/path/to/anonymous_vector_search/implementation/code/shared/index/21000000_ids.npy"
fi
IDS="$(absolute_input_file "${ANON_PROFIMEDIA_IDS:-$DEFAULT_IDS}")"
CLIP_CACHE="$(absolute_input_file "${ANON_CLIP_CACHE:-$PWD/../../shared/query_embeddings/clip_query_vectors_vit_l14_single.npz}")"
MATRIX_MANIFEST="$(absolute_input_file "${ANON_MATRIX_MANIFEST:-$PWD/../../shared/matrices/matrix_manifest.json}")"
BLOCK_SIZE="${ANON_DISTRIBUTION_BLOCK_SIZE:-4096}"
BINS="${ANON_DISTRIBUTION_BINS:-1000}"
EXTREMES="${ANON_DISTRIBUTION_EXTREMES:-10}"
PYTHON_BIN="$(absolute_input_file "${ANON_PYTHON:-/path/to/experiment_data/faiss312/bin/python}")"
[[ -x "$PYTHON_BIN" ]] || { echo "Python is not executable: $PYTHON_BIN" >&2; exit 1; }

for variable in BLOCK_SIZE BINS EXTREMES; do
  value="${!variable}"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$variable must be a positive integer; got '$value'" >&2
    exit 1
  fi
done
if (( BINS < 2 )); then
  echo "BINS must be at least 2" >&2
  exit 1
fi
for required in query_distance_distribution.py run_experiment.sh run_experiment_common.sh ../distribution.py ../preflight.py ../report_template.html ../result_readme.md; do
  [[ -r "$required" ]] || { echo "Required experiment code not found: $required" >&2; exit 1; }
done
for value in "$PWD" "$FLAT_INDEX" "$IDS" "$CLIP_CACHE" "$MATRIX_MANIFEST" "$PYTHON_BIN"; do
  if [[ "$value" == *","* || "$value" == *$'\n'* ]]; then
    echo "PBS -v input paths must not contain commas or newlines: $value" >&2
    exit 1
  fi
done
RESULTS_ENV=""
if [[ -n "${ANON_RESULTS_DIR:-}" ]]; then
  [[ "$ANON_RESULTS_DIR" = /* ]] || ANON_RESULTS_DIR="$PWD/$ANON_RESULTS_DIR"
  if [[ "$ANON_RESULTS_DIR" == *","* || "$ANON_RESULTS_DIR" == *$'\n'* ]]; then
    echo "PBS result path must not contain commas or newlines" >&2
    exit 1
  fi
  export ANON_RESULTS_DIR
  RESULTS_ENV=",ANON_RESULTS_DIR=$ANON_RESULTS_DIR"
fi

echo "Using existing Profimedia FlatIP index: $FLAT_INDEX"
echo "Using Profimedia ID map: $IDS"
echo "Using CLIP query cache: $CLIP_CACHE"
echo "Using query manifest: $MATRIX_MANIFEST"
echo "Block size: $BLOCK_SIZE; histogram bins: $BINS; extremes per side: $EXTREMES"
echo "Checking inputs and the same Python environment that the job will use..."
ANON_PROFIMEDIA_FLAT_INDEX="$FLAT_INDEX" ANON_PROFIMEDIA_IDS="$IDS" \
ANON_CLIP_CACHE="$CLIP_CACHE" ANON_MATRIX_MANIFEST="$MATRIX_MANIFEST" \
ANON_DISTRIBUTION_BLOCK_SIZE="$BLOCK_SIZE" ANON_DISTRIBUTION_BINS="$BINS" \
ANON_DISTRIBUTION_EXTREMES="$EXTREMES" FAISS_THREADS=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
"$PYTHON_BIN" "$PWD/query_distance_distribution.py" --preflight
qsub -v "ANON_EXPERIMENT_DIR=$PWD,ANON_PYTHON=$PYTHON_BIN,ANON_PROFIMEDIA_FLAT_INDEX=$FLAT_INDEX,ANON_PROFIMEDIA_IDS=$IDS,ANON_CLIP_CACHE=$CLIP_CACHE,ANON_MATRIX_MANIFEST=$MATRIX_MANIFEST,ANON_DISTRIBUTION_BLOCK_SIZE=$BLOCK_SIZE,ANON_DISTRIBUTION_BINS=$BINS,ANON_DISTRIBUTION_EXTREMES=$EXTREMES$RESULTS_ENV" run_experiment.sh
