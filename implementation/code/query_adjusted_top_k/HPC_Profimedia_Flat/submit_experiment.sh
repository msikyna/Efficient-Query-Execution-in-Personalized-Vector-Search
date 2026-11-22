#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
FLAT_INDEX="${ANON_PROFIMEDIA_FLAT_INDEX:-/path/to/anonymous_vector_search/implementation/code/shared/index/Profimedia_FlatIP_19569280.faiss}"
DEFAULT_IDS="$PWD/../../shared/index/21000000_ids.npy"
if [[ ! -f "$DEFAULT_IDS" ]]; then
  DEFAULT_IDS="/path/to/anonymous_vector_search/implementation/code/shared/index/21000000_ids.npy"
fi
IDS="${ANON_PROFIMEDIA_IDS:-$DEFAULT_IDS}"
VECTORS="${ANON_PROFIMEDIA_VECTORS:-/path/to/experiment_data/dataset/vectors}"
[[ -f "$IDS" ]] || { echo "Profimedia ID map not found: $IDS" >&2; exit 1; }
[[ -d "$VECTORS" ]] || { echo "Profimedia vector directory not found: $VECTORS" >&2; exit 1; }
echo "Using Profimedia ID map: $IDS"
echo "Using Profimedia vectors: $VECTORS"
qsub -v "ANON_EXPERIMENT_DIR=$PWD,ANON_PROFIMEDIA_FLAT_INDEX=$FLAT_INDEX,ANON_PROFIMEDIA_IDS=$IDS,ANON_PROFIMEDIA_VECTORS=$VECTORS" run_experiment.sh
