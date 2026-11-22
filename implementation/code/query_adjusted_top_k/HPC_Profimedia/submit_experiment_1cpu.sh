#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
REPO_ROOT="$(cd ../../../.. && pwd)"
RESULTS_BASE="$REPO_ROOT/results/query_adjusted_top_k/HPC_Profimedia"
mkdir -p "$RESULTS_BASE"
# The directory must exist before qsub so PBS can deliver even startup errors there.
RUN_DIR="$(mktemp -d "$RESULTS_BASE/$(date -u +%Y%m%dT%H%M%SZ)_full_1cpu_XXXXXX")"
: > "$RUN_DIR/output_log.txt"
job="$(qsub -e "$RUN_DIR/error.txt" \
  -v "ANON_EXPERIMENT_DIR=$PWD,ANON_RESULTS_DIR=$RUN_DIR" \
  run_experiment_1cpu.sh)"
printf 'Submitted Profimedia 1-CPU job: %s\nResults: %s\n' "$job" "$RUN_DIR"
