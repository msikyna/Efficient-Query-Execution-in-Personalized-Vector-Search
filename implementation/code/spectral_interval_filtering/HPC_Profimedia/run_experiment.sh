#!/bin/bash
#PBS -q large_mem
#PBS -l walltime=24:00:00
#PBS -l select=1:ncpus=8:mem=1000gb:scratch_local=400gb

set -euo pipefail
export ANON_TEST_RUN=0
EXPERIMENT_DIR="${ANON_EXPERIMENT_DIR:-${PBS_O_WORKDIR:?Submit from the spectral_interval_filtering directory}}"
exec bash "$EXPERIMENT_DIR/run_experiment_common.sh"
