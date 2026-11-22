#!/bin/bash
#PBS -q default
#PBS -l walltime=72:00:00
#PBS -l select=1:ncpus=8:mem=1000gb:scratch_local=400gb

set -euo pipefail
export ANON_TEST_RUN=0
export ANON_RUN_KIND=full_8cpu
EXPERIMENT_DIR="${ANON_EXPERIMENT_DIR:-${PBS_O_WORKDIR:?Submit from HPC_Profimedia_Flat}}"
exec bash "$EXPERIMENT_DIR/run_experiment_common.sh"
