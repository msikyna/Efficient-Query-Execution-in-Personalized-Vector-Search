#!/bin/bash
#PBS -q default
#PBS -l walltime=04:00:00
#PBS -l select=1:ncpus=1:mem=32gb:scratch_ssd=50gb

set -euo pipefail
export ANON_TEST_RUN=1
export ANON_RUN_KIND=test
EXPERIMENT_DIR="${ANON_EXPERIMENT_DIR:-${PBS_O_WORKDIR:?Submit from HPC_Profimedia}}"
exec bash "$EXPERIMENT_DIR/run_experiment_common.sh"
