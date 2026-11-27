#!/bin/bash
#PBS -q default
#PBS -l walltime=72:00:00
#PBS -l select=1:ncpus=8:mem=128gb

set -euo pipefail
EXPERIMENT_DIR="${ANON_EXPERIMENT_DIR:-${PBS_O_WORKDIR:?Submit from HPC_Profimedia_Flat}}"
exec bash "$EXPERIMENT_DIR/run_experiment_common.sh"
